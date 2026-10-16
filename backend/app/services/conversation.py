"""Conversation mode: the live translator's signs go to the conversation agent, which answers.

A :class:`ConversationSession` wraps one :class:`LiveTranslator` (camera frames -> signs ->
utterances, exactly as in live translation) and one :class:`ConversationAgent` (utterance ->
reply). It also accepts typed messages and the signer's answer to a clarification question,
and turns each reply's ASL gloss into a sign plan the page can play.
"""
from __future__ import annotations

import threading
from collections import defaultdict

from ..agent.conversation import AgentReply, ConversationAgent, InvalidAction, UserInput
from ..agent.signing import SignLibrary, plan_signs
from .live import LiveInputError, LiveOutput, LiveTranslator

MAX_TEXT_CHARS = 500


class ConversationSession:
    def __init__(self, translator: LiveTranslator, agent: ConversationAgent, library: SignLibrary):
        self.tr = translator
        self.agent = agent
        self.library = library
        self._lock = threading.Lock()  # one agent turn at a time: turns share the conversation memory
        self._unrecognized: dict[int, int] = defaultdict(int)
        self._typed_id = 0
        translator.keep_low_confidence = True

    @property
    def session_id(self) -> str:
        return self.tr.session_id

    @property
    def stats(self) -> dict:
        return {**self.tr.stats, "turns": sum(1 for t in self.agent.memory.turns if t.role == "user")}

    def ready_message(self) -> dict:
        msg = self.tr.ready_message()
        msg["notes"] = [n.replace("Captions cover", "The agent understands") for n in msg["notes"]]
        msg.update(mode="conversation", agent=self.agent.name, reply_mode=self.agent.reply_mode,
                   sign_references=len(self.library.labels()))
        return msg

    def reply_message(self, reply: AgentReply) -> dict:
        return {"type": "agent_reply", **reply.as_dict(), "signs": plan_signs(reply.gloss, self.agent.vocab, self.library)}

    def greeting(self) -> dict:
        with self._lock:
            return self.reply_message(self.agent.greeting())

    # ------------------------------------------------------------------ inputs
    def utterances(self, out: LiveOutput) -> list[UserInput]:
        """Agent inputs from one batch of translator output: utterances with usable signs, and
        utterances where every sign was unreadable (the agent asks the signer to repeat those)."""
        ready = {uid: signs for uid, signs in out.compose}
        inputs = []
        for m in out.messages:
            if m["type"] == "sign" and m["status"] in ("unrecognized", "no_recognizer"):
                self._unrecognized[m["utterance_id"]] += 1
            elif m["type"] == "utterance_end":
                uid = m["utterance_id"]
                missed = self._unrecognized.pop(uid, 0)
                if uid in ready:
                    inputs.append(UserInput(uid, "signs", ready[uid], unrecognized=missed))
                elif missed:
                    inputs.append(UserInput(uid, "signs", [], unrecognized=missed))
        return inputs

    def text_input(self, msg: dict) -> UserInput:
        text = str(msg.get("text") or "").strip()
        if not text:
            raise LiveInputError("bad_message", "Typed messages need some text.")
        if len(text) > MAX_TEXT_CHARS:
            raise LiveInputError("bad_message", f"Typed messages are limited to {MAX_TEXT_CHARS} characters.")
        self._typed_id += 1
        return UserInput(-self._typed_id, "text", text=text)  # negative ids never collide with signed utterances

    def choice_input(self, msg: dict) -> UserInput:
        label = msg.get("label")
        if label is not None and not isinstance(label, str):
            raise LiveInputError("bad_message", "'label' must be a sign label or null.")
        with self._lock:
            pending = self.agent.memory.pending
            try:
                return self.agent.choice_input(pending.utterance_id if pending else 0, label)
            except InvalidAction as e:
                raise LiveInputError("no_question", str(e)) from e

    def set_reply_mode(self, msg: dict) -> dict:
        try:
            self.agent.set_reply_mode(str(msg.get("reply_mode")))
        except ValueError as e:
            raise LiveInputError("bad_message", str(e)) from e
        return {"type": "settings", "reply_mode": self.agent.reply_mode}

    # ------------------------------------------------------------------ agent
    def respond(self, inp: UserInput) -> dict:
        """Blocking (may call the LLM several times); the WebSocket handler runs it off the event loop."""
        with self._lock:
            return self.reply_message(self.agent.turn(inp))

    def close(self) -> None:
        self.tr.close()
