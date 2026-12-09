"""Conversation mode: the live translator's signs go to the conversation agent, which answers.

A :class:`ConversationSession` wraps one :class:`LiveTranslator` (camera frames -> signs ->
utterances, exactly as in live translation) and one :class:`ConversationAgent` (utterance ->
reply). It also accepts typed messages and the signer's answer to a clarification question,
and turns each reply's ASL gloss into a sign plan the page can play.
"""
from __future__ import annotations

import logging
import threading
import time
from collections import defaultdict

import numpy as np

from ..agent.conversation import AgentReply, ConversationAgent, InvalidAction, UserInput
from ..agent.signing import SignLibrary, normalize, plan_signs
from ..vision.fingerspell import FingerspellReader, SpelledWords
from .learning import PersonalLearning
from .live import SPELL_REST_MS, LiveInputError, LiveOutput, LiveTranslator

log = logging.getLogger(__name__)

MAX_TEXT_CHARS = 500


def practice_word(word) -> str | None:
    """A word to practise spelling, as the reader writes it (lower case letters, spaces, ' and -), or None."""
    if not isinstance(word, str):
        return None
    w = " ".join("".join(c for c in word.lower() if c.isalpha() or c in " '-").split())
    return w if 2 <= len(w) <= 30 else None


class ConversationSession:
    def __init__(self, translator: LiveTranslator, agent: ConversationAgent, library: SignLibrary,
                 learning: PersonalLearning | None = None, speller: FingerspellReader | None = None,
                 spelled_words: SpelledWords | None = None):
        self.tr = translator
        self.agent = agent
        self.library = library
        self.learning = learning
        self.learn = learning is not None  # save corrected signs as training clips (the signer can turn it off)
        self._lock = threading.Lock()  # one agent turn at a time: turns share the conversation memory
        self._unrecognized: dict[int, int] = defaultdict(int)
        self._typed_id = 0
        self.speller = speller
        self.spelled_words = spelled_words  # names and words the signer spells often; readings snap to them
        self._spell_target: dict | None = None  # the word a spelling replaces: {utterance_id, segment_id}
        self._practice: str | None = None  # practice: the word being spelled, saved to train the reader on this signer
        self._spell_read = 0  # frames already decoded for the live "spelling" preview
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
        msg.update(mode="conversation", agent=self.agent.name, agent_model=self._model(),
                   reply_mode=self.agent.reply_mode,
                   sign_references=len(self.library.labels()), learn=self.learn,
                   learning=self.learning.stats() if self.learning else None,
                   spell=bool(self.speller and self.speller.available))
        return msg

    def _model(self) -> str | None:
        """The language model's name, once it is known (the workshop's comes with its first answer)."""
        model = getattr(self.agent.provider, "model", None)
        return None if model in (None, "", "workshop selection") else model

    def reply_message(self, reply: AgentReply) -> dict:
        model = self._model() if reply.agent.startswith("llm:") else None  # the model that wrote this reply
        return {"type": "agent_reply", **reply.as_dict(), "agent_model": model,
                "signs": plan_signs(reply.gloss, self.agent.vocab, self.library)}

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
                    signs = [self.learning.adjust(x) for x in ready[uid]] if self.learning else ready[uid]
                    inputs.append(UserInput(uid, "signs", signs, unrecognized=missed, face=m.get("face")))
                elif missed:
                    inputs.append(UserInput(uid, "signs", [], unrecognized=missed))
        return inputs

    def text_input(self, msg: dict, how: str | None = None) -> UserInput:
        text = str(msg.get("text") or "").strip()
        if not text:
            raise LiveInputError("bad_message", "Typed messages need some text.")
        if len(text) > MAX_TEXT_CHARS:
            raise LiveInputError("bad_message", f"Typed messages are limited to {MAX_TEXT_CHARS} characters.")
        self._typed_id += 1
        how = how or ("picked" if msg.get("how") == "picked" else "typed")  # picked: one of the agent's suggestions
        # negative ids never collide with signed utterances
        return UserInput(-self._typed_id, "text", text=text, how=how)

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

    def correction(self, msg: dict) -> tuple[UserInput | None, dict]:
        """The signer fixed (or confirmed) one word of what they signed: {"type": "correct", "utterance_id",
        "segment_id", "label": str | null, "text": str | null}. Learns from it, and returns the re-answer turn to
        run (None when the word was only confirmed) and an acknowledgement message for the page."""
        try:
            uid, seg = int(msg.get("utterance_id")), int(msg.get("segment_id"))
        except (TypeError, ValueError):
            raise LiveInputError("bad_message", "'utterance_id' and 'segment_id' must be numbers.") from None
        label, text = msg.get("label"), msg.get("text")
        if (label is not None and not isinstance(label, str)) or (text is not None and not isinstance(text, str)):
            raise LiveInputError("bad_message", "'label' and 'text' must be strings or null.")
        with self._lock:
            try:
                inp = self.agent.correction_input(uid, seg, label, text)
            except InvalidAction as e:
                raise LiveInputError("cannot_correct", str(e)) from e
        c = inp.correction or {}
        before, after = c.get("before"), c.get("after")
        saved = None
        if self.learning and after:
            rec = self.tr.recognizers.get(self.tr.method) if self.tr.method else None
            name = (rec.sign_name(after) if hasattr(rec, "sign_name") else None) or (normalize(text) if text else None)
            saved = self.learning.record(before, after, self.tr.sign_frames.get(seg), name, save_clip=self.learn)
        ack = {"type": "learned", "utterance_id": uid, "segment_id": seg, "before": before, "after": after,
               "saved_clip": bool(saved), "learning": self.learning.stats() if self.learning else None}
        return (None if before == after else inp), ack

    def reading(self, msg: dict) -> tuple[UserInput, list[dict]]:
        """The signer tapped another reading of what they signed: {"type": "reading", "utterance_id", "index"}.
        Learns from every sign it changes, and returns the re-answer turn and one acknowledgement per changed sign."""
        try:
            uid, index = int(msg.get("utterance_id")), int(msg.get("index"))
        except (TypeError, ValueError):
            raise LiveInputError("bad_message", "'utterance_id' and 'index' must be numbers.") from None
        with self._lock:
            try:
                inp = self.agent.reading_input(uid, index)
            except InvalidAction as e:
                raise LiveInputError("cannot_correct", str(e)) from e
        acks = []
        for c in (inp.correction or {}).get("changes", []):
            seg, before, after = c["segment_id"], c["before"], c["after"]
            saved = None
            if self.learning and after:
                rec = self.tr.recognizers.get(self.tr.method) if self.tr.method else None
                name = rec.sign_name(after) if hasattr(rec, "sign_name") else None
                saved = self.learning.record(before, after, self.tr.sign_frames.get(seg), name, save_clip=self.learn)
            acks.append({"type": "learned", "utterance_id": uid, "segment_id": seg, "before": before, "after": after,
                         "saved_clip": bool(saved), "learning": self.learning.stats() if self.learning else None})
        return inp, acks

    # ------------------------------------------------------------------ fingerspelling
    def spell(self, msg: dict) -> tuple[list[dict], UserInput | None]:
        """{"type": "spell", "on": true, "utterance_id"?, "segment_id"?} starts reading fingerspelled letters (for a
        name, or to replace one word of an earlier utterance); {"type": "spell", "on": false} reads what was spelled
        and sends it on, {"type": "spell", "cancel": true} drops it. With "practice": "<word>" the signer is spelling
        that word to train the reader: it is saved with its word and not sent to the agent.
        Returns messages for the page and the turn to run."""
        if msg.get("on"):
            if not (self.speller and self.speller.available):
                raise LiveInputError("spell_unavailable", "Fingerspelling needs its model: run scripts/train_fingerspelling.py.")
            target = None
            if msg.get("utterance_id") is not None and msg.get("segment_id") is not None:
                try:
                    target = {"utterance_id": int(msg["utterance_id"]), "segment_id": int(msg["segment_id"])}
                except (TypeError, ValueError):
                    raise LiveInputError("bad_message", "'utterance_id' and 'segment_id' must be numbers.") from None
            practice = practice_word(msg.get("practice"))
            if msg.get("practice") is not None and not practice:
                raise LiveInputError("bad_message", "'practice' must be a word of 2-30 letters.")
            self.tr.spelling, self._spell_target, self._spell_read, self._practice = [], target, 0, practice
            self.tr.spell_hand_t = None
            return [{"type": "spelling", "on": True, "text": "", "target": target, "practice": practice}], None
        frames, target, practice = self.tr.spelling, self._spell_target, self._practice
        self.tr.spelling, self._spell_target, self._practice = None, None, None
        if frames is None:
            return [], None
        text, conf = self.speller.read(np.stack(frames), self._known()) if frames and not msg.get("cancel") else ("", 0.0)
        word = " ".join(text.split())
        if practice:
            saved = self._keep_practice(np.stack(frames), practice) if frames and not msg.get("cancel") else None
            return [{"type": "spelling", "on": False, "text": word, "confidence": round(conf, 3), "target": None,
                     "practice": practice, "practice_saved": saved}], None
        if frames and not msg.get("cancel"):
            self._keep_attempt(np.stack(frames), word)
        done = {"type": "spelling", "on": False, "text": word, "confidence": round(conf, 3), "target": target}
        if not word:
            return [done], None
        if target:
            inp, ack = self.correction({"type": "correct", **target, "label": None, "text": word})
            return [done, ack], inp
        return [done], self.text_input({"text": word}, how="spelled")

    def _known(self) -> list[str]:
        return self.spelled_words.list() if self.spelled_words is not None else []

    def _keep_practice(self, frames: np.ndarray, word: str, keep: int = 2000) -> int | None:
        """A practice spelling as landmarks (never video) in <data_dir>/spelling_practice/<word>__<time>.npy, for
        scripts/train_fingerspelling.py --personal. Returns how many recordings of this word there are now."""
        if len(frames) < 6 or not self.tr.settings.keep_spellings:  # too short to hold a word, or hosted
            return None
        try:
            d = self.tr.settings.data_dir / "spelling_practice"
            d.mkdir(parents=True, exist_ok=True)
            np.save(d / f"{word}__{time.strftime('%Y%m%d-%H%M%S')}-{int(time.time() * 1000) % 1000:03d}.npy", frames.astype(np.float16))
            for old in sorted(d.glob("*.npy"), key=lambda p: p.stat().st_mtime)[:-keep]:
                old.unlink()
            return len(list(d.glob(f"{word}__*.npy")))
        except OSError as e:
            log.warning("could not keep the practice spelling: %s", e)
            return None

    def _keep_attempt(self, frames: np.ndarray, word: str, keep: int = 10) -> None:
        """The last few spellings as landmarks (hand, body and face points; never video), in
        <data_dir>/spelling_attempts/, so a reading that went wrong can be looked into."""
        if not self.tr.settings.keep_spellings:
            return
        try:
            d = self.tr.settings.data_dir / "spelling_attempts"
            d.mkdir(parents=True, exist_ok=True)
            name = time.strftime("%Y%m%d-%H%M%S") + "-" + ("".join(c for c in word if c.isalnum())[:20] or "nothing")
            np.save(d / f"{name}.npy", frames.astype(np.float16))
            for old in sorted(d.glob("*.npy"))[:-keep]:
                old.unlink()
        except OSError as e:  # a full disk must not break the call
            log.warning("could not keep the spelling attempt: %s", e)

    def spelling_ended(self) -> bool:
        """Whether the signer finished spelling by lowering their hands (then the word is read without a tap)."""
        if self.tr.spelling is None or self.tr.spell_hand_t is None or len(self.tr.spelling) < 6:
            return False
        return self.tr._last_t - self.tr.spell_hand_t >= SPELL_REST_MS

    def spelling_preview(self) -> dict | None:
        """What has been spelled so far, every few frames while spelling."""
        frames = self.tr.spelling
        if frames is None or not self.speller or len(frames) - self._spell_read < 4:
            return None
        self._spell_read = len(frames)
        text, conf = self.speller.read(np.stack(frames), self._known())
        return {"type": "spelling", "on": True, "text": " ".join(text.split()), "confidence": round(conf, 3),
                "target": self._spell_target}

    def set_reply_mode(self, msg: dict) -> dict:
        if "learn" in msg:
            self.learn = bool(msg["learn"]) and self.learning is not None
        if "reply_mode" in msg:
            try:
                self.agent.set_reply_mode(str(msg.get("reply_mode")))
            except ValueError as e:
                raise LiveInputError("bad_message", str(e)) from e
        return {"type": "settings", "reply_mode": self.agent.reply_mode, "learn": self.learn}

    # ------------------------------------------------------------------ agent
    def respond(self, inp: UserInput) -> dict:
        """Blocking (may call the LLM several times); the WebSocket handler runs it off the event loop."""
        with self._lock:
            return self.reply_message(self.agent.turn(inp))

    def close(self) -> None:
        self.tr.close()
