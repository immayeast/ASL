"""Conversation mode: the agent's tool loop, memory, confidence handling, ASL sign plans and the WebSocket."""
import json

import numpy as np
import pytest
import synthetic as S
from conftest import FakeRecognizer
from fastapi.testclient import TestClient

from app.agent.composer import UtteranceSign
from app.agent.conversation import ConversationAgent, InvalidAction, Turn, UserInput
from app.agent.signing import SignLibrary, gloss_from_text, plan_signs
from app.llm.providers import ProviderError, ToolCall
from app.main import create_app

HELLO = UtteranceSign(1, "accepted", "HELLO", "Hello", 0.93)
UNSURE = UtteranceSign(2, "uncertain", "WATER", "Water", 0.5, [{"label": "WATER", "english": "Water", "score": 0.5},
                                                                {"label": "EAT", "english": "Eat", "score": 0.4}])


class ScriptedProvider:
    """Returns the scripted tool calls in order and records every prompt it was sent."""

    name = "fake"
    model = "fake-1"

    def __init__(self, *calls):
        self.calls = list(calls)
        self.prompts = []
        self.tools = []

    def choose_tool(self, system, user, tools):
        self.prompts.append(user)
        self.tools.append([t["name"] for t in tools])
        nxt = self.calls.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        name, args = nxt
        return ToolCall(name, args, "", self.model, {})


def signs_input(*signs, uid=1, unrecognized=0):
    return UserInput(uid, "signs", list(signs), unrecognized=unrecognized)


# ---------------------------------------------------------------- sign plans
def test_plan_signs_uses_vocabulary_and_fingerspells_the_rest(vocab, tmp_path):
    (tmp_path / "HELLO.json").write_text(json.dumps({"fps": 15, "frames": [{"hands": {}, "pose": None}]}))
    plan = plan_signs(["HELLO", "FS:Sam", "thank you", "zebra", "", "!!"], vocab, SignLibrary(tmp_path))
    assert [p["kind"] for p in plan] == ["sign", "fingerspell", "sign", "fingerspell"]
    assert plan[0]["has_reference"] is True and plan[0]["hint"]
    assert plan[1] == {"kind": "fingerspell", "word": "SAM", "letters": ["S", "A", "M"]}
    assert plan[2]["label"] == "THANK_YOU" and plan[2]["has_reference"] is False
    assert plan[3]["letters"] == list("ZEBRA")


def test_sign_library_ignores_bad_files_and_unsafe_labels(tmp_path):
    (tmp_path / "GOOD.json").write_text("{not json")
    lib = SignLibrary(tmp_path)
    assert lib.get("GOOD") is None and lib.get("../etc/passwd") is None and not lib.has("../x")


def test_gloss_from_text_keeps_signable_words_in_order(vocab):
    assert gloss_from_text("Hello! Thank you for the water.", vocab) == ["HELLO", "THANK_YOU", "WATER"]
    # words without a sign are fingerspelled, so the signed reply carries the whole message; "is", "the" are not signed
    assert gloss_from_text("Hello Kikki, the water is here.", vocab) == ["HELLO", "FS:KIKKI", "WATER"]


def test_llm_agent_opens_the_call_itself_and_falls_back_to_the_fixed_greeting(vocab):
    p = ScriptedProvider(("reply", {"text": "Hi there! How are you today?", "understood": "", "asl_gloss": ["HELLO", "HOW", "YOU"],
                                    "suggestions": ["Good", "Tired"]}))
    a = ConversationAgent(vocab, p)
    g = a.greeting()
    assert g.kind == "greeting" and g.text == "Hi there! How are you today?" and g.agent == "llm:fake"
    assert g.suggestions == ["Good", "Tired"] and g.understood is None and "has just started" in p.prompts[0]
    assert a.memory.turns[-1].text == "Hi there! How are you today?"
    down = ConversationAgent(vocab, ScriptedProvider(ProviderError("HTTP 500")))
    g = down.greeting()
    assert g.text.startswith("Hi! I'm the ASL Conversation Agent") and g.agent == "rule" and "HTTP 500" in g.fallback_reason


# ---------------------------------------------------------------- rule agent (no LLM)
def test_rule_agent_greets_replies_and_remembers_turns(vocab):
    a = ConversationAgent(vocab)
    assert a.greeting().kind == "greeting"
    r = a.turn(signs_input(HELLO))
    assert r.kind == "reply" and r.understood == "Hello." and r.agent == "rule" and r.confidence == "clear"
    assert r.gloss[0] == "HELLO" and r.words[0]["source"] == "recognized"
    assert [t.role for t in a.memory.turns] == ["agent", "user", "agent"]


def test_rule_agent_answers_its_best_guess_and_offers_alternatives(vocab):
    a = ConversationAgent(vocab)
    r = a.turn(signs_input(HELLO, UNSURE))
    assert r.kind == "reply" and r.confidence == "partial" and r.options == [] and a.memory.pending is None
    assert r.words[1]["label"] == "WATER" and r.words[1]["source"] == "best_guess" and r.words[1]["status"] == "uncertain"
    assert r.words[1]["alternatives"] == [{"label": "EAT", "english": "Eat"}]


def test_correction_re_answers_and_is_remembered(vocab):
    a = ConversationAgent(vocab)
    a.turn(signs_input(HELLO, UNSURE))
    with pytest.raises(InvalidAction):
        a.correction_input(1, 2, "FRIEND_NOT_A_SIGN")
    with pytest.raises(InvalidAction):
        a.correction_input(99, 2, "EAT")
    inp = a.correction_input(1, 2, "EAT")
    assert inp.kind == "correction" and inp.correction == {"segment_id": 2, "before": "WATER", "after": "EAT"}
    r = a.turn(inp)
    assert r.kind == "reply" and r.confidence == "confirmed" and "eat" in r.text.lower()
    assert [w["source"] for w in r.words] == ["recognized", "confirmed"]
    assert a.memory.corrections == ["WATER -> EAT"] and a.memory.turns[-2].kind == "corrected"
    # typed fix and removing the word
    typed = a.correction_input(1, 2, None, "coffee")
    assert typed.signs[1].english == "coffee" and typed.correction["after"] == "COFFEE"
    assert [s.segment_id for s in a.correction_input(1, 2, None).signs] == [1]


def test_unclear_utterance_asks_to_repeat_and_then_suggests_typing(vocab):
    p = ScriptedProvider()  # must never be called for an unreadable utterance
    a = ConversationAgent(vocab, p)
    replies = [a.turn(signs_input(uid=i, unrecognized=1)) for i in range(3)]
    assert all(r.kind == "missed" and r.gloss == [] for r in replies)
    assert "again" in replies[0].text and "type" in replies[2].text and p.prompts == []
    assert all(t.role == "user" for t in a.memory.turns[1:])  # a miss is a hint, not an agent turn


def test_typed_message_gets_a_reply(vocab):
    a = ConversationAgent(vocab)
    r = a.turn(UserInput(-1, "text", text="thank you so much"))
    assert r.kind == "reply" and r.understood == "thank you so much" and r.confidence == "typed"
    assert a.memory.turns[-2].kind == "typed"


# ---------------------------------------------------------------- LLM agent
def test_llm_agent_replies_in_one_call_and_remembers(vocab):
    p = ScriptedProvider(
        ("reply", {"understood": "Hello, I want water.", "choices": [{"segment_id": 1, "label": "HELLO"}, {"segment_id": 2, "label": "WATER"}],
                   "text": "Hi Sam! I'll get you some water.", "asl_gloss": ["HELLO", "FS:SAM", "WATER", "GIVE", "NOTASIGN"],
                   "remember": ["The signer's name is Sam."]}),
    )
    a = ConversationAgent(vocab, p)
    r = a.turn(signs_input(HELLO, UNSURE))
    assert r.kind == "reply" and r.agent == "llm:fake" and r.fallback_reason is None
    assert len(p.prompts) == 1 and p.tools[0] == ["reply"]  # the vocabulary is in the prompt, so no lookups
    assert r.words[1] == {"segment_id": 2, "label": "WATER", "english": "Water", "source": "chosen_from_context",
                         "status": "uncertain", "alternatives": [{"label": "EAT", "english": "Eat"}]}
    assert r.gloss[-1] == "FS:NOTASIGN"  # unknown labels are fingerspelled, not trusted
    assert [s["tool"] for s in r.steps] == ["remember", "reply"]
    assert a.memory.facts == ["The signer's name is Sam."]
    assert "landmarks" not in p.prompts[0] and json.loads(p.prompts[0].split("\n")[3])["signs"][1]["candidates"][1]["label"] == "EAT"
    # the next turn sees the fact and the previous exchange
    p.calls.append(("reply", {"understood": "Thank you.", "choices": [{"segment_id": 3, "label": "THANK_YOU"}],
                              "text": "You're welcome, Sam.", "asl_gloss": ["FS:SAM"]}))
    a.turn(signs_input(UtteranceSign(3, "accepted", "THANK_YOU", "Thank you", 0.9), uid=2))
    ctx = json.loads(p.prompts[-1].split("\n")[1])
    assert ctx["facts_about_signer"] == ["The signer's name is Sam."] and ctx["recent_turns"][-1]["text"].startswith("Hi Sam")


def test_llm_agent_builds_up_topics_and_remembers_them_in_the_next_call(vocab, tmp_path):
    mem = tmp_path / "memory.json"
    hello = {"understood": "Hello.", "choices": [{"segment_id": 1, "label": "HELLO"}], "asl_gloss": ["HELLO"]}
    p = ScriptedProvider(
        ("reply", {**hello, "text": "Hi! Big plans this weekend?", "remember": ["Their name is Kiki."], "topic": "weekend plans",
                   "topic_summary": "Kiki is going to Boston on Saturday.", "open_threads": ["Ask how the Boston trip went"]}),
        ("reply", {**hello, "text": "Coffee sounds good.", "topic": "coffee", "topic_summary": "Kiki likes coffee."}),
        ("reply", {**hello, "text": "Back to Boston: by train?", "topic": "Weekend plans",
                   "topic_summary": "Boston on Saturday, probably by train.", "open_threads": []}))
    a = ConversationAgent(vocab, p, memory_path=mem)
    a.turn(signs_input(HELLO, uid=1))
    r = a.turn(signs_input(HELLO, uid=2))
    assert {"tool": "topic", "summary": "coffee"} in r.steps
    a.turn(signs_input(HELLO, uid=3))
    ctx = a.memory.context()
    # going back to a topic picks it up (same entry, now current) and updates what was said about it
    assert [t["topic"] for t in ctx["earlier_topics"]] == ["coffee"] and ctx["current_topic"]["topic"] == "Weekend plans"
    assert ctx["current_topic"]["summary"] == "Boston on Saturday, probably by train." and ctx["open_threads"] == []
    assert "earlier_topics" in p.prompts[-1] and "Kiki likes coffee." in p.prompts[-1]

    # the next call keeps it, but opens as with someone new: earlier calls are recalled only when the signer asks
    p2 = ScriptedProvider(("reply", {"text": "Hi! How are you?", "understood": ""}),
                          ("reply", {**hello, "text": "Hi again!"}),
                          ("reply", {"understood": "Do you remember me?", "choices": [{"segment_id": 7, "label": "REMEMBER"}],
                                     "text": "Yes, Kiki! How was Boston?", "asl_gloss": ["FS:KIKI"]}),
                          ("reply", {**hello, "text": "Good."}))
    b = ConversationAgent(vocab, p2, memory_path=mem)
    b.greeting()
    b.turn(signs_input(HELLO, uid=1))
    assert not any("Kiki" in q or "Boston" in q or "from_earlier_calls" in q for q in p2.prompts)
    b.turn(signs_input(UtteranceSign(7, "accepted", "REMEMBER", "Remember", 0.9), uid=2))
    ctx = json.loads(p2.prompts[-1].split("\n")[1])["from_earlier_calls"]
    assert "Their name is Kiki." in ctx["facts_about_signer"] and "Back to Boston" in json.dumps(ctx["end_of_previous_call"])
    b.turn(signs_input(HELLO, uid=3))
    assert "from_earlier_calls" in p2.prompts[-1]  # for the rest of the call
    b._save()
    assert "Their name is Kiki." in json.loads(mem.read_text())["facts"]  # what earlier calls left is kept
    b.forget()
    assert not mem.exists() and ConversationAgent(vocab, memory_path=mem).memory.context()["facts_about_signer"] == []


def test_llm_agent_can_look_up_signs_when_the_vocabulary_is_large(vocab, monkeypatch):
    monkeypatch.setattr("app.agent.conversation.INLINE_VOCAB_LIMIT", 3)
    p = ScriptedProvider(
        ("lookup_signs", {"words": ["hello", "Sam"]}),
        ("reply", {"understood": "Hello.", "choices": [{"segment_id": 1, "label": "HELLO"}], "text": "Hi Sam!", "asl_gloss": ["HELLO", "FS:SAM"]}),
    )
    r = ConversationAgent(vocab, p).turn(signs_input(HELLO))
    assert p.tools[0] == ["reply", "lookup_signs"] and [s["tool"] for s in r.steps] == ["lookup_signs", "reply"]
    obs = p.prompts[1].split("Results of your tool calls this turn (JSON):\n")[1]
    assert json.loads(obs)[0]["result"] == {"hello": "HELLO", "Sam": "fingerspell"}


def test_llm_agent_corrects_itself_after_a_rejected_call(vocab):
    p = ScriptedProvider(
        ("reply", {"understood": "x", "choices": [{"segment_id": 1, "label": "GOOD"}], "text": "Hi", "asl_gloss": []}),
        ("reply", {"understood": "Hello.", "choices": [{"segment_id": 1, "label": "HELLO"}], "text": "Hello there!", "asl_gloss": []}),
    )
    r = ConversationAgent(vocab, p).turn(signs_input(HELLO))
    assert r.text == "Hello there!" and r.gloss == ["HELLO"]  # empty gloss is derived from the text
    assert r.steps[0]["error"] and "cannot be changed" in json.loads(p.prompts[1].split("(JSON):\n")[-1])[0]["error"]


def test_llm_agent_never_asks_it_answers(vocab):
    ask = ("ask_to_repeat", {"message": "Water or eat?", "segment_id": 2, "options": ["WATER", "EAT"]})
    p = ScriptedProvider(ask, ("reply", {"understood": "Hello, water.", "choices": [{"segment_id": 1, "label": "HELLO"},
                                                                                     {"segment_id": 2, "label": None}],
                                         "text": "Hi! What can I get you?", "asl_gloss": ["HELLO"]}))
    r = ConversationAgent(vocab, p).turn(signs_input(HELLO, UNSURE))
    assert "ask_to_repeat" not in p.tools[0] and r.steps[0]["error"]
    assert r.kind == "reply" and r.words[1]["label"] is None and r.words[1]["source"] == "left_out"


def test_last_step_only_offers_terminal_tools_and_falls_back(vocab, monkeypatch):
    monkeypatch.setattr("app.agent.conversation.INLINE_VOCAB_LIMIT", 3)
    p = ScriptedProvider(*[("lookup_signs", {"words": [f"w{i}"]}) for i in range(4)])
    r = ConversationAgent(vocab, p, max_steps=4).turn(signs_input(HELLO))
    assert p.tools[-1] == ["reply"]
    assert r.agent == "rule" and "no valid reply" in r.fallback_reason


def test_provider_failure_falls_back_to_rules(vocab):
    r = ConversationAgent(vocab, ScriptedProvider(ProviderError("rate limited"))).turn(signs_input(HELLO))
    assert r.kind == "reply" and r.agent == "rule" and "rate limited" in r.fallback_reason


# ---------------------------------------------------------------- WebSocket
def stream(labels, seed=0):
    rng = np.random.default_rng(seed)
    return S.generate_stream(labels, S.make_signer(f"C{seed}", rng), rng, fps=30.0, rest_ms=700.0)


def as_msg(t, fl):
    return {"type": "landmarks", "t": t, "pose": fl.pose.tolist() if fl.pose is not None else None,
            "hands": [{"handedness": h.handedness, "score": h.score, "landmarks": h.landmarks.tolist()} for h in fl.hands]}


def receive_until(ws, kind):
    got = []
    while True:
        m = ws.receive_json()
        got.append(m)
        if m["type"] == kind:
            return got


@pytest.fixture
def app(settings):
    app = create_app(settings)
    fake = FakeRecognizer({(False, "uniform"): [("HELLO", 0.92), ("GOOD", 0.04)]})
    app.state.service.recognizer_factory = lambda s, scenario=None: {"landmark_classifier": fake}
    return app


def test_conversation_socket_answers_signs_text_and_choices(app):
    with TestClient(app) as c, c.websocket_connect("/api/conversation") as ws:
        ready = ws.receive_json()
        assert ready["type"] == "ready" and ready["mode"] == "conversation" and ready["agent"] == "rule"
        assert ws.receive_json() == {"type": "agent_thinking", "utterance_id": 0, "input": "opening"}
        hello = ws.receive_json()
        assert hello["type"] == "agent_reply" and hello["kind"] == "greeting" and hello["signs"][0]["label"] == "HELLO"
        for t, fl in stream(["HELLO"], seed=1).frames:
            ws.send_text(json.dumps(as_msg(t, fl)))
        ws.send_text(json.dumps({"type": "flush"}))
        got = receive_until(ws, "agent_reply")
        assert any(m["type"] == "sign" and m["english"] == "Hello" for m in got)
        assert any(m["type"] == "agent_thinking" for m in got) and not any(m["type"] == "sentence" for m in got)
        reply = got[-1]
        assert reply["kind"] == "reply" and reply["understood"] == "Hello." and reply["signs"][0]["kind"] == "sign"

        ws.send_text(json.dumps({"type": "settings", "reply_mode": "asl"}))
        assert receive_until(ws, "settings")[-1] == {"type": "settings", "reply_mode": "asl", "learn": True}
        ws.send_text(json.dumps({"type": "text", "text": "my name is Sam"}))
        typed = receive_until(ws, "agent_reply")[-1]
        assert typed["confidence"] == "typed" and typed["understood"] == "my name is Sam"

        ws.send_text(json.dumps({"type": "choose", "label": "HELLO"}))
        assert receive_until(ws, "error")[-1]["code"] == "no_question"
        ws.send_text(json.dumps({"type": "reading", "utterance_id": reply["utterance_id"], "index": 0}))
        assert receive_until(ws, "error")[-1]["code"] == "cannot_correct"  # HELLO was clear: no other readings
        ws.send_text(json.dumps({"type": "text", "text": ""}))
        assert receive_until(ws, "error")[-1]["code"] == "bad_message"
        ws.send_text(json.dumps({"type": "stop"}))


def test_conversation_signs_and_sign_references_endpoints(app, settings):
    settings.sign_refs_dir.mkdir(parents=True)
    (settings.sign_refs_dir / "HELLO.json").write_text(json.dumps({"label": "HELLO", "fps": 15, "frames": [{"hands": {}, "pose": None}]}))
    with TestClient(app) as c:
        signs = c.get("/api/signs").json()["signs"]
        assert next(s for s in signs if s["label"] == "HELLO")["has_reference"] is True
        assert c.get("/api/signs/HELLO/reference").json()["fps"] == 15
        assert c.get("/api/signs/GOOD/reference").status_code == 404
        plan = c.get("/api/signs/plan", params={"gloss": "HELLO,FS:AB"}).json()["signs"]
        assert [p["kind"] for p in plan] == ["sign", "fingerspell"]


def test_conversation_can_use_its_own_faster_model(settings, monkeypatch):
    from app.llm.providers import build_provider

    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    s = settings.model_copy(update={"llm_provider": "anthropic", "conversation_anthropic_model": "claude-haiku-5-5"})
    assert build_provider(s).model == "claude-opus-5-5"
    assert build_provider(s, conversation=True).model == "claude-haiku-5-5"
    assert build_provider(settings.model_copy(update={"llm_provider": "anthropic"}), conversation=True).model == "claude-opus-5-5"


def test_agent_vocabulary_grows_to_every_sign_the_model_knows(vocab):
    from app.agent.signing import extend_vocabulary

    big = extend_vocabulary(vocab, [("HELLO", "Hello"), ("WANT", "want"), ("THANK_YOU", "Thank you"), ("bad-label", "x")])
    assert "WANT" in big["by_label"] and len(big["signs"]) == len(vocab["signs"]) + 1 and "WANT" not in vocab["by_label"]
    assert plan_signs(["WANT", "HELLO"], big)[0] == {"kind": "sign", "label": "WANT", "english": "want", "hint": None, "has_reference": False}
    assert "WANT" in ConversationAgent(big, ScriptedProvider())._system()


def test_llm_agent_asks_again_when_it_answers_in_text(vocab):
    from app.llm.providers import NoToolCall

    p = ScriptedProvider(NoToolCall("Hi there!"), ("reply", {"understood": "Hello.", "choices": [{"segment_id": 1, "label": "HELLO"}],
                                                              "text": "Hi there!", "asl_gloss": ["HELLO"]}))
    r = ConversationAgent(vocab, p).turn(signs_input(HELLO))
    assert r.agent == "llm:fake" and r.text == "Hi there!" and r.steps[0]["error"]
    assert "calling the reply tool" in p.prompts[1]


def test_llm_agent_offers_other_readings_and_suggestions_instead_of_asking(vocab):
    hello_choices = [{"segment_id": 1, "label": "HELLO"}]
    p = ScriptedProvider(
        ("reply", {"understood": "Hello, I want water.", "choices": hello_choices + [{"segment_id": 2, "label": "WATER"}],
                   "text": "Hi! Water coming up.", "asl_gloss": ["HELLO", "WATER"],
                   "readings": [{"understood": "Hello, I want to eat.", "choices": hello_choices + [{"segment_id": 2, "label": "EAT"}]},
                                {"understood": "Same as mine", "choices": hello_choices + [{"segment_id": 2, "label": "WATER"}]},
                                {"understood": "Bad label", "choices": hello_choices + [{"segment_id": 2, "label": "SODA"}]}],
                   "suggestions": ["Thanks!", "thanks!", "Cold, please"]}),
        ("reply", {"understood": "Hello, I want to eat.", "choices": hello_choices + [{"segment_id": 2, "label": "EAT"}],
                   "text": "Let's find you something to eat.", "asl_gloss": ["EAT"]}),
    )
    a = ConversationAgent(vocab, p)
    r = a.turn(signs_input(HELLO, UNSURE, uid=7))
    assert r.readings == ["Hello, I want to eat."]  # same-as-chosen and invalid readings are left out
    assert r.suggestions == ["Thanks!", "Cold, please"]
    with pytest.raises(InvalidAction):
        a.reading_input(7, 3)
    inp = a.reading_input(7, 0)
    assert inp.kind == "correction" and [s.label for s in inp.signs] == ["HELLO", "EAT"]
    assert inp.correction["changes"] == [{"segment_id": 2, "before": "WATER", "after": "EAT"}]
    r2 = a.turn(inp)
    assert "another reading" in p.prompts[-1] and r2.text.startswith("Let's") and a.memory.corrections == ["WATER -> EAT"]


def test_the_prompt_forbids_confirming_and_explains_eyebrows(vocab):
    p = ScriptedProvider(("reply", {"understood": "Where is the bathroom?", "choices": [{"segment_id": 5, "label": "BATHROOM"}],
                                    "text": "Down the hall.", "asl_gloss": ["BATHROOM"]}))
    a = ConversationAgent(vocab, p)
    inp = signs_input(UtteranceSign(5, "accepted", "BATHROOM", "Bathroom", 0.9))
    inp.face = {"eyebrows": "lowered", "question": "wh"}
    a.turn(inp)
    system = a._system()
    assert "Never confirm or repeat back" in system and "raised eyebrows mark a yes/no question" in system
    assert json.loads(p.prompts[0].split("\n")[3])["face"] == {"eyebrows": "lowered", "question": "wh"}


def test_rule_agent_does_not_repeat_itself_or_echo_the_signer(vocab):
    a = ConversationAgent(vocab)
    first = a.turn(signs_input(HELLO, uid=1))
    second = a.turn(signs_input(HELLO, uid=2))
    assert first.text != second.text and "?" not in second.text
    other = a.turn(signs_input(UNSURE, uid=3))
    assert "I got" not in other.text and other.readings == ["Eat."]
    assert [s.label for s in a.reading_input(3, 0).signs] == ["EAT"]


class FakeSpeller:
    available = True

    def __init__(self):
        self.frames = []

    def read(self, frames, words=None):
        self.frames.append(len(frames))
        return ("sam", 0.8) if len(frames) else ("", 0.0)


def test_conversation_socket_reads_fingerspelling_for_a_name_or_a_word(app):
    speller = FakeSpeller()
    with TestClient(app) as c:
        app.state.service.fingerspell = speller
        with c.websocket_connect("/api/conversation") as ws:
            assert ws.receive_json()["spell"] is True
            receive_until(ws, "agent_reply")  # the agent's opening
            ws.send_text(json.dumps({"type": "spell", "on": True}))
            assert receive_until(ws, "spelling")[-1] == {"type": "spelling", "on": True, "text": "", "target": None, "practice": None}
            for t, fl in stream(["HELLO"], seed=2).frames[:40]:
                ws.send_text(json.dumps(as_msg(t, fl)))
            ws.send_text(json.dumps({"type": "spell", "on": False}))
            got = receive_until(ws, "agent_reply")
            done = [m for m in got if m["type"] == "spelling" and not m["on"]][0]
            assert done["text"] == "sam" and not any(m["type"] == "sign" for m in got)  # spelled, not read as signs
            assert any(m["type"] == "spelling" and m["on"] and m["text"] == "sam" for m in got)  # live preview
            assert got[-1]["understood"] == "sam" and got[-1]["confidence"] == "typed"

            # spell the word of one sign: it replaces that word
            for t, fl in stream(["HELLO"], seed=3).frames:
                ws.send_text(json.dumps(as_msg(t + 60_000, fl)))
            ws.send_text(json.dumps({"type": "flush"}))
            signed = receive_until(ws, "agent_reply")[-1]
            seg = signed["words"][0]["segment_id"]
            ws.send_text(json.dumps({"type": "spell", "on": True, "utterance_id": signed["utterance_id"], "segment_id": seg}))
            receive_until(ws, "spelling")
            for t, fl in stream(["HELLO"], seed=4).frames[:20]:
                ws.send_text(json.dumps(as_msg(t + 120_000, fl)))
            ws.send_text(json.dumps({"type": "spell", "on": False}))
            got = receive_until(ws, "agent_reply")
            learned = [m for m in got if m["type"] == "learned"][0]
            assert learned["after"] == "SAM" and got[-1]["confidence"] == "confirmed"
            assert got[-1]["words"][0]["english"] == "sam"


def test_spelling_without_a_model_says_how_to_get_one(app):
    with TestClient(app) as c, c.websocket_connect("/api/conversation") as ws:
        assert ws.receive_json()["spell"] is False
        ws.receive_json()
        ws.send_text(json.dumps({"type": "spell", "on": True}))
        assert receive_until(ws, "error")[-1]["code"] == "spell_unavailable"


def test_agent_follows_the_signer_and_states_the_models_real_accuracy(vocab):
    a = ConversationAgent(vocab, accuracy=(0.85, 0.96))
    assert "right 85% of the time on the first guess and 96% within its top five" in a._system()
    assert "The signer leads" in a._system() and "two times in three" not in a._system()
    assert "often only among its other candidates" in ConversationAgent(vocab)._system()
    m = a.memory
    m.note_topic("weekend plans", "Boston on Saturday.")
    m.note_topic("coffee", "Likes coffee.")
    ctx = m.context()
    assert ctx["current_topic"]["topic"] == "coffee" and [t["topic"] for t in ctx["earlier_topics"]] == ["weekend plans"]
    # how the previous call ended is shown only once the signer asks the agent to remember
    m.earlier, m.earlier_when = [{"who": "signer", "text": "Bye"}], "2026-10-24"
    assert "from_earlier_calls" not in m.context()
    from app.agent.conversation import UserInput, asks_to_recall
    assert asks_to_recall(UserInput(1, "text", text="Do you remember my name?"))
    assert asks_to_recall(UserInput(1, "text", text="what's my name"))
    assert not asks_to_recall(UserInput(1, "text", text="My name is Kikki"))
    m.recall = True
    assert m.context()["from_earlier_calls"]["end_of_previous_call"]["turns"] == [{"who": "signer", "text": "Bye"}]


def test_conversation_socket_reports_an_agent_failure_instead_of_going_silent(app, monkeypatch):
    from app.services.conversation import ConversationSession

    def broken(self, inp):
        raise RuntimeError("boom")

    monkeypatch.setattr(ConversationSession, "respond", broken)
    with TestClient(app) as c, c.websocket_connect("/api/conversation") as ws:
        receive_until(ws, "agent_reply")  # the greeting
        ws.send_text(json.dumps({"type": "text", "text": "hello"}))
        reply = receive_until(ws, "agent_reply")[-1]
        assert reply["kind"] == "missed" and reply["agent"] == "error" and "boom" in reply["fallback_reason"]
        ws.send_text(json.dumps({"type": "text", "text": "still there?"}))
        assert receive_until(ws, "agent_reply")[-1]["agent"] == "error"  # the socket keeps working


def test_spelling_ends_by_itself_when_the_hands_are_lowered(app):
    from app.vision.types import FrameLandmarks

    with TestClient(app) as c:
        app.state.service.fingerspell = FakeSpeller()
        with c.websocket_connect("/api/conversation") as ws:
            receive_until(ws, "agent_reply")
            ws.send_text(json.dumps({"type": "spell", "on": True}))
            receive_until(ws, "spelling")
            frames = stream(["HELLO"], seed=2).frames[:40]
            for t, fl in frames:
                ws.send_text(json.dumps(as_msg(t, fl)))
            end = frames[-1][0]
            for k in range(1, 12):  # 0.9 s with no hands in view, and no "Done" tap
                ws.send_text(json.dumps(as_msg(end + 83.0 * k, FrameLandmarks(0, end + 83.0 * k, []))))
            got = receive_until(ws, "agent_reply")
            assert any(m["type"] == "spelling" and not m["on"] and m["text"] == "sam" for m in got)
            assert got[-1]["understood"] == "sam"


def test_names_the_signer_spells_are_kept_for_the_reader(app):
    with TestClient(app) as c:
        assert c.get("/api/spelling/words").json() == {"words": []}
        assert c.put("/api/spelling/words", json={"words": ["Kikki", "kikki", "Boston"]}).json() == {"words": ["kikki", "boston"]}
        assert c.get("/api/spelling/words").json() == {"words": ["kikki", "boston"]}
        assert c.put("/api/spelling/words", json={"words": "kikki"}).status_code == 422


def test_practice_spellings_are_saved_with_their_word_and_not_sent_to_the_agent(app):
    from app.vision.types import FrameLandmarks

    with TestClient(app) as c:
        app.state.service.fingerspell = FakeSpeller()
        with c.websocket_connect("/api/conversation") as ws:
            receive_until(ws, "agent_reply")
            ws.send_text(json.dumps({"type": "spell", "on": True, "practice": "Kikki!"}))
            assert receive_until(ws, "spelling")[-1]["practice"] == "kikki"
            frames = stream(["HELLO"], seed=2).frames[:40]
            for t, fl in frames:
                ws.send_text(json.dumps(as_msg(t, fl)))
            end = frames[-1][0]
            for k in range(1, 12):  # hands lowered ends it, as in a call
                ws.send_text(json.dumps(as_msg(end + 83.0 * k, FrameLandmarks(0, end + 83.0 * k, []))))
            got = []
            while not any(m["type"] == "spelling" and not m["on"] for m in got):
                got += receive_until(ws, "spelling")
            done = next(m for m in got if m["type"] == "spelling" and not m["on"])
            assert done["practice"] == "kikki" and done["practice_saved"] == 1 and done["text"] == "sam"
            ws.send_text(json.dumps({"type": "spell", "on": True, "practice": "x"}))
            assert receive_until(ws, "error")[-1]["code"] == "bad_message"
            assert not any(m["type"] == "agent_thinking" for m in got)
        saved = list((app.state.service.settings.data_dir / "spelling_practice").glob("kikki__*.npy"))
        assert len(saved) == 1
