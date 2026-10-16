"""Conversation mode: the agent's tool loop, memory, confidence handling, ASL sign plans and the WebSocket."""
import json

import numpy as np
import pytest
import synthetic as S
from conftest import FakeRecognizer
from fastapi.testclient import TestClient

from app.agent.composer import UtteranceSign
from app.agent.conversation import ConversationAgent, InvalidAction, UserInput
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


# ---------------------------------------------------------------- rule agent (no LLM)
def test_rule_agent_greets_replies_and_remembers_turns(vocab):
    a = ConversationAgent(vocab)
    assert a.greeting().kind == "greeting"
    r = a.turn(signs_input(HELLO))
    assert r.kind == "reply" and r.understood == "Hello." and r.agent == "rule" and r.confidence == "clear"
    assert r.gloss[0] == "HELLO" and r.words[0]["source"] == "recognized"
    assert [t.role for t in a.memory.turns] == ["agent", "user", "agent"]


def test_rule_agent_asks_to_choose_then_uses_the_answer(vocab):
    a = ConversationAgent(vocab)
    r = a.turn(signs_input(HELLO, UNSURE))
    assert r.kind == "clarify" and [o["label"] for o in r.options] == ["WATER", "EAT"] and r.confidence == "partial"
    assert a.memory.pending is not None and a.memory.repeat_streak == 1
    with pytest.raises(InvalidAction):
        a.choice_input(5, "FRIEND")
    r2 = a.turn(a.choice_input(5, "WATER"))
    assert r2.kind == "reply" and r2.confidence == "confirmed" and "drink" in r2.text.lower()
    assert [w["source"] for w in r2.words] == ["recognized", "confirmed"]
    assert a.memory.pending is None and a.memory.repeat_streak == 0


def test_unclear_utterance_asks_to_repeat_and_then_suggests_typing(vocab):
    p = ScriptedProvider()  # must never be called for an unreadable utterance
    a = ConversationAgent(vocab, p)
    texts = [a.turn(signs_input(uid=i, unrecognized=1)).text for i in range(3)]
    assert "again" in texts[0] and "type" in texts[2] and p.prompts == []


def test_none_of_these_asks_again(vocab):
    a = ConversationAgent(vocab)
    a.turn(signs_input(UNSURE))
    r = a.turn(a.choice_input(2, None))
    assert r.kind == "clarify" and "again" in r.text


def test_typed_message_gets_a_reply(vocab):
    a = ConversationAgent(vocab)
    r = a.turn(UserInput(-1, "text", text="thank you so much"))
    assert r.kind == "reply" and r.understood == "thank you so much" and r.confidence == "typed"
    assert a.memory.turns[-2].kind == "typed"


# ---------------------------------------------------------------- LLM agent
def test_llm_agent_uses_tools_then_replies_with_memory(vocab):
    p = ScriptedProvider(
        ("remember", {"fact": "The signer's name is Sam."}),
        ("lookup_signs", {"words": ["hello", "Sam"]}),
        ("reply", {"understood": "Hello, I want water.", "choices": [{"segment_id": 1, "label": "HELLO"}, {"segment_id": 2, "label": "WATER"}],
                   "text": "Hi Sam! I'll get you some water.", "asl_gloss": ["HELLO", "FS:SAM", "WATER", "GIVE", "NOTASIGN"]}),
    )
    a = ConversationAgent(vocab, p)
    r = a.turn(signs_input(HELLO, UNSURE))
    assert r.kind == "reply" and r.agent == "llm:fake" and r.fallback_reason is None
    assert r.words[1] == {"segment_id": 2, "label": "WATER", "english": "Water", "source": "chosen_from_context"}
    assert r.gloss[-1] == "FS:NOTASIGN"  # unknown labels are fingerspelled, not trusted
    assert [s["tool"] for s in r.steps] == ["remember", "lookup_signs", "reply"]
    assert a.memory.facts == ["The signer's name is Sam."]
    obs = p.prompts[2].split("Results of your tool calls this turn (JSON):\n")[1]
    assert json.loads(obs)[1]["result"] == {"hello": "HELLO", "Sam": "fingerspell"}
    assert "landmarks" not in p.prompts[0] and json.loads(p.prompts[0].split("\n")[3])["signs"][1]["candidates"][1]["label"] == "EAT"
    # the next turn sees the fact and the previous exchange
    p.calls.append(("reply", {"understood": "Thank you.", "choices": [{"segment_id": 3, "label": "THANK_YOU"}],
                              "text": "You're welcome, Sam.", "asl_gloss": ["FS:SAM"]}))
    a.turn(signs_input(UtteranceSign(3, "accepted", "THANK_YOU", "Thank you", 0.9), uid=2))
    ctx = json.loads(p.prompts[-1].split("\n")[1])
    assert ctx["facts_about_signer"] == ["The signer's name is Sam."] and ctx["recent_turns"][-1]["text"].startswith("Hi Sam")


def test_llm_agent_corrects_itself_after_a_rejected_call(vocab):
    p = ScriptedProvider(
        ("reply", {"understood": "x", "choices": [{"segment_id": 1, "label": "GOOD"}], "text": "Hi", "asl_gloss": []}),
        ("reply", {"understood": "Hello.", "choices": [{"segment_id": 1, "label": "HELLO"}], "text": "Hello there!", "asl_gloss": []}),
    )
    r = ConversationAgent(vocab, p).turn(signs_input(HELLO))
    assert r.text == "Hello there!" and r.gloss == ["HELLO"]  # empty gloss is derived from the text
    assert r.steps[0]["error"] and "cannot be changed" in json.loads(p.prompts[1].split("(JSON):\n")[-1])[0]["error"]


def test_llm_agent_ask_to_repeat_offers_only_real_candidates(vocab):
    bad = ("ask_to_repeat", {"message": "Water or friend?", "segment_id": 2, "options": ["WATER", "FRIEND"]})
    good = ("ask_to_repeat", {"message": "Did you mean water or eat?", "segment_id": 2, "options": ["WATER", "EAT"]})
    a = ConversationAgent(vocab, ScriptedProvider(bad, good))
    r = a.turn(signs_input(HELLO, UNSURE))
    assert r.kind == "clarify" and [o["english"] for o in r.options] == ["Water", "Eat"]
    assert a.memory.pending.segment_id == 2


def test_llm_agent_cannot_ask_more_than_twice_in_a_row(vocab):
    ask = ("ask_to_repeat", {"message": "Again?", "segment_id": None, "options": []})
    a = ConversationAgent(vocab, ScriptedProvider(ask, ask, ask, ("reply", {"understood": "", "choices": [{"segment_id": 2, "label": None}],
                                                                             "text": "I'm not sure, but hello!", "asl_gloss": ["HELLO"]})))
    a.turn(signs_input(UNSURE, uid=1))
    a.turn(signs_input(UNSURE, uid=2))
    r = a.turn(signs_input(UNSURE, uid=3))
    assert r.kind == "reply" and r.steps[0]["error"]


def test_last_step_only_offers_terminal_tools_and_falls_back(vocab):
    p = ScriptedProvider(*[("remember", {"fact": f"f{i}"}) for i in range(4)])
    r = ConversationAgent(vocab, p, max_steps=4).turn(signs_input(HELLO))
    assert p.tools[-1] == ["reply", "ask_to_repeat"]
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
        assert receive_until(ws, "settings")[-1] == {"type": "settings", "reply_mode": "asl"}
        ws.send_text(json.dumps({"type": "text", "text": "my name is Sam"}))
        typed = receive_until(ws, "agent_reply")[-1]
        assert typed["confidence"] == "typed" and typed["understood"] == "my name is Sam"

        ws.send_text(json.dumps({"type": "choose", "label": "HELLO"}))
        assert receive_until(ws, "error")[-1]["code"] == "no_question"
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
