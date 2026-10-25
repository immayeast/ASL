"""Live translation: online segmentation, per-sign captions, sentence composition and the WebSocket."""
import json
import struct
import time

import cv2
import numpy as np
import pytest
import synthetic as S
from conftest import FakeRecognizer
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from app.agent.composer import LLMComposer, RuleComposer, UtteranceSign
from app.llm.providers import ProviderError, ToolCall
from app.main import create_app
from app.models.schemas import Candidate, RecognitionResult
from app.services.live import LiveInputError, LiveTranslator, decode_frame_packet, judge, segment_context
from app.vision.streaming import SegmenterConfig, SegmentEvent, StreamFrame, StreamSegmenter
from app.vision.types import FrameLandmarks, HandObservation


def stream(labels, seed=0, fps=30.0, rest_ms=700.0):
    rng = np.random.default_rng(seed)
    return S.generate_stream(labels, S.make_signer(f"L{seed}", rng), rng, fps=fps, rest_ms=rest_ms)


def as_msg(t, fl):
    return {"type": "landmarks", "t": t, "pose": fl.pose.tolist() if fl.pose is not None else None,
            "hands": [{"handedness": h.handedness, "score": h.score, "landmarks": h.landmarks.tolist()} for h in fl.hands]}


# ---------------------------------------------------------------- segmentation
@pytest.mark.parametrize("fps", [30.0, 15.0, 10.0])
def test_segmenter_finds_each_sign_and_one_utterance(fps):
    st = stream(["HELLO", "PLEASE", "WATER"], seed=3, fps=fps, rest_ms=800.0)
    seg = StreamSegmenter()
    closed, utterances = [], 0
    for t, fl in st.frames:
        for ev in seg.push(StreamFrame(t, fl)):
            closed += [ev] if ev.kind == "closed" else []
            utterances += ev.kind == "utterance_end"
    assert len(closed) == 3 and utterances == 1
    for ev, (label, a, b) in zip(closed, st.truth):
        overlap = (min(b, ev.end_ms) - max(a, ev.start_ms)) / (b - a)
        assert overlap > 0.75, (label, ev.start_ms, ev.end_ms, a, b)


def test_segmenter_ignores_resting_hands_and_empty_frames():
    rng = np.random.default_rng(0)
    signer = S.make_signer("R", rng)
    seg = StreamSegmenter()
    events = []
    for i in range(90):  # 3 s of a resting hand, then 1 s with no hands
        hands = [S._rest_hand(signer, rng, 0.003)] if i < 60 else []
        events += seg.push(StreamFrame(i * 33.3, FrameLandmarks(i, i * 33.3, hands)))
    assert events == [] and seg.state == "idle"


def test_segmenter_can_open_a_sign_when_a_hand_comes_into_view():
    rng = np.random.default_rng(0)
    signer = S.make_signer("R", rng)
    still = [S._rest_hand(signer, rng, 0.003)]
    for gap, expect in ((0.0, "idle"), (300.0, "signing")):
        seg = StreamSegmenter(SegmenterConfig(hand_entry_gap_ms=gap))
        for i in range(12):  # no hands, then a still hand appears
            seg.push(StreamFrame(i * 33.3, FrameLandmarks(i, i * 33.3, still if i >= 10 else [])))
        assert seg.state == expect
    # a hand that only flickers out briefly does not reopen a sign
    seg = StreamSegmenter(SegmenterConfig(hand_entry_gap_ms=300.0))
    seg.push(StreamFrame(0.0, FrameLandmarks(0, 0.0, still)))
    seg.state = "idle"
    seg.push(StreamFrame(33.3, FrameLandmarks(1, 33.3, [])))
    assert seg.push(StreamFrame(66.6, FrameLandmarks(2, 66.6, still))) == [] and seg.state == "idle"


def test_flush_closes_open_sign_and_ends_utterance():
    st = stream(["SORRY"], seed=1)
    seg = StreamSegmenter()
    t_mid = (st.truth[0][1] + st.truth[0][2]) / 2
    for t, fl in st.frames:
        if t > t_mid:
            break
        seg.push(StreamFrame(t, fl))
    assert seg.state == "signing"
    kinds = [e.kind for e in seg.flush()]
    assert kinds == ["closed", "utterance_end"]


def _ends(cfg, confident=False):
    """When the sign closed and when the sentence ended, for one sign followed by the hands leaving the picture."""
    st = stream(["SORRY"], seed=1)
    seg = StreamSegmenter(cfg)
    closed = ended = reason = None
    end = st.truth[0][2] + 400.0  # the hands hold still briefly, then drop out of the picture
    frames = [(t, fl) for t, fl in st.frames if t <= end]
    frames += [(frames[-1][0] + 33.3 * k, FrameLandmarks(0, 0.0, [])) for k in range(1, 80)]
    for t, fl in frames:
        for ev in seg.push(StreamFrame(t, fl)):
            if ev.kind == "opened" and confident:
                seg.mark_confident(ev.segment_id)
            closed = t if ev.kind == "closed" and closed is None else closed
            if ev.kind == "utterance_end":
                ended, reason = t, ev.reason
        if ended is not None:
            break
    return closed, ended, reason


def test_lowered_hands_end_the_sentence_sooner():
    _, slow, why_slow = _ends(SegmenterConfig())
    _, fast, why_fast = _ends(SegmenterConfig(rest_ms=300.0))
    assert why_slow == "pause" and why_fast == "hands_down" and fast < slow - 500


def test_confident_sign_closes_on_a_shorter_pause_and_ends_the_sentence_sooner():
    cfg = dict(hold_ms=350.0, utterance_gap_ms=800.0, confident_hold_ms=150.0, confident_utterance_gap_ms=500.0)
    closed, ended, _ = _ends(SegmenterConfig(**cfg))
    closed_c, ended_c, _ = _ends(SegmenterConfig(**cfg), confident=True)
    assert closed_c <= closed and ended_c < ended


def test_resting_hand_low_in_the_picture_counts_as_lowered():
    rng = np.random.default_rng(0)
    signer = S.make_signer("R", rng)
    seg = StreamSegmenter(SegmenterConfig(rest_ms=300.0))
    low = S._rest_hand(signer, rng, 0.0)
    low.landmarks[:, 1] += 0.95 - low.landmarks[0, 1]
    high = S._rest_hand(signer, rng, 0.0)
    high.landmarks[:, 1] += 0.5 - high.landmarks[0, 1]
    assert seg._resting(StreamFrame(0.0, FrameLandmarks(0, 0.0, [low]), activity=0.0))
    assert not seg._resting(StreamFrame(0.0, FrameLandmarks(0, 0.0, [high]), activity=0.0))
    assert seg._resting(StreamFrame(0.0, FrameLandmarks(0, 0.0, [])))


def test_segment_context_uses_uniform_time_axis():
    frames = [StreamFrame(t, FrameLandmarks(0, t, [HandObservation(np.zeros((21, 3), np.float32), "Right", 0.9)]))
              for t in (1000.0, 1100.0, 1133.0, 1300.0)]
    ctx, seg = segment_context(frames)
    assert sorted(ctx.track) == [0, 3, 4, 9] and seg.end == 9 and ctx.fps == 30.0


# ---------------------------------------------------------------- per-sign decisions
def _res(cands, calibrated=True, novelty=0.5):
    return RecognitionResult(attempt_id="x", method="m", candidate_signs=[Candidate(label=lbl, score=s) for lbl, s in cands],
                             model_version="v", calibrated=calibrated, novelty=novelty)


def test_judge_applies_policy_thresholds():
    assert judge(_res([("HELLO", 0.9), ("GOOD", 0.05)]))[0] == "accepted"
    assert judge(_res([("HELLO", 0.55), ("GOOD", 0.4)]))[0] == "uncertain"
    assert judge(_res([("HELLO", 0.2), ("GOOD", 0.1)]))[0] == "unrecognized"
    assert judge(_res([("HELLO", 0.95)], novelty=3.0))[0] == "unrecognized"
    assert judge(_res([("I_LOVE_YOU", 0.7)], calibrated=False))[0] == "uncertain"
    assert judge(_res([("I_LOVE_YOU", 0.85)], calibrated=False))[0] == "accepted"


@pytest.fixture
def translator(settings, vocab):
    def make(script, **kw):
        fake = FakeRecognizer(script, **kw)
        return LiveTranslator(settings, vocab, {"landmark_classifier": fake}), fake

    return make


def run(tr, st):
    msgs, utterances = [], []
    for t, fl in st.frames:
        out = tr.on_landmarks(as_msg(t, fl))
        msgs += out.messages
        utterances += out.compose
    return msgs, utterances


def test_live_translator_captions_each_sign_then_composes(translator):
    tr, fake = translator({(False, "uniform"): [("HELLO", 0.92), ("GOOD", 0.04)]})
    msgs, utterances = run(tr, stream(["HELLO", "THANK_YOU"], seed=2))
    types = [m["type"] for m in msgs]
    signs = [m for m in msgs if m["type"] == "sign"]
    assert types.count("tracking") == len(stream(["HELLO", "THANK_YOU"], seed=2).frames)
    assert "sign_started" in types and "partial" in types and types[-1] != "error"
    assert [s["status"] for s in signs] == ["accepted", "accepted"] and signs[0]["english"] == "Hello"
    assert signs[0]["start_ms"] < signs[0]["end_ms"] < signs[1]["start_ms"]
    assert len(utterances) == 1
    sentence = tr.compose(*utterances[0])
    assert sentence["type"] == "sentence" and sentence["text"] == "Hello hello." and sentence["composer"] == "rule"
    assert all(not c[0] for c in fake.calls[:1])  # first pass is not mirrored


def test_confident_early_guess_is_flagged_and_shortens_the_sign(settings, vocab):
    from app.services.live import TRANSFORMER_SEGMENTER

    fake = FakeRecognizer({(False, "uniform"): [("HELLO", 0.95), ("GOOD", 0.02)]})
    tr = LiveTranslator(settings, vocab, {"landmark_classifier": fake}, segmenter_config=TRANSFORMER_SEGMENTER)
    msgs, _ = run(tr, stream(["HELLO"], seed=2))
    partials = [m for m in msgs if m["type"] == "partial"]
    assert len(partials) >= 2 and not partials[0].get("confident") and partials[1].get("confident")
    # a guess that is not sure enough never counts
    unsure = FakeRecognizer({(False, "uniform"): [("HELLO", 0.6), ("GOOD", 0.3)]})
    tr = LiveTranslator(settings, vocab, {"landmark_classifier": unsure}, segmenter_config=TRANSFORMER_SEGMENTER)
    msgs, _ = run(tr, stream(["HELLO"], seed=2))
    assert not any(m.get("confident") for m in msgs if m["type"] == "partial")


def test_live_translator_retries_mirrored_and_marks_uncertain(translator):
    tr, fake = translator({(False, "uniform"): [("PLEASE", 0.5), ("SORRY", 0.4)],
                           (True, "uniform"): [("PLEASE", 0.58), ("SORRY", 0.35)]})
    msgs, utterances = run(tr, stream(["PLEASE"], seed=4))
    sign = next(m for m in msgs if m["type"] == "sign")
    assert sign["status"] == "uncertain" and sign["mirrored"] is True and sign["attempts"] == 2
    assert tr.compose(*utterances[0])["text"] == ""  # the rule composer never speaks an uncertain sign


def test_live_without_recognizer_still_reports_signs(settings, vocab):
    tr = LiveTranslator(settings, vocab, {})
    assert tr.ready_message()["method"] is None
    msgs, utterances = run(tr, stream(["HELLO"], seed=5))
    assert [m["status"] for m in msgs if m["type"] == "sign"] == ["no_recognizer"] and utterances == []


def test_bad_inputs_are_rejected(translator):
    tr, _ = translator({(False, "uniform"): [("HELLO", 0.9)]})
    with pytest.raises(LiveInputError, match="21"):
        tr.on_landmarks({"type": "landmarks", "t": 1, "hands": [{"landmarks": [[0, 0, 0]] * 5}]})
    tr.on_landmarks({"type": "landmarks", "t": 10, "hands": []})
    with pytest.raises(LiveInputError, match="increase"):
        tr.on_landmarks({"type": "landmarks", "t": 5, "hands": []})
    with pytest.raises(LiveInputError, match="timestamp"):
        decode_frame_packet(struct.pack("<d", 1.0) + b"not an image at all", 1_000_000)
    with pytest.raises(LiveInputError, match="limit"):
        decode_frame_packet(b"\0" * 2000, 1000)


# ---------------------------------------------------------------- sentence composition
SIGNS = [
    UtteranceSign(1, "accepted", "HELLO", "Hello", 0.93),
    UtteranceSign(2, "uncertain", "WATER", "Water", 0.5, [{"label": "WATER", "english": "Water", "score": 0.5},
                                                           {"label": "EAT", "english": "Eat", "score": 0.4}]),
]


class FakeProvider:
    name = "fake"
    model = "fake-1"

    def __init__(self, args=None, error=None, tool="compose_sentence"):
        self.args, self.error, self.tool, self.seen = args, error, tool, None

    def choose_tool(self, system, user, tools):
        self.seen = user
        if self.error:
            raise ProviderError(self.error)
        return ToolCall(self.tool, self.args, "", self.model, {})


def test_rule_composer_uses_accepted_signs_only():
    c = RuleComposer().compose(SIGNS)
    assert c.text == "Hello." and [w["label"] for w in c.words] == ["HELLO"]


def test_llm_composer_can_resolve_uncertain_sign_from_candidates():
    p = FakeProvider({"choices": [{"segment_id": 1, "label": "HELLO"}, {"segment_id": 2, "label": "EAT"}], "sentence": "Hello, let's eat."})
    c = LLMComposer(p).compose(SIGNS)
    assert c.fallback_reason is None and c.text == "Hello, let's eat." and c.composer == "llm:fake"
    assert c.words[1] == {"segment_id": 2, "label": "EAT", "english": "Eat", "source": "chosen_from_context"}
    sent = json.loads(p.seen.split("\n", 1)[1])
    assert sent[1]["candidates"][1]["label"] == "EAT" and "landmarks" not in p.seen


@pytest.mark.parametrize("provider", [
    FakeProvider({"choices": [{"segment_id": 1, "label": "HELLO"}, {"segment_id": 2, "label": "FRIEND"}], "sentence": "Hi friend."}),
    FakeProvider({"choices": [{"segment_id": 1, "label": None}, {"segment_id": 2, "label": "WATER"}], "sentence": "Water."}),
    FakeProvider({"choices": [{"segment_id": 1, "label": "HELLO"}], "sentence": "Hello."}),
    FakeProvider({"choices": [{"segment_id": 1, "label": "HELLO"}, {"segment_id": 2, "label": None}], "sentence": ""}),
    FakeProvider(error="rate limited"),
    FakeProvider({}, tool="abstain"),
])
def test_llm_composer_falls_back_on_invalid_or_failed_answers(provider):
    c = LLMComposer(provider).compose(SIGNS)
    assert c.composer == "rule" and c.fallback_reason and c.text == "Hello."


# ---------------------------------------------------------------- WebSocket
class FakeLandmarker:
    def __init__(self):
        self.closed = False

    def detect(self, frame, t_ms, index):
        return FrameLandmarks(index, t_ms, [HandObservation(np.full((21, 3), 0.5, np.float32), "Right", 0.9)],
                              np.full((33, 3), 0.4, np.float32), 0.5, np.full((478, 3), 0.3, np.float32))

    def close(self):
        self.closed = True


@pytest.fixture
def app(settings):
    app = create_app(settings)
    fake = FakeRecognizer({(False, "uniform"): [("THANK_YOU", 0.91), ("GOOD", 0.05)]})
    app.state.service.recognizer_factory = lambda s, scenario=None: {"landmark_classifier": fake}
    return app


def test_websocket_streams_captions_and_sentence(app):
    st = stream(["THANK_YOU"], seed=6)
    with TestClient(app) as c, c.websocket_connect("/api/live") as ws:
        ready = ws.receive_json()
        assert ready["type"] == "ready" and ready["method"] == "landmark_classifier" and ready["composer"] == "rule"
        got = []
        for t, fl in st.frames:
            ws.send_text(json.dumps(as_msg(t, fl)))
            while True:
                m = ws.receive_json()
                got.append(m)
                if m["type"] == "tracking":
                    break
        ws.send_text(json.dumps({"type": "nonsense"}))
        err = ws.receive_json()
        assert err["type"] == "error" and err["code"] == "bad_message"
        while not any(m["type"] == "sentence" for m in got):
            got.append(ws.receive_json())
    sign = next(m for m in got if m["type"] == "sign")
    assert sign["english"] == "Thank you" and sign["status"] == "accepted"
    assert next(m for m in got if m["type"] == "sentence")["text"] == "Thank you."


def test_websocket_accepts_jpeg_frames(app):
    fake = FakeLandmarker()
    app.state.service.landmarker_factory = lambda: fake
    ok, jpg = cv2.imencode(".jpg", np.full((120, 160, 3), 128, np.uint8))
    with TestClient(app) as c, c.websocket_connect("/api/live") as ws:
        ws.receive_json()
        ws.send_bytes(struct.pack("<d", 1234.0) + jpg.tobytes())
        m = ws.receive_json()
        assert m["type"] == "tracking" and m["hands"] == 1 and len(m["points"][0]) == 21
        # what the page draws: hands with depth, the upper body, and the face's outline, brows, eyes and lips
        assert len(m["points"][0][0]) == 3 and len(m["pose"]) == 25 and len(m["face"]) == 70
        ws.send_bytes(struct.pack("<d", 1300.0) + b"GIF89a-not-allowed-here")
        assert ws.receive_json()["code"] == "bad_frame"
        ws.send_text(json.dumps({"type": "stop"}))
        with pytest.raises(WebSocketDisconnect):
            ws.receive_json()
    deadline = time.time() + 5
    while not fake.closed and time.time() < deadline:  # the server releases the stream after the socket closes
        time.sleep(0.01)
    assert fake.closed


def test_websocket_rejects_foreign_origin_and_limits_streams(app):
    with TestClient(app) as c:
        with pytest.raises(WebSocketDisconnect), c.websocket_connect("/api/live", headers={"origin": "https://evil.example"}) as ws:
            ws.receive_json()
        with c.websocket_connect("/api/live", headers={"origin": "http://localhost:5173"}) as a, c.websocket_connect("/api/live") as b:
            assert a.receive_json()["type"] == "ready" and b.receive_json()["type"] == "ready"
            with c.websocket_connect("/api/live") as third:
                assert third.receive_json()["code"] == "busy"



class HalvesRecognizer(FakeRecognizer):
    """Reads which sign each frame belongs to from its pose (0 = BOOK, 1 = DRINK); a window holding both is read
    as the majority sign, with less confidence."""

    name = "sign_transformer"

    def recognize(self, ctx, segment, *, mirrored, sampling, attempt_id):
        share = float(np.mean([fl.pose[0, 0] for fl in ctx.track.values()]))
        mixed = min(share, 1 - share)
        first, second = ("DRINK", "BOOK") if share > 0.5 else ("BOOK", "DRINK")
        cands = [Candidate(label=first, score=0.9 - 1.2 * mixed), Candidate(label=second, score=0.05 + 0.5 * mixed)]
        return RecognitionResult(attempt_id=attempt_id, method=self.name, candidate_signs=cands, model_version="fake",
                                 calibrated=True, novelty=0.1, segment=[segment.start, segment.end], mirrored=mirrored, sampling=sampling)


def test_two_signs_without_a_pause_are_split_where_the_hands_slow_down(settings):
    tr = LiveTranslator(settings, {"signs": [], "by_label": {}}, {"sign_transformer": HalvesRecognizer({})})
    hand = [HandObservation(np.full((21, 3), 0.5, np.float32), "Right", 0.9)]

    def frames(which):  # 12 fps; BOOK for 0.8 s, then DRINK for 0.8 s, slowest at the change
        out = []
        for k, w in enumerate(which):
            pose = np.full((33, 3), float(w), np.float32)
            out.append(StreamFrame(k * 83.0, FrameLandmarks(k, k * 83.0, hand, pose), activity=abs(k - len(which) / 2) + 1))
        return out

    both = SegmentEvent("closed", 7, frames([0] * 10 + [1] * 10), "hold")
    parts = tr._split(both)
    assert [p.segment_id for p in parts][0] == 7 and len(parts) == 2 and parts[1].segment_id != 7
    assert [len(p.frames) for p in parts] == [10, 10]
    assert [tr._recognize(p.frames, False).candidate_signs[0].label for p in parts] == ["BOOK", "DRINK"]
    one = SegmentEvent("closed", 8, frames([0] * 20), "hold")
    assert tr._split(one) == [one]  # one sign: the whole is read best
    short = SegmentEvent("closed", 9, frames([0] * 5 + [1] * 5), "hold")
    assert tr._split(short) == [short]  # too short to hold two signs
