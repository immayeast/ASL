"""The pretrained 250-sign recognizer: preprocessing, label mapping and its use in live conversation."""
import json

import numpy as np
import pytest
import synthetic as S

from app.agent.conversation import ConversationAgent
from app.agent.signing import SignLibrary
from app.services.conversation import ConversationSession
from app.services.live import LiveTranslator
from app.vision import sign_model as M
from app.vision.types import FrameLandmarks, HandObservation, MediaContext, Segment


def hand(x, y, label="Right"):
    lm = np.zeros((21, 3), np.float32)
    lm[:, 0], lm[:, 1] = x + np.linspace(0, 0.05, 21), y
    return HandObservation(lm, label, 0.9)


def pose(left_wrist=(0.7, 0.6), right_wrist=(0.3, 0.6)):
    p = np.full((33, 3), 0.5, np.float32)
    p[15, :2], p[16, :2] = left_wrist, right_wrist
    return p


def test_label_map_uses_vocabulary_labels_and_keeps_other_signs(vocab):
    labels = M.label_map(vocab)
    by_sign = dict(zip(M.SIGNS, labels))
    assert len(labels) == 250
    assert by_sign["thankyou"] == ("THANK_YOU", "Thank you") and by_sign["hello"] == ("HELLO", "Hello")
    assert by_sign["airplane"] == ("AIRPLANE", "airplane") and by_sign["callonphone"][1] == "call (phone)"


def test_hands_go_to_the_side_of_the_nearest_pose_wrist():
    fl = FrameLandmarks(0, 0, [hand(0.28, 0.6, "Left"), hand(0.72, 0.6, "Left")], pose())
    h = M.holistic_frame(fl)
    assert np.isclose(h[M.RIGHT_HAND0, 0], 0.28) and np.isclose(h[M.LEFT_HAND0, 0], 0.72)
    assert np.isnan(h[:468]).all()  # no face mesh -> lips missing (zeros in the window), as in augmentation
    # without a pose, MediaPipe's handedness on an unmirrored frame decides: "Left" is the signer's right hand
    h = M.holistic_frame(FrameLandmarks(0, 0, [hand(0.3, 0.6, "Left")]))
    assert not np.isnan(h[M.RIGHT_HAND0]).any() and np.isnan(h[M.LEFT_HAND0]).all()


def test_window_mirrors_right_dominant_signing_and_masks_padding():
    frames = np.stack([M.holistic_frame(FrameLandmarks(i, 0, [hand(0.3, 0.6)], pose())) for i in range(10)])
    xy, mask, mirrored = M.to_window(frames)
    assert mirrored and mask.sum() == 10 and xy.shape == (64, 66, 2)
    assert np.isclose(xy[0, M.HAND_START, 0], 0.7)  # x flipped for hand and arm only
    assert (xy[10:] == 0).all()


class FakeModel:
    """Puts all probability on one dataset sign, and records the windows it was given."""

    def __init__(self, sign="water", p=0.9, second="drink"):
        self.probs = np.full(250, (1 - p - 0.05) / 248, np.float32)
        self.probs[M.SIGNS.index(sign)] = p
        self.probs[M.SIGNS.index(second)] = 0.05
        self.calls = []

    def __call__(self, xy, mask):
        self.calls.append((xy, mask))
        return self.probs


def test_recognizer_returns_vocabulary_candidates(settings, vocab):
    fake = FakeModel("thankyou", 0.85, "please")
    rec = M.SignTransformerRecognizer(settings, vocab, model_factory=lambda: fake)
    assert rec.status()["available"] and rec.supports("video") and not rec.supports("image")
    track = {i: FrameLandmarks(i, i * 33.3, [hand(0.3, 0.6)], pose()) for i in range(20)}
    ctx = MediaContext(kind="video", fps=30, n_frames=20, width=0, height=0, detector=None, track=track)
    res = rec.recognize(ctx, Segment(0, 19, 0, 1), mirrored=False, sampling="uniform", attempt_id="a")
    assert [c.label for c in res.candidate_signs[:2]] == ["THANK_YOU", "PLEASE"] and res.candidate_signs[0].english == "Thank you"
    assert not res.calibrated and fake.calls[0][1].sum() == 20


def test_recognizer_without_model_file_is_unavailable(settings, vocab, tmp_path):
    rec = M.SignTransformerRecognizer(settings.model_copy(update={"assets_dir": tmp_path}), vocab)
    assert not rec.status()["available"] and "download_sign_model" in rec.status()["reason"]


def _stream(labels, seed):
    rng = np.random.default_rng(seed)
    return S.generate_stream(labels, S.make_signer(f"M{seed}", rng), rng, fps=30.0, rest_ms=700.0)


def test_live_prefers_the_pretrained_model_and_keeps_low_confidence_signs_for_the_agent(settings, vocab):
    rec = M.SignTransformerRecognizer(settings, vocab, model_factory=lambda: FakeModel("water", 0.4, "drink"))
    tr = LiveTranslator(settings, vocab, {"sign_transformer": rec})
    assert tr.method == "sign_transformer" and "HELLO" in tr.ready_message()["signs"]
    assert tr.segmenter.cfg.pre_roll_ms == 600.0  # longer lead-in for the transformer (tuned on WLASL)
    conv = ConversationSession(tr, ConversationAgent(vocab), SignLibrary(settings.sign_refs_dir))
    msgs, inputs = [], []
    for t, fl in _stream(["WATER"], 3).frames:
        out = tr.on_landmarks({"type": "landmarks", "t": t, "pose": fl.pose.tolist() if fl.pose is not None else None,
                               "hands": [{"handedness": h.handedness, "score": h.score, "landmarks": h.landmarks.tolist()} for h in fl.hands]})
        msgs += out.messages
        inputs += conv.utterances(out)
    sign = next(m for m in msgs if m["type"] == "sign")
    assert sign["method"] == "sign_transformer" and sign["status"] == "uncertain" and any(m["type"] == "partial" for m in msgs)
    assert len(inputs) == 1 and inputs[0].signs[0].candidates[1]["label"] == "DRINK"
    reply = conv.respond(inputs[0])
    assert reply["kind"] == "clarify" and [o["label"] for o in reply["options"]][:2] == ["WATER", "DRINK"]


def test_landmarks_message_accepts_face_points(settings, vocab):
    tr = LiveTranslator(settings, vocab, {})
    face = np.full((478, 3), 0.5).tolist()
    tr.on_landmarks({"type": "landmarks", "t": 1, "hands": [], "face": face})
    with pytest.raises(Exception, match="face"):
        tr.on_landmarks({"type": "landmarks", "t": 2, "hands": [], "face": [[0, 0, 0]] * 3})


def test_signs_json_with_wrong_length_is_ignored(settings, vocab, tmp_path):
    settings = settings.model_copy(update={"assets_dir": tmp_path})
    settings.sign_model_dir.mkdir(parents=True)
    (settings.sign_model_dir / "signs.json").write_text(json.dumps(["a", "b"]))
    assert len(M.SignTransformerRecognizer(settings, vocab)._labels) == 250
