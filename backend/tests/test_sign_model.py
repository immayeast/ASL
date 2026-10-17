"""The pretrained 250-sign recognizer: preprocessing, label mapping and its use in live conversation."""
import json

import numpy as np
import pytest
import synthetic as S

from app.agent.conversation import ConversationAgent
from app.agent.signing import SignLibrary
from app.services.conversation import ConversationSession
from app.services.learning import PersonalLearning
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


def test_everyday_signs_outweigh_kids_vocabulary(settings, vocab):
    assert set(M.CORE_SIGNS) <= set(M.SIGNS)
    track = {i: FrameLandmarks(i, i * 33.3, [hand(0.3, 0.6)], pose()) for i in range(20)}
    ctx = MediaContext(kind="video", fps=30, n_frames=20, width=0, height=0, detector=None, track=track)

    def top(s):
        rec = M.SignTransformerRecognizer(s, vocab, model_factory=lambda: FakeModel("giraffe", 0.4, "drink"))
        res = rec.recognize(ctx, Segment(0, 19, 0, 1), mirrored=False, sampling="uniform", attempt_id="a")
        return res.candidate_signs[0], sum(c.score for c in res.candidate_signs)

    (cand, total) = top(settings)
    assert cand.label == "DRINK" and total <= 1.0 + 1e-6  # 0.05 vs 0.4 x 0.1, renormalized
    assert top(settings.model_copy(update={"sign_other_weight": 1.0}))[0].english == "giraffe"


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
    learning = PersonalLearning(settings.personal_dir, M.STORED_POINTS)
    conv = ConversationSession(tr, ConversationAgent(vocab), SignLibrary(settings.sign_refs_dir), learning=learning)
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
    word = reply["words"][0]
    assert reply["kind"] == "reply" and word["label"] == "WATER" and word["alternatives"][0]["label"] == "DRINK"
    # the signer taps DRINK: the agent re-answers and the sign's landmarks become a training clip
    seg = word["segment_id"]
    assert len(tr.sign_frames[seg]) > 0
    inp, ack = conv.correction({"utterance_id": reply["utterance_id"], "segment_id": seg, "label": "DRINK"})
    assert inp.kind == "correction" and ack["before"] == "WATER" and ack["after"] == "DRINK" and ack["saved_clip"]
    rows = (settings.personal_dir / "train.csv").read_text().splitlines()
    assert rows[0] == "file,sign,signer" and rows[1].endswith(",drink,me")
    clip = np.load(settings.personal_dir / "train" / rows[1].split(",")[0])
    assert clip.dtype == np.float16 and clip.shape[1:] == (len(M.STORED_POINTS), 2) and not np.isnan(clip).all()
    # confirming the same word only learns, and turning learning off stops saving clips
    assert conv.correction({"utterance_id": reply["utterance_id"], "segment_id": seg, "label": "WATER"})[0] is None
    conv.set_reply_mode({"learn": False})
    _, ack = conv.correction({"utterance_id": reply["utterance_id"], "segment_id": seg, "label": "DRINK"})
    assert not ack["saved_clip"] and ack["learning"] == {"corrections": 2, "confirmed": 3, "saved_clips": 2}


def test_personal_learning_boosts_what_the_signer_meant(tmp_path):
    from app.agent.composer import UtteranceSign
    lr = PersonalLearning(tmp_path)
    cands = [{"label": "WATER", "english": "Water", "score": 0.5}, {"label": "DRINK", "english": "Drink", "score": 0.3}]
    sign = UtteranceSign(1, "accepted", "WATER", "Water", 0.5, cands)
    assert lr.adjust(sign) is sign  # nothing learned yet
    lr.record("WATER", "DRINK")
    lr.record("WATER", "DRINK")
    out = lr.adjust(sign)
    assert out.status == "uncertain" and out.candidates[0]["label"] == "DRINK" and out.candidates[0]["learned"]
    assert PersonalLearning(tmp_path).confusions["WATER>DRINK"] == 2  # persisted
    assert lr.record("WATER", None) is None and lr.stats() == {"corrections": 2, "confirmed": 2, "saved_clips": 0}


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


def _tiny_onnx(path, n_classes, x_shape=(1, 64, 66, 2)):
    """A stand-in fine-tuned model with the real inputs and output: fixed probabilities, peaked on the last class."""
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper

    bias = np.zeros((1, n_classes), np.float32)
    bias[0, -1] = 5.0
    g = helper.make_graph(
        [helper.make_node("ReduceSum", ["mask"], ["s"], keepdims=1), helper.make_node("Mul", ["s", "zero"], ["z"]),
         helper.make_node("Add", ["z", "bias"], ["logits"]), helper.make_node("Softmax", ["logits"], ["probs"], axis=-1)],
        "tiny", [helper.make_tensor_value_info("xy", TensorProto.FLOAT, list(x_shape)),
                 helper.make_tensor_value_info("mask", TensorProto.FLOAT, [1, 64])],
        [helper.make_tensor_value_info("probs", TensorProto.FLOAT, [1, n_classes])],
        [helper.make_tensor("zero", TensorProto.FLOAT, [1], [0.0]),
         helper.make_tensor("bias", TensorProto.FLOAT, [1, n_classes], bias.ravel().tolist())])
    model = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    onnx.save(model, str(path))


def test_finetuned_model_with_new_signs_is_used_when_installed(settings, vocab, tmp_path):
    pytest.importorskip("onnxruntime")
    settings = settings.model_copy(update={"assets_dir": tmp_path})
    d = settings.sign_model_dir
    d.mkdir(parents=True)
    signs = list(M.SIGNS) + ["want"]
    _tiny_onnx(d / M.FINETUNED_FILE, len(signs))
    (d / M.FINETUNED_INFO).write_text(json.dumps({"signs": signs, "version": "asl-finetuned-251-test"}))
    rec = M.SignTransformerRecognizer(settings, vocab)
    assert rec.finetuned and rec.status()["available"] and rec.status()["model_version"] == "asl-finetuned-251-test"
    track = {i: FrameLandmarks(i, i * 33.3, [hand(0.3, 0.6)], pose()) for i in range(20)}
    ctx = MediaContext(kind="video", fps=30, n_frames=20, width=0, height=0, detector=None, track=track)
    res = rec.recognize(ctx, Segment(0, 19, 0, 1), mirrored=False, sampling="uniform", attempt_id="a")
    assert res.candidate_signs[0].label == "WANT" and res.model_version == "asl-finetuned-251-test"
    # a sign list that does not match the model's outputs makes it unavailable instead of mislabelling signs
    (d / M.FINETUNED_INFO).write_text(json.dumps({"signs": signs[:-1], "version": "bad"}))
    assert not M.SignTransformerRecognizer(settings, vocab).status()["available"]


def test_body_window_is_relative_to_the_shoulders_and_mirrors_right_handed_signing():
    def frames(hand_x, slot):
        f = np.full((12, M.N_HOLISTIC, 2), np.nan, np.float32)
        f[:, M.POSE0 + 11], f[:, M.POSE0 + 12] = (0.6, 0.6), (0.4, 0.6)  # signer's left / right shoulder
        f[:, slot] = np.stack([np.full(21, hand_x), np.linspace(0.3, 0.5, 21)], axis=1)
        return f

    x, mask, mirrored = M.body_window(frames(0.7, M.LEFT_HAND))
    assert x.shape == (64, M.BODY_FEATURES) and mask.sum() == 12 and not mirrored
    hand = int(np.flatnonzero(M.BODY_POINTS == M.LEFT_HAND0)[0])
    assert np.isclose(x[0, 2 * hand], 1.0)  # 0.2 right of the shoulder midpoint = one shoulder width (0.2)
    # the same sign with the other hand, at the mirrored spot, gives the same input
    x2, _, mirrored2 = M.body_window(frames(0.3, M.RIGHT_HAND))
    assert mirrored2 and np.allclose(x, x2, atol=1e-5)
    assert not M.body_window(np.full((5, M.N_HOLISTIC, 2), np.nan, np.float32))[1].any()


def test_body_v2_relates_the_hands_to_the_face_and_reads_eyebrows():
    def frames(brow_y):
        f = np.full((10, M.N_HOLISTIC, 2), np.nan, np.float32)
        f[:, M.POSE0 + 11], f[:, M.POSE0 + 12] = (0.6, 0.6), (0.4, 0.6)
        f[:, [10, 152]] = [(0.5, 0.2), (0.5, 0.45)]  # forehead, chin
        f[:, M._EYE_R + M._EYE_L] = (0.5, 0.3)
        f[:, M._BROW_R + M._BROW_L] = (0.5, brow_y)
        f[:, 1] = (0.5, 0.35)  # nose tip
        f[:, M.LEFT_HAND] = np.stack([np.full(21, 0.5), np.full(21, 0.35)], axis=1)  # the whole hand on the nose
        return f

    x, mask, _ = M.body_window(frames(0.27), version=2)
    assert x.shape == (64, M.BODY2_FEATURES) and np.allclose(x[:, :M.BODY_FEATURES], M.body_window(frames(0.27))[0])
    extra = x[0, M.BODY_FEATURES:]
    assert np.allclose(extra[:2], 0.0)  # dominant wrist to nose: no offset
    raised = M.body_window(frames(0.22), version=2)[0][0, M.BODY_FEATURES:]
    brow = 2 * 5 * 8 * 2  # the expression features follow the hand-to-face offsets
    assert raised[brow] > extra[brow] > 0


def test_model_trained_on_body_input_reads_body_windows(settings, vocab, tmp_path):
    pytest.importorskip("onnxruntime")
    settings = settings.model_copy(update={"assets_dir": tmp_path})
    d = settings.sign_model_dir
    d.mkdir(parents=True)
    signs = ["hello", "want", "name"]
    _tiny_onnx(d / M.FINETUNED_FILE, len(signs), (1, 64, M.BODY_FEATURES))
    (d / M.FINETUNED_INFO).write_text(json.dumps({"signs": signs, "version": "asl-body-3", "input": M.BODY_INPUT}))
    rec = M.SignTransformerRecognizer(settings, vocab)
    assert rec.body_input and rec.status()["available"]
    track = {i: FrameLandmarks(i, i * 33.3, [hand(0.3, 0.6)], pose()) for i in range(20)}
    ctx = MediaContext(kind="video", fps=30, n_frames=20, width=0, height=0, detector=None, track=track)
    res = rec.recognize(ctx, Segment(0, 19, 0, 1), mirrored=False, sampling="uniform", attempt_id="a")
    assert res.candidate_signs[0].label == "NAME" and len(res.candidate_signs) == 3
