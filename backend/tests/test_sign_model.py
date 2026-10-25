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
    assert clip.dtype == np.float16 and clip.shape[1:] == (len(M.STORED_POINTS), 3) and not np.isnan(clip).all()  # x, y, hand z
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


# ---------------------------------------------------------------- body-v3
def _open_hand(wrist=(0.5, 0.5), size=0.04, tip_z=0.0):
    """(21, 3) a flat open hand pointing up from ``wrist``; ``tip_z`` moves the index finger's last two joints
    toward (negative) or away from the camera, which x/y cannot show."""
    lm = np.zeros((21, 3), np.float32)
    for f, dx in enumerate((-1.2, -0.5, 0.0, 0.5, 1.0)):  # thumb .. little finger
        for j in range(4):
            lm[1 + 4 * f + j, :2] = (dx * size * (0.6 + 0.25 * j), -size * (1.0 + 0.6 * j))
    lm[[7, 8], 2] = (tip_z / 2, tip_z)
    lm[:, :2] += wrist
    return lm


def _scene(n=10, aspect=1.0, hand=None, other=None, face=True):
    """(n, 543, 3) frames of a signer seen by a camera whose height/width is ``aspect``: positions are given in frame
    widths, so y is divided by ``aspect`` as MediaPipe's normalized coordinates are."""
    f = np.full((n, M.N_HOLISTIC, 3), np.nan, np.float32)
    f[:, M.POSE0 + 11, :2], f[:, M.POSE0 + 12, :2] = (0.65, 0.75), (0.35, 0.75)
    f[:, M.POSE0, :2] = (0.5, 0.75 - 0.30 / M._POSE_ASPECT)
    if face:  # cheeks 0.14 apart, forehead to chin 0.14 / 0.8 (MediaPipe's proportions on a frontal face)
        f[:, [234, 454], :2] = [(0.43, 0.42), (0.57, 0.42)]
        f[:, 10, :2], f[:, 152, :2] = (0.5, 0.42 - 0.0875), (0.5, 0.42 + 0.0875)
        f[:, 1, :2] = (0.5, 0.42)
    f[:, M.LEFT_HAND] = _open_hand((0.6, 0.6)) if hand is None else hand
    if other is not None:
        f[:, M.RIGHT_HAND] = other
    f[..., 1] /= aspect
    return f


def test_body_v3_adds_depth_features_after_body_v2():
    flat = M.body_window(_scene(face=False), version=3)[0]
    assert flat.shape == (64, M.BODY3_FEATURES)
    # with no face to go by the shoulders set the camera shape, here square: the body-v2 part is unchanged
    assert np.allclose(flat[:, :M.BODY2_FEATURES], M.body_window(_scene(face=False)[..., :2], version=2)[0], atol=1e-5)
    # a finger bent toward the camera looks the same in x/y but not to body-v3
    bent = M.body_window(_scene(hand=_open_hand((0.6, 0.6), tip_z=-0.05), face=False), version=3)[0]
    assert np.allclose(bent[:10, :M.BODY2_FEATURES], flat[:10, :M.BODY2_FEATURES], atol=1e-5)
    index_bend = M.BODY2_FEATURES + 3  # dominant hand's bend cosines: thumb's 3 first
    assert flat[0, index_bend + 1] > 0.99 and bent[0, index_bend + 1] < 0.9
    assert (flat[:10, -2] == 1).all() and (flat[:10, -1] == 0).all()  # depth seen for the dominant hand only


def test_body_v3_palm_normal_tells_palm_from_back():
    palm = _open_hand((0.6, 0.6))
    back = palm.copy()
    back[:, 0] = 2 * 0.6 - back[:, 0]  # turned around its pointing axis: outline mirrored, depth flipped
    back[:, 2] = -back[:, 2]
    normal = M.BODY2_FEATURES + 15 + 4
    a = M.body_window(_scene(hand=palm, face=False), version=3)[0][0, normal:normal + 3]
    b = M.body_window(_scene(hand=back, face=False), version=3)[0][0, normal:normal + 3]
    assert np.isclose(abs(a[2]), 1.0, atol=1e-3) and np.isclose(a[2], -b[2], atol=1e-3)


def test_body_v3_does_not_depend_on_the_camera_shape():
    land, port = (M.body_window(_scene(aspect=a), version=3)[0] for a in (0.75, 1.78))
    assert np.allclose(land, port, atol=2e-3)
    # body-v2 reads the same signer very differently on the two cameras
    v2 = [M.body_window(_scene(aspect=a)[..., :2], version=2)[0] for a in (0.75, 1.78)]
    assert np.abs(v2[0] - v2[1]).max() > 0.2
    assert np.isclose(M._aspect(_scene(aspect=1.78)), 1.78, rtol=0.01)
    assert np.isclose(M._aspect(_scene(aspect=1.78, face=False)), 1.78, rtol=0.01)  # from the shoulders and nose


def test_body_v3_fills_short_hand_dropouts_only():
    f = _scene(n=12, face=False)
    f[:, M.LEFT_HAND, 0] += np.linspace(0, 0.11, 12)[:, None]  # the hand moves right
    short = f.copy()
    short[4:6, M.LEFT_HAND] = np.nan  # lost for 2 frames
    filled = M._fill_gaps(short)
    assert np.allclose(filled[4:6, M.LEFT_HAND], f[4:6, M.LEFT_HAND], atol=1e-6)
    long = f.copy()
    long[3:9, M.LEFT_HAND] = np.nan  # 6 frames: a real pause, left alone
    assert np.isnan(M._fill_gaps(long)[3:9, M.LEFT_HAND]).all()
    assert M.body_window(short, version=3)[1].sum() == 12 and M.body_window(short, version=2)[1].sum() == 10


def test_body_v3_measures_where_the_hands_meet():
    other = _open_hand((0.42, 0.62))
    on_palm = _open_hand((0.42, 0.62))
    on_palm[:, :2] += np.mean(other[M._PALM, :2], axis=0) - on_palm[8, :2]  # index fingertip on the other palm
    x = M.body_window(_scene(hand=on_palm, other=other, face=False), version=3)[0][0]
    two = M.BODY2_FEATURES + 2 * M._N_HAND3D
    assert np.allclose(x[two + 2:two + 4], 0.0, atol=1e-5)  # index tip to the other palm's centre
    assert (x[-2:] == 1).all()


def test_body_v3_reads_clips_without_depth():
    x, mask, _ = M.body_window(_scene()[..., :2], version=3)
    assert x.shape == (64, M.BODY3_FEATURES) and mask.sum() == 10 and (x[:10, -2:] == 0).all()


def test_holistic_frame_keeps_hand_depth_only():
    lm = _open_hand(tip_z=-0.03)
    face = np.full((478, 3), 0.4, np.float32)
    h = M.holistic_frame(FrameLandmarks(0, 0, [HandObservation(lm, "Right", 0.9)], pose(), 0.5, face))
    assert h.shape == (M.N_HOLISTIC, 3) and np.isclose(h[M.LEFT_HAND0 + 8, 2], -0.03)
    assert np.isnan(h[:M.LEFT_HAND0, 2]).all() and np.isnan(h[M.POSE0:M.POSE0 + 33, 2]).all()
    assert M.to_window(h[None])[0].shape == (64, 66, 2)


def test_location_histogram_and_rescore_favour_the_sign_made_where_the_hand_was():
    rng = np.random.default_rng(0)

    def clip(where, right=False):
        f = np.full((20, 543, 3), np.nan, np.float32)
        f[:, 1, :2] = [0.5, 0.35]  # nose
        f[:, M.POSE0 + 11, :2], f[:, M.POSE0 + 12, :2] = [0.65, 0.55], [0.35, 0.55]
        hand = M.RIGHT_HAND if right else M.LEFT_HAND
        f[:, hand, :2] = np.array(where) + rng.normal(0, 0.01, (20, 21, 2))
        return f

    chin, side = M.location_histogram(clip((0.5, 0.42))), M.location_histogram(clip((0.8, 0.75)))
    assert chin.shape == (M.LOC_SIZE,) and not np.allclose(chin, side)
    # the other hand dominant (mirrored), on the mirrored side, lands in the same cells
    assert np.allclose(M.location_histogram(clip((0.2, 0.75), right=True)), side)
    prof = np.stack([chin, side]) + 1e-3
    match = M.location_match(chin, prof)
    assert match[0] > 0.9 > 0.1 > match[1]
    p = M.location_rescore(np.array([0.4, 0.6]), chin, prof, 1.0)
    assert p[0] > p[1] and np.isclose(p.sum(), 1.0)
    assert np.allclose(M.location_rescore(np.array([0.4, 0.6]), chin, prof, 0.0), [0.4, 0.6])
