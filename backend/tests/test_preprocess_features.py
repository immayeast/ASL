import numpy as np
import pytest
from conftest import write_video

from app.vision import features as F
from app.vision import preprocess as P
from app.vision.types import Segment


def test_uniform_indices_preserve_order():
    idx = P.uniform_indices(10, 100, 12)
    assert idx == sorted(idx) and idx[0] == 10 and idx[-1] == 100 and len(idx) == 12
    assert P.uniform_indices(0, 4, 10) == [0, 1, 2, 3, 4]
    assert P.uniform_indices(5, 4, 3) == []


def test_frame_statistics(tmp_path):
    import cv2

    from app.vision.media import MediaInfo, decode_video

    v = write_video(tmp_path / "v.mp4", frames=12)
    frames = decode_video(v, MediaInfo("video", "video/mp4", "mp4", 1), 8, 6)
    b, s, m = P.frame_statistics(frames)
    assert b.shape == (12,) and 0 < b.mean() < 1 and m[0] == 0 and m[1:].max() > 0
    dark = [np.zeros_like(frames[0]) for _ in range(3)]
    assert P.frame_statistics(dark)[0].max() == 0.0
    del cv2


def test_quality_report_flags_missing_hands(synthetic_ctx):
    ctx = synthetic_ctx(case="missing_hands")
    ctx.merge(ctx.detector.detect(P.uniform_indices(0, ctx.n_frames - 1, 24), 0.5))
    rep = P.quality_report(ctx)
    assert rep["hand_visibility"] == 0 and "no_hands_detected" in rep["issues"]


def test_quality_report_flags_dark_and_blur(synthetic_ctx):
    ctx = synthetic_ctx(case="poor_lighting")
    ctx.merge(ctx.detector.detect(P.uniform_indices(0, ctx.n_frames - 1, 24), 0.5))
    assert "too_dark" in P.quality_report(ctx)["issues"]
    ctx = synthetic_ctx(case="blurry")
    ctx.merge(ctx.detector.detect(P.uniform_indices(0, ctx.n_frames - 1, 24), 0.5))
    assert "blurry" in P.quality_report(ctx)["issues"]


def test_segment_selection_trims_idle_frames(synthetic_ctx):
    ctx = synthetic_ctx(case="idle_padding")
    ctx.merge(ctx.detector.detect(list(range(ctx.n_frames)), 0.5))
    segs = P.detect_segments(ctx)
    assert segs
    trimmed = P.trim_to_motion(ctx, segs[0])
    assert trimmed.start > 10 and trimmed.end < ctx.n_frames - 10


def test_sequence_features_shape_and_mirror_invariance(synthetic_ctx):
    import synthetic as S

    rng = np.random.default_rng(3)
    signer = S.make_signer("T", rng)
    right = S.context_for(S.generate_clip("HELLO", "clear", signer, np.random.default_rng(1)))
    left = S.context_for(S.generate_clip("HELLO", "left_handed", signer, np.random.default_rng(1)))
    for c in (right, left):
        c.merge(c.detector.detect(list(range(c.n_frames)), 0.5))
    seg_r = Segment(0, right.n_frames - 1, 0, 0)
    fr = F.sequence_features(right, seg_r)
    fl_m = F.sequence_features(left, Segment(0, left.n_frames - 1, 0, 0), mirrored=True)
    fl = F.sequence_features(left, Segment(0, left.n_frames - 1, 0, 0), mirrored=False)
    assert fr.vector.shape == (F.SEQUENCE_DIM,)
    # Mirroring a left-handed clip brings it close to the right-handed clip.
    assert np.linalg.norm(fr.vector - fl_m.vector) < 0.25 * np.linalg.norm(fr.vector - fl.vector)


def test_features_fail_explicitly_without_hands(synthetic_ctx):
    ctx = synthetic_ctx(case="missing_hands")
    ctx.merge(ctx.detector.detect(list(range(ctx.n_frames)), 0.5))
    with pytest.raises(F.InsufficientLandmarks):
        F.sequence_features(ctx, Segment(0, ctx.n_frames - 1, 0, 0))
    with pytest.raises(F.InsufficientLandmarks):
        F.static_features(ctx)
