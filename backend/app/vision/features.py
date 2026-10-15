"""Landmark normalization and fixed-length feature construction.

Sequence features (for signs with movement):
  per time step: dominant-hand shape (21x3, wrist-centred, palm-scaled),
  dominant wrist position relative to the shoulders (or frame centre),
  non-dominant presence flag, relative offset and shape;
  resampled to ``T`` evenly spaced steps over the selected segment,
  plus the dominant wrist velocity profile.

Static features (single image): handshapes only.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .types import FrameLandmarks, MediaContext, Segment

T_STEPS = 10
SHAPE_DIM = 63
STEP_DIM = SHAPE_DIM + 2 + 1 + 2 + SHAPE_DIM
SEQUENCE_DIM = T_STEPS * STEP_DIM + (T_STEPS - 1) * 2
STATIC_DIM = SHAPE_DIM + 1 + SHAPE_DIM
FEATURE_VERSION = "feat-v1"


class InsufficientLandmarks(ValueError):
    pass


@dataclass
class SignFeatures:
    kind: str  # "sequence" | "static"
    vector: np.ndarray
    detected_frames: int
    frames_considered: int
    mirrored: bool
    segment: tuple[int, int]

    def summary(self) -> dict:
        return {
            "kind": self.kind,
            "detected_frames": self.detected_frames,
            "frames_considered": self.frames_considered,
            "mirrored": self.mirrored,
            "segment": list(self.segment),
            "feature_version": FEATURE_VERSION,
        }


def _flip(lm: np.ndarray) -> np.ndarray:
    out = lm.copy()
    out[:, 0] = 1.0 - out[:, 0]
    return out


def _swap(label: str) -> str:
    return "Left" if label == "Right" else "Right"


def normalize_shape(lm: np.ndarray) -> np.ndarray:
    centred = lm - lm[0]
    scale = float(np.linalg.norm(centred[9, :2])) + 1e-6
    return (centred / scale).reshape(-1)


def _hands_by_label(fl: FrameLandmarks, mirrored: bool) -> dict[str, np.ndarray]:
    out: dict[str, tuple[float, np.ndarray]] = {}
    for h in fl.hands:
        lm = _flip(h.landmarks) if mirrored else h.landmarks
        label = _swap(h.handedness) if mirrored else h.handedness
        if label not in out or h.score > out[label][0]:
            out[label] = (h.score, lm)
    return {k: v[1] for k, v in out.items()}


def _body_frame(frames: list[FrameLandmarks], mirrored: bool) -> tuple[np.ndarray, float] | None:
    """Shoulder midpoint and shoulder width from pose landmarks (11, 12), if available."""
    mids, widths = [], []
    for fl in frames:
        if fl.pose is None:
            continue
        p = _flip(fl.pose) if mirrored else fl.pose
        ls, rs = p[11, :2], p[12, :2]
        w = float(np.linalg.norm(ls - rs))
        if w > 0.02:
            mids.append((ls + rs) / 2)
            widths.append(w)
    if not mids:
        return None
    return np.mean(mids, axis=0), float(np.median(widths))


def choose_dominant(frames: list[FrameLandmarks], mirrored: bool) -> str:
    """Dominant hand = the one that is visible most and moves most."""
    score = {"Left": 0.0, "Right": 0.0}
    last: dict[str, np.ndarray] = {}
    for fl in frames:
        for label, lm in _hands_by_label(fl, mirrored).items():
            score[label] += 1.0
            if label in last:
                score[label] += 20.0 * float(np.linalg.norm(lm[0, :2] - last[label]))
            last[label] = lm[0, :2]
    return max(score, key=score.get)


def _interp(times: np.ndarray, values: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """Linear interpolation of (n, d) values at target times (edge values held)."""
    out = np.empty((len(targets), values.shape[1]), dtype=np.float32)
    for d in range(values.shape[1]):
        out[:, d] = np.interp(targets, times, values[:, d])
    return out


def sequence_features(ctx: MediaContext, segment: Segment, mirrored: bool = False) -> SignFeatures:
    frames = [ctx.track[i] for i in sorted(ctx.track) if segment.start <= i <= segment.end]
    detected = [fl for fl in frames if fl.hands]
    if len(detected) < 3:
        raise InsufficientLandmarks(
            f"Only {len(detected)} frame(s) with visible hands in frames {segment.start}-{segment.end}; need at least 3."
        )
    dom = choose_dominant(detected, mirrored)
    body = _body_frame(detected, mirrored)

    dom_t, dom_shape, dom_wrist, dom_raw = [], [], [], []
    nd_t, nd_shape, nd_rel = [], [], []
    for fl in detected:
        hands = _hands_by_label(fl, mirrored)
        if dom in hands:
            lm = hands[dom]
            dom_raw.append(lm)
            dom_t.append(fl.frame_index)
            dom_shape.append(normalize_shape(lm))
            dom_wrist.append(lm[0, :2])
        other = _swap(dom)
        if other in hands and dom in hands:
            nd_t.append(fl.frame_index)
            nd_shape.append(normalize_shape(hands[other]))
            nd_rel.append(hands[other][0, :2] - hands[dom][0, :2])
    if len(dom_t) < 3:
        raise InsufficientLandmarks("The dominant hand is visible in fewer than 3 frames.")

    dom_wrist_arr = np.asarray(dom_wrist)
    if body is not None:
        origin, scale = body
    else:
        # No pose: approximate shoulder width as ~3.5 palm lengths, centred on the frame.
        raw_palm = np.median([np.linalg.norm(lm[9, :2] - lm[0, :2]) for lm in dom_raw])
        origin, scale = np.array([0.5, 0.5]), float(raw_palm) * 3.5 + 1e-6

    t0, t1 = float(min(dom_t)), float(max(dom_t))
    if t1 - t0 < 1:
        t1 = t0 + 1
    targets = np.linspace(t0, t1, T_STEPS)
    dt = np.asarray(dom_t, dtype=np.float64)
    shape_r = _interp(dt, np.asarray(dom_shape), targets)
    pos_r = _interp(dt, (dom_wrist_arr - origin) / scale, targets)
    nd_present = np.zeros((T_STEPS, 1), dtype=np.float32)
    nd_shape_r = np.zeros((T_STEPS, SHAPE_DIM), dtype=np.float32)
    nd_rel_r = np.zeros((T_STEPS, 2), dtype=np.float32)
    if len(nd_t) >= 2:
        ndt = np.asarray(nd_t, dtype=np.float64)
        nd_shape_r = _interp(ndt, np.asarray(nd_shape), targets)
        nd_rel_r = _interp(ndt, np.asarray(nd_rel) / scale, targets)
        # presence: fraction of nearby frames where the non-dominant hand was seen
        for k, tt in enumerate(targets):
            near = np.abs(ndt - tt).min()
            nd_present[k, 0] = 1.0 if near <= max(2.0, (t1 - t0) / T_STEPS) else 0.0
    steps = np.concatenate([shape_r, pos_r, nd_present, nd_rel_r, nd_shape_r], axis=1)
    velocity = np.diff(pos_r, axis=0)
    vec = np.concatenate([steps.reshape(-1), velocity.reshape(-1) * 5.0]).astype(np.float32)
    assert vec.shape[0] == SEQUENCE_DIM
    return SignFeatures("sequence", vec, len(detected), len(frames), mirrored, (segment.start, segment.end))


def static_features(ctx: MediaContext, segment: Segment | None = None, mirrored: bool = False) -> SignFeatures:
    """Handshape features from the single most confident frame in range."""
    seg = segment or Segment(0, ctx.n_frames - 1, 0.0, 0.0)
    cands = [ctx.track[i] for i in sorted(ctx.track) if seg.start <= i <= seg.end and ctx.track[i].hands]
    if not cands:
        raise InsufficientLandmarks("No hands were detected in the image.")
    best = max(cands, key=lambda fl: max(h.score for h in fl.hands))
    hands = _hands_by_label(best, mirrored)
    dom = max(hands, key=lambda k: float(np.linalg.norm(hands[k][9, :2] - hands[k][0, :2])))
    vec = [normalize_shape(hands[dom])]
    other = _swap(dom)
    if other in hands:
        vec += [np.ones(1, dtype=np.float32), normalize_shape(hands[other])]
    else:
        vec += [np.zeros(1, dtype=np.float32), np.zeros(SHAPE_DIM, dtype=np.float32)]
    v = np.concatenate(vec).astype(np.float32)
    assert v.shape[0] == STATIC_DIM
    return SignFeatures("static", v, len(cands), len(cands), mirrored, (seg.start, seg.end))
