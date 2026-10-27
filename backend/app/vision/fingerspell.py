"""Reading fingerspelled letters (names, a word the sign model got wrong) from the holistic landmarks.

The reader is a small CTC model trained on Kaggle's asl-fingerspelling landmarks by
scripts/train_fingerspelling.py: it turns a stretch of frames into a string, so letters need no pauses between
them. Its input is the signing hand only (mirrored so left- and right-handed signers look alike), measured from
its wrist, plus where the wrist is relative to the nose and how the hand moves (see features()). The same code
builds the features in training and in the app.
"""
from __future__ import annotations

import json
import logging
from functools import cached_property
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

MODEL_FILE = "fingerspell.onnx"
INFO_FILE = "fingerspell.json"
INPUT = "spell-v1"

# raw layout: left hand 21, right hand 21, pose nose and both shoulders, as (x, y)
N_RAW = 45
NOSE, L_SHOULDER, R_SHOULDER = 42, 43, 44
_HOLISTIC = np.concatenate((np.arange(468, 489), np.arange(522, 543), [489, 500, 501]))  # app.vision.sign_model layout
N_FEATURES = 42 + 2 + 42 + 1


def raw_from_holistic(frames: np.ndarray) -> np.ndarray:
    """(T, 543, >=2) holistic landmarks in the app's layout -> (T, 45, 2), NaN where not detected."""
    return np.asarray(frames, np.float32)[:, _HOLISTIC, :2]


POSE_ASPECT = 1.85  # a person's shoulder width / nose-to-shoulders height, in pixels (as in app.vision.sign_model)


def frame_aspect(raw: np.ndarray) -> float | None:
    """Estimated frame height / width of a recording, from the shoulders and the nose (None without them).

    Landmark x is a fraction of the frame's width and y of its height, so the same hand is measured differently by a
    tall phone video and a wide webcam: the reader corrects for that with this (see FingerspellReader.read)."""
    raw = np.asarray(raw, np.float32)
    nose, ls, rs = raw[:, NOSE], raw[:, L_SHOULDER], raw[:, R_SHOULDER]
    with np.errstate(invalid="ignore", divide="ignore"):
        h = (ls[:, 1] + rs[:, 1]) / 2 - nose[:, 1]
        r = np.abs(ls[:, 0] - rs[:, 0]) / np.where(h > 1e-3, h, np.nan) / POSE_ASPECT
    r = r[np.isfinite(r)]
    return float(np.clip(np.median(r), 0.3, 3.0)) if len(r) >= 2 else None


def match_aspect(raw: np.ndarray, target: float | None) -> np.ndarray:
    """Rescale y so a recording looks as if it came from a camera of the given height / width (the training videos')."""
    a = frame_aspect(raw) if target else None
    if not a:
        return raw
    raw = np.array(raw, np.float32)
    raw[..., 1] = (raw[..., 1] - 0.5) * (a / target) + 0.5
    return raw


def _hand_seen(hand: np.ndarray) -> np.ndarray:
    return np.isfinite(hand).all(axis=(1, 2))


def features(raw: np.ndarray) -> np.ndarray:
    """(T, 45, 2) raw landmarks -> (T, N_FEATURES) float32: the spelling hand's shape (21 points from the wrist,
    in hand sizes), its wrist from the nose (in shoulder widths), its frame-to-frame motion, and whether it is seen."""
    raw = np.asarray(raw, np.float32)
    left, right = raw[:, :21], raw[:, 21:42]
    seen_l, seen_r = _hand_seen(left), _hand_seen(right)
    mirror = seen_l.sum() > seen_r.sum()
    hand, seen = (left, seen_l) if mirror else (right, seen_r)
    hand = hand.copy()
    pose = raw[:, NOSE:].copy()
    if mirror:  # the left hand spells: mirror everything so it looks like a right hand
        hand[..., 0] = 1.0 - hand[..., 0]
        pose[..., 0] = 1.0 - pose[..., 0]
    wrist = hand[:, :1]
    scale = np.linalg.norm(hand[:, 9] - hand[:, 0], axis=-1)  # wrist to middle-finger knuckle
    scale = np.where(np.isfinite(scale) & (scale > 1e-4), scale, np.nan)
    shape = (hand - wrist) / scale[:, None, None]
    shoulders = np.linalg.norm(pose[:, 1] - pose[:, 2], axis=-1)
    fallback = np.nanmedian(scale) * 3.0 if np.isfinite(scale).any() else 1.0  # about a shoulder width
    shoulders = np.where(np.isfinite(shoulders) & (shoulders > 1e-4), shoulders, fallback)
    where = (hand[:, 0] - pose[:, 0]) / shoulders[:, None]
    shape = shape.reshape(len(raw), 42)
    motion = np.zeros_like(shape)
    motion[1:] = shape[1:] - shape[:-1]
    out = np.concatenate((shape, where, motion, seen[:, None].astype(np.float32)), axis=1)
    out[~seen] = 0.0
    return np.nan_to_num(np.clip(out, -10, 10), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def greedy_decode(logits: np.ndarray, chars: list[str]) -> tuple[str, float]:
    """CTC best path (blank = 0) -> (text, mean probability of the kept letters)."""
    z = logits - logits.max(axis=-1, keepdims=True)
    p = np.exp(z)
    p /= p.sum(axis=-1, keepdims=True)
    best = p.argmax(-1)
    text, conf, prev = [], [], 0
    for t, k in enumerate(best):
        if k != 0 and k != prev:
            text.append(chars[k - 1])
            conf.append(p[t, k])
        prev = k
    return "".join(text), float(np.mean(conf)) if conf else 0.0


class FingerspellReader:
    """Loads backend/assets/fingerspell/fingerspell.onnx when it has been trained; .available says whether it is."""

    def __init__(self, assets_dir: Path):
        self.dir = Path(assets_dir) / "fingerspell"

    @cached_property
    def _model(self):
        path, info = self.dir / MODEL_FILE, self.dir / INFO_FILE
        if not (path.exists() and info.exists()):
            return None
        try:
            import onnxruntime as ort

            meta = json.loads(info.read_text())
            if meta.get("input") != INPUT:
                log.warning("Fingerspelling model %s has input %r, this app reads %r; retrain it", path, meta.get("input"), INPUT)
                return None
            sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
            return sess, meta
        except Exception as e:  # noqa: BLE001 - a broken model must not stop the app
            log.warning("Could not load the fingerspelling model %s: %s", path, e)
            return None

    @property
    def available(self) -> bool:
        return self._model is not None

    @property
    def info(self) -> dict:
        return self._model[1] if self._model else {}

    def read(self, holistic_frames: np.ndarray) -> tuple[str, float]:
        """Holistic frames (T, 543, 2 or 3) of someone spelling -> (letters, confidence). ("", 0.0) without a model."""
        if self._model is None or len(holistic_frames) < 3:
            return "", 0.0
        sess, meta = self._model
        # the camera's shape made to match the training videos' (train_aspect, measured by the training script)
        raw = match_aspect(raw_from_holistic(holistic_frames), meta.get("train_aspect"))
        x = features(raw)[None]
        (logits,) = sess.run(None, {"x": x})
        return greedy_decode(logits[0], meta["chars"])
