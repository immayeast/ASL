"""Pretrained isolated-sign recognizer: 250 ASL signs from MediaPipe landmarks.

The model is the temporal transformer of the open-source `asl-realtime` project
(https://github.com/ceydaakin/asl-realtime, MIT), trained on Google's "Isolated Sign
Language Recognition" dataset (Kaggle ``asl-signs``: 250 signs by 21 Deaf signers). It
reports 74.7% top-1 and 92.3% top-5 on signers it never saw, is 1.5 MB as an 8-bit TFLite
file and takes well under 10 ms per sign on a laptop CPU, so it can run on every sign of a
live conversation. ``scripts/download_sign_model.py`` puts it in
``backend/assets/sign_model/``.

Model contract (from asl-realtime's ``export.py``): inputs ``xy`` (1, 64, 66, 2) raw
MediaPipe x/y and ``mask`` (1, 64) with 1.0 for real frames; output (1, 250) class
probabilities. Normalization happens inside the model. The 66 points per frame are 40 lip
points, the 21 points of the dominant hand and 5 points of the dominant arm, in MediaPipe
Holistic numbering; right-dominant clips are mirrored so every clip looks left-dominant.
:func:`holistic_frame` and :func:`to_window` reproduce that preprocessing (adapted from
asl-realtime's ``landmarks.py`` and ``live.py``) from this app's hand, pose and face
landmarks.

A model trained with ``scripts/train_sign_model.py`` (more signers, extra conversation signs, optionally body and
face input) is used instead when ``asl_finetuned.onnx`` and its ``.json`` sign list are installed next to it.
"""
from __future__ import annotations

import json
import logging
import threading
import time
import warnings
from pathlib import Path

import numpy as np

from ..config import Settings
from ..models.schemas import Candidate, RecognitionResult
from .recognizer import Recognizer
from .types import FrameLandmarks, MediaContext, Segment

log = logging.getLogger(__name__)

MODEL_FILE = "asl.tflite"
SIGNS_FILE = "signs.json"
# Written by scripts/train_sign_model.py; used instead of the published model when present.
FINETUNED_FILE = "asl_finetuned.onnx"
FINETUNED_INFO = "asl_finetuned.json"  # {"signs": [...], "version": ..., "report": {...}}

# ---------------------------------------------------------------- landmark layout (MediaPipe Holistic numbering)
N_HOLISTIC = 543  # 468 face, 21 left hand, 33 pose, 21 right hand
FACE0, LEFT_HAND0, POSE0, RIGHT_HAND0 = 0, 468, 489, 522
INPUT_SIZE = 64
LIPS = np.array([
    61, 185, 40, 39, 37, 0, 267, 269, 270, 409,
    291, 146, 91, 181, 84, 17, 314, 405, 321, 375,
    78, 191, 80, 81, 82, 13, 312, 311, 310, 415,
    95, 88, 178, 87, 14, 317, 402, 318, 324, 308,
])
LEFT_HAND = np.arange(LEFT_HAND0, LEFT_HAND0 + 21)
RIGHT_HAND = np.arange(RIGHT_HAND0, RIGHT_HAND0 + 21)
LEFT_ARM = np.array([502, 504, 506, 508, 510])  # pose 13, 15, 17, 19, 21: elbow, wrist, pinky, index, thumb
RIGHT_ARM = np.array([503, 505, 507, 509, 511])
COLS_LEFT = np.concatenate((LIPS, LEFT_HAND, LEFT_ARM))
COLS_RIGHT = np.concatenate((LIPS, RIGHT_HAND, RIGHT_ARM))
N_COLS = COLS_LEFT.size  # 66
HAND_START = LIPS.size  # columns from here on are hand and arm (mirrored), before are lips (not mirrored)

# Class order of the Kaggle competition's sign_to_prediction_index_map.json (asl-realtime labels.py).
SIGNS = (
    "TV", "after", "airplane", "all", "alligator", "animal", "another", "any", "apple", "arm", "aunt",
    "awake", "backyard", "bad", "balloon", "bath", "because", "bed", "bedroom", "bee", "before", "beside",
    "better", "bird", "black", "blow", "blue", "boat", "book", "boy", "brother", "brown", "bug", "bye",
    "callonphone", "can", "car", "carrot", "cat", "cereal", "chair", "cheek", "child", "chin", "chocolate",
    "clean", "close", "closet", "cloud", "clown", "cow", "cowboy", "cry", "cut", "cute", "dad", "dance",
    "dirty", "dog", "doll", "donkey", "down", "drawer", "drink", "drop", "dry", "dryer", "duck", "ear",
    "elephant", "empty", "every", "eye", "face", "fall", "farm", "fast", "feet", "find", "fine", "finger",
    "finish", "fireman", "first", "fish", "flag", "flower", "food", "for", "frenchfries", "frog", "garbage",
    "gift", "giraffe", "girl", "give", "glasswindow", "go", "goose", "grandma", "grandpa", "grass", "green",
    "gum", "hair", "happy", "hat", "hate", "have", "haveto", "head", "hear", "helicopter", "hello", "hen",
    "hesheit", "hide", "high", "home", "horse", "hot", "hungry", "icecream", "if", "into", "jacket", "jeans",
    "jump", "kiss", "kitty", "lamp", "later", "like", "lion", "lips", "listen", "look", "loud", "mad", "make",
    "man", "many", "milk", "minemy", "mitten", "mom", "moon", "morning", "mouse", "mouth", "nap", "napkin",
    "night", "no", "noisy", "nose", "not", "now", "nuts", "old", "on", "open", "orange", "outside", "owie",
    "owl", "pajamas", "pen", "pencil", "penny", "person", "pig", "pizza", "please", "police", "pool", "potty",
    "pretend", "pretty", "puppy", "puzzle", "quiet", "radio", "rain", "read", "red", "refrigerator", "ride",
    "room", "sad", "same", "say", "scissors", "see", "shhh", "shirt", "shoe", "shower", "sick", "sleep",
    "sleepy", "smile", "snack", "snow", "stairs", "stay", "sticky", "store", "story", "stuck", "sun", "table",
    "talk", "taste", "thankyou", "that", "there", "think", "thirsty", "tiger", "time", "tomorrow", "tongue",
    "tooth", "toothbrush", "touch", "toy", "tree", "uncle", "underwear", "up", "vacuum", "wait", "wake",
    "water", "wet", "weus", "where", "white", "who", "why", "will", "wolf", "yellow", "yes", "yesterday",
    "yourself", "yucky", "zebra", "zipper",
)
ENGLISH = {
    "TV": "TV", "callonphone": "call (phone)", "frenchfries": "french fries", "glasswindow": "window", "haveto": "have to",
    "hesheit": "he/she/it", "icecream": "ice cream", "minemy": "my/mine", "owie": "ouch", "shhh": "shh", "thankyou": "thank you",
    "weus": "we/us", "potty": "potty (bathroom)",
}
# dataset sign -> vocabulary label, where the names differ
# Everyday conversation signs among the 250 (the rest are mostly animals, toys and household objects). In
# conversation these are far more likely, so the others are down-weighted (Settings.sign_other_weight). On WLASL
# clips a weight of 0.1 raised top-1 on these signs from 38% to 44% and lowered it on the others from 59% to 50%
# (evaluation/wlasl_eval.py).
CORE_SIGNS = frozenset("""
hello bye please thankyou yes no not fine happy sad mad sick hungry thirsty sleepy better bad like hate have haveto
go stay wait finish now later tomorrow yesterday time morning night home store outside food drink water milk snack pizza
where who why that there same think see look listen hear talk say read make give find callonphone person man boy girl
child mom dad brother grandma grandpa aunt uncle minemy weus hesheit yourself can will if because before after first all
any every another many open close hot fast loud quiet clean dirty wet dry up down on into sleep nap wake dance ride cry
smile room bath shower potty table chair car TV book story gift dog cat cut pretty cute old high empty
""".split())

TO_VOCAB = {"minemy": "MY", "callonphone": "CALL", "potty": "BATHROOM", "thankyou": "THANK_YOU", "food": "EAT"}


def _norm(s: str) -> str:
    return "".join(c for c in s.lower() if c.isalnum())


def label_map(vocab: dict, signs: tuple[str, ...] = SIGNS) -> list[tuple[str, str]]:
    """(label, english) per class: the app's vocabulary label when the sign is in it, else the sign in upper case."""
    idx: dict[str, str] = {}
    for s in vocab["signs"]:
        for key in (s["label"], s["english"], *s.get("aliases", [])):
            idx.setdefault(_norm(key), s["label"])
    out = []
    for sign in signs:
        label = TO_VOCAB.get(sign) if TO_VOCAB.get(sign) in vocab["by_label"] else idx.get(_norm(sign))
        if label:
            out.append((label, vocab["by_label"][label]["english"]))
        else:
            out.append((sign.upper(), ENGLISH.get(sign, sign)))
    return out


# ---------------------------------------------------------------- preprocessing
def _slot_hands(fl: FrameLandmarks) -> dict[str, np.ndarray]:
    """Assign detected hands to Holistic's left/right hand slots (the signer's own left and right).

    When the pose is known, each hand goes to the side whose pose wrist is closer, which also
    keeps hand and arm points together. Otherwise MediaPipe's handedness is used: on an
    unmirrored camera frame HandLandmarker reports the signer's right hand as "Left"."""
    slots: dict[str, np.ndarray] = {}
    hands = sorted(fl.hands, key=lambda h: -h.score)[:2]
    if fl.pose is not None and len(hands):
        wrists = {"left": fl.pose[15, :2], "right": fl.pose[16, :2]}
        for h in hands:
            d = {side: float(np.linalg.norm(h.landmarks[0, :2] - w)) for side, w in wrists.items()}
            for side in sorted(d, key=d.get):
                if side not in slots:
                    slots[side] = h.landmarks
                    break
        return slots
    for h in hands:
        side = "right" if h.handedness == "Left" else "left"
        if side in slots:
            side = "left" if side == "right" else "right"
        slots[side] = h.landmarks
    return slots


def holistic_frame(fl: FrameLandmarks) -> np.ndarray:
    """(543, 3) x/y/z in MediaPipe Holistic numbering, NaN where nothing was detected. Only the hands keep z (their
    depth relative to the wrist, which body-v3 reads for palm orientation and finger bends); face and pose z are
    NaN. Everything else reads x/y only, so (T, 543, 2) arrays work wherever these do."""
    out = np.full((N_HOLISTIC, 3), np.nan, np.float32)
    face = getattr(fl, "face", None)
    if face is not None and len(face) >= 468:
        out[FACE0:FACE0 + 468, :2] = face[:468, :2]
    if fl.pose is not None:
        out[POSE0:POSE0 + 33, :2] = fl.pose[:33, :2]
    for side, lm in _slot_hands(fl).items():
        start = LEFT_HAND0 if side == "left" else RIGHT_HAND0
        lm = np.asarray(lm, np.float32)
        out[start:start + 21, :lm.shape[1]] = lm[:, :3]
    return out


def _detected(frames: np.ndarray, idxs: np.ndarray) -> np.ndarray:
    return ~np.isnan(frames[:, idxs]).all(axis=(1, 2))


def to_window(frames: np.ndarray) -> tuple[np.ndarray, np.ndarray, bool]:
    """(T, 543, 2 or 3) Holistic frames -> model window xy (64, 66, 2), mask (64,), and whether the clip was
    mirrored (right-dominant). Keeps only frames where the dominant hand is visible and averages clips longer
    than 64 such frames down in equal chunks, as in training."""
    frames = frames[..., :2]
    left, right = _detected(frames, LEFT_HAND), _detected(frames, RIGHT_HAND)
    left_dominant = left.sum() >= right.sum()
    clip = frames[left if left_dominant else right][:, COLS_LEFT if left_dominant else COLS_RIGHT]
    if not left_dominant:
        clip = clip.copy()
        clip[:, HAND_START:, 0] = 1.0 - clip[:, HAND_START:, 0]
    if len(clip) > INPUT_SIZE:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # a landmark missing in a whole chunk stays NaN
            clip = np.stack([np.nanmean(chunk, axis=0) for chunk in np.array_split(clip, INPUT_SIZE)])
    xy = np.zeros((INPUT_SIZE, N_COLS, 2), np.float32)
    xy[: len(clip)] = np.nan_to_num(clip, nan=0.0)
    return xy, (np.arange(INPUT_SIZE) < len(clip)).astype(np.float32), not left_dominant


# ---------------------------------------------------------------- body-relative input (models trained by this app)
# A model trained with scripts/train_sign_model.py (--arch body) sees more than the published one: both hands,
# the upper body, and the face points that carry expression (eyebrows, eyes, mouth). Everything is measured from
# the shoulders in shoulder widths, so where a hand is relative to the head and chest counts, and each hand's shape
# is also given relative to its own wrist. Training and the live app both build windows with body_window().
BODY_INPUT = "body-v1"
BODY2_INPUT = "body-v2"  # body-v1 plus hand-to-face distances, facial expression and movement (see body_window)
BODY3_INPUT = "body-v3"  # body-v2 plus hand depth (palm orientation, finger bends), hands touching, camera shape
BODY_VERSIONS = {BODY_INPUT: 1, BODY2_INPUT: 2, BODY3_INPUT: 3}
_BROW_R = [46, 53, 52, 65, 55, 70, 63, 105, 66, 107]  # MediaPipe face mesh, signer's right; the next list mirrors it
_BROW_L = [276, 283, 282, 295, 285, 300, 293, 334, 296, 336]
_EYE_R = [33, 7, 163, 144, 145, 153, 154, 155, 133, 246, 161, 160, 159, 158, 157, 173]
_EYE_L = [263, 249, 390, 373, 374, 380, 381, 382, 362, 466, 388, 387, 386, 385, 384, 398]
_FACE_MID = [1, 4, 10, 152]  # nose tip, nose, forehead, chin
_CHEEKS = [234, 454]
_POSE_MID = [0]
_POSE_PAIRS = [(2, 5), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16)]  # eyes, ears, mouth, shoulders, elbows, wrists
BODY_POINTS = np.concatenate([
    LIPS, _BROW_R, _BROW_L, _EYE_R, _EYE_L, _FACE_MID, _CHEEKS,
    POSE0 + np.array(_POSE_MID + [a for a, _ in _POSE_PAIRS] + [b for _, b in _POSE_PAIRS]),
    LEFT_HAND, RIGHT_HAND,
]).astype(int)
N_BODY = BODY_POINTS.size  # 153
BODY_FEATURES = N_BODY * 2 + 42 * 2 + 3  # positions, both hand shapes, which parts were seen
# body-v2 adds, per frame: where 5 points of each hand (wrist, thumb, index, middle and little fingertips) are
# relative to 8 face landmarks (nose, forehead, chin, mouth, both eyes, both ears); 6 facial-expression measures
# (each eyebrow's height over its eye, mouth open, mouth width, each eye's opening); and how far both hands and
# arms moved since the previous frame.
_HAND_KEYS = [0, 4, 8, 12, 20]
_N_ANCHORS = 8
_N_EXPR = 6
_ARM_POINTS = [13, 14, 15, 16]  # pose elbows and wrists
BODY2_FEATURES = BODY_FEATURES + 2 * len(_HAND_KEYS) * _N_ANCHORS * 2 + _N_EXPR + (42 + len(_ARM_POINTS)) * 2
# body-v3 adds, per hand, what x/y alone cannot tell apart (from MediaPipe's hand z, see _hand3d_features): which way
# the palm faces and the fingers point, how much each finger joint bends, how spread the fingers are and how close the
# thumb is to each fingertip; then where the dominant hand is relative to the other one (touching, tapping); and
# whether depth was there. It also undoes the camera's shape (_aspect) and fills short hand-tracking dropouts
# (_fill_gaps) before measuring anything.
_N_HAND3D = 15 + 4 + 3 + 3 + 4
_N_TWO_HANDS = 5
BODY3_FEATURES = BODY2_FEATURES + 2 * _N_HAND3D + _N_TWO_HANDS + 2
FEATURE_SIZES = {1: BODY_FEATURES, 2: BODY2_FEATURES, 3: BODY3_FEATURES}
MAX_GAP = 3  # frames a hand may be lost for (fast movement, motion blur) and still be filled in between
# what a training clip keeps per frame (scripts/extract_sign_clips.py and learning from corrections): every point
# either model reads
STORED_POINTS = np.unique(np.concatenate((COLS_LEFT, COLS_RIGHT, BODY_POINTS)))


def _mirror_perm() -> np.ndarray:
    """Index permutation of BODY_POINTS that swaps every left/right pair (lips are kept in place)."""
    pos = {int(p): i for i, p in enumerate(BODY_POINTS)}
    perm = np.arange(N_BODY)
    pairs = list(zip(_BROW_R, _BROW_L)) + list(zip(_EYE_R, _EYE_L)) + [tuple(_CHEEKS)]
    pairs += [(POSE0 + a, POSE0 + b) for a, b in _POSE_PAIRS] + list(zip(LEFT_HAND, RIGHT_HAND))
    for a, b in pairs:
        perm[pos[int(a)]], perm[pos[int(b)]] = pos[int(b)], pos[int(a)]
    return perm


_MIRROR = _mirror_perm()
_B_LEFT_HAND = np.isin(BODY_POINTS, LEFT_HAND).nonzero()[0]
_B_RIGHT_HAND = np.isin(BODY_POINTS, RIGHT_HAND).nonzero()[0]
_B_FACE = (BODY_POINTS < POSE0 - 21).nonzero()[0]


def _body_reference(frames: np.ndarray) -> tuple[np.ndarray, float]:
    """Shoulder midpoint and shoulder width over the clip (median: the torso barely moves while signing)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        ls, rs = np.nanmedian(frames[:, POSE0 + 11], axis=0), np.nanmedian(frames[:, POSE0 + 12], axis=0)
        width = float(np.linalg.norm(ls - rs))
        if np.isfinite(width) and width > 1e-3:
            return (ls + rs) / 2, width
        # no shoulders: estimate them from the face (shoulders are about two face widths wide, a face height below)
        a, b = np.nanmedian(frames[:, _CHEEKS[0]], axis=0), np.nanmedian(frames[:, _CHEEKS[1]], axis=0)
        face = float(np.linalg.norm(a - b))
        if np.isfinite(face) and face > 1e-3:
            return (a + b) / 2 + np.array([0.0, 1.2 * face], np.float32), 2.0 * face
        pts = frames.reshape(-1, 2)
        center = np.nanmean(pts, axis=0)
        spread = float(np.nanstd(pts)) if np.isfinite(pts).any() else 1.0
        return np.nan_to_num(center, nan=0.5), (spread * 2 if spread > 1e-3 else 1.0)


def _hand_shape(hand: np.ndarray) -> np.ndarray:
    """(n, 21, 2) -> the same relative to the wrist, in units of wrist-to-middle-knuckle length."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        size = np.linalg.norm(hand[:, 9] - hand[:, 0], axis=-1)[:, None, None]
        return (hand - hand[:, :1]) / np.where(size > 1e-6, size, np.nan)


_BPOS = {int(p): i for i, p in enumerate(BODY_POINTS)}


def _b(*points: int) -> list[int]:
    return [_BPOS[int(p)] for p in points]


# face anchors as BODY_POINTS indices (after mirroring, "right" is always the dominant side's)
_A_NOSE, _A_FOREHEAD, _A_CHIN = _b(1), _b(10), _b(152)
_A_MOUTH = _b(13, 14)
_A_EYE_R, _A_EYE_L = _b(*_EYE_R), _b(*_EYE_L)
_A_EAR_R, _A_EAR_L = _b(POSE0 + 7), _b(POSE0 + 8)
_ANCHORS = [_A_NOSE, _A_FOREHEAD, _A_CHIN, _A_MOUTH, _A_EYE_R, _A_EYE_L, _A_EAR_R, _A_EAR_L]
_E_BROW_R, _E_BROW_L = _b(*_BROW_R), _b(*_BROW_L)
_E_LIP_TOP, _E_LIP_BOTTOM, _E_MOUTH_R, _E_MOUTH_L = _b(13), _b(14), _b(61), _b(291)
_E_LID_R = (_b(159), _b(145))
_E_LID_L = (_b(386), _b(374))
_B_ARMS = _b(*(POSE0 + np.array(_ARM_POINTS)))


def _mean(pts: np.ndarray, idx: list[int]) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(pts[:, idx], axis=1)


def _face_features(pts: np.ndarray, dom: np.ndarray, other: np.ndarray) -> np.ndarray:
    """body-v2's extra per-frame features: hand-to-face offsets, facial expression, movement. ``pts`` is
    (n, N_BODY, 2) in shoulder widths, already mirrored so the dominant hand is the left-hand slot."""
    n = len(pts)
    anchors = np.stack([_mean(pts, a) for a in _ANCHORS], axis=1)  # (n, 8, 2)
    rel = [(hand[:, _HAND_KEYS][:, :, None] - anchors[:, None]).reshape(n, -1) for hand in (dom, other)]
    face_h = np.linalg.norm(_mean(pts, _A_FOREHEAD) - _mean(pts, _A_CHIN), axis=1)
    face_h = np.where(face_h > 1e-3, face_h, np.nan)[:, None]

    def dist(a, b):
        return np.linalg.norm(_mean(pts, a) - _mean(pts, b), axis=1, keepdims=True) / face_h

    expr = np.concatenate([
        (_mean(pts, _A_EYE_R)[:, 1:] - _mean(pts, _E_BROW_R)[:, 1:]) / face_h,  # eyebrow raised: larger
        (_mean(pts, _A_EYE_L)[:, 1:] - _mean(pts, _E_BROW_L)[:, 1:]) / face_h,
        dist(_E_LIP_TOP, _E_LIP_BOTTOM), dist(_E_MOUTH_R, _E_MOUTH_L),
        dist(*_E_LID_R), dist(*_E_LID_L)], axis=1)
    moving = np.concatenate([dom, other, pts[:, _B_ARMS]], axis=1)
    vel = np.zeros_like(moving)
    vel[1:] = moving[1:] - moving[:-1]
    return np.concatenate([*rel, 5.0 * expr, 3.0 * vel.reshape(n, -1)], axis=1)


# ---------------------------------------------------------------- body-v3: camera shape, dropouts, hand depth
# MediaPipe gives x as a fraction of the frame's width and y of its height, so the same signer looks twice as tall in
# a portrait phone video as on a landscape webcam, and the training sets mix both. Faces have nearly the same shape,
# so a frame's height/width ratio can be read from the face: on MediaPipe's own output, cheek-to-cheek width over
# forehead-to-chin height (in normalized units) is about 0.8 x height/width for a frontal face, and shoulder width
# over the nose's height above the shoulders about 1.85 x height/width. Only consistency matters, since training and
# the app use the same estimate; it varies about 10% between people, against a factor of 2-3 between cameras.
_FACE_ASPECT, _POSE_ASPECT = 0.80, 1.85


def _aspect(frames: np.ndarray) -> float:
    """Estimated frame height / width of a clip (1.0 when there is neither a face nor shoulders to go by)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        f = frames[:, :, :2]
        w = np.abs(f[:, _CHEEKS[1], 0] - f[:, _CHEEKS[0], 0])
        h = np.abs(f[:, 152, 1] - f[:, 10, 1])
        r = w / np.where(h > 1e-3, h, np.nan) / _FACE_ASPECT
        if np.isfinite(r).sum() < 2:  # no face: the shoulders and the nose
            ls, rs, nose = f[:, POSE0 + 11], f[:, POSE0 + 12], f[:, POSE0]
            h = (ls[:, 1] + rs[:, 1]) / 2 - nose[:, 1]
            r = np.abs(ls[:, 0] - rs[:, 0]) / np.where(h > 1e-3, h, np.nan) / _POSE_ASPECT
        a = float(np.nanmedian(r)) if np.isfinite(r).any() else 1.0
    return float(np.clip(a, 0.4, 2.5))


def _fill_gaps(frames: np.ndarray, max_gap: int = MAX_GAP) -> np.ndarray:
    """Hands lost for at most ``max_gap`` frames between two sightings, filled in by straight-line interpolation (all
    channels). MediaPipe drops a hand during fast movement; without this the hand would vanish mid-sign."""
    frames = frames.copy()
    for idx in (LEFT_HAND, RIGHT_HAND):
        seen = np.flatnonzero(_detected(frames, idx))
        for a, b in zip(seen[:-1], seen[1:]):
            if 1 < b - a <= max_gap + 1:
                t = (np.arange(a + 1, b) - a)[:, None, None] / (b - a)
                frames[a + 1:b, idx] = frames[a, idx] * (1 - t) + frames[b, idx] * t
    return frames


# Where the hands are relative to the face: a grid centred on the nose, in shoulder widths (cells of 0.4: about the
# height of a face), with the dominant hand mirrored to the same side as in body_window. Each hand's time in each cell
# is a sign's "location" (forehead, eyes, mouth, chin, chest, side), one of ASL's parameters. The training script
# builds every sign's average location from its training clips; the recognizer can then favour
# candidates whose usual location matches where this sign was made (see location_rescore).
LOC_COLS, LOC_ROWS, LOC_CELL = 5, 6, 0.4
LOC_X0, LOC_Y0 = -LOC_COLS * LOC_CELL / 2, -1.5 * LOC_CELL  # one and a half cells above the nose, four and a half below
LOC_SIZE = 2 * (LOC_COLS * LOC_ROWS + 1)  # both hands, each with an "out of view" cell


def location_histogram(frames: np.ndarray) -> np.ndarray:
    """(T, 543, 2 or 3) Holistic frames -> (LOC_SIZE,) where each hand spent the sign, relative to the face."""
    f = _fill_gaps(frames[..., :2].astype(np.float32))
    f[..., 1] *= _aspect(f)
    out = np.zeros(LOC_SIZE, np.float32)
    left, right = _detected(f, LEFT_HAND), _detected(f, RIGHT_HAND)
    if not (left | right).any():
        return out
    mirrored = bool(right.sum() > left.sum())
    _, width = _body_reference(f)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        nose = np.nanmedian(f[:, 1], axis=0)
        if not np.isfinite(nose).all():
            nose = np.nanmedian(f[:, POSE0], axis=0)
    if not np.isfinite(nose).all():
        return out
    n = LOC_COLS * LOC_ROWS + 1
    for k, idx in enumerate((RIGHT_HAND, LEFT_HAND) if mirrored else (LEFT_HAND, RIGHT_HAND)):
        seen = _detected(f, idx)
        out[k * n + n - 1] = (~seen).sum()
        if seen.any():
            c = (f[seen][:, idx[[0, 5, 9, 13, 17]]].mean(axis=1) - nose) / width  # palm centre
            if mirrored:
                c[:, 0] = -c[:, 0]
            col = np.clip(((c[:, 0] - LOC_X0) / LOC_CELL).astype(int), 0, LOC_COLS - 1)
            row = np.clip(((c[:, 1] - LOC_Y0) / LOC_CELL).astype(int), 0, LOC_ROWS - 1)
            np.add.at(out, k * n + row * LOC_COLS + col, 1.0)
        out[k * n:(k + 1) * n] /= max(1.0, out[k * n:(k + 1) * n].sum())
    return out


def location_match(hist: np.ndarray, profiles: np.ndarray) -> np.ndarray:
    """How well one sign's location histogram matches each class profile (C, LOC_SIZE): the Bhattacharyya overlap of
    each hand, multiplied, in [0, 1]."""
    n = LOC_SIZE // 2
    root = np.sqrt(np.clip(profiles, 0, None) * hist[None])
    return root[:, :n].sum(axis=1) * root[:, n:].sum(axis=1)


def location_rescore(probs: np.ndarray, hist: np.ndarray, profiles: np.ndarray, weight: float) -> np.ndarray:
    """Class probabilities reweighted by location_match ** weight and renormalized (weight 0: unchanged)."""
    if weight <= 0 or not hist.any():
        return probs
    p = probs * (location_match(hist, profiles) + 0.05) ** weight
    return p / max(float(p.sum()), 1e-9)


# finger chains from the wrist (MediaPipe hand numbering): thumb, index, middle, ring, little
_FINGERS = [[0, 1, 2, 3, 4], [0, 5, 6, 7, 8], [0, 9, 10, 11, 12], [0, 13, 14, 15, 16], [0, 17, 18, 19, 20]]
_PALM = [0, 5, 9, 13, 17]


def _unit(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.where(n > 1e-6, n, np.nan)


def _cos(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.sum(_unit(a) * _unit(b), axis=-1)


def _hand3d_features(hand: np.ndarray) -> np.ndarray:
    """(n, 21, 3) one hand, mirrored like the rest -> (n, _N_HAND3D): the cosine of each finger joint's bend (15),
    of the angle between neighbouring fingers (4), the palm's normal (3) and the direction the hand points (3), unit
    vectors, and the thumb tip's distance to each other fingertip in hand sizes (4). With the depth, a palm facing the
    camera and one facing away, or a bent and a straight finger seen end on, no longer look the same."""
    bones = [hand[:, f[1:]] - hand[:, f[:-1]] for f in _FINGERS]  # each (n, 4, 3)
    bend = np.concatenate([_cos(b[:, :-1], b[:, 1:]) for b in bones], axis=1)  # (n, 15)
    spread = np.stack([_cos(bones[i][:, 1], bones[i + 1][:, 1]) for i in range(4)], axis=1)
    normal = _unit(np.cross(hand[:, 5] - hand[:, 0], hand[:, 17] - hand[:, 0]))
    point = _unit(hand[:, 9] - hand[:, 0])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        size = np.linalg.norm(hand[:, 9] - hand[:, 0], axis=-1, keepdims=True)
        pinch = np.linalg.norm(hand[:, [8, 12, 16, 20]] - hand[:, 4:5], axis=-1) / np.where(size > 1e-6, size, np.nan)
    return np.concatenate([bend, spread, normal, point, pinch], axis=1)


def _two_hand_features(dom: np.ndarray, other: np.ndarray) -> np.ndarray:
    """(n, 5): the dominant wrist and index fingertip relative to the other palm's centre (x/y, shoulder widths), and
    the distance between the palms. Signs like MORE, HELP or SHOE are about where the hands meet."""
    palm = np.mean(other[:, _PALM, :2], axis=1)
    rel = np.concatenate([dom[:, 0, :2] - palm, dom[:, 8, :2] - palm], axis=1)
    gap = np.linalg.norm(np.mean(dom[:, _PALM, :2], axis=1) - palm, axis=1, keepdims=True)
    return np.concatenate([rel, gap], axis=1)


def body_window(frames: np.ndarray, version: int = 1) -> tuple[np.ndarray, np.ndarray, bool]:
    """(T, 543, 2 or 3) Holistic frames -> (64, FEATURE_SIZES[version]) window, mask (64,), and whether it was
    mirrored.

    Keeps frames where either hand is visible. Right-dominant signing is mirrored (and left/right points swapped)
    so the dominant hand is always the same input, as in the published model. Version 3 also reads hand depth when
    the frames have it (a third channel; without it the depth features are 0 and flagged missing)."""
    if version >= 3:
        if frames.shape[-1] < 3:
            frames = np.concatenate([frames, np.full(frames.shape[:-1] + (1,), np.nan, np.float32)], axis=-1)
        frames = _fill_gaps(frames[..., :3].astype(np.float32))
        frames[..., 1] *= _aspect(frames)  # y in frame widths, like x and the hands' z
    else:
        frames = frames[..., :2]
    left, right = _detected(frames, LEFT_HAND), _detected(frames, RIGHT_HAND)
    x = np.zeros((INPUT_SIZE, FEATURE_SIZES[max(1, min(version, 3))]), np.float32)
    keep = left | right
    if not keep.any():
        return x, np.zeros(INPUT_SIZE, np.float32), False
    mirrored = bool(right.sum() > left.sum())
    center, width = _body_reference(frames[..., :2])
    pts3 = frames[keep][:, BODY_POINTS]
    pts = (pts3[..., :2] - center) / width
    if mirrored:
        pts = pts[:, _MIRROR]
        pts[..., 0] = -pts[..., 0]
    dom, other = pts[:, _B_LEFT_HAND], pts[:, _B_RIGHT_HAND]
    seen = np.stack([np.isfinite(dom).all(axis=(1, 2)), np.isfinite(other).all(axis=(1, 2)),
                     np.isfinite(pts[:, _B_FACE]).any(axis=(1, 2))], axis=1).astype(np.float32)
    parts = [pts.reshape(len(pts), -1), _hand_shape(dom).reshape(len(pts), -1),
             _hand_shape(other).reshape(len(pts), -1), seen]
    if version >= 2:
        parts.append(_face_features(pts, dom, other))
    if version >= 3:
        z = pts3[..., 2] / width
        if mirrored:
            z = z[:, _MIRROR]
        hands3 = []
        depth = []
        for slot, xy in ((_B_LEFT_HAND, dom), (_B_RIGHT_HAND, other)):
            zz = z[:, slot]
            has = np.isfinite(zz).all(axis=1) & np.isfinite(xy).all(axis=(1, 2))
            depth.append(has)
            # without depth (clips extracted before body-v3) the angles are those of the hand's outline
            hands3.append(_hand3d_features(np.concatenate([xy, np.nan_to_num(zz, nan=0.0)[..., None]], axis=-1)))
        parts += [*hands3, _two_hand_features(dom, other), np.stack(depth, axis=1).astype(np.float32)]
    feats = np.concatenate(parts, axis=1)
    if len(feats) > INPUT_SIZE:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            feats = np.stack([np.nanmean(c, axis=0) for c in np.array_split(feats, INPUT_SIZE)])
    x[: len(feats)] = np.nan_to_num(np.clip(feats, -10, 10), nan=0.0)
    return x, (np.arange(INPUT_SIZE) < len(feats)).astype(np.float32), mirrored


# ---------------------------------------------------------------- recognizer
class _TFLiteModel:
    def __init__(self, path: Path):
        from ai_edge_litert.interpreter import Interpreter

        self.interp = Interpreter(model_path=str(path), num_threads=2)
        self.interp.allocate_tensors()
        by_rank = {len(d["shape"]): d["index"] for d in self.interp.get_input_details()}
        if set(by_rank) != {2, 4}:
            raise ValueError(f"{path.name} does not look like the asl-realtime model (inputs {self.interp.get_input_details()})")
        self.xy_index, self.mask_index = by_rank[4], by_rank[2]
        self.out_index = self.interp.get_output_details()[0]["index"]
        self.n_classes = int(self.interp.get_output_details()[0]["shape"][-1])
        self._lock = threading.Lock()  # one interpreter, shared by the live sessions

    def __call__(self, xy: np.ndarray, mask: np.ndarray) -> np.ndarray:
        with self._lock:
            self.interp.set_tensor(self.xy_index, xy[None])
            self.interp.set_tensor(self.mask_index, mask[None])
            self.interp.invoke()
            return np.asarray(self.interp.get_tensor(self.out_index))[0].copy()


class _ONNXModel:
    """A fine-tuned model exported to ONNX (same inputs and output as the TFLite file)."""

    def __init__(self, path: Path):
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        self.session = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
        names = {len(i.shape): i.name for i in self.session.get_inputs()}
        if len(names) != 2 or 2 not in names or not ({3, 4} & set(names)):
            raise ValueError(f"{path.name} does not look like a sign transformer (inputs {self.session.get_inputs()})")
        self.mask_name = names[2]
        self.xy_name = names[4] if 4 in names else names[3]
        self.n_classes = int(self.session.get_outputs()[0].shape[-1])

    def __call__(self, xy: np.ndarray, mask: np.ndarray) -> np.ndarray:
        return self.session.run(None, {self.xy_name: xy[None].astype(np.float32), self.mask_name: mask[None].astype(np.float32)})[0][0]


_MODELS: dict[tuple[str, float], _TFLiteModel | _ONNXModel] = {}
_MODELS_LOCK = threading.Lock()


class SignTransformerRecognizer(Recognizer):
    """Pretrained 250-sign transformer (see the module docstring). Video only: one prediction per sign."""

    name = "sign_transformer"
    description = "Pretrained 250-sign ASL transformer over MediaPipe hand, arm and lip landmarks (asl-realtime, MIT)."
    min_hand_frames = 3

    def __init__(self, settings: Settings, vocab: dict, model_factory=None):
        self.settings = settings
        self.vocab = vocab
        self._factory = model_factory
        self._info = self._finetuned_info()
        self.signs = self._signs()
        self._labels = label_map(vocab, self.signs)
        self._location = self._location_profiles()
        self.crops = settings.sign_crops
        # signs added by fine-tuning were chosen for conversation, so they count as core
        other = settings.sign_other_weight if self._info is None else settings.sign_other_weight_trained
        other = min(1.0, max(0.0, other))
        self._prior = np.array([1.0 if s in CORE_SIGNS or s not in SIGNS else other for s in self.signs], np.float32)

    def _finetuned_info(self) -> dict | None:
        d = self.settings.sign_model_dir
        if self._factory is not None or not (d / FINETUNED_FILE).exists():
            return None
        try:
            info = json.loads((d / FINETUNED_INFO).read_text())
            if isinstance(info.get("signs"), list) and all(isinstance(x, str) for x in info["signs"]):
                return info
        except (OSError, ValueError):
            pass
        log.warning("%s has no valid %s; using the published model", FINETUNED_FILE, FINETUNED_INFO)
        return None

    def _location_profiles(self) -> tuple[np.ndarray, float] | None:
        """The trained signs' usual locations and how much they count, when training found that they help."""
        loc = (self._info or {}).get("location") or {}
        try:
            prof, w = np.asarray(loc.get("profiles"), np.float32), float(loc.get("weight") or 0)
        except (TypeError, ValueError):
            return None
        if w <= 0 or prof.shape != (len(self.signs), LOC_SIZE):
            return None
        return prof, w

    @property
    def test_accuracy(self) -> tuple[float, float] | None:
        """(top-1, top-5) on signers the installed model never trained on, from its training report; None if unknown."""
        r = (self._info or {}).get("report") or {}
        t1, t5 = r.get("test_top1"), r.get("test_top5")
        return (float(t1), float(t5)) if isinstance(t1, (int, float)) and isinstance(t5, (int, float)) else None

    @property
    def label_pairs(self) -> list[tuple[str, str]]:
        """(vocabulary label, English) for every sign the model knows."""
        return list(self._labels)

    def sign_name(self, label: str) -> str | None:
        """The model's own name for a vocabulary label (what training clips are labelled with)."""
        return next((s for s, (lab, _) in zip(self.signs, self._labels) if lab == label), None)

    @property
    def body_version(self) -> int:
        """0 for the published model's input, else the body_window() version the model was trained on."""
        return BODY_VERSIONS.get((self._info or {}).get("input"), 0)

    @property
    def body_input(self) -> bool:
        return self.body_version > 0

    def window(self, frames: np.ndarray) -> tuple[np.ndarray, np.ndarray, bool]:
        """The model's input window for (T, 543, 2 or 3) Holistic frames."""
        return body_window(frames, self.body_version) if self.body_input else to_window(frames)

    @property
    def finetuned(self) -> bool:
        return self._info is not None

    @property
    def version(self) -> str:
        return str(self._info.get("version") or "finetuned") if self._info else "asl-realtime-transformer-250"

    @property
    def path(self) -> Path:
        return self.settings.sign_model_dir / (FINETUNED_FILE if self.finetuned else MODEL_FILE)

    def _signs(self) -> tuple[str, ...]:
        if self._info:
            return tuple(self._info["signs"])
        p = self.settings.sign_model_dir / SIGNS_FILE
        try:
            signs = tuple(json.loads(p.read_text())) if p.exists() else SIGNS
        except (OSError, ValueError):
            signs = SIGNS
        return signs if len(signs) == len(SIGNS) else SIGNS

    def model(self):
        if self._factory is not None:
            return self._factory()
        if not self.path.exists():
            return None
        key = (str(self.path), self.path.stat().st_mtime)
        with _MODELS_LOCK:
            if key not in _MODELS:
                _MODELS[key] = _ONNXModel(self.path) if self.finetuned else _TFLiteModel(self.path)
            m = _MODELS[key]
        if m.n_classes != len(self.signs):
            raise ValueError(f"{self.path.name} has {m.n_classes} classes but {len(self.signs)} sign names")
        return m

    def status(self) -> dict:
        if self._factory is None and not self.path.exists():
            return {"available": False, "model_version": None,
                    "reason": "Pretrained sign model not installed. Run: python scripts/download_sign_model.py"}
        try:
            self.model()
        except Exception as e:  # noqa: BLE001 - a broken file or missing runtime must not take the app down
            return {"available": False, "model_version": None, "reason": f"Pretrained sign model could not be loaded: {e}"}
        return {"available": True, "reason": "ok", "model_version": self.version,
                "supported_signs": [lab for lab, _ in self._labels], "calibrated": False}

    def supports(self, kind: str) -> bool:
        return kind == "video" and self.status()["available"]

    def frames_for(self, ctx: MediaContext, segment: Segment) -> np.ndarray:
        idx = sorted(i for i in (ctx.track or {}) if segment.start <= i <= segment.end)
        if not idx:
            return np.zeros((0, N_HOLISTIC, 2), np.float32)
        return np.stack([holistic_frame(ctx.track[i]) for i in idx])

    def _probs(self, model, frames: np.ndarray) -> np.ndarray:
        """Class probabilities for one sign. With ``sign_crops``, also scores the sign with a little cut from its start
        and from its end and averages: a live segment often carries a bit of the previous movement or the hand
        dropping afterwards, and averaging over trims makes the reading less sensitive to where the cut fell."""
        window = self.window
        n, cut = len(frames), max(1, round(len(frames) * 0.15))
        spans = [(0, n)] + ([(cut, n), (0, n - cut), (cut, n - cut)] if self.crops and n >= 12 else [])
        return np.mean([model(*window(frames[a:b])[:2]) for a, b in spans], axis=0)

    def recognize(self, ctx, segment, *, mirrored, sampling, attempt_id) -> RecognitionResult:
        from .features import InsufficientLandmarks
        from .recognizer import RecognizerUnavailable

        model = self.model()
        if model is None:
            raise RecognizerUnavailable(self.status()["reason"])
        frames = self.frames_for(ctx, segment)
        hand_frames = int((_detected(frames, LEFT_HAND) | _detected(frames, RIGHT_HAND)).sum()) if len(frames) else 0
        if hand_frames < self.min_hand_frames:
            raise InsufficientLandmarks(f"only {hand_frames} frames with a hand")
        t0 = time.perf_counter()
        probs = self._probs(model, frames) * self._prior
        probs = probs / max(float(probs.sum()), 1e-9)
        if self._location is not None:  # favour signs usually made where these hands were, relative to the face
            probs = location_rescore(probs, location_histogram(frames), *self._location)
        ms = (time.perf_counter() - t0) * 1000
        # several dataset signs can map to one vocabulary label; keep the best of each
        best: dict[str, Candidate] = {}
        for i in np.argsort(probs)[::-1][:12]:
            label, english = self._labels[i]
            if label not in best:
                best[label] = Candidate(label=label, score=float(probs[i]), english=english)
        cands = sorted(best.values(), key=lambda c: -c.score)[:5]
        log.debug("sign_transformer %s in %.1f ms", cands[0].label if cands else None, ms)
        return RecognitionResult(
            attempt_id=attempt_id, method=self.name, candidate_signs=cands, model_version=self.version,
            calibrated=False, novelty=None, segment=[segment.start, segment.end], mirrored=mirrored, sampling=sampling,
        )
