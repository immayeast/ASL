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
    """(543, 2) x/y in MediaPipe Holistic numbering, NaN where nothing was detected."""
    out = np.full((N_HOLISTIC, 2), np.nan, np.float32)
    face = getattr(fl, "face", None)
    if face is not None and len(face) >= 468:
        out[FACE0:FACE0 + 468] = face[:468, :2]
    if fl.pose is not None:
        out[POSE0:POSE0 + 33] = fl.pose[:33, :2]
    for side, lm in _slot_hands(fl).items():
        start = LEFT_HAND0 if side == "left" else RIGHT_HAND0
        out[start:start + 21] = lm[:, :2]
    return out


def _detected(frames: np.ndarray, idxs: np.ndarray) -> np.ndarray:
    return ~np.isnan(frames[:, idxs]).all(axis=(1, 2))


def to_window(frames: np.ndarray) -> tuple[np.ndarray, np.ndarray, bool]:
    """(T, 543, 2) Holistic frames -> model window xy (64, 66, 2), mask (64,), and whether the clip was
    mirrored (right-dominant). Keeps only frames where the dominant hand is visible and averages clips longer
    than 64 such frames down in equal chunks, as in training."""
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


_MODELS: dict[tuple[str, float], _TFLiteModel] = {}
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
        self._labels = label_map(vocab, self._signs())

    @property
    def path(self) -> Path:
        return self.settings.sign_model_dir / MODEL_FILE

    def _signs(self) -> tuple[str, ...]:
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
                _MODELS[key] = _TFLiteModel(self.path)
            return _MODELS[key]

    def status(self) -> dict:
        if self._factory is None and not self.path.exists():
            return {"available": False, "model_version": None,
                    "reason": "Pretrained sign model not installed. Run: python scripts/download_sign_model.py"}
        try:
            self.model()
        except Exception as e:  # noqa: BLE001 - a broken file or missing runtime must not take the app down
            return {"available": False, "model_version": None, "reason": f"Pretrained sign model could not be loaded: {e}"}
        return {"available": True, "reason": "ok", "model_version": "asl-realtime-transformer-250",
                "supported_signs": [lab for lab, _ in self._labels], "calibrated": False}

    def supports(self, kind: str) -> bool:
        return kind == "video" and self.status()["available"]

    def frames_for(self, ctx: MediaContext, segment: Segment) -> np.ndarray:
        idx = sorted(i for i in (ctx.track or {}) if segment.start <= i <= segment.end)
        if not idx:
            return np.zeros((0, N_HOLISTIC, 2), np.float32)
        return np.stack([holistic_frame(ctx.track[i]) for i in idx])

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
        xy, mask, _ = to_window(frames)
        t0 = time.perf_counter()
        probs = model(xy, mask)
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
            attempt_id=attempt_id, method=self.name, candidate_signs=cands, model_version="asl-realtime-transformer-250",
            calibrated=False, novelty=None, segment=[segment.start, segment.end], mirrored=mirrored, sampling=sampling,
        )
