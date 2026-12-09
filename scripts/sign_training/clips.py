"""Shared pieces for extracting and training: which signs, how clips are stored, how videos are read."""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np

BACKEND = Path(__file__).resolve().parents[2] / "backend"
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

from app.vision import sign_model as M  # noqa: E402

# Everyday conversation signs the published model does not know. Matched against the dataset's gloss names
# (case, spaces, punctuation and numbered variants like HELLO2 ignored); the extract step reports which exist.
EXTRA_SIGNS = """
want need you me your name nice meet help sorry friend good great ok welcome excuse what how when which
know understand learn sign again slow deaf hearing hard_of_hearing interpreter work school teacher student class
doctor hospital family sister son daughter wife husband baby people love feel tired sick hurt pain cold warm
eat lunch dinner breakfast coffee tea juice beer restaurant bathroom house apartment money buy pay cost
come leave start stop more done play walk drive write watch movie music phone text email computer internet
busy free ready right wrong true maybe always never sometimes often little big new young age live from city
today week month year day hour minute next last early late soon tonight weekend birthday party holiday
question answer problem fine better worse same different important easy difficult funny scared excited worry
proud interesting favorite think believe remember forget tell ask show bring send meet visit travel bus train
""".split()

# dataset gloss (normalized) -> sign name, where the dataset uses another word for one of the 250
ALIASES = {"thank": "thankyou", "mine": "minemy", "my": "minemy", "we": "weus", "us": "weus", "he": "hesheit",
           "she": "hesheit", "it": "hesheit", "window": "glasswindow", "television": "TV", "tv": "TV",
           "telephone": "callonphone", "ouch": "owie", "fries": "frenchfries", "icecream": "icecream",
           "haveto": "haveto", "must": "haveto", "toilet": "potty", "mother": "mom", "father": "dad",
           "grandmother": "grandma", "grandfather": "grandpa", "shoes": "shoe", "eyes": "eye", "teeth": "tooth",
           "foot": "feet", "wakeup": "wake", "small": "little", "shop": "store", "cop": "police", "kitten": "kitty",
           "nut": "nuts", "pajama": "pajamas", "lookat": "look", "puppydog": "puppy"}

# the Holistic points either model reads: the published one's lips, hands and arms, plus the body-relative
# model's upper body, eyebrows and eyes
KEEP = M.STORED_POINTS
EXTRACT_FPS = 15.0
EXTRACT_WIDTH = 480  # the browser sends 480-pixel-wide frames; train on what the app will see


def norm(gloss: str) -> str:
    g = re.sub(r"[^a-z0-9]", "", gloss.lower())
    return re.sub(r"(?<=[a-z])\d+$", "", g)  # HELLO2 -> hello


_KNOWN = {norm(s): s for s in M.SIGNS}


def sign_for(gloss: str, targets: set[str]) -> str | None:
    """The sign name a dataset gloss counts as, or None when it is not one we train."""
    g = norm(gloss)
    g = norm(ALIASES.get(g, g))
    s = _KNOWN.get(g, g)
    return s if s in targets else None


def default_targets() -> set[str]:
    return set(M.SIGNS) | {norm(s) for s in EXTRA_SIGNS}


_HAND_KEEP = np.isin(KEEP, np.concatenate((M.LEFT_HAND, M.RIGHT_HAND)))


def compact(holistic: np.ndarray) -> np.ndarray:
    """(T, 543, 3) Holistic frames -> (T, len(KEEP), 3) float16, NaN where not detected. Only the hands keep z (as
    the app does, see sign_model.holistic_frame)."""
    clip = holistic[:, KEEP].astype(np.float16)
    if clip.shape[-1] > 2:
        clip[:, ~_HAND_KEEP, 2:] = np.nan
    return clip


def has_depth(clip: np.ndarray) -> bool:
    """Whether a stored clip has hand z (clips extracted before body-v3 have x/y only)."""
    return clip.ndim == 3 and clip.shape[-1] >= 3


def expand(clip: np.ndarray) -> np.ndarray:
    """A stored clip -> (T, 543, 3) Holistic frames; z is NaN for clips without depth."""
    out = np.full((len(clip), M.N_HOLISTIC, 3), np.nan, np.float32)
    out[:, KEEP, :clip.shape[-1]] = clip[..., :3].astype(np.float32)
    return out


def read_video(path: Path, fps: float = EXTRACT_FPS, width: int = EXTRACT_WIDTH, start: int = 1, end: int = -1):
    """[(t_ms, BGR frame)] sampled at about ``fps`` and resized to ``width`` pixels wide."""
    import cv2

    cap = cv2.VideoCapture(str(path))
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frames, i, next_t = [], 0, 0.0
    while True:
        if not cap.grab():  # grab without converting frames that are skipped anyway
            break
        i += 1
        if i < start:
            continue
        if end != -1 and i > end:
            break
        t = (i - start) * 1000.0 / src_fps
        if t + 1e-6 >= next_t:
            ok, img = cap.retrieve()
            if not ok:
                break
            if img.shape[1] > width:
                img = cv2.resize(img, (width, round(img.shape[0] * width / img.shape[1])), interpolation=cv2.INTER_AREA)
            frames.append((t, img))
            next_t += 1000.0 / fps
    cap.release()
    return frames
