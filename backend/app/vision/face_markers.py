"""Non-manual markers: what the signer's eyebrows do during an utterance.

In ASL, raised eyebrows mark a yes/no question and lowered, drawn-together eyebrows mark a who/what/where/why/how
question, often with no question sign at all. Eyebrow height differs a lot between people and with the camera
angle, so each utterance is compared with this signer's own usual brows: the median of every signing frame seen
so far in the session. Measurements are in face heights (forehead to chin), so distance from the camera does not
matter.
"""
from __future__ import annotations

from collections import deque

import numpy as np

# MediaPipe face mesh indices
_BROW = ([70, 63, 105, 66, 107], [300, 293, 334, 296, 336])
_UPPER_LID = (159, 386)
_INNER_BROW = (107, 336)
_FOREHEAD, _CHIN = 10, 152
_CHEEKS = (234, 454)

MIN_BASELINE = 24  # signing frames needed before the signer's usual brows are known
RAISE, LOWER, DRAW = 0.012, 0.008, 0.010  # minimum changes, in face heights / widths


def brow_measures(face: np.ndarray | None) -> tuple[float, float] | None:
    """(eyebrow height above the upper eyelids, inner-eyebrow gap) for one frame, or None without a face."""
    if face is None or len(face) < 468:
        return None
    f = np.asarray(face, np.float32)[:, :2]
    height = np.linalg.norm(f[_FOREHEAD] - f[_CHIN])
    width = np.linalg.norm(f[_CHEEKS[0]] - f[_CHEEKS[1]])
    if not (height > 1e-4 and width > 1e-4):
        return None
    lift = np.mean([f[lid, 1] - f[brow, 1].mean() for brow, lid in zip(_BROW, _UPPER_LID)]) / height
    gap = np.linalg.norm(f[_INNER_BROW[0]] - f[_INNER_BROW[1]]) / width
    return float(lift), float(gap)


class BrowTracker:
    """Learns the signer's usual eyebrows from their signing and says when an utterance's differ."""

    def __init__(self, history: int = 900):
        self._seen: deque[tuple[float, float]] = deque(maxlen=history)

    def marker(self, frames: list[tuple[float, float]]) -> dict | None:
        """The utterance's eyebrow marker ({"eyebrows": "raised", "question": "yes/no"} or lowered / "wh"), or None
        when they look as usual or there is not enough to compare with. Then adds the frames to the baseline."""
        out = None
        if len(self._seen) >= MIN_BASELINE and len(frames) >= 3:
            base = np.array(self._seen)
            mid = np.median(base, axis=0)
            spread = np.median(np.abs(base - mid), axis=0) * 1.4826  # robust standard deviation
            lift, gap = np.median(np.array(frames), axis=0) - mid
            if lift > max(RAISE, 2.5 * spread[0]):
                out = {"eyebrows": "raised", "question": "yes/no"}
            elif lift < -max(LOWER, 2.5 * spread[0]) or gap < -max(DRAW, 2.5 * spread[1]):
                out = {"eyebrows": "lowered", "question": "wh"}
        self._seen.extend(frames)
        return out
