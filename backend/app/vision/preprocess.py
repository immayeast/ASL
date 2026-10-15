"""Frame statistics, temporal sampling, input quality checks and segment selection."""
from __future__ import annotations

import cv2
import numpy as np

from .types import MediaContext, Segment

# Thresholds are heuristics documented in docs/limitations.md; they flag issues, never invent signs.
DARK_THRESHOLD = 0.18
BRIGHT_THRESHOLD = 0.92
BLUR_THRESHOLD = 60.0  # Laplacian variance on 640px frames
LOW_HAND_VISIBILITY = 0.5


def frame_statistics(frames: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-frame brightness (0..1), sharpness (Laplacian variance) and motion (0..1)."""
    n = len(frames)
    brightness = np.zeros(n)
    sharpness = np.zeros(n)
    motion = np.zeros(n)
    prev = None
    for i, f in enumerate(frames):
        gray = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        brightness[i] = float(gray.mean()) / 255.0
        sharpness[i] = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        small = cv2.resize(gray, (80, 60), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        if prev is not None:
            motion[i] = float(np.abs(small - prev).mean())
        prev = small
    return brightness, sharpness, motion


def uniform_indices(start: int, end: int, count: int) -> list[int]:
    """Up to ``count`` evenly spaced frame indices in [start, end], in temporal order."""
    if end < start:
        return []
    span = end - start + 1
    if span <= count:
        return list(range(start, end + 1))
    return sorted({int(round(x)) for x in np.linspace(start, end, count)})


def hand_presence(ctx: MediaContext, start: int = 0, end: int | None = None) -> tuple[float, int]:
    """Fraction of *processed* frames in range where at least one hand was found."""
    end = ctx.n_frames - 1 if end is None else end
    processed = [fl for i, fl in ctx.track.items() if start <= i <= end]
    if not processed:
        return 0.0, 0
    with_hands = sum(1 for fl in processed if fl.hands)
    return with_hands / len(processed), len(processed)


def wrist_motion(ctx: MediaContext, start: int, end: int) -> float:
    """Mean per-step wrist displacement (normalized image units) over detected frames."""
    pts = []
    for i in sorted(ctx.track):
        if start <= i <= end and ctx.track[i].hands:
            h = max(ctx.track[i].hands, key=lambda h: h.score)
            pts.append(h.landmarks[0, :2])
    if len(pts) < 2:
        return 0.0
    arr = np.asarray(pts)
    return float(np.linalg.norm(np.diff(arr, axis=0), axis=1).mean())


def quality_report(ctx: MediaContext, start: int = 0, end: int | None = None) -> dict:
    end = ctx.n_frames - 1 if end is None else end
    visibility, processed = hand_presence(ctx, start, end)
    issues: list[str] = []
    report: dict = {
        "frames_in_range": end - start + 1,
        "frames_processed": processed,
        "hand_visibility": round(visibility, 4),
    }
    if ctx.brightness is not None:
        b = float(ctx.brightness[start : end + 1].mean())
        report["brightness"] = round(b, 4)
        if b < DARK_THRESHOLD:
            issues.append("too_dark")
        elif b > BRIGHT_THRESHOLD:
            issues.append("overexposed")
    if ctx.sharpness is not None:
        s = float(np.median(ctx.sharpness[start : end + 1]))
        report["sharpness"] = round(s, 2)
        if s < BLUR_THRESHOLD:
            issues.append("blurry")
    if ctx.kind == "video":
        detected = [i for i in ctx.track if start <= i <= end and ctx.track[i].hands]
        span = (max(detected) - min(detected) + 1) / (end - start + 1) if detected else 0.0
        report["motion_coverage"] = round(float(span), 4)
        report["wrist_motion"] = round(wrist_motion(ctx, start, end), 5)
        if ctx.pixel_motion is not None:
            report["pixel_motion"] = round(float(ctx.pixel_motion[start : end + 1].mean()), 5)
            if float(np.percentile(ctx.pixel_motion[start : end + 1], 90)) > 0.12:
                issues.append("fast_motion")
        if detected and report["wrist_motion"] < 0.002:
            issues.append("little_hand_motion")
    else:
        report["motion_coverage"] = 1.0 if visibility > 0 else 0.0
    if processed and visibility == 0:
        issues.append("no_hands_detected")
    elif processed and visibility < LOW_HAND_VISIBILITY:
        issues.append("low_hand_visibility")
    report["issues"] = issues
    return report


def detect_segments(ctx: MediaContext, max_segments: int = 3) -> list[Segment]:
    """Find candidate signing segments: contiguous runs of frames where hands are visible,
    ranked by motion energy. Gaps of a few unprocessed/undetected frames are bridged."""
    if ctx.kind == "image":
        cov, _ = hand_presence(ctx)
        return [Segment(0, 0, 0.0, cov)]
    idx = sorted(ctx.track)
    if not idx:
        return []
    present = [i for i in idx if ctx.track[i].hands]
    if not present:
        return []
    step = max(1, int(np.median(np.diff(idx))) if len(idx) > 1 else 1)
    max_gap = max(3 * step, int(0.25 * ctx.fps))
    runs: list[tuple[int, int]] = []
    s = p = present[0]
    for i in present[1:]:
        if i - p > max_gap:
            runs.append((s, p))
            s = i
        p = i
    runs.append((s, p))
    segments = []
    for a, b in runs:
        if ctx.pixel_motion is not None:
            energy = float(ctx.pixel_motion[a : b + 1].sum())
        else:
            energy = wrist_motion(ctx, a, b) * (b - a + 1)
        cov, _ = hand_presence(ctx, a, b)
        segments.append(Segment(a, b, energy, cov))
    segments.sort(key=lambda sg: sg.motion_energy, reverse=True)
    return segments[:max_segments]


def trim_to_motion(ctx: MediaContext, seg: Segment, keep: float = 0.9) -> Segment:
    """Tighten a segment to the central part containing ``keep`` of its pixel-motion energy."""
    if ctx.pixel_motion is None or seg.end - seg.start < 6:
        return seg
    m = ctx.pixel_motion[seg.start : seg.end + 1]
    if m.sum() <= 0:
        return seg
    c = np.cumsum(m) / m.sum()
    lo = int(np.searchsorted(c, (1 - keep) / 2))
    hi = int(np.searchsorted(c, 1 - (1 - keep) / 2))
    a, b = seg.start + lo, seg.start + max(hi, lo + 5)
    b = min(b, seg.end)
    return Segment(a, b, float(m[lo : hi + 1].sum()), seg.hand_coverage)
