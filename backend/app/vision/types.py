"""Core data structures shared by the vision subsystem.

Landmarks are stored in MediaPipe's normalized image coordinates
(x, y in [0, 1] relative to frame width/height, z relative depth).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

import numpy as np


@dataclass
class HandObservation:
    landmarks: np.ndarray  # (21, 3)
    handedness: str  # "Left" | "Right" as reported by MediaPipe (image is not mirrored)
    score: float


@dataclass
class FrameLandmarks:
    frame_index: int
    timestamp_ms: float
    hands: list[HandObservation] = field(default_factory=list)
    pose: np.ndarray | None = None  # (33, 3) or None
    detection_confidence: float = 0.5  # threshold used when this frame was processed
    face: np.ndarray | None = None  # (478, 3) face mesh, only where a recognizer needs lip points


class FrameDetector(Protocol):
    """Anything that can (re-)detect landmarks for specific frames.

    The real implementation runs MediaPipe on decoded frames; the evaluation
    suite supplies a synthetic detector so the same agent tools can be exercised
    without video.
    """

    def detect(self, frame_indices: list[int], min_confidence: float) -> dict[int, FrameLandmarks]: ...


@dataclass
class Segment:
    start: int  # inclusive frame index
    end: int  # inclusive frame index
    motion_energy: float
    hand_coverage: float

    def as_dict(self) -> dict:
        return {
            "start_frame": self.start,
            "end_frame": self.end,
            "motion_energy": round(float(self.motion_energy), 4),
            "hand_coverage": round(float(self.hand_coverage), 4),
        }


@dataclass
class MediaContext:
    """Everything the agent's tools may observe about one submitted input.

    Raw pixels live only in ``frames`` while a run is in progress and are never
    serialized. ``track`` accumulates landmark detections as tools inspect more
    frames.
    """

    kind: str  # "image" | "video"
    fps: float
    n_frames: int
    width: int
    height: int
    detector: FrameDetector
    frames: list[np.ndarray] | None = None  # BGR frames (in-memory only)
    pixel_motion: np.ndarray | None = None  # (n_frames,) mean abs frame difference, 0..1
    brightness: np.ndarray | None = None  # (n_frames,) 0..1
    sharpness: np.ndarray | None = None  # (n_frames,) Laplacian variance
    track: dict[int, FrameLandmarks] = field(default_factory=dict)
    synthetic: bool = False

    @property
    def duration_s(self) -> float:
        return self.n_frames / self.fps if self.fps > 0 else 0.0

    def timestamp_ms(self, idx: int) -> float:
        return idx * 1000.0 / self.fps if self.fps > 0 else 0.0

    def merge(self, detections: dict[int, FrameLandmarks]) -> int:
        """Merge detections into the track. A frame's entry is replaced when the
        new detection found at least as many hands. Returns # of frames that gained hands."""
        gained = 0
        for idx, fl in detections.items():
            prev = self.track.get(idx)
            if prev is None or len(fl.hands) >= len(prev.hands):
                if (prev is None or not prev.hands) and fl.hands:
                    gained += 1
                self.track[idx] = fl
        return gained
