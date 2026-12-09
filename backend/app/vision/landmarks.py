"""MediaPipe hand / pose landmark extraction (runs fully locally).

Uses the MediaPipe Tasks API (the legacy ``mp.solutions`` API is not shipped in
current MediaPipe releases). Model files are downloaded by
``scripts/download_models.py`` into ``backend/assets/mediapipe``.
"""
from __future__ import annotations

import logging
import os
import threading
from pathlib import Path

import cv2
import numpy as np

from .types import FrameLandmarks, HandObservation

log = logging.getLogger(__name__)
os.environ.setdefault("GLOG_minloglevel", "2")  # silence MediaPipe's C++ info/warning logs

HAND_MODEL = "hand_landmarker.task"
POSE_MODEL = "pose_landmarker_lite.task"
GESTURE_MODEL = "gesture_recognizer.task"
FACE_MODEL = "face_landmarker.task"

_lock = threading.Lock()  # MediaPipe graphs are created per call; serialize to bound CPU use


class LandmarkModelMissing(RuntimeError):
    pass


def model_path(model_dir: Path, name: str) -> Path:
    p = model_dir / name
    if not p.exists():
        raise LandmarkModelMissing(
            f"MediaPipe model '{name}' not found in {model_dir}. Run: python scripts/download_models.py"
        )
    return p


def _mp_image(frame_bgr: np.ndarray):
    import mediapipe as mp

    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    return mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))


class MediaPipeDetector:
    """Detects hands (and optionally pose) on specific frames of an in-memory clip."""

    def __init__(self, frames: list[np.ndarray], fps: float, model_dir: Path, use_pose: bool = True):
        self.frames = frames
        self.fps = fps
        self.model_dir = model_dir
        self.use_pose = use_pose and (model_dir / POSE_MODEL).exists()

    def detect(self, frame_indices: list[int], min_confidence: float) -> dict[int, FrameLandmarks]:
        from mediapipe.tasks.python import BaseOptions, vision

        hand_opts = vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_path(self.model_dir, HAND_MODEL))),
            running_mode=vision.RunningMode.IMAGE,
            num_hands=2,
            min_hand_detection_confidence=min_confidence,
            min_hand_presence_confidence=min_confidence,
            min_tracking_confidence=min_confidence,
        )
        out: dict[int, FrameLandmarks] = {}
        with _lock:
            hands = vision.HandLandmarker.create_from_options(hand_opts)
            pose = None
            if self.use_pose:
                pose = vision.PoseLandmarker.create_from_options(
                    vision.PoseLandmarkerOptions(
                        base_options=BaseOptions(model_asset_path=str(self.model_dir / POSE_MODEL)),
                        running_mode=vision.RunningMode.IMAGE,
                        num_poses=1,
                    )
                )
            try:
                for idx in frame_indices:
                    if idx < 0 or idx >= len(self.frames):
                        continue
                    img = _mp_image(self.frames[idx])
                    res = hands.detect(img)
                    obs = []
                    for lm, hd in zip(res.hand_landmarks, res.handedness):
                        arr = np.array([[p.x, p.y, p.z] for p in lm], dtype=np.float32)
                        obs.append(HandObservation(arr, hd[0].category_name, float(hd[0].score)))
                    pose_arr = None
                    if pose is not None:
                        pr = pose.detect(img)
                        if pr.pose_landmarks:
                            pose_arr = np.array([[p.x, p.y, p.z] for p in pr.pose_landmarks[0]], dtype=np.float32)
                    out[idx] = FrameLandmarks(idx, idx * 1000.0 / self.fps, obs, pose_arr, min_confidence)
            finally:
                hands.close()
                if pose is not None:
                    pose.close()
        return out


def recognize_gestures(frames: list[np.ndarray], indices: list[int], model_dir: Path) -> list[list[tuple[str, float]]]:
    """Run MediaPipe's pretrained Gesture Recognizer. Returns per-frame [(category, score), ...]
    for the most confident hand (empty list when no hand)."""
    from mediapipe.tasks.python import BaseOptions, vision

    opts = vision.GestureRecognizerOptions(
        base_options=BaseOptions(model_asset_path=str(model_path(model_dir, GESTURE_MODEL))),
        running_mode=vision.RunningMode.IMAGE,
        num_hands=2,
    )
    results: list[list[tuple[str, float]]] = []
    with _lock:
        rec = vision.GestureRecognizer.create_from_options(opts)
        try:
            for idx in indices:
                res = rec.recognize(_mp_image(frames[idx]))
                if not res.gestures:
                    results.append([])
                    continue
                best = max(res.gestures, key=lambda g: g[0].score if g else 0)
                results.append([(c.category_name, float(c.score)) for c in best])
        finally:
            rec.close()
    return results
