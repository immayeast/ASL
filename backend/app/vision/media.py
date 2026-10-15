"""Input acquisition: validate uploaded media (MIME, real format, size, duration) and decode it."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

IMAGE_MIMES = {"image/jpeg", "image/png", "image/webp"}
VIDEO_MIMES = {"video/mp4", "video/webm", "video/quicktime", "video/x-matroska"}

MAX_DECODE_SIDE = 640


class MediaValidationError(ValueError):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass
class MediaInfo:
    kind: str  # image | video
    mime: str
    detected_format: str
    size_bytes: int
    width: int = 0
    height: int = 0
    fps: float = 0.0
    frame_count: int = 0
    duration_s: float = 0.0

    def as_dict(self) -> dict:
        return {
            "kind": self.kind,
            "mime": self.mime,
            "detected_format": self.detected_format,
            "size_bytes": self.size_bytes,
            "width": self.width,
            "height": self.height,
            "fps": round(self.fps, 3),
            "frame_count": self.frame_count,
            "duration_s": round(self.duration_s, 3),
        }


def sniff_format(head: bytes) -> tuple[str, str] | None:
    """Identify a container from magic bytes. Returns (kind, format) or None."""
    if head.startswith(b"\xff\xd8\xff"):
        return "image", "jpeg"
    if head.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image", "png"
    if head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        return "image", "webp"
    if head[:4] == b"\x1a\x45\xdf\xa3":
        # EBML: WebM or Matroska
        return "video", "webm" if b"webm" in head[:64] else "matroska"
    if head[4:8] == b"ftyp":
        brand = head[8:12]
        if brand.startswith(b"qt"):
            return "video", "quicktime"
        return "video", "mp4"
    return None


_FORMAT_MIMES = {
    "jpeg": {"image/jpeg"},
    "png": {"image/png"},
    "webp": {"image/webp"},
    "webm": {"video/webm", "video/x-matroska"},
    "matroska": {"video/webm", "video/x-matroska"},
    "mp4": {"video/mp4", "video/quicktime"},
    "quicktime": {"video/quicktime", "video/mp4"},
}


def validate_upload(path: Path, declared_mime: str, max_bytes: int) -> MediaInfo:
    size = path.stat().st_size
    if size == 0:
        raise MediaValidationError("empty_file", "The uploaded file is empty.")
    if size > max_bytes:
        raise MediaValidationError(
            "file_too_large", f"File is {size / 1e6:.1f} MB; the limit is {max_bytes / 1e6:.0f} MB."
        )
    declared = (declared_mime or "").split(";")[0].strip().lower()
    if declared not in IMAGE_MIMES | VIDEO_MIMES:
        raise MediaValidationError(
            "unsupported_type",
            f"Unsupported file type '{declared or 'unknown'}'. Use JPEG, PNG or WebP images, or MP4, WebM or MOV video.",
        )
    with path.open("rb") as fh:
        head = fh.read(64)
    sniffed = sniff_format(head)
    if sniffed is None:
        raise MediaValidationError("unrecognized_format", "The file contents are not a recognized image or video format.")
    kind, fmt = sniffed
    if declared not in _FORMAT_MIMES[fmt]:
        raise MediaValidationError(
            "type_mismatch", f"The file claims to be '{declared}' but its contents look like {fmt}."
        )
    return MediaInfo(kind=kind, mime=declared, detected_format=fmt, size_bytes=size)


def _resize(frame: np.ndarray) -> np.ndarray:
    h, w = frame.shape[:2]
    scale = MAX_DECODE_SIDE / max(h, w)
    if scale < 1.0:
        frame = cv2.resize(frame, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    return frame


def decode_image(path: Path, info: MediaInfo, max_side: int) -> list[np.ndarray]:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise MediaValidationError("decode_failed", "The image could not be decoded.")
    h, w = img.shape[:2]
    if max(h, w) > max_side:
        raise MediaValidationError("image_too_large", f"Image is {w}x{h}; the maximum side is {max_side}px.")
    img = _resize(img)
    info.height, info.width = img.shape[:2]
    info.frame_count = 1
    return [img]


def decode_video(path: Path, info: MediaInfo, max_seconds: float, min_frames: int) -> list[np.ndarray]:
    """Decode all frames in order. Browser (MediaRecorder) WebM files often lack
    duration/frame-count metadata, so frames are counted by reading."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise MediaValidationError("decode_failed", "The video could not be opened. Try MP4 (H.264) or WebM.")
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 1 or fps > 240 or np.isnan(fps):
        fps = 30.0
    max_frames = int(max_seconds * fps) + 1
    frames: list[np.ndarray] = []
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(_resize(frame))
            if len(frames) > max_frames:
                raise MediaValidationError(
                    "video_too_long", f"Video is longer than {max_seconds:.0f} seconds. Please record one isolated sign."
                )
    finally:
        cap.release()
    if len(frames) < min_frames:
        raise MediaValidationError(
            "video_too_short", f"Only {len(frames)} frames could be decoded; at least {min_frames} are needed."
        )
    info.fps = float(fps)
    info.frame_count = len(frames)
    info.duration_s = len(frames) / fps
    info.height, info.width = frames[0].shape[:2]
    return frames
