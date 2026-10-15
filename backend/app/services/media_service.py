"""Turn a validated upload into a MediaContext for the agent's tools."""
from __future__ import annotations

import shutil
from pathlib import Path

from fastapi import UploadFile

from ..config import Settings
from ..vision import media as M
from ..vision.landmarks import MediaPipeDetector
from ..vision.preprocess import frame_statistics
from ..vision.types import FrameLandmarks, MediaContext

EXT = {"jpeg": ".jpg", "png": ".png", "webp": ".webp", "webm": ".webm", "matroska": ".mkv", "mp4": ".mp4", "quicktime": ".mov"}


async def save_upload(upload: UploadFile, dest_dir: Path, max_bytes: int) -> Path:
    """Stream an upload to disk, enforcing the size limit while reading."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    tmp = dest_dir / "upload.part"
    total = 0
    with tmp.open("wb") as fh:
        while chunk := await upload.read(1 << 20):
            total += len(chunk)
            if total > max_bytes:
                fh.close()
                tmp.unlink(missing_ok=True)
                raise M.MediaValidationError("file_too_large", f"File exceeds the {max_bytes / 1e6:.0f} MB limit.")
            fh.write(chunk)
    return tmp


def validate_saved(tmp: Path, declared_mime: str, settings: Settings) -> tuple[Path, M.MediaInfo]:
    try:
        info = M.validate_upload(tmp, declared_mime, int(settings.max_upload_mb * 1e6))
        final = tmp.with_name("input" + EXT[info.detected_format])
        shutil.move(str(tmp), final)
        # Decode once now so format/duration problems are reported at upload time.
        if info.kind == "image":
            M.decode_image(final, info, settings.max_image_side)
        else:
            M.decode_video(final, info, settings.max_video_seconds, settings.min_video_frames)
        return final, info
    except M.MediaValidationError:
        tmp.unlink(missing_ok=True)
        for p in tmp.parent.glob("input.*"):
            p.unlink(missing_ok=True)
        raise


def build_context(path: Path, info: dict, settings: Settings) -> MediaContext:
    mi = M.MediaInfo(kind=info["kind"], mime=info["mime"], detected_format=info["detected_format"], size_bytes=info["size_bytes"])
    if mi.kind == "image":
        frames = M.decode_image(path, mi, settings.max_image_side)
        fps = 1.0
    else:
        frames = M.decode_video(path, mi, settings.max_video_seconds, settings.min_video_frames)
        fps = mi.fps
    brightness, sharpness, motion = frame_statistics(frames)
    detector = MediaPipeDetector(frames, fps, settings.mediapipe_dir, use_pose=mi.kind == "video")
    return MediaContext(kind=mi.kind, fps=fps, n_frames=len(frames), width=mi.width, height=mi.height, detector=detector,
                        frames=frames, pixel_motion=motion, brightness=brightness, sharpness=sharpness)


class _NoDetector:
    def detect(self, frame_indices, min_confidence) -> dict[int, FrameLandmarks]:
        return {}


def placeholder_context(info: dict | None) -> MediaContext:
    """Context for resuming a clarification after the media was discarded (no further detection possible)."""
    info = info or {}
    return MediaContext(kind=info.get("kind", "video"), fps=info.get("fps") or 1.0, n_frames=max(1, info.get("frame_count") or 1),
                        width=info.get("width", 0), height=info.get("height", 0), detector=_NoDetector())
