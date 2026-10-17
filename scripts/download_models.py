"""Download the MediaPipe model assets (Apache-2.0, published by Google) into backend/assets/mediapipe."""
from __future__ import annotations

import shutil
import ssl
import sys
import urllib.request
from pathlib import Path

DEST = Path(__file__).resolve().parent.parent / "backend" / "assets" / "mediapipe"
BASE = "https://storage.googleapis.com/mediapipe-models"
MODELS = {
    "hand_landmarker.task": f"{BASE}/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task",
    "pose_landmarker_lite.task": f"{BASE}/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task",
    "gesture_recognizer.task": f"{BASE}/gesture_recognizer/gesture_recognizer/float16/latest/gesture_recognizer.task",
    # lip points for the pretrained sign model (scripts/download_sign_model.py)
    "face_landmarker.task": f"{BASE}/face_landmarker/face_landmarker/float16/latest/face_landmarker.task",
}


def _ssl_context() -> ssl.SSLContext:
    """Python from python.org on macOS ships without root certificates until "Install Certificates.command" is
    run; certifi's bundle (installed with the backend's requirements) works either way."""
    try:
        import certifi

        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return ssl.create_default_context()


def fetch(url: str, target: Path) -> None:
    tmp = target.with_suffix(target.suffix + ".part")
    with urllib.request.urlopen(url, context=_ssl_context(), timeout=60) as r, tmp.open("wb") as fh:
        shutil.copyfileobj(r, fh)
    tmp.replace(target)


def main() -> int:
    DEST.mkdir(parents=True, exist_ok=True)
    for name, url in MODELS.items():
        target = DEST / name
        if target.exists() and target.stat().st_size > 1_000_000:
            print(f"ok      {name} (already present)")
            continue
        print(f"fetch   {name} ...", flush=True)
        try:
            fetch(url, target)
        except Exception as e:  # noqa: BLE001
            print(f"FAILED  {name}: {e}", file=sys.stderr)
            return 1
        print(f"ok      {name} ({target.stat().st_size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
