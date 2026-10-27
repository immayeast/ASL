"""Start ASL Bridge on the workshop host: python main.py (or uv run main.py). Serves the web app and its API on $PORT.

Hosted mode is on: nothing anyone signs is kept, calls don't remember each other, and training is off.
MediaPipe's hand tracker (Apache-2.0, Google) is in the ZIP; its body and face trackers are fetched on first start.
"""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BACKEND = ROOT / "backend"
sys.path.insert(0, str(BACKEND))
# the host installs pyproject.toml/uv.lock into .venv; start with python3.12 main.py still finds those packages
for site in sorted((ROOT / ".venv" / "lib").glob("python3*/site-packages")):
    sys.path.insert(0, str(site))
sys.path.insert(0, str(ROOT / "scripts"))

os.environ.setdefault("ASL_HOSTED", "true")
os.environ.setdefault("ASL_STATIC_DIR", str(BACKEND / "static"))
os.environ.setdefault("ASL_REFS_DIR", str(BACKEND / "assets" / "sign_refs"))
os.environ.setdefault("ASL_DATA_DIR", str(Path(tempfile.gettempdir()) / "asl-bridge"))
os.environ.setdefault("ASL_LLM_PROVIDER", "workshop")


def fetch_trackers() -> None:
    """The hand tracker ships in the ZIP; the body and face trackers (which sharpen sign reading) are fetched here."""
    from download_models import DEST, MODELS, fetch  # scripts/download_models.py

    DEST.mkdir(parents=True, exist_ok=True)
    for name in ("hand_landmarker.task", "pose_landmarker_lite.task", "face_landmarker.task"):
        target = DEST / name
        if target.exists() and target.stat().st_size > 1_000_000:
            continue
        try:
            fetch(MODELS[name], target)  # 60 s timeout each
            print(f"fetched {name}", flush=True)
        except Exception as e:  # noqa: BLE001 - without body and face points the app still reads signs, less well
            print(f"could not fetch {name}: {e}", flush=True)


def main() -> None:
    # Readiness must not wait on a download: the server starts at once, and the body and face trackers arrive in the
    # background (calls opened before then track hands only).
    import threading

    threading.Thread(target=fetch_trackers, daemon=True).start()
    import uvicorn

    uvicorn.run("app.main:app", host="0.0.0.0", port=int(os.environ.get("PORT", "8080")), proxy_headers=True,
                forwarded_allow_ips="*", workers=1)


if __name__ == "__main__":
    main()
