"""Make the backend package importable from evaluation scripts."""
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent


def ensure_backend_path() -> None:
    p = str(REPO / "backend")
    if p not in sys.path:
        sys.path.insert(0, p)
    e = str(REPO / "evaluation")
    if e not in sys.path:
        sys.path.insert(0, e)
