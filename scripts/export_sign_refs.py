"""Export one reference recording per vocabulary sign, for the agent's ASL replies.

When the conversation agent answers in ASL, the page animates each sign from a reference
landmark recording (hands plus shoulders, elbows and wrists; no video, no face). This script
picks one clean clip per sign from Google's "ASL Signs" landmark dataset (Kaggle competition
"asl-signs", recorded by Deaf signers) and writes it to ``<data_dir>/sign_refs/<LABEL>.json``.
Signs without a reference are shown as a gloss card with the vocabulary's production hint.

Use the same download as scripts/import_asl_signs.py (pyarrow and pandas are needed):

  python scripts/export_sign_refs.py --root ~/datasets/asl-signs

The dataset's license is the competition's rules: keep the exported files local (data/ is
git-ignored) and do not redistribute them.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import re
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "backend"))

from app.config import Settings  # noqa: E402
from app.vision.recognizer import load_vocabulary  # noqa: E402

SRC_FPS = 30.0
POSE_POINTS = [0, 11, 12, 13, 14, 15, 16]  # nose, shoulders, elbows, wrists


def norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def load_clip(path: Path) -> list[dict]:
    """Per-frame 2D landmarks: {"hands": {"left": [[x, y] x 21] | None, "right": ...}, "pose": [[x, y] x 7] | None}.
    Hands are named from the signer's point of view, as in the dataset."""
    import pyarrow.parquet as pq

    t = pq.read_table(path, columns=["frame", "type", "landmark_index", "x", "y"]).to_pandas()
    t = t[t["type"] != "face"]
    frames = []
    for _, g in t.groupby("frame", sort=True):
        f: dict = {"hands": {"left": None, "right": None}, "pose": None}
        for typ, part in g.groupby("type"):
            arr = part.sort_values("landmark_index")[["x", "y"]].to_numpy(dtype=np.float64)
            if typ == "pose" and arr.shape[0] == 33:
                sub = arr[POSE_POINTS]
                f["pose"] = None if np.isnan(sub).any() else np.round(sub, 3).tolist()
            elif typ in ("left_hand", "right_hand") and arr.shape[0] == 21 and not np.isnan(arr).any():
                f["hands"][typ.split("_")[0]] = np.round(arr, 3).tolist()
        frames.append(f)
    return frames


def has_hand(f: dict) -> bool:
    return f["hands"]["left"] is not None or f["hands"]["right"] is not None


def trim(frames: list[dict]) -> list[dict]:
    idx = [i for i, f in enumerate(frames) if has_hand(f)]
    return frames[idx[0]: idx[-1] + 1] if idx else []


def score(frames: list[dict]) -> float:
    """Prefer clips where the hands are tracked throughout, with a typical length (about 0.7-2.5 s)."""
    if not frames:
        return -1.0
    coverage = sum(has_hand(f) for f in frames) / len(frames)
    pose = sum(f["pose"] is not None for f in frames) / len(frames)
    secs = len(frames) / SRC_FPS
    length = 1.0 if 0.7 <= secs <= 2.5 else 0.5
    return coverage * 2 + pose * 0.5 + length


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, required=True, help="unzipped asl-signs folder (train.csv, train_landmark_files/)")
    ap.add_argument("--out", type=Path, help="output folder (default: <data_dir>/sign_refs)")
    ap.add_argument("--candidates", type=int, default=40, help="clips to consider per sign")
    ap.add_argument("--fps", type=float, default=15.0, help="frame rate of the exported animation")
    args = ap.parse_args(argv)

    settings = Settings()
    vocab = load_vocabulary(str(settings.vocabulary_path))
    index = {}
    for s in vocab["signs"]:
        for key in (s["label"], s["english"], *s.get("aliases", [])):
            index.setdefault(norm(key), s["label"])
    out_dir = args.out or settings.sign_refs_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    csv_path = args.root / "train.csv"
    if not csv_path.exists():
        raise SystemExit(f"{csv_path} not found; --root should be the unzipped asl-signs folder")
    clips: dict[str, list[tuple[Path, str]]] = {}
    with csv_path.open() as fh:
        for r in csv.DictReader(fh):
            label = index.get(norm(r["sign"]))
            if label:
                clips.setdefault(label, []).append((args.root / r["path"], r["participant_id"]))

    step = max(1, round(SRC_FPS / args.fps))
    rng = random.Random(0)
    written = 0
    for label in sorted(clips):
        pool = clips[label]
        rng.shuffle(pool)
        best = None
        for path, signer in pool[: args.candidates]:
            try:
                frames = trim(load_clip(path))
            except (OSError, ValueError) as e:
                print(f"  skip {path.name}: {e}", file=sys.stderr)
                continue
            sc = score(frames)
            if best is None or sc > best[0]:
                best = (sc, frames, signer, path)
        if best is None or not best[1]:
            print(f"{label:14s} no usable clip")
            continue
        _, frames, signer, path = best
        ref = {"label": label, "english": vocab["by_label"][label]["english"], "fps": SRC_FPS / step,
               "source": f"Google ASL Signs dataset, participant {signer}", "pose_points": ["nose", "left_shoulder", "right_shoulder",
                                                                                          "left_elbow", "right_elbow", "left_wrist", "right_wrist"],
               "frames": frames[::step]}
        (out_dir / f"{label}.json").write_text(json.dumps(ref, separators=(",", ":")))
        written += 1
        print(f"{label:14s} {len(ref['frames']):3d} frames from {path.name}")
    missing = sorted(set(vocab["by_label"]) - set(clips))
    print(f"Wrote {written} references to {out_dir}.")
    if missing:
        print(f"Not in the dataset (shown as gloss cards): {', '.join(missing)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
