"""Convert Google's "ASL Signs" landmark dataset into training features (no video decoding needed).

Dataset: Kaggle competition "asl-signs" (Google - Isolated Sign Language Recognition,
~94k clips of 250 isolated signs by 21 Deaf signers, already extracted with MediaPipe).
Download it yourself after accepting the competition rules on kaggle.com:

  pip install kaggle pyarrow pandas            # see backend/requirements-train.txt
  kaggle competitions download -c asl-signs -p ~/datasets/asl-signs
  unzip -q ~/datasets/asl-signs/asl-signs.zip -d ~/datasets/asl-signs

Then:

  python scripts/import_asl_signs.py --root ~/datasets/asl-signs --out data/features/asl-signs.npz
  python scripts/train_recognizer.py --npz data/features/asl-signs.npz

Only signs listed in backend/app/vision/vocabulary.json are imported (matched by label or alias,
ignoring case and punctuation: "thankyou" == THANK_YOU). Use --list-signs to see the dataset's signs.

Each clip goes through the same feature code the app uses at inference time: frames are
subsampled like the app's dense pass, the signing segment is found with detect_segments,
and sequence_features builds the vector. Left-handed signing is handled at inference time by
the agent's mirrored retry; --mirror also adds a mirrored copy of every clip, which can hurt the
linear classifier (a sign and its mirror image then share a label), so it is off by default.
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "backend"))

from app.config import Settings  # noqa: E402
from app.vision import features as F  # noqa: E402
from app.vision import preprocess as P  # noqa: E402
from app.vision.recognizer import load_vocabulary  # noqa: E402
from app.vision.types import FrameLandmarks, HandObservation, MediaContext  # noqa: E402

sys.path.insert(0, str(REPO / "scripts"))
from prepare_dataset import norm, vocab_index  # noqa: E402

FPS = 30.0
# Holistic names hands from the signer's point of view; MediaPipe's HandLandmarker on an
# unmirrored frame reports the opposite label. Labels only tell the two hands apart in the
# features (the dominant hand is chosen by visibility and motion), but keep the app's convention.
HAND_LABEL = {"left_hand": "Right", "right_hand": "Left"}


def load_clip(path: Path) -> dict[int, FrameLandmarks]:
    """Read one landmark parquet file into per-frame landmarks (face rows are ignored)."""
    import pyarrow.parquet as pq

    t = pq.read_table(path, columns=["frame", "type", "landmark_index", "x", "y", "z"]).to_pandas()
    t = t[t["type"] != "face"]
    out: dict[int, FrameLandmarks] = {}
    for pos, (_, g) in enumerate(t.groupby("frame", sort=True)):
        hands, pose = [], None
        for typ, part in g.groupby("type"):
            arr = part.sort_values("landmark_index")[["x", "y", "z"]].to_numpy(dtype=np.float32)
            if np.isnan(arr[:, :2]).any():
                continue
            if typ == "pose" and arr.shape[0] == 33:
                pose = arr
            elif typ in HAND_LABEL and arr.shape[0] == 21:
                hands.append(HandObservation(arr, HAND_LABEL[typ], 1.0))
        out[pos] = FrameLandmarks(pos, pos * 1000.0 / FPS, hands, pose, 0.5)
    return out


def clip_features(path: Path, n_sample: int, mirror: bool) -> list[np.ndarray]:
    frames = load_clip(path)
    if not frames:
        raise F.InsufficientLandmarks("empty clip")
    n = len(frames)
    ctx = MediaContext(kind="video", fps=FPS, n_frames=n, width=0, height=0, detector=None)
    ctx.track = {i: frames[i] for i in P.uniform_indices(0, n - 1, n_sample)}
    segs = P.detect_segments(ctx)
    if not segs:
        raise F.InsufficientLandmarks("no hands detected")
    seg = P.trim_to_motion(ctx, segs[0])
    vecs = [F.sequence_features(ctx, seg, mirrored=False).vector]
    if mirror:
        vecs.append(F.sequence_features(ctx, seg, mirrored=True).vector)
    return vecs


def _work(args):
    path, label, signer, n_sample, mirror = args
    try:
        return label, signer, clip_features(path, n_sample, mirror), None
    except (F.InsufficientLandmarks, OSError, ValueError) as e:
        return label, signer, [], f"{path.name}: {e}"


def read_index(root: Path) -> list[tuple[Path, str, str]]:
    idx = root / "train.csv"
    if not idx.exists():
        raise SystemExit(f"{idx} not found; --root should be the unzipped asl-signs folder (train.csv, train_landmark_files/)")
    with idx.open() as fh:
        return [(root / r["path"], r["sign"], r["participant_id"]) for r in csv.DictReader(fh)]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, required=True, help="unzipped asl-signs folder")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--list-signs", action="store_true", help="print dataset signs and whether the vocabulary covers them")
    ap.add_argument("--limit-per-sign", type=int, default=0, help="cap clips per sign (0 = all, about 300-400 each)")
    ap.add_argument("--mirror", action="store_true", help="also add a left/right mirrored copy of each clip")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = ap.parse_args(argv)

    settings = Settings()
    vocab = load_vocabulary(str(settings.vocabulary_path))
    vidx = vocab_index(vocab)
    rows = read_index(args.root)
    if args.list_signs:
        for s in sorted({r[1] for r in rows}):
            print(f"{s:16s} -> {vidx.get(norm(s), '-')}")
        return 0
    if not args.out:
        ap.error("--out is required")

    jobs, per_label = [], {}
    for path, sign, signer in rows:
        label = vidx.get(norm(sign))
        if label is None:
            continue
        if args.limit_per_sign and per_label.get(label, 0) >= args.limit_per_sign:
            continue
        per_label[label] = per_label.get(label, 0) + 1
        jobs.append((path, label, signer, settings.dense_sample_frames, args.mirror))
    if not jobs:
        print("No dataset signs match the vocabulary; run with --list-signs.", file=sys.stderr)
        return 1
    print(f"Extracting {len(jobs)} clips for {len(per_label)} signs with {args.workers} workers ...", flush=True)

    X, y, signers, skipped = [], [], [], 0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i, (label, signer, vecs, err) in enumerate(pool.map(_work, jobs, chunksize=32), 1):
            if err:
                skipped += 1
            for v in vecs:
                X.append(v)
                y.append(label)
                signers.append(f"aslsigns-{signer}")
            if i % 2000 == 0:
                print(f"  {i}/{len(jobs)} clips", flush=True)
    if not X:
        print("No samples extracted.", file=sys.stderr)
        return 1
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, X=np.array(X, dtype=object), y=np.array(y), signer=np.array(signers),
                        kind=np.array(["sequence"] * len(X)), feature_version=F.FEATURE_VERSION)
    print(f"Wrote {len(X)} samples from {len(jobs) - skipped} clips ({skipped} skipped, no usable hands) to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
