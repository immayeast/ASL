"""Extract landmark features from labelled videos into an .npz for training/evaluation.

Raw video is read locally and never copied; only normalized landmark feature vectors are written.

Generic CSV (columns: path,label,signer; paths relative to the CSV):
  python scripts/prepare_dataset.py --csv my_clips.csv --out data/features/mine.npz

ASL Citizen (download it yourself from Microsoft Research and accept its license):
  python scripts/prepare_dataset.py --asl-citizen /path/to/ASL_Citizen --split train --out data/features/aslc-train.npz
  python scripts/prepare_dataset.py --asl-citizen /path/to/ASL_Citizen --split test  --out data/features/aslc-test.npz
ASL Citizen's splits are signer-independent: keep train and test files separate to avoid leakage.
Glosses are matched to the vocabulary by normalized name (THANK_YOU == THANKYOU == "THANK YOU");
use --list-glosses to print the dataset's glosses and add aliases to backend/app/vision/vocabulary.json.
"""
from __future__ import annotations

import argparse
import csv
import re
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "backend"))

from app.config import Settings  # noqa: E402
from app.services.media_service import build_context  # noqa: E402
from app.vision import features as F  # noqa: E402
from app.vision import preprocess as P  # noqa: E402
from app.vision.media import MediaValidationError, validate_upload  # noqa: E402
from app.vision.recognizer import load_vocabulary  # noqa: E402


def norm(g: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", g.upper())


def vocab_index(vocab: dict) -> dict[str, str]:
    idx = {}
    for s in vocab["signs"]:
        for name in [s["label"], *s.get("aliases", [])]:
            idx[norm(name)] = s["label"]
    return idx


def mime_for(p: Path) -> str:
    return {".mp4": "video/mp4", ".m4v": "video/mp4", ".mov": "video/quicktime", ".webm": "video/webm",
            ".mkv": "video/x-matroska", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png"}.get(p.suffix.lower(), "video/mp4")


def extract(path: Path, settings: Settings):
    info = validate_upload(path, mime_for(path), 10**9).as_dict()
    ctx = build_context(path, info, settings)
    if ctx.kind == "image":
        ctx.merge(ctx.detector.detect([0], 0.5))
        return F.static_features(ctx)
    ctx.merge(ctx.detector.detect(P.uniform_indices(0, ctx.n_frames - 1, settings.dense_sample_frames), 0.5))
    segs = P.detect_segments(ctx)
    if not segs:
        raise F.InsufficientLandmarks("no hands detected")
    return F.sequence_features(ctx, P.trim_to_motion(ctx, segs[0]))


def rows_from_csv(csv_path: Path):
    with csv_path.open() as fh:
        for r in csv.DictReader(fh):
            yield (csv_path.parent / r["path"]).resolve(), r["label"], r.get("signer") or "unknown"


def rows_from_asl_citizen(root: Path, split: str):
    split_csv = root / "splits" / f"{split}.csv"
    if not split_csv.exists():
        raise SystemExit(f"{split_csv} not found; expected the ASL Citizen layout with splits/{{train,val,test}}.csv")
    with split_csv.open() as fh:
        for r in csv.DictReader(fh):
            yield root / "videos" / r["Video file"], r["Gloss"], r["Participant ID"]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--csv", type=Path)
    src.add_argument("--asl-citizen", type=Path)
    ap.add_argument("--split", default="train")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--list-glosses", action="store_true")
    ap.add_argument("--limit-per-label", type=int, default=0)
    args = ap.parse_args(argv)

    settings = Settings()
    vocab = load_vocabulary(str(settings.vocabulary_path))
    vidx = vocab_index(vocab)
    rows = rows_from_csv(args.csv) if args.csv else rows_from_asl_citizen(args.asl_citizen, args.split)
    if args.list_glosses:
        gl = sorted({g for _, g, _ in rows})
        print("\n".join(gl))
        return 0
    if not args.out:
        ap.error("--out is required")
    X, y, signers, kinds = [], [], [], []
    per_label: dict[str, int] = {}
    skipped = 0
    for path, gloss, signer in rows:
        # ASL Citizen numbers sign variants (e.g. HELLO2); fall back to the base gloss.
        label = (vidx.get(norm(gloss)) or vidx.get(norm(gloss).rstrip("0123456789"))) if args.asl_citizen else gloss
        if label is None or label not in vocab["by_label"]:
            continue
        if args.limit_per_label and per_label.get(label, 0) >= args.limit_per_label:
            continue
        try:
            f = extract(path, settings)
        except (MediaValidationError, F.InsufficientLandmarks, FileNotFoundError) as e:
            skipped += 1
            print(f"skip {path.name}: {e}", file=sys.stderr)
            continue
        X.append(f.vector)
        y.append(label)
        signers.append(str(signer))
        kinds.append(f.kind)
        per_label[label] = per_label.get(label, 0) + 1
        print(f"{label:12s} {path.name}")
    if not X:
        print("No samples extracted.", file=sys.stderr)
        return 1
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, X=np.array(X, dtype=object), y=np.array(y), signer=np.array(signers), kind=np.array(kinds),
                        feature_version=F.FEATURE_VERSION)
    print(f"Wrote {len(X)} samples ({skipped} skipped) to {args.out}: {per_label}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
