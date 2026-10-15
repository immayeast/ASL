"""Train the landmark classifier and write it to ASL_DATA_DIR/models/sign_classifier.joblib.

  python scripts/train_recognizer.py --from-db                 # samples recorded on the Teach page
  python scripts/train_recognizer.py --npz data/features/aslc-train.npz
  python scripts/train_recognizer.py --from-db --npz extra.npz  # combine

The held-out report uses a signer-independent split whenever two or more signers are present.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "backend"))

from app.config import Settings  # noqa: E402
from app.db.database import Database  # noqa: E402
from app.harness.memory import SampleStore  # noqa: E402
from app.vision import features as F  # noqa: E402
from app.vision.recognizer import MODEL_FILE  # noqa: E402
from app.vision.training import Sample, train_bundle  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--from-db", action="store_true")
    ap.add_argument("--npz", type=Path, action="append", default=[])
    args = ap.parse_args(argv)
    settings = Settings()
    samples: list[Sample] = []
    sources = []
    if args.from_db:
        rows = SampleStore(Database(settings.db_path)).all(F.FEATURE_VERSION)
        samples += [Sample(r["label"], r["kind"], r["vector"], r["signer"]) for r in rows]
        sources.append(f"teach_page({len(rows)})")
    for p in args.npz:
        d = np.load(p, allow_pickle=True)
        if str(d["feature_version"]) != F.FEATURE_VERSION:
            print(f"{p}: feature version {d['feature_version']} != {F.FEATURE_VERSION}; re-run prepare_dataset.py", file=sys.stderr)
            return 1
        for v, lbl, sg, kd in zip(d["X"], d["y"], d["signer"], d["kind"]):
            samples.append(Sample(str(lbl), str(kd), np.asarray(v, dtype=np.float32), str(sg)))
        sources.append(f"{p.name}({len(d['y'])})")
    if not samples:
        ap.error("no samples: pass --from-db and/or --npz")
    bundle = train_bundle(samples, data_source=", ".join(sources))
    settings.model_dir.mkdir(parents=True, exist_ok=True)
    out = settings.model_dir / MODEL_FILE
    joblib.dump(bundle, out)
    print(json.dumps({"model_version": bundle["version"], "report": bundle["report"]}, indent=1, default=str))
    print(f"Saved {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
