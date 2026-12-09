"""Install the pretrained 250-sign ASL model into backend/assets/sign_model/.

The model is the 8-bit TFLite export of the asl-realtime temporal transformer
(https://github.com/ceydaakin/asl-realtime, MIT), published on Kaggle as
https://www.kaggle.com/models/ceydaakin2004/asl-realtime-transformer (TFLite variation).
About 1.5 MB. It recognizes 250 isolated signs (74.7% top-1 / 92.3% top-5 on unseen signers).

  pip install kagglehub
  python scripts/download_sign_model.py                    # downloads with kagglehub
  python scripts/download_sign_model.py --file asl_int8.tflite [--signs signs.json]
                                                           # or use a file you downloaded from the model page

The script checks that the file has the expected inputs (xy 1x64x66x2, mask 1x64) and output
(1x250) before installing it, and times one prediction.
"""
from __future__ import annotations

import argparse
import shutil
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
DEST = REPO / "backend" / "assets" / "sign_model"
MODEL = "ceydaakin2004/asl-realtime-transformer"
# kagglehub needs owner/model/framework/variation; try the likely names of the TFLite variation
HANDLES = [f"{MODEL}/tfLite/{v}" for v in ("int8", "default", "asl-int8", "transformer-int8", "v1")]


def check(path: Path) -> float:
    from ai_edge_litert.interpreter import Interpreter

    interp = Interpreter(model_path=str(path))
    interp.allocate_tensors()
    ins = {len(d["shape"]): d for d in interp.get_input_details()}
    out = interp.get_output_details()[0]
    if sorted(ins) != [2, 4] or list(ins[4]["shape"]) != [1, 64, 66, 2] or list(ins[2]["shape"]) != [1, 64] or out["shape"][-1] != 250:
        raise SystemExit(f"{path} is not the asl-realtime model: inputs {[list(d['shape']) for d in ins.values()]}, "
                         f"output {list(out['shape'])}")
    xy = np.random.default_rng(0).random((1, 64, 66, 2), dtype=np.float32)
    mask = np.ones((1, 64), np.float32)
    interp.set_tensor(ins[4]["index"], xy)
    interp.set_tensor(ins[2]["index"], mask)
    t0 = time.perf_counter()
    for _ in range(20):
        interp.invoke()
    probs = interp.get_tensor(out["index"])[0]
    if not np.isclose(probs.sum(), 1.0, atol=1e-2):
        raise SystemExit(f"{path} does not output probabilities (sum {probs.sum():.3f})")
    return (time.perf_counter() - t0) / 20 * 1000


def from_kaggle() -> tuple[Path, Path | None]:
    try:
        import kagglehub
    except ImportError:
        raise SystemExit("pip install kagglehub, or download the TFLite file from the model page and pass --file") from None
    errors = []
    for handle in HANDLES:
        try:
            folder = Path(kagglehub.model_download(handle))
        except Exception as e:  # noqa: BLE001 - try the next variation name
            errors.append(f"{handle}: {e}")
            continue
        tfl = sorted(folder.rglob("*.tflite"), key=lambda p: ("int8" not in p.name, p.name))
        if tfl:
            signs = next(iter(folder.rglob("signs.json")), None)
            print(f"downloaded {handle}")
            return tfl[0], signs
        errors.append(f"{handle}: no .tflite file in {folder}")
    raise SystemExit("Could not download the model with kagglehub:\n  " + "\n  ".join(errors) +
                     f"\nDownload the TFLite variation from https://www.kaggle.com/models/{MODEL} and run this script with --file.")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--file", type=Path, help="a downloaded asl_int8.tflite (or asl_fp32.tflite)")
    ap.add_argument("--signs", type=Path, help="signs.json that came with it (optional: the class order is built in)")
    args = ap.parse_args(argv)
    src, signs = (args.file, args.signs) if args.file else from_kaggle()
    if not src.exists():
        raise SystemExit(f"{src} not found")
    ms = check(src)
    DEST.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, DEST / "asl.tflite")
    if signs and signs.exists():
        shutil.copyfile(signs, DEST / "signs.json")
    print(f"installed {src.name} ({src.stat().st_size / 1e6:.1f} MB) -> {DEST / 'asl.tflite'}; {ms:.2f} ms per sign on this machine")
    return 0


if __name__ == "__main__":
    sys.exit(main())
