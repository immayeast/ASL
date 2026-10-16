"""Step 1 of training our own sign model: turn sign videos into landmark clips.

Reads ASL Citizen (https://www.microsoft.com/en-us/download/details.aspx?id=105253; its splits keep signers
apart, so the test split measures accuracy on people the model never saw) or your own CSV, keeps the videos of
the signs we train (the published model's 250 plus everyday conversation signs it lacks, see
sign_training/clips.py), and runs each through the same MediaPipe hand, pose and face landmarkers the app uses
live, on 480-pixel frames at 15 per second, like the browser sends.

  python scripts/extract_sign_clips.py --asl-citizen ~/datasets/ASL_Citizen --list-glosses   # what matches
  python scripts/extract_sign_clips.py --asl-citizen ~/datasets/ASL_Citizen --out data/sign_clips
  python scripts/extract_sign_clips.py --csv my_clips.csv --out data/sign_clips   # columns: path,label,signer,split

It uses all CPU cores but one (--workers), prints progress, and can be stopped and rerun: finished clips are
skipped. Output: data/sign_clips/<split>/<video>.npy (landmark x/y per frame: hands, arms, shoulders, head, eyebrows,
eyes, mouth) and <split>.csv.
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
from sign_training.clips import BACKEND, KEEP, compact, default_targets, norm, read_video, sign_for  # noqa: E402

SPLITS = ("train", "val", "test")


def rows_asl_citizen(root: Path):
    for split in SPLITS:
        f = root / "splits" / f"{split}.csv"
        if not f.exists():
            raise SystemExit(f"{f} not found; expected the ASL Citizen layout: splits/{{train,val,test}}.csv and videos/")
        with f.open(newline="") as fh:
            for r in csv.DictReader(fh):
                yield split, root / "videos" / r["Video file"], r["Gloss"], r["Participant ID"]


def rows_csv(path: Path):
    with path.open(newline="") as fh:
        for r in csv.DictReader(fh):
            split = (r.get("split") or "train").strip()
            if split not in SPLITS:
                raise SystemExit(f"{path}: split must be one of {SPLITS}, got {split!r}")
            yield split, (path.parent / r["path"]).resolve(), r["label"], r.get("signer") or "unknown"



def _landmarker():
    from app.config import Settings
    from app.services.live import StreamingLandmarker

    return StreamingLandmarker(Settings().mediapipe_dir, use_face=True)


def extract_one(video: str, out: str) -> tuple[str, int, float]:
    """Runs in a worker process. Returns (out path, frames with a hand, seconds)."""
    from app.vision import sign_model as M

    t0 = time.perf_counter()
    frames = read_video(Path(video))
    lm = _landmarker()  # fresh per clip: VIDEO-mode tracking must not carry over from the previous video
    try:
        hol = np.stack([M.holistic_frame(lm.detect(img, t, k + 1)) for k, (t, img) in enumerate(frames)]) if frames \
            else np.zeros((0, M.N_HOLISTIC, 2), np.float32)
    finally:
        lm.close()
    has_hand = M._detected(hol, M.LEFT_HAND) | M._detected(hol, M.RIGHT_HAND) if len(hol) else np.zeros(0, bool)
    clip = compact(hol) if has_hand.sum() >= 3 else np.zeros((0, len(KEEP), 2), np.float16)  # empty = no usable hands
    tmp = out + ".tmp.npy"
    np.save(tmp, clip)
    os.replace(tmp, out)
    return out, int(has_hand.sum()), time.perf_counter() - t0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--asl-citizen", type=Path, help="the unzipped ASL_Citizen folder")
    src.add_argument("--csv", type=Path, help="your own clips: path,label,signer,split (split = train/val/test)")
    ap.add_argument("--out", type=Path, default=Path("data/sign_clips"))
    ap.add_argument("--signs", type=Path, help="text file with the signs to keep, one per line (default: built-in list)")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--max-per-sign", type=int, default=0, help="cap clips per sign and split (0 = all)")
    ap.add_argument("--max-test-per-sign", type=int, default=8,
                    help="cap test clips per sign (default 8: plenty to measure accuracy, saves a third of the time)")
    ap.add_argument("--list-glosses", action="store_true", help="only report which signs the dataset has")
    args = ap.parse_args(argv)

    targets = default_targets()
    if args.signs:
        targets = {norm(s) for s in args.signs.read_text().split() if s.strip()}
        from app.vision import sign_model as M
        targets = {next((s for s in M.SIGNS if norm(s) == t), t) for t in targets}
    rows = list(rows_asl_citizen(args.asl_citizen) if args.asl_citizen else rows_csv(args.csv))
    keep, per = [], Counter()
    for split, video, gloss, signer in rows:
        sign = sign_for(gloss, targets)
        if sign is None:
            continue
        cap = args.max_test_per_sign if split == "test" and args.max_test_per_sign else args.max_per_sign
        if cap and per[(split, sign)] >= cap:
            continue
        per[(split, sign)] += 1
        keep.append((split, video, sign, signer))
    found = {s for _, _, s, _ in keep}
    print(f"{len(rows)} videos in the dataset; {len(keep)} are of {len(found)} of our {len(targets)} signs.")
    if args.list_glosses:
        from app.vision import sign_model as M
        new = sorted(found - set(M.SIGNS))
        print(f"New signs found ({len(new)}): {' '.join(new)}")
        missing = sorted(targets - found)
        print(f"Not in the dataset ({len(missing)}): {' '.join(missing)}")
        glosses = sorted({g for _, _, g, _ in rows})
        hints = []
        for t in missing:  # dataset names that might be the same sign under another word form
            near = [g for g in glosses if len(t) >= 3 and (norm(g).startswith(t) or t.startswith(norm(g))) and len(norm(g)) >= 3]
            if near:
                hints.append(f"{t}: {', '.join(near[:4])}")
        if hints:
            print("Possible matches for missing signs (check before adding aliases):\n  " + "\n  ".join(hints))
        by_split = Counter(split for split, *_ in keep)
        print("Clips per split: " + ", ".join(f"{k} {v}" for k, v in sorted(by_split.items())))
        return 0

    from app.config import Settings
    from app.services.live import FACE_MODEL, HAND_MODEL, POSE_MODEL

    mp_dir = Settings().mediapipe_dir
    missing = [m for m in (HAND_MODEL, POSE_MODEL, FACE_MODEL) if not (mp_dir / m).exists()]
    if missing:  # without them the clips would silently lack the body or the face
        raise SystemExit(f"Missing {', '.join(missing)} in {mp_dir}. Run: python scripts/download_models.py")
    todo = []
    for split, video, _sign, _signer in keep:
        (args.out / split).mkdir(parents=True, exist_ok=True)
        out = args.out / split / f"{Path(video).stem}.npy"
        if not out.exists():
            if not Path(video).exists():
                print(f"missing {video}", file=sys.stderr)
                continue
            todo.append((str(video), str(out)))
    print(f"{len(keep) - len(todo)} clips already done, {len(todo)} to go with {args.workers} workers.", flush=True)
    t0, done, no_hands = time.time(), 0, 0
    if todo:
        with ProcessPoolExecutor(args.workers, initializer=_init_worker) as pool:
            futures = [pool.submit(extract_one, v, o) for v, o in todo]
            for f in as_completed(futures):
                try:
                    _, hands, _ = f.result()
                except Exception as e:  # noqa: BLE001 - one unreadable video must not stop hours of work
                    print(f"failed: {e}", file=sys.stderr)
                    continue
                done += 1
                no_hands += hands < 3
                if done % 25 == 0 or done == len(todo):
                    rate = done / (time.time() - t0)
                    left = (len(todo) - done) / rate if rate else 0
                    print(f"{done}/{len(todo)} clips, {rate:.1f}/s, about {left / 60:.0f} min left"
                          f"{f'; {no_hands} without usable hands' if no_hands else ''}", flush=True)
    for split in SPLITS:
        lines = [(f"{Path(v).stem}.npy", s, signer) for sp, v, s, signer in keep
                 if sp == split and (args.out / split / f"{Path(v).stem}.npy").exists()]
        if lines:
            with (args.out / f"{split}.csv").open("w", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(["file", "sign", "signer"])
                w.writerows(lines)
            print(f"{split}: {len(lines)} clips of {len({s for _, s, _ in lines})} signs -> {args.out / f'{split}.csv'}")
    print("Next: python scripts/train_sign_model.py --clips", args.out)
    return 0


def _init_worker():
    os.environ.setdefault("GLOG_minloglevel", "2")
    sys.path.insert(0, str(BACKEND))


if __name__ == "__main__":
    raise SystemExit(main())
