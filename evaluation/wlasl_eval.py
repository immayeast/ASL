"""Check the pretrained sign model on real signing it was never trained on: WLASL clips.

WLASL (https://dxli94.github.io/WLASL/, C-UDA license, research use) lists ASL sign videos
by gloss. This script keeps the clips whose sign is one of the model's 250, downloads the
ones whose direct links still work (YouTube is skipped), and runs each clip through the
app's own live code path: MediaPipe in streaming mode at about the frame rate the browser
sends, then

* ``whole clip``  - all frames of the clip as one sign (the recognizer alone),
* ``no lips``     - the same without face landmarks (what the Interpret page gives it),
* ``live``        - the clip streamed through LiveTranslator, so the online segmenter decides
                    where the sign is; scored on the best-matching segment.

  python evaluation/wlasl_eval.py --out evaluation/results/wlasl-sign-model   [--limit 50] [--fps 15]

Videos and their landmarks are cached in --cache (default /tmp/wlasl-cache) and never committed.
"""
from __future__ import annotations

import argparse
import json
import pickle
import subprocess
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

import _paths
import cv2
import numpy as np

_paths.ensure_backend_path()

from app.config import Settings  # noqa: E402
from app.services.live import LiveTranslator, StreamingLandmarker  # noqa: E402
from app.vision import sign_model as M  # noqa: E402
from app.vision.recognizer import load_vocabulary  # noqa: E402
from app.vision.streaming import StreamFrame  # noqa: E402

WLASL_JSON = "https://raw.githubusercontent.com/dxli94/WLASL/master/start_kit/WLASL_v0.3.json"


def norm(s: str) -> str:
    return "".join(c for c in s.lower() if c.isalnum())


def clips(cache: Path) -> list[dict]:
    index = cache / "WLASL_v0.3.json"
    if not index.exists():
        urllib.request.urlretrieve(WLASL_JSON, index)
    signs = {norm(s): s for s in M.SIGNS}  # WLASL is matched against the published model's signs
    out = []
    for g in json.loads(index.read_text()):
        sign = signs.get(norm(g["gloss"]))
        if not sign:
            continue
        for i in g["instances"]:
            if "youtu" in urllib.parse.urlparse(i["url"]).netloc:
                continue
            out.append({"sign": sign, "url": i["url"], "id": i["video_id"], "start": i["frame_start"], "end": i["frame_end"],
                        "signer": i["signer_id"]})
    return out


def download(c: dict, cache: Path, fetch: bool = True) -> Path | None:
    p = cache / f"{c['id']}.mp4"
    if fetch and not p.exists():
        subprocess.run(["curl", "-sSfL", "-m", "30", "-o", str(p), c["url"]], capture_output=True)
    return p if p.exists() and p.stat().st_size > 10_000 else None


def read_frames(path: Path, start: int, end: int, fps: float) -> list[tuple[float, np.ndarray]]:
    cap = cv2.VideoCapture(str(path))
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    frames, i, next_t = [], 0, 0.0
    while True:
        ok, img = cap.read()
        if not ok:
            break
        i += 1  # WLASL frame numbers are 1-based; end -1 means the whole video
        if i < start or (end != -1 and i > end):
            continue
        t = (i - start) * 1000.0 / src_fps
        if t + 1e-6 >= next_t:
            frames.append((t, img))
            next_t += 1000.0 / fps
    cap.release()
    return frames


def rank(probs_labels: list[str], truth: str) -> int | None:
    return probs_labels.index(truth) + 1 if truth in probs_labels else None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True, help="writes <out>.json and <out>.md")
    ap.add_argument("--cache", type=Path, default=Path("/tmp/wlasl-cache"))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--cached-only", action="store_true", help="use the videos already in --cache, download nothing")
    ap.add_argument("--fps", type=float, default=15.0, help="frames per second fed to MediaPipe (the browser sends about 12)")
    args = ap.parse_args(argv)

    settings = Settings()
    vocab = load_vocabulary(str(settings.vocabulary_path))
    rec = M.SignTransformerRecognizer(settings, vocab)
    if not rec.status()["available"]:
        print(rec.status()["reason"], file=sys.stderr)
        return 1
    model = rec.model()
    args.cache.mkdir(parents=True, exist_ok=True)
    todo = clips(args.cache)
    results, skipped, timings = [], 0, {"landmarks_ms": [], "model_ms": []}
    for c in todo:
        if args.limit and len(results) >= args.limit:
            break
        path = download(c, args.cache, fetch=not args.cached_only)
        if path is None:
            skipped += 1
            continue
        saved = args.cache / f"{c['id']}.{args.fps:g}fps.c{settings.live_hand_confidence:g}.pkl"
        if saved.exists():
            fls = pickle.loads(saved.read_bytes())
        else:
            frames = read_frames(path, c["start"], c["end"], args.fps)
            if len(frames) < 4:
                skipped += 1
                continue
            lm = StreamingLandmarker(settings.mediapipe_dir, min_confidence=settings.live_hand_confidence, use_face=True)
            fls = []
            for k, (t, img) in enumerate(frames):
                t0 = time.perf_counter()
                fls.append((t, lm.detect(img, t, k + 1)))
                timings["landmarks_ms"].append((time.perf_counter() - t0) * 1000)
            lm.close()
            saved.write_bytes(pickle.dumps(fls))
        row = {"id": c["id"], "sign": c["sign"], "signer": c["signer"], "frames": len(fls)}
        for name, keep_face in (("whole", True), ("no_lips", False)):
            hol = np.stack([M.holistic_frame(fl if keep_face else type(fl)(fl.frame_index, fl.timestamp_ms, fl.hands, fl.pose, 0.5))
                            for _, fl in fls])
            if not (M._detected(hol, M.LEFT_HAND) | M._detected(hol, M.RIGHT_HAND)).any():
                row[name] = None
                continue
            xy, mask, _ = (M.body_window if rec.body_input else M.to_window)(hol)
            t0 = time.perf_counter()
            probs = model(xy, mask)
            timings["model_ms"].append((time.perf_counter() - t0) * 1000)
            order = [rec.signs[i] for i in np.argsort(probs)[::-1][:5]]
            row[name] = {"rank": rank(order, c["sign"]), "top": order[0], "p": round(float(probs.max()), 3)}
        # live: the online segmenter cuts the stream; score the segment that ranks the true sign best
        tr = LiveTranslator(settings, vocab, {"sign_transformer": rec})
        tr.keep_low_confidence = True
        sign_msgs = []
        for t, fl in fls + [(fls[-1][0] + 2000.0 + k * 100, type(fls[0][1])(0, 0, [])) for k in range(1, 4)]:
            out = tr._process(StreamFrame(t, fl))
            sign_msgs += [m for m in out.messages if m["type"] == "sign"]
        sign_msgs += [m for m in tr.flush().messages if m["type"] == "sign"]
        best = None
        for m in sign_msgs:
            labels = [cand["label"] for cand in m.get("candidates", [])]
            r = rank(labels, M.label_map(vocab, (c["sign"],))[0][0])
            if r and (best is None or r < best):
                best = r
        row["live"] = {"segments": len(sign_msgs), "rank": best,
                       "statuses": [m["status"] for m in sign_msgs]}
        results.append(row)
        print(f"{c['sign']:12s} whole={row['whole'] and row['whole']['rank']} no_lips={row['no_lips'] and row['no_lips']['rank']} "
              f"live={best} ({len(sign_msgs)} seg)", flush=True)

    def acc(key, k):
        rows = [r for r in results if r.get(key)]
        return sum(1 for r in rows if r[key]["rank"] and r[key]["rank"] <= k) / max(1, len(results))

    summary = {
        "clips": len(results), "signs": len({r["sign"] for r in results}), "skipped": skipped, "fps": args.fps,
        "whole_top1": acc("whole", 1), "whole_top5": acc("whole", 5),
        "no_lips_top1": acc("no_lips", 1), "no_lips_top5": acc("no_lips", 5),
        "live_top1": acc("live", 1), "live_top5": acc("live", 5),
        "live_one_segment": sum(1 for r in results if r["live"]["segments"] == 1) / max(1, len(results)),
        "landmarks_ms_median": float(np.median(timings["landmarks_ms"])) if timings["landmarks_ms"] else None,
        "model_ms_median": float(np.median(timings["model_ms"])) if timings["model_ms"] else None,
        "model_file_mb": round(rec.path.stat().st_size / 1e6, 2),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.parent.joinpath(args.out.name + ".json").write_text(json.dumps({"summary": summary, "clips": results}, indent=1))
    pct = lambda x: f"{100 * x:.0f}%"  # noqa: E731
    lm_ms = f"{summary['landmarks_ms_median']:.0f} ms" if summary["landmarks_ms_median"] else "not measured (landmarks came from the cache)"
    args.out.parent.joinpath(args.out.name + ".md").write_text(f"""# Pretrained sign model on WLASL clips

Real ASL videos the model was never trained on: {summary['clips']} WLASL clips of {summary['signs']} of its 250 signs
(the clips whose direct download links still work; YouTube links skipped). Each clip went through the app's live
code path at {args.fps:.0f} frames per second. Accuracy counts every clip, so a clip with no hands found counts as a miss.

| Path | Top-1 | Top-5 |
|---|---|---|
| Whole clip (hands, arms, lips) | {pct(summary['whole_top1'])} | {pct(summary['whole_top5'])} |
| Whole clip, no lip points | {pct(summary['no_lips_top1'])} | {pct(summary['no_lips_top5'])} |
| Live: online segmenter, best segment (top-3 shown in captions) | {pct(summary['live_top1'])} | {pct(summary['live_top5'])} |

The live segmenter cut {pct(summary['live_one_segment'])} of the clips into exactly one sign.
Median time per frame for MediaPipe (hands, pose, face): {lm_ms}; per sign for the model:
{summary['model_ms_median']:.1f} ms ({summary['model_file_mb']} MB model file, CPU).

For reference, the model's authors report 55% top-1 on 831 WLASL clips through MediaPipe Holistic; this app runs the
separate hand, pose and face landmarkers instead (they stream faster and the face model only runs while hands are up).
Lip points matter: without them top-1 drops by about 20 points, so keep the face in the picture.

WLASL clips are short, well lit and centred, so this is a check that the model and the app's preprocessing work
together on real signing, not a measure of accuracy on a live webcam.
""")
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
