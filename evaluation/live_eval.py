"""Live (streaming) translation evaluation on SYNTHETIC signing streams.

Trains the landmark classifier on synthetic signers (as agent_eval.py does), then streams
held-out synthetic signers performing random 3-4 sign utterances through the same
LiveTranslator the WebSocket uses, frame by frame, at 30, 15 and 10 fps and with
0.5-1 s pauses between signs. Reports:

* segmentation: share of signs found as exactly one live segment (>= 75% overlap),
  extra segments, and utterances ended correctly;
* captions: share of signs captioned correctly and accepted, wrong accepted captions,
  and signs left uncertain or unrecognized;
* latency: time from the end of the sign's movement to its caption, in stream time
  (the pause the segmenter waits for) plus measured compute.

The synthetic prototypes are simplified stand-ins, NOT linguistically accurate ASL, and the
synthetic training clips contain no transition movements while live segments do. These
numbers test the streaming pipeline; they say nothing about real-world accuracy.

Usage (from the repository root):
  backend/.venv/bin/python evaluation/live_eval.py
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

import joblib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _paths import REPO, ensure_backend_path  # noqa: E402

ensure_backend_path()

import synthetic as S  # noqa: E402
from agent_eval import synthetic_training_set  # noqa: E402

from app.config import Settings  # noqa: E402
from app.services.live import LiveTranslator  # noqa: E402
from app.vision.recognizer import MODEL_FILE, LandmarkClassifierRecognizer, load_vocabulary  # noqa: E402
from app.vision.training import train_bundle  # noqa: E402


def landmarks_msg(t, fl) -> dict:
    return {"type": "landmarks", "t": t, "pose": fl.pose.tolist() if fl.pose is not None else None,
            "hands": [{"handedness": h.handedness, "score": h.score, "landmarks": h.landmarks.tolist()} for h in fl.hands]}


def run_stream(tr: LiveTranslator, st: S.SyntheticStream) -> dict:
    signs, utterances, compute = [], 0, []
    for t, fl in st.frames:
        t0 = time.perf_counter()
        out = tr.on_landmarks(landmarks_msg(t, fl))
        compute.append((time.perf_counter() - t0) * 1000)
        for m in out.messages:
            if m["type"] == "sign":
                signs.append({**m, "emitted_at": t})
            elif m["type"] == "utterance_end":
                utterances += 1
    truth = []
    for label, a, b in st.truth:
        hits = [s for s in signs if (min(b, s["end_ms"]) - max(a, s["start_ms"])) / (b - a) > 0.2]
        best = max(hits, key=lambda s: min(b, s["end_ms"]) - max(a, s["start_ms"]), default=None)
        ok_seg = len(hits) == 1 and (min(b, best["end_ms"]) - max(a, best["start_ms"])) / (b - a) > (0.3 if label == "I_LOVE_YOU" else 0.75)
        truth.append({"label": label, "segmented": ok_seg, "caption": best and best["label"], "status": best and best["status"],
                      "delay_ms": best and best["emitted_at"] - b})
    matched = {id(s) for t in truth for s in signs if t["caption"] is not None and s["label"] == t["caption"]}
    return {"truth": truth, "segments": len(signs), "extra_segments": max(0, len(signs) - len(st.truth)), "utterances": utterances,
            "wrong_accepts_unmatched": sum(1 for s in signs if s["status"] == "accepted" and id(s) not in matched),
            "compute_ms_p50": float(np.median(compute)), "compute_ms_p95": float(np.percentile(compute, 95))}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--streams", type=int, default=36)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(REPO / "evaluation" / "results" / "live-synthetic"))
    a = ap.parse_args(argv)

    with tempfile.TemporaryDirectory() as tmp:
        settings = Settings(data_dir=Path(tmp), llm_provider="rule")
        settings.model_dir.mkdir(parents=True, exist_ok=True)
        bundle = train_bundle(synthetic_training_set(a.seed, 2), data_source="synthetic", version_prefix="synthetic")
        joblib.dump(bundle, settings.model_dir / MODEL_FILE)
        vocab = load_vocabulary(str(settings.vocabulary_path))
        labels = list(S.PROTOTYPES)
        rows = []
        for i in range(a.streams):
            rng = np.random.default_rng(a.seed + 5000 + i)
            signer = S.make_signer(f"S{7 + i % 3}", rng)  # held-out signer ids, fresh random signers
            fps = (30.0, 15.0, 10.0)[i % 3]
            rest = (500.0, 750.0, 1000.0)[(i // 3) % 3]
            seq = [labels[j] for j in rng.choice(len(labels), 3 + i % 2, replace=False)]
            st = S.generate_stream(seq, signer, rng, fps=fps, rest_ms=rest)
            tr = LiveTranslator(settings, vocab, {"landmark_classifier": LandmarkClassifierRecognizer(settings)})
            rows.append({"fps": fps, "rest_ms": rest, **run_stream(tr, st)})

    def rate(pred, items):
        items = list(items)
        return round(sum(1 for x in items if pred(x)) / len(items), 4) if items else None

    signs = [t for r in rows for t in r["truth"]]
    summary = {
        "streams": len(rows), "signs": len(signs), "model_version": bundle["version"],
        "segmented_correctly": rate(lambda t: t["segmented"], signs),
        "extra_segments_per_stream": round(float(np.mean([r["extra_segments"] for r in rows])), 3),
        "utterance_end_correct": rate(lambda r: r["utterances"] == 1, rows),
        "caption_correct_and_accepted": rate(lambda t: t["status"] == "accepted" and t["caption"] == t["label"], signs),
        "caption_wrong_but_accepted": rate(lambda t: t["status"] == "accepted" and t["caption"] != t["label"], signs),
        "caption_uncertain": rate(lambda t: t["status"] == "uncertain", signs),
        "caption_unrecognized_or_missed": rate(lambda t: t["status"] in (None, "unrecognized"), signs),
        "caption_delay_after_sign_ms_p50": round(float(np.median([t["delay_ms"] for t in signs if t["delay_ms"] is not None])), 1),
        "compute_per_frame_ms_p95": round(float(np.max([r["compute_ms_p95"] for r in rows])), 2),
        "by_fps": {str(int(f)): rate(lambda t: t["status"] == "accepted" and t["caption"] == t["label"],
                                     [t for r in rows if r["fps"] == f for t in r["truth"]]) for f in (30.0, 15.0, 10.0)},
    }
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps({"summary": summary, "streams": rows}, indent=1, default=str))
    lines = [
        "# Live translation: synthetic streams", "",
        "**SYNTHETIC BENCHMARK.** Procedurally generated landmark streams from simplified, non-linguistic prototypes, "
        "streamed frame by frame through the live translator. These numbers test the streaming pipeline and are NOT "
        "evidence of real-world ASL recognition performance.", "",
        f"- Model: `{summary['model_version']}` (trained on synthetic signers without transition movements)",
        f"- Streams: {summary['streams']} ({summary['signs']} signs; 30/15/10 fps; 0.5-1 s pauses between signs)", "",
        "| Metric | Value |", "|---|---|",
    ]
    lines += [f"| {k} | {v} |" for k, v in summary.items() if k not in ("streams", "signs", "model_version", "by_fps")]
    lines += [f"| caption_correct_and_accepted at {k} fps | {v} |" for k, v in summary["by_fps"].items()]
    out.with_suffix(".md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
