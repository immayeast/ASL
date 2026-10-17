"""Back-to-back signs: two WLASL clips joined with no pause between them, streamed through the live path.

Signers in conversation rarely drop their hands between signs, so the live segmenter must split a stream where one
sign flows into the next. This joins pairs of cached WLASL clips (frames without hands at the join are cut, so
the hands never leave the picture), streams each pair through LiveTranslator and checks whether both signs come out
as separate signs, in order.

  python evaluation/wlasl_pairs.py --cache /tmp/wlasl-cache --out evaluation/results/wlasl-pairs   [--pairs 150]

Needs the landmark cache written by wlasl_eval.py (run that first).
"""
from __future__ import annotations

import argparse
import json
import pickle
import random
import sys
from pathlib import Path

import _paths
import numpy as np

_paths.ensure_backend_path()

from wlasl_eval import clips  # noqa: E402

from app.config import Settings  # noqa: E402
from app.services.live import LiveTranslator  # noqa: E402
from app.vision import sign_model as M  # noqa: E402
from app.vision.recognizer import load_vocabulary  # noqa: E402
from app.vision.streaming import StreamFrame  # noqa: E402

STEP_MS = 1000 / 15


def trimmed(fls, start: bool, end: bool):
    """Cut the frames without hands at the start and/or end of a clip."""
    have = [i for i, (_, fl) in enumerate(fls) if fl.hands]
    if not have:
        return []
    return fls[have[0] if start else 0: (have[-1] + 1) if end else len(fls)]


def found(top5: list[list[str]], truth: list[str], k: int) -> bool:
    """Both signs, in order, each in the top k of its own segment."""
    i = next((n for n, c in enumerate(top5) if truth[0] in c[:k]), None)
    return i is not None and any(truth[1] in c[:k] for c in top5[i + 1:])


def stream(tr: LiveTranslator, fls) -> list[dict]:
    empty = type(fls[0][1])(0, 0, [])
    tail = [(fls[-1][0] + 2000.0 + k * 100, empty) for k in range(1, 4)]
    msgs = []
    for t, fl in fls + tail:
        msgs += [m for m in tr._process(StreamFrame(t, fl)).messages if m["type"] == "sign"]
    msgs += [m for m in tr.flush().messages if m["type"] == "sign"]
    return msgs


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cache", type=Path, default=Path("/tmp/wlasl-cache"))
    ap.add_argument("--pairs", type=int, default=150)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    settings = Settings()
    vocab = load_vocabulary(str(settings.vocabulary_path))
    rec = M.SignTransformerRecognizer(settings, vocab)
    if not rec.status()["available"]:
        print(rec.status()["reason"], file=sys.stderr)
        return 1
    cached = []
    for c in clips(args.cache):
        f = args.cache / f"{c['id']}.15fps.c{settings.live_hand_confidence:g}.pkl"
        if f.exists():
            fls = pickle.loads(f.read_bytes())
            if any(fl.hands for _, fl in fls):
                cached.append((c, fls))
    if len(cached) < 2:
        print(f"Need cached clips in {args.cache}; run wlasl_eval.py first.", file=sys.stderr)
        return 1
    rng = random.Random(args.seed)
    rows = []
    for _ in range(args.pairs):
        (a, fa), (b, fb) = rng.sample(cached, 2)
        if a["sign"] == b["sign"]:
            continue
        fa, fb = trimmed(fa, False, True), trimmed(fb, True, False)
        t0 = fa[-1][0] + STEP_MS
        joined = list(fa) + [(t0 + k * STEP_MS, fl) for k, (_, fl) in enumerate(fb)]
        tr = LiveTranslator(settings, vocab, {"sign_transformer": rec})
        tr.keep_low_confidence = True
        msgs = stream(tr, joined)
        truth = [M.label_map(vocab, (s,))[0][0] for s in (a["sign"], b["sign"])]
        tops = [m["label"] for m in msgs if m.get("label")]
        top5 = [[c["label"] for c in m.get("candidates", [])] for m in msgs]

        rows.append({"a": a["sign"], "b": b["sign"], "segments": len(msgs), "tops": tops,
                     "both_top1": found(top5, truth, 1), "both_top3": found(top5, truth, 3),
                     "first_top1": truth[0] in tops, "second_top1": truth[1] in tops})
        print(f"{a['sign']:>12s} + {b['sign']:<12s} -> {' '.join(tops) or '-':40s} both={found(top5, truth, 1)}", flush=True)
    n = max(1, len(rows))
    summary = {"pairs": len(rows), "both_top1": sum(r["both_top1"] for r in rows) / n,
               "both_top3": sum(r["both_top3"] for r in rows) / n,
               "sign_top1": sum(r["first_top1"] + r["second_top1"] for r in rows) / (2 * n),
               "two_or_more_segments": sum(r["segments"] >= 2 for r in rows) / n,
               "mean_segments": float(np.mean([r["segments"] for r in rows])) if rows else 0.0}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.parent.joinpath(args.out.name + ".json").write_text(json.dumps({"summary": summary, "pairs": rows}, indent=1))
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
