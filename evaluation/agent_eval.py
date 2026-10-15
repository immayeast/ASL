"""Baseline (single-pass) vs agentic interpreter evaluation.

Two datasets are supported:

  synthetic  (default)  Procedural landmark benchmark from evaluation/synthetic.py.
                        Trains a landmark classifier on synthetic signers S1-S6 and tests on
                        held-out signers S7-S9 under controlled perturbations. Measures the
                        harness's decision behaviour, NOT real-world ASL accuracy.
  --videos CSV          Real held-out clips (columns: path,label,signer) run through the full
                        MediaPipe pipeline with the trained model in ASL_DATA_DIR/models.

Usage (from the repository root):
  backend/.venv/bin/python evaluation/agent_eval.py                     # synthetic
  backend/.venv/bin/python evaluation/agent_eval.py --planner llm       # use the configured LLM planner
  backend/.venv/bin/python evaluation/agent_eval.py --videos data/heldout.csv
"""
from __future__ import annotations

import argparse
import csv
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

import metrics as M  # noqa: E402
import synthetic as S  # noqa: E402

from app.agent.controller import AgentController  # noqa: E402
from app.agent.planner import LLMPlanner, RulePlanner  # noqa: E402
from app.agent.state import AgentState, Budget  # noqa: E402
from app.agent.tools.core import RunContext, build_registry  # noqa: E402
from app.config import Settings  # noqa: E402
from app.harness.executor import ToolError, ToolExecutor  # noqa: E402
from app.harness.tracing import Tracer  # noqa: E402
from app.vision import features as F  # noqa: E402
from app.vision import preprocess as P  # noqa: E402
from app.vision.recognizer import MODEL_FILE, LandmarkClassifierRecognizer, load_vocabulary  # noqa: E402
from app.vision.training import Sample, train_bundle  # noqa: E402

TRAIN_SIGNERS = [f"S{i}" for i in range(1, 7)]
TEST_SIGNERS = ["S7", "S8", "S9"]


def features_for_training(ctx, dense: int = 48):
    ctx.merge(ctx.detector.detect(P.uniform_indices(0, ctx.n_frames - 1, dense), 0.5))
    segs = P.detect_segments(ctx)
    if not segs:
        return None
    return F.sequence_features(ctx, P.trim_to_motion(ctx, segs[0]))


def synthetic_training_set(seed: int, reps: int) -> list[Sample]:
    rng = np.random.default_rng(seed)
    out = []
    for sid in TRAIN_SIGNERS:
        signer = S.make_signer(sid, rng)
        for label in S.PROTOTYPES:
            for _ in range(reps):
                # mild augmentation: landmark jitter and tempo variation (no handedness or occlusion changes)
                clip = S.generate_clip(label, "clear", signer, rng, jitter_scale=float(rng.uniform(1.0, 3.0)), speed_jitter=0.2)
                f = features_for_training(S.context_for(clip))
                if f is not None:
                    out.append(Sample(label, "sequence", f.vector, sid))
    return out


def synthetic_test_set(seed: int) -> list[S.SyntheticClip]:
    rng = np.random.default_rng(seed + 1000)
    clips = []
    for sid in TEST_SIGNERS:
        signer = S.make_signer(sid, rng)
        for case in S.CASES:
            if case == "unsupported":
                labels = list(S.UNSUPPORTED) * 3
            elif case == "ambiguous":
                labels = ["PLEASE", "SORRY"] * 3
            elif case == "missing_hands":
                labels = list(S.PROTOTYPES)[:5]
            else:
                labels = list(S.PROTOTYPES)
            for label in labels:
                clip = S.generate_clip(label, case, signer, rng)
                clip.meta["clip_id"] = f"{sid}-{case}-{label}-{len(clips)}"
                clips.append(clip)
    return clips


class FaultInjector:
    """Makes the first call of one tool fail with a transient timeout, to measure recovery."""

    def __init__(self, registry, tool: str):
        self.spec = registry.get(tool)
        self.orig = self.spec.handler
        self.fired = False

        def handler(rc, args):
            if not self.fired:
                self.fired = True
                raise ToolError("timeout", f"injected transient failure in {tool}", retryable=True)
            return self.orig(rc, args)

        self.spec.handler = handler

    def restore(self):
        self.spec.handler = self.orig


def run_one(ctx, truth: str, case: str, clip_id: str, mode: str, settings: Settings, recognizers, planner,
            fault_tool: str | None = None) -> dict:
    registry = build_registry()
    injector = FaultInjector(registry, fault_tool) if fault_tool else None
    executor = ToolExecutor(registry, settings.tool_timeout_s)
    budget = Budget(max_iterations=settings.agent_max_iterations, max_recognition_runs=settings.agent_max_recognition_runs,
                    max_clarifications=settings.agent_max_clarifications, request_timeout_s=settings.request_timeout_s)
    state = AgentState(session_id=clip_id, input={"kind": ctx.kind, "frame_count": ctx.n_frames, "fps": ctx.fps}, budget=budget)
    vocab = load_vocabulary(str(settings.vocabulary_path))
    rc = RunContext(state=state, media=ctx, recognizers=recognizers, settings=settings, vocab=vocab)
    tracer = Tracer(clip_id)
    t0 = time.perf_counter()
    try:
        state = AgentController(registry, executor, planner, tracer).run(rc, mode=mode)
    finally:
        if injector:
            injector.restore()
    latency = (time.perf_counter() - t0) * 1000
    o = state.outcome
    first = next((a for a in state.attempts if a.candidate_signs), None)
    tokens = 0
    for ev in tracer.events:
        if ev.kind == "decision" and ev.result and "llm" in ev.result:
            u = ev.result["llm"].get("usage") or {}
            tokens += int(u.get("input_tokens", 0) or u.get("prompt_tokens", 0)) + int(u.get("output_tokens", 0) or u.get("completion_tokens", 0))
    return {
        "clip_id": clip_id, "truth": truth, "case": case, "mode": mode, "outcome_type": o.type,
        "label": getattr(o, "label", None), "score": getattr(o, "score", None),
        "initial_candidates": [c.label for c in (first.candidate_signs if first else [])],
        "initial_top_score": first.candidate_signs[0].score if first else None, "initial_novelty": first.novelty if first else None,
        "clarification_options": [c.label for c in o.options] if o.type == "clarification" else None,
        "abstain_code": getattr(o, "code", None),
        "tool_calls": len(state.actions), "agent_decisions": state.budget.iterations_used,
        "recognition_runs": state.budget.recognition_runs_used, "latency_ms": round(latency, 2), "llm_tokens": tokens or None,
        "injected_fault": fault_tool, "actions": [a.action for a in state.actions],
    }


def evaluate(records_input, settings, recognizers, planner, fault_every: int = 7) -> dict:
    """records_input: list of (ctx_factory, truth, case, clip_id)."""
    base, agent, faulted = [], [], []
    for k, (factory, truth, case, cid) in enumerate(records_input):
        base.append(run_one(factory(), truth, case, cid, "baseline", settings, recognizers, planner))
        a = run_one(factory(), truth, case, cid, "agent", settings, recognizers, planner)
        agent.append(a)
        if fault_every and k % fault_every == 0 and case not in ("missing_hands",):
            tool = ["run_recognition", "inspect_segment", "inspect_frames"][(k // fault_every) % 3]
            f = run_one(factory(), truth, case, cid, "agent", settings, recognizers, planner, fault_tool=tool)
            f["recovered"] = f["outcome_type"] != "failed" and (f["outcome_type"], f["label"]) == (a["outcome_type"], a["label"])
            faulted.append(f)
    return {
        "systems": {"baseline_single_pass": M.system_metrics(base), "agent": M.system_metrics(agent)},
        "fault_injection": M.system_metrics(faulted) if faulted else None,
        "by_case": {"baseline_single_pass": M.by_case(base), "agent": M.by_case(agent)},
        "paired": M.paired(base, agent),
        "records": {"baseline": base, "agent": agent, "faulted": faulted},
    }


def markdown(report: dict) -> str:
    s = report["results"]["systems"]
    rows = ["top1_accuracy", "top3_accuracy", "coverage_accepted", "accuracy_on_accepted", "incorrect_accept_rate",
            "incorrect_high_confidence_rate", "clarification_rate", "abstention_rate",
            "correct_decline_rate_on_unsupported_or_no_hands", "correct_after_simulated_clarification",
            "avg_tool_calls", "avg_recognition_runs", "avg_latency_ms", "avg_llm_tokens"]
    out = [f"# Evaluation: {report['dataset']}", "", report["disclaimer"], "",
           f"- Planner: `{report['planner']}`  ", f"- Model: `{report['model_version']}`  ",
           f"- Test clips: {s['agent']['n']} ({report.get('split', '')})", "",
           "| Metric | Baseline (single pass) | Agent |", "|---|---|---|"]
    for r in rows:
        out.append(f"| {r} | {s['baseline_single_pass'].get(r)} | {s['agent'].get(r)} |")
    p = report["results"]["paired"]
    out += ["", "## Paired comparison (same inputs)", "",
            f"- Agent avoided or fixed a wrong baseline answer: **{p['agent_improved']}** / {p['n']}",
            f"- Agent lost a correct baseline answer (asked, abstained or changed it): **{p['agent_regressed']}** / {p['n']}",
            f"- Both correct but the agent spent extra decisions: **{p['correct_but_extra_decisions']}**"]
    fi = report["results"].get("fault_injection")
    if fi:
        out += ["", "## Tool-failure injection", "",
                f"- Runs with one injected transient tool failure: {fi['fault_cases']}",
                f"- Recovered to the same outcome as the fault-free run: {fi['fault_recovery_rate']}"]
    out += ["", "## Per case (agent / baseline accuracy on accepted, coverage)", "", "| Case | Baseline acc / cov | Agent acc / cov | Agent clarify | Agent abstain |", "|---|---|---|---|---|"]
    bc = report["results"]["by_case"]
    for case in bc["agent"]:
        b, a = bc["baseline_single_pass"][case], bc["agent"][case]
        out.append(f"| {case} | {b['accuracy_on_accepted']} / {b['coverage_accepted']} | {a['accuracy_on_accepted']} / {a['coverage_accepted']} | {a['clarification_rate']} | {a['abstention_rate']} |")
    return "\n".join(out) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--videos", type=Path, help="CSV of real held-out clips: path,label,signer")
    ap.add_argument("--planner", choices=["rule", "llm"], default="rule")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--reps", type=int, default=5, help="synthetic training repetitions per sign per signer")
    ap.add_argument("--out", type=Path, default=REPO / "evaluation" / "results")
    ap.add_argument("--no-db", action="store_true", help="do not store the report in the app database")
    args = ap.parse_args(argv)

    from dotenv import load_dotenv

    load_dotenv(REPO / ".env")
    app_settings = Settings()
    planner = RulePlanner()
    if args.planner == "llm":
        from app.llm.providers import build_provider

        prov = build_provider(app_settings)
        if prov is None:
            print("No LLM key configured (ANTHROPIC_API_KEY or OPENROUTER_API_KEY); aborting.", file=sys.stderr)
            return 2
        planner = LLMPlanner(prov)

    if args.videos:
        from app.services.media_service import build_context
        from app.vision.media import MediaInfo, validate_upload

        settings = app_settings
        rec = LandmarkClassifierRecognizer(settings)
        if rec.bundle() is None:
            print(f"No trained model at {rec.path}; train one first (scripts/train_recognizer.py).", file=sys.stderr)
            return 2
        items = []
        with args.videos.open() as fh:
            for row in csv.DictReader(fh):
                path = (args.videos.parent / row["path"]).resolve()
                mime = "video/mp4" if path.suffix.lower() in (".mp4", ".m4v") else ("video/webm" if path.suffix.lower() == ".webm" else "video/quicktime")
                info: MediaInfo = validate_upload(path, mime, 10**9)
                d = info.as_dict()
                items.append((lambda p=path, d=d: build_context(p, d, settings), row["label"], "real", f"{row.get('signer', '?')}-{path.name}"))
        dataset, synthetic, model_version = f"real:{args.videos.name}", False, rec.bundle()["version"]
        disclaimer = "Real held-out clips. Results reflect only this dataset, its signers and recording conditions."
        split = "as provided in the CSV"
        recognizers = {"landmark_classifier": rec}
    else:
        tmp = Path(tempfile.mkdtemp(prefix="aslb-eval-"))
        settings = Settings(data_dir=tmp, demo_mode=False)
        settings.model_dir.mkdir(parents=True, exist_ok=True)
        print("Generating synthetic training data ...")
        train = synthetic_training_set(args.seed, args.reps)
        bundle = train_bundle(train, data_source="synthetic-benchmark", version_prefix="synthetic")
        joblib.dump(bundle, settings.model_dir / MODEL_FILE)
        print("Held-out (signer-independent) training report:", json.dumps(bundle["report"]["sequence"]["held_out"]))
        clips = synthetic_test_set(args.seed)
        items = [(lambda c=c: S.context_for(c), c.label, c.case, c.meta["clip_id"]) for c in clips]
        dataset, synthetic, model_version = "synthetic-landmark-benchmark", True, bundle["version"]
        disclaimer = ("**SYNTHETIC BENCHMARK.** Procedurally generated landmark sequences from simplified, non-linguistic "
                      "prototypes. These numbers test the agent harness under controlled conditions and are NOT evidence of "
                      "real-world ASL recognition performance.")
        split = f"train signers {TRAIN_SIGNERS}, test signers {TEST_SIGNERS} (signer-independent)"
        recognizers = {"landmark_classifier": LandmarkClassifierRecognizer(settings)}

    print(f"Running {len(items)} test inputs through baseline and agent ...")
    t0 = time.time()
    results = evaluate(items, settings, recognizers, planner)
    report = {"dataset": dataset, "synthetic": synthetic, "disclaimer": disclaimer, "planner": planner.name,
              "model_version": model_version, "split": split, "seed": args.seed, "elapsed_s": round(time.time() - t0, 1),
              "results": results}
    args.out.mkdir(parents=True, exist_ok=True)
    stem = f"{'synthetic' if synthetic else 'real'}-{planner.name.replace(':', '-')}"
    (args.out / f"{stem}.json").write_text(json.dumps(report, indent=1, default=str))
    (args.out / f"{stem}.md").write_text(markdown(report))
    print(markdown(report))
    if not args.no_db:
        from app.db.database import Database
        from app.harness.memory import EvaluationStore

        slim = {k: v for k, v in report.items() if k != "results"}
        slim["results"] = {k: v for k, v in results.items() if k != "records"}
        EvaluationStore(Database(app_settings.db_path)).add(dataset, synthetic, slim)
        print(f"Stored summary in {app_settings.db_path}")
    print(f"Wrote {args.out / (stem + '.md')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
