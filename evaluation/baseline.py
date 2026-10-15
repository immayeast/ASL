"""Baseline A: single-pass recognizer.

Runs the same input validation, landmark extraction and one recognition pass as the agent,
then reports the top-1 candidate with no investigation, clarification or abstention.
Implemented as ``AgentController.run(mode="baseline")`` so both systems share identical
tools and inputs; this module is a thin entry point used by agent_eval.py and tests.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _paths import ensure_backend_path  # noqa: E402

ensure_backend_path()

from agent_eval import run_one  # noqa: E402


def run_baseline(ctx, truth, case, clip_id, settings, recognizers):
    from app.agent.planner import RulePlanner

    return run_one(ctx, truth, case, clip_id, "baseline", settings, recognizers, RulePlanner())
