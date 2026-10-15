"""Bounded agent controller.

State machine (see docs/architecture.md):

RECEIVE_INPUT -> VALIDATE_INPUT -> EXTRACT_FEATURES -> INITIAL_RECOGNITION
  -> AGENT_EVALUATION (<= max_iterations decisions: observe -> assess -> plan -> act -> update)
       accept -> finalize | gather -> inspect/re-run -> re-evaluate | clarify -> pause | abstain
  -> PRESENT_RESULT  (COLLECT_FEEDBACK / SAVE_EVALUATION happen when the signer responds)

``mode="baseline"`` runs the same front half once and reports the top-1 candidate with no
investigation, clarification or abstention; it is the comparison system for evaluation.
"""
from __future__ import annotations

import logging
import time
from typing import Callable

from ..harness.executor import ToolExecutor, ToolResult
from ..harness.registry import ToolRegistry
from ..harness.tracing import Tracer
from ..models.schemas import (
    AbstainedOutcome,
    AcceptedOutcome,
    Candidate,
    ClarificationIn,
    ClarificationOutcome,
)
from . import policies
from .planner import Decision, RulePlanner
from .state import ActionRecord, AgentState
from .tools.core import RunContext

log = logging.getLogger(__name__)


class AgentController:
    def __init__(self, registry: ToolRegistry, executor: ToolExecutor, planner, tracer: Tracer,
                 persist: Callable[[AgentState], None] | None = None):
        self.registry = registry
        self.executor = executor
        self.planner = planner
        self.tracer = tracer
        self.persist = persist or (lambda s: None)

    # ------------------------------------------------------------------ helpers
    def _phase(self, rc: RunContext, phase: str, title: str, **kw) -> None:
        rc.state.phase = phase
        self.tracer.emit(phase, "phase", title, **kw)
        self.persist(rc.state)

    def _snapshot(self, s: AgentState) -> dict:
        ev = policies.summarize_evidence(s)
        return {
            "attempts": len(s.attempts),
            "active_segment": s.active_segment,
            "hand_visibility": (s.quality or {}).get("hand_visibility"),
            "evidence_top": ev.top_label,
            "evidence_score": round(ev.top_score, 4),
            "evidence_source": ev.source,
            "recognition_runs_left": s.budget.recognition_runs_left,
            "iterations_left": s.budget.iterations_left,
        }

    def _diff(self, before: dict, after: dict) -> dict:
        return {k: {"from": before[k], "to": after[k]} for k in after if before.get(k) != after[k]}

    def _call(self, rc: RunContext, tool: str, args: dict, *, phase: str, iteration: int | None, planner: str,
              justification: str, deadline: float) -> ToolResult:
        rc.state.current_action = tool
        self.tracer.emit(phase, "tool_call", f"Calling {tool}", action=tool, args=args, iteration=iteration, planner=planner,
                         justification=justification)
        self.persist(rc.state)
        before = self._snapshot(rc.state)
        res = self.executor.execute(rc, tool, args, deadline=deadline)
        self._apply(rc, res)
        after = self._snapshot(rc.state)
        rc.state.actions.append(ActionRecord(iteration=iteration or 0, action=tool, args=res.args, ok=res.ok,
                                             summary=res.output.summary if res.ok else f"failed: {res.error['code']}", planner=planner))
        self.tracer.emit(phase, "tool_result" if res.ok else "error",
                         (res.output.summary if res.ok else f"{tool} failed: {res.error.get('message')}"),
                         action=tool, result=res.as_dict(), state_changes=self._diff(before, after) or None,
                         duration_ms=round(res.duration_ms, 1), iteration=iteration, planner=planner)
        rc.state.current_action = None
        self.persist(rc.state)
        return res

    def _apply(self, rc: RunContext, res: ToolResult) -> None:
        s = rc.state
        if not res.ok:
            s.tool_failures.append({"tool": res.tool, **(res.error or {})})
            return
        out = res.output
        if res.tool == "check_input_quality":
            s.quality = out.report
        elif res.tool == "inspect_frames":
            s.inspections.append(out.model_dump())
        elif res.tool == "run_recognition":
            s.attempts.append(out.result)
            if s.comparison:
                s.comparison["covers_latest"] = False
        elif res.tool == "compare_candidates":
            s.comparison = out.model_dump()
        elif res.tool == "request_clarification":
            s.budget.clarifications_used += 1
            s.pending_clarification = ClarificationOutcome(question=out.question, options=out.options,
                                                           reason=res.args.get("reason", ""), is_demo=s.is_demo)
            s.outcome = s.pending_clarification
        elif res.tool == "finalize_interpretation":
            s.outcome = AcceptedOutcome(
                label=out.label, english=out.english, score=out.score, calibrated=out.calibrated, attempt_ids=out.attempt_ids,
                alternatives=out.alternatives, is_demo=s.is_demo, explanation=self._explain_accept(s),
            )
        elif res.tool == "abstain":
            ev = policies.summarize_evidence(s)
            s.outcome = AbstainedOutcome(
                code=out.code, reason=out.reason, suggestion=_suggestion(out.code, s), is_demo=s.is_demo,
                best_guess=Candidate(label=ev.top_label, score=round(ev.top_score, 4), english=_english(rc, ev.top_label)) if ev.top_label else None,
            )

    def _explain_accept(self, s: AgentState) -> str:
        steps = [a.action for a in s.actions if a.ok and a.action not in ("finalize_interpretation",)]
        ev = policies.summarize_evidence(s)
        basis = "a consensus of %d attempts" % ev.n_attempts if ev.source == "comparison" else "a single recognition attempt"
        return (f"Accepted from {basis} (score {ev.top_score:.2f}, margin {ev.margin:.2f}"
                f"{', calibrated' if ev.calibrated else ', uncalibrated'}) after: {', '.join(steps) or 'initial recognition'}.")

    def observation(self, rc: RunContext, a: policies.Assessment, iteration: int) -> dict:
        s = rc.state
        return {
            "iteration": iteration,
            "input": {k: s.input.get(k) for k in ("kind", "duration_s", "frame_count", "fps", "width", "height")},
            "quality": s.quality,
            "segments": s.segments,
            "active_segment": s.active_segment,
            "inspections": [{k: v for k, v in i.items() if k != "summary"} for i in s.inspections],
            "recognition_attempts": [
                {"attempt_id": x.attempt_id, "method": x.method, "calibrated": x.calibrated, "mirrored": x.mirrored,
                 "sampling": x.sampling, "segment": x.segment, "novelty": x.novelty,
                 "top_candidates": [{"label": c.label, "score": round(c.score, 4)} for c in x.candidate_signs[:3]]}
                for x in s.attempts
            ],
            "comparison": s.comparison and {k: s.comparison[k] for k in ("consensus", "agreement", "n_attempts", "attempt_ids", "covers_latest")},
            "methods": {k: {"available": v["available"], "supports_input": v["supports_input"]} for k, v in rc.method_status().items()},
            "tool_failures": s.tool_failures[-3:],
            "actions_so_far": [f"{x.action}({', '.join(f'{k}={v}' for k, v in x.args.items() if k not in ('justification', 'reason'))}) -> {x.summary}" for x in s.actions],
            "budget": s.budget.public(),
            "policy_assessment": a.as_dict(),
        }

    # ------------------------------------------------------------------ run
    def run(self, rc: RunContext, mode: str = "agent") -> AgentState:
        s = rc.state
        s.mode = mode
        s.run_count += 1
        s.outcome = None
        s.pending_clarification = None
        rc.extra["t0"] = time.monotonic()
        deadline = rc.extra["t0"] + s.budget.request_timeout_s
        planner_name = self.planner.name if mode == "agent" else "baseline"
        s.planner = planner_name

        self._phase(rc, "RECEIVE_INPUT", f"Received {s.input.get('kind')} input",
                    result={k: s.input.get(k) for k in ("kind", "mime", "size_bytes", "duration_s", "frame_count")})
        self._phase(rc, "VALIDATE_INPUT", "Input validated and decoded",
                    result={"frames": rc.media.n_frames, "fps": round(rc.media.fps, 2), "synthetic": rc.media.synthetic})
        s.available_methods = rc.method_status()
        self.tracer.emit("VALIDATE_INPUT", "observation", "Available recognizers",
                         result={k: {"available": v["available"], "supports_input": v["supports_input"], "reason": v["reason"]}
                                 for k, v in s.available_methods.items()})

        self._phase(rc, "EXTRACT_FEATURES", "Extracting frames and hand landmarks")
        self._call(rc, "check_input_quality", {}, phase="EXTRACT_FEATURES", iteration=None, planner="harness",
                   justification="every run starts with a quality check", deadline=deadline)

        self._phase(rc, "INITIAL_RECOGNITION", "Running initial recognition")
        self._call(rc, "run_recognition", {"method": "auto"}, phase="INITIAL_RECOGNITION", iteration=None, planner="harness",
                   justification="initial single-pass recognition", deadline=deadline)

        if mode == "baseline":
            return self._finish_baseline(rc)

        self._phase(rc, "AGENT_EVALUATION", "Agent evaluating evidence")
        self._loop(rc, deadline)
        return self._present(rc)

    def _loop(self, rc: RunContext, deadline: float) -> None:
        s = rc.state
        tools = self.registry.specs()
        while s.outcome is None and s.budget.iterations_left > 0:
            if time.monotonic() > deadline:
                self.tracer.emit("AGENT_EVALUATION", "policy", "Request time budget exhausted")
                break
            it = s.budget.iterations_used + 1
            a = policies.assess(s, media_kind=rc.media.kind, has_frames=rc.media.frames is not None or rc.media.synthetic,
                                methods=rc.method_status())
            obs = self.observation(rc, a, it)
            self.tracer.emit("AGENT_EVALUATION", "observation", f"Iteration {it}: evidence assessed as '{a.level}'",
                             iteration=it, result={"assessment": a.as_dict(), "budget": s.budget.public()})
            decision: Decision = self.planner.plan(obs, a, tools)
            if decision.action not in a.allowed:
                fb = RulePlanner().plan(obs, a, tools)
                fb.fallback_reason = f"'{decision.action}' is not permitted in this state"
                decision = fb
            s.budget.iterations_used += 1
            self.tracer.emit("AGENT_EVALUATION", "decision", f"Decided: {decision.action}", action=decision.action,
                             args=decision.args, justification=decision.justification, iteration=it, planner=decision.planner,
                             result=({"fallback_reason": decision.fallback_reason} if decision.fallback_reason else None) or
                                    ({"llm": decision.meta} if decision.meta else None))
            phase = "INSPECT_MORE_EVIDENCE" if decision.action in ("inspect_frames", "inspect_segment", "run_recognition",
                                                                  "check_input_quality", "compare_candidates") else "AGENT_EVALUATION"
            res = self._call(rc, decision.action, decision.args, phase=phase, iteration=it, planner=decision.planner,
                             justification=decision.justification, deadline=deadline)
            if not res.ok and decision.action == "finalize_interpretation":
                self.tracer.emit("AGENT_EVALUATION", "policy", "Harness rejected finalization", iteration=it, result=res.error)
            if phase == "INSPECT_MORE_EVIDENCE" and res.ok:
                self.tracer.emit("REEVALUATE", "phase", "Re-evaluating with new evidence", iteration=it)

        if s.outcome is None:
            # Budget exhausted: return the best supported result or abstain.
            a = policies.assess(s, media_kind=rc.media.kind, has_frames=False, methods=rc.method_status())
            if a.level == "accept":
                self._call(rc, "finalize_interpretation", {"label": a.accept_label, "justification": "budget exhausted; evidence meets policy"},
                           phase="AGENT_EVALUATION", iteration=None, planner="harness", justification="budget exhausted", deadline=time.monotonic() + 10)
            if s.outcome is None:
                self._call(rc, "abstain", {"code": "budget_exhausted", "reason": "The action budget ran out before the evidence met the acceptance bar. " + "; ".join(a.reasons[:2])},
                           phase="AGENT_EVALUATION", iteration=None, planner="harness", justification="budget exhausted", deadline=time.monotonic() + 10)

    def _present(self, rc: RunContext) -> AgentState:
        s = rc.state
        o = s.outcome
        title = {"accepted": f"Interpretation: {getattr(o, 'english', '')}", "clarification": "Waiting for the signer to clarify",
                 "abstained": "Abstained"}.get(o.type, o.type)
        s.metrics = {
            "tool_calls": len(s.actions),
            "agent_decisions": s.budget.iterations_used,
            "recognition_runs": s.budget.recognition_runs_used,
            "tool_failures": len(s.tool_failures),
            "latency_ms": round((time.monotonic() - rc.extra.get("t0", time.monotonic())) * 1000, 1),
        }
        self._phase(rc, "PRESENT_RESULT", title, result=o.model_dump())
        if o.type == "clarification":
            s.phase = "AWAITING_CLARIFICATION"
        self.persist(s)
        return s

    def _finish_baseline(self, rc: RunContext) -> AgentState:
        s = rc.state
        valid = [x for x in s.attempts if x.candidate_signs]
        if valid:
            top = valid[0].candidate_signs[0]
            s.outcome = AcceptedOutcome(
                label=top.label, english=top.english or top.label, score=round(top.score, 4), calibrated=valid[0].calibrated,
                attempt_ids=[valid[0].attempt_id], alternatives=valid[0].candidate_signs[1:4], is_demo=s.is_demo,
                explanation="Single-pass baseline: top-1 candidate reported without verification.",
            )
        else:
            err = s.tool_failures[-1] if s.tool_failures else {"code": "no_candidates", "message": "no candidates"}
            s.outcome = AbstainedOutcome(code="no_evidence", reason=f"Baseline recognition produced no candidates ({err.get('code')}).",
                                         is_demo=s.is_demo)
        return self._present(rc)

    # ------------------------------------------------------------------ clarification
    def resume_clarification(self, rc: RunContext, answer: ClarificationIn) -> AgentState:
        s = rc.state
        pending = s.pending_clarification
        if pending is None:
            raise ValueError("No clarification is pending for this session.")
        self.tracer.emit("RESUME_CLARIFICATION", "observation", "Signer answered the clarification",
                         result=answer.model_dump())
        if answer.choice == "select":
            opt = next((o for o in pending.options if o.label == answer.label), None)
            if opt is None:
                raise ValueError("The selected label was not one of the offered options.")
            s.outcome = AcceptedOutcome(
                label=opt.label, english=opt.english or opt.label, score=opt.score, calibrated=bool(s.attempts and s.attempts[-1].calibrated),
                attempt_ids=[a.attempt_id for a in s.attempts], confirmed_by_signer=True, is_demo=s.is_demo,
                alternatives=[o for o in pending.options if o.label != opt.label],
                explanation=f"The signer confirmed '{opt.english}' from the candidates offered (model score {opt.score:.2f}).",
            )
        elif answer.choice == "none_of_these":
            s.outcome = AbstainedOutcome(code="signer_rejected_candidates", reason="The signer indicated none of the candidates were correct.",
                                         suggestion="The sign may be outside the supported vocabulary. See the About page for supported signs.",
                                         is_demo=s.is_demo)
        else:
            s.outcome = AbstainedOutcome(code="rerecord_requested", reason="The signer chose to record the sign again.",
                                         suggestion="Upload or record a new clip for this session.", is_demo=s.is_demo)
        s.pending_clarification = None
        return self._present(rc)


def _english(rc: RunContext, label: str | None) -> str | None:
    from ..vision.recognizer import english_for

    return english_for(rc.vocab, label) if label else None


def _suggestion(code: str, s: AgentState) -> str | None:
    issues = (s.quality or {}).get("issues", [])
    tips = []
    if "too_dark" in issues:
        tips.append("add light in front of the signer")
    if "blurry" in issues or "fast_motion" in issues:
        tips.append("hold the camera steady and sign at a natural pace")
    if code in ("no_hands_detected",) or "low_hand_visibility" in issues:
        tips.append("keep both hands and the upper body in frame")
    if code in ("possibly_unsupported_sign", "no_recognizer_for_input"):
        tips.append("check the supported vocabulary on the About page")
    if code in ("ambiguous", "low_confidence"):
        tips.append("record the sign once more, clearly, from the front")
    return ("Try to " + ", ".join(tips) + ".") if tips else None
