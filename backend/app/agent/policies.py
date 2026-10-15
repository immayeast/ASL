"""Explicit uncertainty policy: when to accept, gather evidence, ask, or abstain.

The policy never produces an interpretation by itself. It (1) summarizes the
recognition evidence, (2) states which actions are *permitted* in the current
state, and (3) recommends evidence-gathering steps. The planner (LLM or local
rule planner) chooses among permitted actions; ``finalize_interpretation`` is only
permitted for a label that meets the acceptance criteria below.

Scores from calibrated heads are treated as probabilities. Uncalibrated scores
(e.g. MediaPipe gesture scores) are only accepted with stricter, multi-attempt
agreement. LLM self-reported confidence is never used.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ..models.schemas import RecognitionResult
from .state import AgentState

ACCEPT_PROB = 0.70  # calibrated top-1 probability needed to accept
ACCEPT_MARGIN = 0.25  # top-1 minus top-2
ACCEPT_PROB_POOR_QUALITY = 0.82  # when the input has quality issues
UNCALIBRATED_ACCEPT = 0.80  # mean score across >= 2 agreeing attempts
MIN_AGREEMENT = 0.66
NOVELTY_LIMIT = 1.2  # 1.0 = 95th percentile of held-out in-vocabulary novelty; above the limit input looks unlike training data
CLARIFY_MIN_TOP = 0.30
CLARIFY_OPTION_MIN = 0.15
MIN_HAND_VISIBILITY = 0.35

POLICY_TEXT = f"""Acceptance: a calibrated top-1 probability >= {ACCEPT_PROB} with margin >= {ACCEPT_MARGIN} over the runner-up
(>= {ACCEPT_PROB_POOR_QUALITY} if the input has quality issues), novelty <= {NOVELTY_LIMIT}, and hands visible in >= {int(MIN_HAND_VISIBILITY*100)}% of frames.
If several recognition attempts exist they must be combined with compare_candidates first; the consensus must agree (>= {int(MIN_AGREEMENT*100)}% of attempts share the top label).
Uncalibrated scores need >= 2 agreeing attempts with mean >= {UNCALIBRATED_ACCEPT}.
Gather more evidence when below the bar and a useful, untried action exists. Ask the signer to clarify when 1-3 plausible candidates remain
(top >= {CLARIFY_MIN_TOP}). Abstain when there is no usable evidence, the input looks unlike any supported sign, or the budget is exhausted."""


@dataclass
class Recommendation:
    action: str
    args: dict[str, Any]
    why: str

    def as_dict(self) -> dict:
        return {"action": self.action, "args": self.args, "why": self.why}


@dataclass
class Evidence:
    source: str  # "none" | "single_attempt" | "comparison"
    top_label: str | None = None
    top_score: float = 0.0
    margin: float = 0.0
    calibrated: bool = False
    agreement: float | None = None
    n_attempts: int = 0
    novelty: float | None = None
    candidates: list[dict] = field(default_factory=list)
    attempt_ids: list[str] = field(default_factory=list)
    is_demo: bool = False

    def as_dict(self) -> dict:
        return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in self.__dict__.items()}


@dataclass
class Assessment:
    level: str  # accept | gather | clarify | abstain
    reasons: list[str]
    evidence: Evidence
    allowed: list[str]
    recommended: list[Recommendation]
    accept_label: str | None = None
    abstain_code: str | None = None

    def as_dict(self) -> dict:
        return {
            "level": self.level,
            "reasons": self.reasons,
            "evidence": self.evidence.as_dict(),
            "allowed_actions": self.allowed,
            "recommended": [r.as_dict() for r in self.recommended],
            "accept_label": self.accept_label,
        }


def _valid(attempts: list[RecognitionResult]) -> list[RecognitionResult]:
    return [a for a in attempts if a.candidate_signs]


def variant(a: RecognitionResult) -> tuple:
    return (a.method, a.mirrored, tuple(a.segment or []))


def best_attempt(state: AgentState) -> RecognitionResult | None:
    valid = _valid(state.attempts)
    if not valid:
        return None
    return max(valid, key=lambda a: (a.calibrated, a.candidate_signs[0].score, state.attempts.index(a)))


def variant_group(state: AgentState, a: RecognitionResult) -> list[RecognitionResult]:
    return [x for x in _valid(state.attempts) if variant(x) == variant(a)]


def summarize_evidence(state: AgentState) -> Evidence:
    valid = _valid(state.attempts)
    if not valid:
        return Evidence(source="none")
    comp = state.comparison
    if comp and comp.get("n_attempts", 0) >= 2 and comp.get("covers_latest"):
        c = comp["consensus"]
        return Evidence(
            source="comparison",
            top_label=c[0]["label"] if c else None,
            top_score=c[0]["score"] if c else 0.0,
            margin=(c[0]["score"] - (c[1]["score"] if len(c) > 1 else 0.0)) if c else 0.0,
            calibrated=comp["calibrated"],
            agreement=comp["agreement"],
            n_attempts=comp["n_attempts"],
            novelty=comp.get("max_novelty"),
            candidates=c[:5],
            attempt_ids=comp["attempt_ids"],
            is_demo=comp.get("is_demo", False),
        )
    a = best_attempt(state)
    cs = a.candidate_signs
    return Evidence(
        source="single_attempt",
        top_label=cs[0].label,
        top_score=cs[0].score,
        margin=cs[0].score - (cs[1].score if len(cs) > 1 else 0.0),
        calibrated=a.calibrated,
        n_attempts=len(valid),
        novelty=a.novelty,
        candidates=[c.model_dump() for c in cs[:5]],
        attempt_ids=[a.attempt_id],
        is_demo=a.is_demo,
    )


def _visibility(state: AgentState) -> float | None:
    for a in reversed(state.attempts):
        if a.is_demo and "hand_visibility" in a.quality:
            return float(a.quality["hand_visibility"])
    if state.quality is not None:
        return float(state.quality.get("hand_visibility", 0.0))
    return None


def acceptance(state: AgentState, ev: Evidence) -> tuple[bool, list[str]]:
    """Return (meets_bar, reasons_not_met)."""
    unmet: list[str] = []
    if ev.top_label is None:
        return False, ["no recognition candidates"]
    quality_issues = [i for i in (state.quality or {}).get("issues", []) if i != "little_hand_motion"]
    vis = _visibility(state)
    if vis is not None and vis < MIN_HAND_VISIBILITY:
        unmet.append(f"hands visible in only {vis:.0%} of processed frames")
    if ev.novelty is not None and ev.novelty > NOVELTY_LIMIT:
        unmet.append(f"input is unlike the training examples (novelty {ev.novelty:.2f} > {NOVELTY_LIMIT})")
    valid_same_method = ev.n_attempts
    if ev.source == "single_attempt" and valid_same_method > 1:
        unmet.append("the input was reprocessed; the best result must be reproduced by >= 2 attempts and combined with compare_candidates")
    if ev.calibrated:
        bar = ACCEPT_PROB_POOR_QUALITY if quality_issues else ACCEPT_PROB
        if ev.top_score < bar:
            unmet.append(f"top probability {ev.top_score:.2f} < {bar:.2f}")
        if ev.margin < ACCEPT_MARGIN:
            unmet.append(f"margin {ev.margin:.2f} < {ACCEPT_MARGIN}")
    else:
        if ev.source != "comparison" or ev.n_attempts < 2:
            unmet.append("scores are uncalibrated; need >= 2 agreeing attempts combined with compare_candidates")
        elif ev.top_score < UNCALIBRATED_ACCEPT:
            unmet.append(f"uncalibrated mean score {ev.top_score:.2f} < {UNCALIBRATED_ACCEPT}")
    if ev.agreement is not None and ev.agreement < MIN_AGREEMENT:
        unmet.append(f"attempts disagree (agreement {ev.agreement:.0%})")
    return (not unmet), unmet


def assess(state: AgentState, *, media_kind: str, has_frames: bool, methods: dict[str, dict]) -> Assessment:
    ev = summarize_evidence(state)
    budget = state.budget
    ok, unmet = acceptance(state, ev)
    allowed = ["abstain", "check_input_quality"]
    rec: list[Recommendation] = []
    reasons: list[str] = []

    can_recognize = budget.recognition_runs_left > 0 and any(m["available"] for m in methods.values())
    if can_recognize:
        allowed.append("run_recognition")
    if media_kind == "video" and has_frames:
        allowed += ["inspect_frames", "inspect_segment"]
    if len(_valid(state.attempts)) >= 2:
        allowed.append("compare_candidates")
    plausible = [c for c in ev.candidates if c["score"] >= CLARIFY_OPTION_MIN][:3]
    if budget.clarifications_left > 0 and plausible and ev.top_score >= CLARIFY_MIN_TOP:
        allowed.append("request_clarification")
    if ok:
        allowed.append("finalize_interpretation")
        reasons.append(f"{ev.top_label} meets the acceptance bar ({ev.source}, score {ev.top_score:.2f}, margin {ev.margin:.2f})")
        rec.append(Recommendation("finalize_interpretation", {"label": ev.top_label}, "evidence meets the acceptance policy"))
        return Assessment("accept", reasons, ev, sorted(set(allowed)), rec, accept_label=ev.top_label)

    reasons += unmet
    last_turn = budget.iterations_left <= 1
    vis = _visibility(state)
    valid = _valid(state.attempts)

    best = best_attempt(state)
    group = variant_group(state, best) if best else []
    prefer_mirrored = bool(best and best.mirrored)

    # ---- evidence-gathering options (each tried at most once) -------------------------
    if not last_turn:
        if media_kind == "video" and has_frames and (vis is None or vis < 0.6) and not state.tried("inspect_frames"):
            rec.append(Recommendation("inspect_frames", {"min_confidence": 0.3, "density": "all"},
                                      "hands were missed in many frames; re-run detection on every frame at a lower confidence threshold"))
        if media_kind == "video" and has_frames and not state.tried("inspect_segment") and (vis or 0) > 0:
            rec.append(Recommendation("inspect_segment", {}, "locate the active signing segment and exclude idle frames"))
        novel_now = ev.novelty is not None and ev.novelty > NOVELTY_LIMIT
        if can_recognize and valid and novel_now and not state.tried("run_recognition", mirrored=True):
            # Unfamiliar input: the most common benign cause is a left-hand-dominant signer.
            rec.insert(0, Recommendation("run_recognition", {"method": "auto", "mirrored": True},
                                         "input looks unlike the training data; test whether the signer is left-hand dominant"))
        if can_recognize:
            last = state.attempts[-1] if state.attempts else None
            seg_changed = state.active_segment is not None and (last is None or last.segment != state.active_segment) \
                and not state.ran_after("inspect_segment", "run_recognition")
            gained = any(i.get("frames_gained_hands", 0) > 0 for i in state.inspections if not i.get("used"))
            transient = bool(state.tool_failures) and state.tool_failures[-1].get("tool") == "run_recognition" \
                and state.tool_failures[-1].get("code") == "timeout"
            if seg_changed or gained or (not valid and transient):
                rec.append(Recommendation("run_recognition", {"method": "auto", "mirrored": prefer_mirrored},
                                          "new evidence (segment or additional detections) has not been recognized yet"))
            if best and len(valid) >= 2 and len(group) == 1 and best.candidate_signs[0].score >= 0.5 \
                    and media_kind == "video" and not state.tried("run_recognition", mirrored=best.mirrored, sampling="dense"):
                rec.append(Recommendation("run_recognition", {"method": "auto", "mirrored": best.mirrored, "sampling": "dense"},
                                          f"reproduce the best result ({best.candidate_signs[0].label}) with denser sampling before accepting it"))
            if valid and not state.tried("run_recognition", mirrored=True) and not novel_now:
                rec.append(Recommendation("run_recognition", {"method": "auto", "mirrored": True},
                                          "re-run with the image mirrored in case the signer is left-hand dominant"))
            if valid and media_kind == "video" and not state.tried("run_recognition", sampling="dense"):
                rec.append(Recommendation("run_recognition", {"method": "auto", "mirrored": prefer_mirrored, "sampling": "dense"},
                                          "re-run with denser temporal sampling to check stability"))
            alt = [m for m, st in methods.items() if st["available"] and st.get("supports_input") and not state.tried("run_recognition", method=m)
                   and m not in {a.method for a in state.attempts}]
            if alt and valid:
                rec.append(Recommendation("run_recognition", {"method": alt[0]}, f"cross-check with another supported method ({alt[0]})"))
    if len(group) >= 2 and not (state.comparison and state.comparison.get("covers_latest")):
        rec.insert(0, Recommendation("compare_candidates", {"attempt_ids": [a.attempt_id for a in group]},
                                     "combine the repeated attempts of the best variant into a consensus before deciding"))

    if not valid:
        code = "no_evidence"
        if vis == 0:
            code = "no_hands_detected"
        elif not any(m["available"] and m.get("supports_input") for m in methods.values()):
            code = "no_recognizer_for_input"
        gather = [r for r in rec if r.action in ("inspect_frames", "inspect_segment", "run_recognition")]
        if gather and not last_turn and code != "no_recognizer_for_input":
            return Assessment("gather", reasons + ["no usable recognition result yet"], ev, sorted(set(allowed)), gather)
        return Assessment("abstain", reasons + ["no usable recognition result"], ev, sorted(set(allowed)),
                          [Recommendation("abstain", {"code": code}, "no supported evidence to interpret")], abstain_code=code)

    novel = ev.novelty is not None and ev.novelty > NOVELTY_LIMIT
    if rec and not last_turn:
        return Assessment("gather", reasons, ev, sorted(set(allowed)), rec)
    # On the final decision, a comparison is only worth it if it could still reach the bar.
    if last_turn and rec and rec[0].action == "compare_candidates" and best is not None \
            and best.candidate_signs[0].score >= (ACCEPT_PROB if best.calibrated else UNCALIBRATED_ACCEPT):
        return Assessment("gather", reasons, ev, sorted(set(allowed)), rec[:1])
    if "request_clarification" in allowed and not novel:
        opts = [c["label"] for c in plausible]
        rec = [Recommendation("request_clarification", {"options": opts}, "evidence is plausible but below the acceptance bar; ask the signer")]
        return Assessment("clarify", reasons, ev, sorted(set(allowed)), rec)
    code = "possibly_unsupported_sign" if novel else ("low_confidence" if ev.top_score < CLARIFY_MIN_TOP else "ambiguous")
    return Assessment("abstain", reasons, ev, sorted(set(allowed)),
                      [Recommendation("abstain", {"code": code}, "evidence remains insufficient")], abstain_code=code)
