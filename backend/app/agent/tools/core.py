"""The agent's tools. Each has typed input/output models and operates only on the
run's in-memory evidence (no shell, no file system, no network)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

from pydantic import BaseModel, Field

from ...config import Settings
from ...harness.executor import ToolError
from ...harness.registry import ToolOutput, ToolRegistry, ToolSpec
from ...models.schemas import Candidate, RecognitionResult
from ...vision import preprocess as P
from ...vision.features import InsufficientLandmarks
from ...vision.recognizer import Recognizer, RecognizerUnavailable, english_for
from ...vision.types import MediaContext, Segment
from ..state import AgentState


@dataclass
class RunContext:
    state: AgentState
    media: MediaContext
    recognizers: dict[str, Recognizer]
    settings: Settings
    vocab: dict
    attempt_counter: int = 0
    extra: dict[str, Any] = field(default_factory=dict)

    def method_status(self) -> dict[str, dict]:
        out = {}
        for name, r in self.recognizers.items():
            st = r.status()
            out[name] = {
                "available": st["available"],
                "supports_input": bool(st["available"] and r.supports(self.media.kind)),
                "reason": st["reason"],
                "model_version": st.get("model_version"),
                "description": r.description,
            }
        return out

    def resolve_method(self, method: str) -> str:
        if method != "auto":
            return method
        status = self.method_status()
        order = ["sign_transformer", "landmark_classifier", "gesture_pretrained"]
        if self.state.demo_scenario and "demo_fixture" in status:
            order = ["demo_fixture"]
        for m in order:
            if status.get(m, {}).get("supports_input"):
                return m
        raise ToolError("no_recognizer", "No available recognizer supports this input. " +
                        "; ".join(f"{k}: {v['reason']}" for k, v in status.items()))

    def segment(self) -> Segment:
        if self.state.active_segment:
            a, b = self.state.active_segment
            return Segment(a, b, 0.0, 0.0)
        return Segment(0, self.media.n_frames - 1, 0.0, 0.0)


# ------------------------------------------------------------------ check_input_quality
class QualityIn(BaseModel):
    start_frame: int | None = Field(default=None, ge=0, description="Inclusive start frame; defaults to whole clip.")
    end_frame: int | None = Field(default=None, ge=0, description="Inclusive end frame; defaults to whole clip.")


class QualityOut(ToolOutput):
    report: dict[str, Any]


def check_input_quality(rc: RunContext, a: QualityIn) -> QualityOut:
    end = min(a.end_frame if a.end_frame is not None else rc.media.n_frames - 1, rc.media.n_frames - 1)
    start = min(a.start_frame or 0, end)
    if not rc.media.track:
        idx = P.uniform_indices(start, end, rc.settings.sample_frames)
        rc.media.merge(rc.media.detector.detect(idx, 0.5))
    rep = P.quality_report(rc.media, start, end)
    issues = ", ".join(rep["issues"]) or "none"
    return QualityOut(summary=f"hands visible in {rep['hand_visibility']:.0%} of {rep['frames_processed']} processed frames; issues: {issues}", report=rep)


# ------------------------------------------------------------------ inspect_frames
class InspectFramesIn(BaseModel):
    start_frame: int | None = Field(default=None, ge=0)
    end_frame: int | None = Field(default=None, ge=0)
    density: Literal["dense", "all"] = Field(default="all", description="'dense' = up to 48 frames, 'all' = every frame in range.")
    min_confidence: float = Field(default=0.3, ge=0.1, le=0.9, description="Hand detection confidence threshold for re-detection.")


class InspectFramesOut(ToolOutput):
    frames_processed: int
    frames_gained_hands: int
    hand_visibility_before: float
    hand_visibility_after: float
    range: list[int]


def inspect_frames(rc: RunContext, a: InspectFramesIn) -> InspectFramesOut:
    m = rc.media
    if m.kind != "video":
        raise ToolError("not_applicable", "inspect_frames applies to video input only.")
    seg = rc.segment()
    start = a.start_frame if a.start_frame is not None else seg.start
    end = min(a.end_frame if a.end_frame is not None else seg.end, m.n_frames - 1)
    if end < start:
        raise ToolError("invalid_range", f"end_frame {end} < start_frame {start}")
    before, _ = P.hand_presence(m, start, end)
    if a.density == "all":
        idx = list(range(start, end + 1))
    else:
        idx = P.uniform_indices(start, end, rc.settings.dense_sample_frames)
    # Re-detect frames not yet processed, plus processed frames with no hands at a lower threshold.
    todo = [i for i in idx if i not in m.track or (not m.track[i].hands and m.track[i].detection_confidence > a.min_confidence)]
    gained = m.merge(m.detector.detect(todo, a.min_confidence)) if todo else 0
    after, _ = P.hand_presence(m, start, end)
    rc.state.quality = P.quality_report(m)
    return InspectFramesOut(
        summary=f"re-examined {len(todo)} frames at confidence {a.min_confidence}; {gained} gained hand detections; visibility {before:.0%} -> {after:.0%}",
        frames_processed=len(todo), frames_gained_hands=gained,
        hand_visibility_before=round(before, 4), hand_visibility_after=round(after, 4), range=[start, end],
    )


# ------------------------------------------------------------------ inspect_segment
class InspectSegmentIn(BaseModel):
    segment_index: int | None = Field(default=None, ge=0, le=4, description="Select this candidate segment; default = highest motion energy.")
    trim: bool = Field(default=True, description="Tighten the segment to the frames that contain most of the motion.")


class InspectSegmentOut(ToolOutput):
    segments: list[dict[str, Any]]
    selected: dict[str, Any] | None


def inspect_segment(rc: RunContext, a: InspectSegmentIn) -> InspectSegmentOut:
    m = rc.media
    if m.kind != "video":
        raise ToolError("not_applicable", "inspect_segment applies to video input only.")
    segs = P.detect_segments(m)
    if not segs:
        raise ToolError("no_segments", "No frames with visible hands, so no signing segment could be located.")
    i = a.segment_index or 0
    if i >= len(segs):
        raise ToolError("invalid_segment", f"Only {len(segs)} segment(s) found.")
    chosen = P.trim_to_motion(m, segs[i]) if a.trim else segs[i]
    rc.state.segments = [s.as_dict() for s in segs]
    prev = rc.state.active_segment
    rc.state.active_segment = [chosen.start, chosen.end]
    return InspectSegmentOut(
        summary=f"found {len(segs)} segment(s); selected frames {chosen.start}-{chosen.end} (previous: {prev or 'whole clip'})",
        segments=rc.state.segments, selected=chosen.as_dict(),
    )


# ------------------------------------------------------------------ run_recognition
class RunRecognitionIn(BaseModel):
    method: Literal["auto", "sign_transformer", "landmark_classifier", "gesture_pretrained", "demo_fixture"] = "auto"
    mirrored: bool = Field(default=False, description="Mirror horizontally (for left-hand-dominant signers).")
    sampling: Literal["uniform", "dense"] = Field(default="uniform", description="'dense' adds landmark detections on more frames first.")


class RunRecognitionOut(ToolOutput):
    result: RecognitionResult


def run_recognition(rc: RunContext, a: RunRecognitionIn) -> RunRecognitionOut:
    if rc.state.budget.recognition_runs_left <= 0:
        raise ToolError("budget_exhausted", "Recognition run budget exhausted.")
    method = rc.resolve_method(a.method)
    rec = rc.recognizers.get(method)
    if rec is None or not rec.status()["available"]:
        raise ToolError("method_unavailable", f"Method '{method}' is not available.")
    if not rec.supports(rc.media.kind):
        raise ToolError("method_unsupported", f"Method '{method}' does not support {rc.media.kind} input.")
    seg = rc.segment()
    if a.sampling == "dense" and rc.media.kind == "video" and method != "demo_fixture":
        idx = P.uniform_indices(seg.start, seg.end, rc.settings.dense_sample_frames)
        todo = [i for i in idx if i not in rc.media.track]
        if todo:
            rc.media.merge(rc.media.detector.detect(todo, 0.5))
    rc.state.budget.recognition_runs_used += 1
    rc.attempt_counter += 1
    attempt_id = f"r{rc.attempt_counter}"
    for ins in rc.state.inspections:
        ins["used"] = True
    try:
        res = rec.recognize(rc.media, seg, mirrored=a.mirrored, sampling=a.sampling, attempt_id=attempt_id)
    except InsufficientLandmarks as e:
        raise ToolError("insufficient_landmarks", str(e)) from e
    except RecognizerUnavailable as e:
        raise ToolError("method_unavailable", str(e)) from e
    top = res.candidate_signs[0] if res.candidate_signs else None
    desc = f"{top.label} {top.score:.2f}" if top else "no supported sign candidates"
    return RunRecognitionOut(summary=f"{method}{' (mirrored)' if a.mirrored else ''}{' dense' if a.sampling == 'dense' else ''}: {desc}", result=res)


# ------------------------------------------------------------------ compare_candidates
class CompareIn(BaseModel):
    attempt_ids: list[str] | None = Field(default=None, description="Attempts to combine (same method); default = repeated attempts of the best variant (method, mirroring, segment).")


class CompareOut(ToolOutput):
    consensus: list[dict[str, Any]]
    agreement: float
    n_attempts: int
    attempt_ids: list[str]
    calibrated: bool
    max_novelty: float | None
    covers_latest: bool
    is_demo: bool


def compare_candidates(rc: RunContext, a: CompareIn) -> CompareOut:
    valid = [x for x in rc.state.attempts if x.candidate_signs]
    if a.attempt_ids:
        sel = [x for x in valid if x.attempt_id in set(a.attempt_ids)]
        missing = set(a.attempt_ids) - {x.attempt_id for x in sel}
        if missing:
            raise ToolError("unknown_attempts", f"Unknown or empty attempts: {sorted(missing)}")
    else:
        if not valid:
            raise ToolError("nothing_to_compare", "No recognition attempts with candidates.")
        from .. import policies

        sel = policies.variant_group(rc.state, policies.best_attempt(rc.state))
    if len(sel) < 2:
        raise ToolError("nothing_to_compare", "Need at least two attempts of the same variant to compare; reproduce the result first.")
    if len({x.method for x in sel}) > 1:
        raise ToolError("mixed_methods", "Scores from different methods are not on the same scale; compare one method at a time.")
    labels = {c.label for x in sel for c in x.candidate_signs}
    mean = {lbl: sum(next((c.score for c in x.candidate_signs if c.label == lbl), 0.0) for x in sel) / len(sel) for lbl in labels}
    ranked = sorted(mean.items(), key=lambda kv: -kv[1])
    tops = [x.candidate_signs[0].label for x in sel]
    agreement = tops.count(ranked[0][0]) / len(sel)
    nov = [x.novelty for x in sel if x.novelty is not None]
    consensus = [{"label": lbl, "score": round(sc, 4), "english": english_for(rc.vocab, lbl)} for lbl, sc in ranked[:5]]
    latest = valid[-1].attempt_id if valid else None
    return CompareOut(
        summary=f"consensus over {len(sel)} attempts: {ranked[0][0]} {ranked[0][1]:.2f}, agreement {agreement:.0%}",
        consensus=consensus, agreement=round(agreement, 4), n_attempts=len(sel),
        attempt_ids=[x.attempt_id for x in sel], calibrated=all(x.calibrated for x in sel),
        max_novelty=max(nov) if nov else None, covers_latest=latest in {x.attempt_id for x in sel},
        is_demo=any(x.is_demo for x in sel),
    )


# ------------------------------------------------------------------ terminal actions
class ClarifyIn(BaseModel):
    options: list[str] = Field(min_length=1, max_length=3, description="Candidate sign labels to offer the signer (from the evidence).")
    reason: str = Field(max_length=300)


class ClarifyOut(ToolOutput):
    question: str
    options: list[Candidate]


def request_clarification(rc: RunContext, a: ClarifyIn) -> ClarifyOut:
    from .. import policies

    if rc.state.budget.clarifications_left <= 0:
        raise ToolError("budget_exhausted", "Clarification already used for this request.")
    ev = policies.summarize_evidence(rc.state)
    scores = {c["label"]: c["score"] for c in ev.candidates}
    bad = [o for o in a.options if o not in scores]
    if bad:
        raise ToolError("unsupported_option", f"Options must come from recognition evidence; not found: {bad}")
    opts = [Candidate(label=o, score=round(scores[o], 4), english=english_for(rc.vocab, o)) for o in a.options]
    q = "Which sign did you mean?" if len(opts) > 1 else f"Did you sign '{opts[0].english or opts[0].label}'?"
    return ClarifyOut(summary=f"asked the signer to choose among {', '.join(a.options)}", question=q, options=opts)


class FinalizeIn(BaseModel):
    label: str = Field(max_length=64)
    justification: str = Field(max_length=400)


class FinalizeOut(ToolOutput):
    label: str
    english: str
    score: float
    calibrated: bool
    attempt_ids: list[str]
    alternatives: list[Candidate]


def finalize_interpretation(rc: RunContext, a: FinalizeIn) -> FinalizeOut:
    from .. import policies

    ev = policies.summarize_evidence(rc.state)
    ok, unmet = policies.acceptance(rc.state, ev)
    if a.label != ev.top_label:
        raise ToolError("unsupported_label", f"'{a.label}' is not the top supported candidate ({ev.top_label}). The interpreter may only output labels backed by evidence.")
    if not ok:
        raise ToolError("policy_rejected", "Acceptance policy not met: " + "; ".join(unmet))
    english = english_for(rc.vocab, a.label)
    if english is None:
        raise ToolError("unknown_label", f"'{a.label}' is not in the vocabulary.")
    alts = [Candidate(**c) for c in ev.candidates[1:4]]
    return FinalizeOut(summary=f"accepted {a.label} ('{english}')", label=a.label, english=english,
                       score=round(ev.top_score, 4), calibrated=ev.calibrated, attempt_ids=ev.attempt_ids, alternatives=alts)


class AbstainIn(BaseModel):
    code: Literal["no_hands_detected", "no_evidence", "no_recognizer_for_input", "low_confidence", "ambiguous",
                  "possibly_unsupported_sign", "poor_quality", "budget_exhausted", "tool_failures"] = "low_confidence"
    reason: str = Field(max_length=400)


class AbstainOut(ToolOutput):
    code: str
    reason: str


def abstain(rc: RunContext, a: AbstainIn) -> AbstainOut:
    return AbstainOut(summary=f"abstained ({a.code})", code=a.code, reason=a.reason)


DESCRIPTIONS = {
    "check_input_quality": "Measure brightness, sharpness, motion and hand visibility for the clip or a frame range.",
    "inspect_frames": "Re-run hand detection on more frames (or every frame) of the active range at a chosen confidence threshold. Use when hands were missed.",
    "inspect_segment": "Locate candidate signing segments (runs of frames with visible, moving hands) and select one as the active segment for recognition.",
    "run_recognition": "Run a sign recognizer on the active segment. Options: method, mirrored (left-hand-dominant signers), dense sampling.",
    "compare_candidates": "Combine several recognition attempts from one method into a consensus with agreement statistics. Required before accepting when more than one attempt exists.",
    "request_clarification": "Pause and ask the signer to choose among 1-3 candidate signs taken from the evidence, or to re-record. Ends this run.",
    "finalize_interpretation": "Accept the top supported candidate as the interpretation. Rejected by the harness unless the acceptance policy is met. Ends this run.",
    "abstain": "Decline to interpret because the evidence is insufficient. Ends this run.",
}


def build_registry() -> ToolRegistry:
    r = ToolRegistry()
    r.register(ToolSpec("check_input_quality", DESCRIPTIONS["check_input_quality"], QualityIn, QualityOut, check_input_quality))
    r.register(ToolSpec("inspect_frames", DESCRIPTIONS["inspect_frames"], InspectFramesIn, InspectFramesOut, inspect_frames))
    r.register(ToolSpec("inspect_segment", DESCRIPTIONS["inspect_segment"], InspectSegmentIn, InspectSegmentOut, inspect_segment))
    r.register(ToolSpec("run_recognition", DESCRIPTIONS["run_recognition"], RunRecognitionIn, RunRecognitionOut, run_recognition,
                        idempotent=False, consumes_recognition=True))
    r.register(ToolSpec("compare_candidates", DESCRIPTIONS["compare_candidates"], CompareIn, CompareOut, compare_candidates))
    r.register(ToolSpec("request_clarification", DESCRIPTIONS["request_clarification"], ClarifyIn, ClarifyOut, request_clarification,
                        terminal=True, max_retries=0))
    r.register(ToolSpec("finalize_interpretation", DESCRIPTIONS["finalize_interpretation"], FinalizeIn, FinalizeOut, finalize_interpretation,
                        terminal=True, max_retries=0))
    r.register(ToolSpec("abstain", DESCRIPTIONS["abstain"], AbstainIn, AbstainOut, abstain, terminal=True, max_retries=0))
    return r
