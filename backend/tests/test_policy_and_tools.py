import pytest
from conftest import FakeRecognizer

from app.agent import policies
from app.agent.state import ActionRecord
from app.agent.tools import core as T
from app.harness.executor import ToolError
from app.models.schemas import Candidate, RecognitionResult


def attempt(i, cands, calibrated=True, mirrored=False, sampling="uniform", segment=(0, 49), novelty=0.5, method="landmark_classifier"):
    return RecognitionResult(attempt_id=f"r{i}", method=method, candidate_signs=[Candidate(label=lbl, score=s) for lbl, s in cands],
                             model_version="t", calibrated=calibrated, novelty=novelty, segment=list(segment), mirrored=mirrored, sampling=sampling)


def assess(rc):
    return policies.assess(rc.state, media_kind=rc.media.kind, has_frames=True, methods=rc.method_status())


def setup(run_context, quality=None):
    rc = run_context({"landmark_classifier": FakeRecognizer({(False, "uniform"): [("HELLO", 0.9)]})})
    rc.state.quality = quality or {"hand_visibility": 0.95, "issues": [], "motion_coverage": 1.0}
    return rc


def test_accept_single_confident_attempt(run_context):
    rc = setup(run_context)
    rc.state.attempts = [attempt(1, [("HELLO", 0.9), ("GOOD", 0.05)])]
    a = assess(rc)
    assert a.level == "accept" and a.accept_label == "HELLO" and "finalize_interpretation" in a.allowed


def test_borderline_gathers_evidence(run_context):
    rc = setup(run_context)
    rc.state.attempts = [attempt(1, [("HELLO", 0.55), ("GOOD", 0.3)])]
    a = assess(rc)
    assert a.level == "gather" and "finalize_interpretation" not in a.allowed
    assert a.recommended[0].action in ("inspect_segment", "run_recognition")


def test_reprocessed_result_must_be_reproduced(run_context):
    rc = setup(run_context)
    rc.state.attempts = [attempt(1, [("HELLO", 0.5), ("GOOD", 0.3)]), attempt(2, [("HELLO", 0.92), ("GOOD", 0.03)], segment=(5, 40))]
    ok, unmet = policies.acceptance(rc.state, policies.summarize_evidence(rc.state))
    assert not ok and any("reproduced" in u for u in unmet)
    rc.state.attempts.append(attempt(3, [("HELLO", 0.9), ("GOOD", 0.04)], segment=(5, 40), sampling="dense"))
    a = assess(rc)
    assert a.recommended[0].action == "compare_candidates" and a.recommended[0].args["attempt_ids"] == ["r2", "r3"]


def test_uncalibrated_scores_need_agreement(run_context):
    rc = setup(run_context)
    rc.state.attempts = [attempt(1, [("I_LOVE_YOU", 0.95)], calibrated=False, method="gesture_pretrained")]
    ok, unmet = policies.acceptance(rc.state, policies.summarize_evidence(rc.state))
    assert not ok and any("uncalibrated" in u for u in unmet)


def test_novel_input_tries_mirroring_first(run_context):
    rc = setup(run_context)
    rc.state.attempts = [attempt(1, [("WATER", 0.97)], novelty=2.5)]
    a = assess(rc)
    assert a.level == "gather" and a.recommended[0].action == "run_recognition" and a.recommended[0].args["mirrored"] is True


def test_no_hands_abstains_after_reinspection(run_context):
    rc = setup(run_context, {"hand_visibility": 0.0, "issues": ["no_hands_detected"]})
    a = assess(rc)
    assert a.level == "gather" and a.recommended[0].action == "inspect_frames"
    rc.state.actions.append(ActionRecord(iteration=1, action="inspect_frames", ok=True, summary="", planner="rule"))
    a = assess(rc)
    assert a.level == "abstain" and a.abstain_code == "no_hands_detected"


def test_clarify_when_ambiguous_and_budget_low(run_context):
    rc = setup(run_context)
    rc.state.attempts = [attempt(1, [("THANK_YOU", 0.48), ("GOOD", 0.4)])]
    rc.state.budget.iterations_used = rc.state.budget.max_iterations - 1
    a = assess(rc)
    assert a.level == "clarify" and set(a.recommended[0].args["options"]) == {"THANK_YOU", "GOOD"}


def test_finalize_tool_rejects_unsupported_labels(run_context):
    rc = setup(run_context)
    rc.state.attempts = [attempt(1, [("HELLO", 0.55), ("GOOD", 0.3)])]
    with pytest.raises(ToolError) as e:
        T.finalize_interpretation(rc, T.FinalizeIn(label="HELLO", justification="x"))
    assert e.value.code == "policy_rejected"
    with pytest.raises(ToolError) as e:
        T.finalize_interpretation(rc, T.FinalizeIn(label="BANANA", justification="x"))
    assert e.value.code == "unsupported_label"


def test_clarification_options_must_come_from_evidence(run_context):
    rc = setup(run_context)
    rc.state.attempts = [attempt(1, [("THANK_YOU", 0.48), ("GOOD", 0.4)])]
    with pytest.raises(ToolError):
        T.request_clarification(rc, T.ClarifyIn(options=["PIZZA"], reason="x"))
    out = T.request_clarification(rc, T.ClarifyIn(options=["THANK_YOU", "GOOD"], reason="x"))
    assert [o.label for o in out.options] == ["THANK_YOU", "GOOD"]


def test_compare_rejects_mixed_methods(run_context):
    rc = setup(run_context)
    rc.state.attempts = [attempt(1, [("HELLO", 0.6)]), attempt(2, [("HELLO", 0.9)], method="gesture_pretrained", calibrated=False)]
    with pytest.raises(ToolError) as e:
        T.compare_candidates(rc, T.CompareIn(attempt_ids=["r1", "r2"]))
    assert e.value.code == "mixed_methods"


def test_inspect_frames_recovers_low_confidence_detections(run_context, synthetic_ctx):
    ctx = synthetic_ctx(case="poor_lighting")
    rc = run_context({"landmark_classifier": FakeRecognizer({(False, "uniform"): [("HELLO", 0.9)]})}, ctx)
    T.check_input_quality(rc, T.QualityIn())
    before = rc.state.quality = T.check_input_quality(rc, T.QualityIn()).report
    out = T.inspect_frames(rc, T.InspectFramesIn(min_confidence=0.3, density="all"))
    assert out.frames_gained_hands > 0 and out.hand_visibility_after > before["hand_visibility"]
