from conftest import FakeRecognizer

from app.agent.controller import AgentController
from app.agent.planner import Decision, LLMPlanner, RulePlanner
from app.agent.tools.core import build_registry
from app.harness.executor import ToolExecutor
from app.harness.tracing import Tracer
from app.llm.providers import LLMProvider, ProviderError, ToolCall
from app.models.schemas import ClarificationIn


def controller(planner=None):
    reg = build_registry()
    return AgentController(reg, ToolExecutor(reg, 5.0), planner or RulePlanner(), Tracer("t"))


def test_clear_sign_accepted_in_one_decision(run_context):
    rc = run_context({"landmark_classifier": FakeRecognizer({(False, "uniform"): [("HELLO", 0.93), ("GOOD", 0.04)]})})
    ctl = controller()
    s = ctl.run(rc)
    assert s.outcome.type == "accepted" and s.outcome.label == "HELLO" and s.outcome.english == "Hello"
    assert s.budget.iterations_used == 1
    kinds = [e.kind for e in ctl.tracer.events]
    assert {"phase", "observation", "decision", "tool_call", "tool_result"} <= set(kinds)
    phases = [e.phase for e in ctl.tracer.events if e.kind == "phase"]
    assert phases[:5] == ["RECEIVE_INPUT", "VALIDATE_INPUT", "EXTRACT_FEATURES", "INITIAL_RECOGNITION", "AGENT_EVALUATION"]
    assert phases[-1] == "PRESENT_RESULT"


def test_left_handed_signer_recovered_by_mirroring(run_context):
    fake = FakeRecognizer({(False, "uniform"): [("WATER", 0.6), ("HELLO", 0.3)], (True, "uniform"): [("HELLO", 0.95), ("WATER", 0.02)]},
                          novelty=lambda mirrored: 0.6 if mirrored else 2.4)
    rc = run_context({"landmark_classifier": fake})
    s = controller().run(rc)
    assert s.outcome.type == "accepted" and s.outcome.label == "HELLO"
    assert any(a.mirrored for a in s.attempts)
    assert s.budget.iterations_used <= 5


def test_ambiguous_leads_to_clarification_and_resume(run_context):
    fake = FakeRecognizer({(False, "uniform"): [("THANK_YOU", 0.48), ("GOOD", 0.41)], (True, "uniform"): [("GOOD", 0.45), ("THANK_YOU", 0.43)]})
    rc = run_context({"landmark_classifier": fake})
    ctl = controller()
    s = ctl.run(rc)
    assert s.outcome.type == "clarification"
    assert {o.label for o in s.outcome.options} >= {"THANK_YOU", "GOOD"}
    s = ctl.resume_clarification(rc, ClarificationIn(choice="select", label="GOOD"))
    assert s.outcome.type == "accepted" and s.outcome.label == "GOOD" and s.outcome.confirmed_by_signer


def test_clarification_none_of_these_abstains(run_context):
    fake = FakeRecognizer({(False, "uniform"): [("THANK_YOU", 0.48), ("GOOD", 0.41)]})
    rc = run_context({"landmark_classifier": fake})
    ctl = controller()
    ctl.run(rc)
    s = ctl.resume_clarification(rc, ClarificationIn(choice="none_of_these"))
    assert s.outcome.type == "abstained" and s.outcome.code == "signer_rejected_candidates"


def test_low_confidence_abstains(run_context):
    fake = FakeRecognizer({(False, "uniform"): [("NAME", 0.2), ("FRIEND", 0.18), ("MORE", 0.15)]}, novelty=2.5)
    s = controller().run(run_context({"landmark_classifier": fake}))
    assert s.outcome.type == "abstained"
    assert s.outcome.best_guess is not None  # shown as unverified context only


def test_unsupported_vocabulary_is_never_accepted(run_context):
    fake = FakeRecognizer({(False, "uniform"): [("NAME", 0.91), ("FRIEND", 0.05)]}, novelty=3.0)
    s = controller().run(run_context({"landmark_classifier": fake}))
    assert s.outcome.type != "accepted"


class Stubborn:
    """A planner that keeps asking for the same evidence; the harness must still terminate."""

    name = "stubborn"

    def plan(self, obs, assessment, tools):
        return Decision("check_input_quality", {}, "again", self.name)


def test_iteration_limit_is_enforced(run_context):
    fake = FakeRecognizer({(False, "uniform"): [("HELLO", 0.55), ("GOOD", 0.3)]})
    rc = run_context({"landmark_classifier": fake})
    ctl = controller(Stubborn())
    s = ctl.run(rc)
    assert s.budget.iterations_used == 5
    assert s.outcome.type == "abstained" and s.outcome.code == "budget_exhausted"
    assert len(fake.calls) == 1


def test_recovers_when_initial_recognition_fails(run_context):
    fake = FakeRecognizer({(False, "uniform"): [("HELLO", 0.93), ("GOOD", 0.04)]}, fail_first="hands lost")
    rc = run_context({"landmark_classifier": fake})
    s = controller().run(rc)
    assert s.tool_failures and s.tool_failures[0]["code"] == "insufficient_landmarks"
    assert s.outcome.type == "accepted" and s.outcome.label == "HELLO"


class FailingProvider(LLMProvider):
    name, model = "fake", "fake-model"

    def choose_tool(self, system, user, tools):
        raise ProviderError("network down")


class RogueProvider(LLMProvider):
    """Tries to finalize a label without evidence, then to call a tool that is not permitted."""

    name, model = "rogue", "rogue-model"

    def __init__(self):
        self.n = 0
        self.seen_tools = []

    def choose_tool(self, system, user, tools):
        self.n += 1
        self.seen_tools.append([t["name"] for t in tools])
        assert "video" not in user.lower() or '"kind": "video"' in user  # only metadata, no media payloads
        if self.n == 1:
            return ToolCall("finalize_interpretation", {"label": "PIZZA", "justification": "trust me"}, "", self.model, {})
        return ToolCall("abstain", {"code": "low_confidence", "reason": "insufficient", "justification": "low"}, "", self.model, {})


def test_llm_failure_falls_back_to_rule_planner(run_context):
    rc = run_context({"landmark_classifier": FakeRecognizer({(False, "uniform"): [("HELLO", 0.93), ("GOOD", 0.04)]})})
    ctl = controller(LLMPlanner(FailingProvider()))
    s = ctl.run(rc)
    assert s.outcome.type == "accepted"
    decisions = [e for e in ctl.tracer.events if e.kind == "decision"]
    assert "rule planner" in decisions[0].result["fallback_reason"]


def test_llm_cannot_finalize_unsupported_label(run_context):
    rc = run_context({"landmark_classifier": FakeRecognizer({(False, "uniform"): [("HELLO", 0.55), ("GOOD", 0.3)]})})
    prov = RogueProvider()
    s = controller(LLMPlanner(prov)).run(rc)
    # finalize was not offered (policy not met) so the rogue choice was replaced; nothing invented reaches the output
    assert "finalize_interpretation" not in prov.seen_tools[0]
    assert s.outcome.type != "accepted" or s.outcome.label == "HELLO"


def test_baseline_reports_top1_without_investigation(run_context):
    fake = FakeRecognizer({(False, "uniform"): [("THANK_YOU", 0.4), ("GOOD", 0.38)]})
    s = controller().run(run_context({"landmark_classifier": fake}), mode="baseline")
    assert s.outcome.type == "accepted" and s.outcome.label == "THANK_YOU" and s.budget.iterations_used == 0
    assert len(fake.calls) == 1
