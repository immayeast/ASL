"""Agent session state (session memory). Serialized to SQLite after every step so a
run can be inspected while in progress and resumed after clarification."""
from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from ..models.schemas import ClarificationOutcome, Outcome, RecognitionResult


class Budget(BaseModel):
    max_iterations: int
    iterations_used: int = 0
    max_recognition_runs: int
    recognition_runs_used: int = 0
    max_clarifications: int
    clarifications_used: int = 0
    request_timeout_s: float

    @property
    def iterations_left(self) -> int:
        return max(0, self.max_iterations - self.iterations_used)

    @property
    def recognition_runs_left(self) -> int:
        return max(0, self.max_recognition_runs - self.recognition_runs_used)

    @property
    def clarifications_left(self) -> int:
        return max(0, self.max_clarifications - self.clarifications_used)

    def public(self) -> dict:
        return {
            "iterations_used": self.iterations_used,
            "iterations_left": self.iterations_left,
            "max_iterations": self.max_iterations,
            "recognition_runs_used": self.recognition_runs_used,
            "recognition_runs_left": self.recognition_runs_left,
            "clarifications_left": self.clarifications_left,
        }


class ActionRecord(BaseModel):
    iteration: int
    action: str
    args: dict[str, Any] = Field(default_factory=dict)
    ok: bool
    summary: str
    planner: str


class AgentState(BaseModel):
    session_id: str
    mode: str = "agent"
    phase: str = "RECEIVE_INPUT"
    input: dict[str, Any] = Field(default_factory=dict)
    budget: Budget
    available_methods: dict[str, dict] = Field(default_factory=dict)
    demo_scenario: str | None = None
    quality: dict[str, Any] | None = None
    segments: list[dict[str, Any]] = Field(default_factory=list)
    active_segment: list[int] | None = None
    inspections: list[dict[str, Any]] = Field(default_factory=list)
    attempts: list[RecognitionResult] = Field(default_factory=list)
    comparison: dict[str, Any] | None = None
    tool_failures: list[dict[str, Any]] = Field(default_factory=list)
    actions: list[ActionRecord] = Field(default_factory=list)
    current_action: str | None = None
    pending_clarification: ClarificationOutcome | None = None
    outcome: Outcome | None = None
    planner: str | None = None
    feedback: dict[str, Any] | None = None
    run_count: int = 0
    metrics: dict[str, Any] = Field(default_factory=dict)

    @property
    def is_demo(self) -> bool:
        return any(a.is_demo for a in self.attempts)

    def tried(self, action: str, **match: Any) -> bool:
        for a in self.actions:
            if a.action == action and all(a.args.get(k) == v for k, v in match.items()):
                return True
        return False

    def ran_after(self, first: str, then: str) -> bool:
        """True if ``then`` was attempted after the most recent ``first``."""
        idx = [i for i, a in enumerate(self.actions) if a.action == first]
        if not idx:
            return False
        return any(a.action == then for a in self.actions[idx[-1] + 1 :])
