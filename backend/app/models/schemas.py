"""Pydantic schemas shared by the API, harness and agent."""
from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Annotated, Any, Literal, Union

from pydantic import BaseModel, Field


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


# ---------------------------------------------------------------- recognition
class Candidate(BaseModel):
    label: str
    score: float = Field(ge=0.0, le=1.0)
    english: str | None = None


class RecognitionResult(BaseModel):
    """Structured output of one recognizer run. Scores come from the model; the
    ``calibrated`` flag says whether they were calibrated on held-out data."""

    attempt_id: str
    method: str
    candidate_signs: list[Candidate]
    quality: dict[str, Any] = Field(default_factory=dict)
    model_version: str
    calibrated: bool
    is_demo: bool = False
    novelty: float | None = Field(
        default=None, description="Distance to the nearest training example, scaled so that 1.0 = the 95th percentile seen for held-out in-vocabulary signers."
    )
    segment: list[int] | None = None
    mirrored: bool = False
    sampling: str = "uniform"
    notes: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------- outcomes
class AcceptedOutcome(BaseModel):
    type: Literal["accepted"] = "accepted"
    label: str
    english: str
    score: float
    calibrated: bool
    attempt_ids: list[str]
    confirmed_by_signer: bool = False
    is_demo: bool = False
    scope: Literal["isolated_sign"] = "isolated_sign"
    alternatives: list[Candidate] = Field(default_factory=list)
    explanation: str


class ClarificationOutcome(BaseModel):
    type: Literal["clarification"] = "clarification"
    question: str
    options: list[Candidate]
    allow_rerecord: bool = True
    reason: str
    is_demo: bool = False


class AbstainedOutcome(BaseModel):
    type: Literal["abstained"] = "abstained"
    code: str
    reason: str
    suggestion: str | None = None
    best_guess: Candidate | None = Field(default=None, description="Shown only as unverified context, never as the interpretation.")
    is_demo: bool = False


class FailedOutcome(BaseModel):
    type: Literal["failed"] = "failed"
    code: str
    message: str


Outcome = Annotated[
    Union[AcceptedOutcome, ClarificationOutcome, AbstainedOutcome, FailedOutcome], Field(discriminator="type")
]


# ---------------------------------------------------------------- sessions
class SessionStatus(str, Enum):
    created = "created"
    media_ready = "media_ready"
    queued = "queued"
    running = "running"
    awaiting_clarification = "awaiting_clarification"
    completed = "completed"
    failed = "failed"


class TraceEvent(BaseModel):
    seq: int
    ts: str
    phase: str
    kind: Literal["phase", "observation", "decision", "tool_call", "tool_result", "policy", "state_change", "final", "error"]
    title: str
    action: str | None = None
    args: dict[str, Any] | None = None
    result: dict[str, Any] | None = None
    justification: str | None = None
    state_changes: dict[str, Any] | None = None
    duration_ms: float | None = None
    iteration: int | None = None
    planner: str | None = None


class FeedbackIn(BaseModel):
    verdict: Literal["correct", "incorrect", "unsure"]
    corrected_label: str | None = Field(default=None, max_length=64)
    allow_evaluation_use: bool = True


class ClarificationIn(BaseModel):
    choice: Literal["select", "none_of_these", "rerecord"]
    label: str | None = Field(default=None, max_length=64)


class CreateSessionIn(BaseModel):
    retain_media: bool = Field(default=False, description="Explicit consent to keep the raw upload after processing.")
    demo_scenario: str | None = Field(default=None, max_length=64)


class InterpretIn(BaseModel):
    mode: Literal["agent", "baseline"] = "agent"


class SessionOut(BaseModel):
    id: str
    created_at: str
    updated_at: str
    status: SessionStatus
    mode: str | None = None
    input: dict[str, Any] | None = None
    outcome: Outcome | None = None
    model_version: str | None = None
    planner: str | None = None
    is_demo: bool = False
    retain_media: bool = False
    feedback: dict[str, Any] | None = None
    budget: dict[str, Any] | None = None
    current_action: str | None = None
    phase: str | None = None
    attempts: list[RecognitionResult] = Field(default_factory=list)
    metrics: dict[str, Any] | None = None
    demo_scenario: str | None = None
    error: dict[str, Any] | None = None


class SessionSummary(BaseModel):
    id: str
    created_at: str
    status: SessionStatus
    mode: str | None
    outcome_type: str | None
    label: str | None
    english: str | None
    model_version: str | None
    is_demo: bool
    feedback_verdict: str | None
    corrected_label: str | None
