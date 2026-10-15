from __future__ import annotations

import os
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

BACKEND = Path(__file__).resolve().parent.parent
REPO = BACKEND.parent
sys.path.insert(0, str(BACKEND))
sys.path.insert(0, str(REPO / "evaluation"))
os.environ.setdefault("ASL_DATA_DIR", str(Path(os.environ.get("TMPDIR", "/tmp")) / "aslb-test-default"))
os.environ["ASL_LLM_PROVIDER"] = "rule"

from app.agent.state import AgentState, Budget  # noqa: E402
from app.agent.tools.core import RunContext  # noqa: E402
from app.config import Settings  # noqa: E402
from app.models.schemas import Candidate, RecognitionResult  # noqa: E402
from app.vision.recognizer import Recognizer, load_vocabulary  # noqa: E402

DATA = BACKEND / "tests" / "data"
MEDIAPIPE_READY = (BACKEND / "assets" / "mediapipe" / "hand_landmarker.task").exists()


@pytest.fixture
def settings(tmp_path) -> Settings:
    s = Settings(data_dir=tmp_path / "data", demo_mode=True, llm_provider="rule", tool_timeout_s=5.0, request_timeout_s=30.0)
    s.model_dir.mkdir(parents=True, exist_ok=True)
    return s


@pytest.fixture
def vocab(settings):
    return load_vocabulary(str(settings.vocabulary_path))


class FakeRecognizer(Recognizer):
    """Deterministic mocked recognizer. ``script`` maps (mirrored, sampling) -> [(label, score)];
    missing keys fall back to (False, 'uniform')."""

    name = "landmark_classifier"
    description = "fake"

    def __init__(self, script, calibrated=True, novelty=0.5, fail_first: str | None = None, kinds=("video", "image")):
        self.script = script
        self.calibrated = calibrated
        self.novelty = novelty
        self.calls = []
        self.fail_first = fail_first
        self.kinds = kinds

    def status(self):
        return {"available": True, "reason": "ok", "model_version": "fake-v1"}

    def supports(self, kind):
        return kind in self.kinds

    def recognize(self, ctx, segment, *, mirrored, sampling, attempt_id):
        self.calls.append((mirrored, sampling, segment.start, segment.end))
        if self.fail_first and len(self.calls) == 1:
            from app.vision.features import InsufficientLandmarks

            raise InsufficientLandmarks(self.fail_first)
        key = (mirrored, sampling)
        cands = self.script.get(key) or self.script.get((mirrored, "uniform")) or self.script[(False, "uniform")]
        nov = self.novelty(mirrored) if callable(self.novelty) else self.novelty
        return RecognitionResult(attempt_id=attempt_id, method=self.name,
                                 candidate_signs=[Candidate(label=lbl, score=sc) for lbl, sc in cands],
                                 model_version="fake-v1", calibrated=self.calibrated, novelty=nov,
                                 segment=[segment.start, segment.end], mirrored=mirrored, sampling=sampling)


@pytest.fixture
def synthetic_ctx():
    import synthetic as S

    def make(label="HELLO", case="clear", seed=0):
        rng = np.random.default_rng(seed)
        signer = S.make_signer("T1", rng)
        return S.context_for(S.generate_clip(label, case, signer, rng))

    return make


def make_state(settings, kind="video") -> AgentState:
    budget = Budget(max_iterations=settings.agent_max_iterations, max_recognition_runs=settings.agent_max_recognition_runs,
                    max_clarifications=settings.agent_max_clarifications, request_timeout_s=settings.request_timeout_s)
    return AgentState(session_id="test", input={"kind": kind}, budget=budget)


@pytest.fixture
def run_context(settings, vocab, synthetic_ctx):
    def make(recognizers, ctx=None):
        ctx = ctx or synthetic_ctx()
        return RunContext(state=make_state(settings, ctx.kind), media=ctx, recognizers=recognizers, settings=settings, vocab=vocab)

    return make


def write_video(path: Path, frames: int = 20, fps: int = 15, size=(160, 120)) -> Path:
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    for i in range(frames):
        f = np.full((size[1], size[0], 3), 90, np.uint8)
        cv2.circle(f, (20 + i * 5, size[1] // 2), 12, (240, 240, 240), -1)
        w.write(f)
    w.release()
    return path


@pytest.fixture
def video_file(tmp_path) -> Path:
    return write_video(tmp_path / "clip.mp4")
