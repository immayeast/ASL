"""Session orchestration: create sessions, attach media, run the agent in the background,
resume clarifications, record feedback, delete data, train and summarize evaluation."""
from __future__ import annotations

import logging
import shutil
import threading
import uuid
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from ..agent.controller import AgentController
from ..agent.conversation import ConversationAgent
from ..agent.planner import LLMPlanner, RulePlanner
from ..agent.signing import SignLibrary, extend_vocabulary
from ..agent.state import AgentState, Budget
from ..agent.tools.core import RunContext, build_registry
from ..config import Settings
from ..db.database import Database
from ..harness.executor import ToolExecutor
from ..harness.memory import EvaluationStore, FeedbackMemory, SampleStore, SessionStore
from ..harness.tracing import Tracer
from ..llm.providers import build_provider
from ..models.schemas import ClarificationIn, FeedbackIn, SessionStatus, utcnow
from ..vision import features as F
from ..vision import preprocess as P
from ..vision.features import InsufficientLandmarks
from ..vision.fingerspell import FingerspellReader, SpelledWords
from ..vision.recognizer import MODEL_FILE, build_recognizers, load_demo_scenarios, load_vocabulary
from ..vision.training import Sample, train_bundle
from . import media_service
from .conversation import ConversationSession
from .learning import PersonalLearning
from .live import LiveTranslator

log = logging.getLogger(__name__)


class NotFound(LookupError):
    pass


class Conflict(RuntimeError):
    pass


class InterpretationService:
    def __init__(self, settings: Settings, db: Database | None = None):
        self.settings = settings
        settings.data_dir.mkdir(parents=True, exist_ok=True)
        settings.media_dir.mkdir(parents=True, exist_ok=True)
        settings.model_dir.mkdir(parents=True, exist_ok=True)
        self.db = db or Database(settings.db_path)
        self.sessions = SessionStore(self.db)
        self.feedback = FeedbackMemory(self.db)
        self.samples = SampleStore(self.db)
        self.evaluations = EvaluationStore(self.db)
        self.registry = build_registry()
        self.executor = ToolExecutor(self.registry, settings.tool_timeout_s)
        self.vocab = load_vocabulary(str(settings.vocabulary_path))
        self.provider = build_provider(settings)
        self.conversation_provider = build_provider(settings, conversation=True)
        self._threads: dict[str, threading.Thread] = {}
        self._run_slots = threading.Semaphore(2)
        self._lock = threading.Lock()
        self.recognizer_factory = build_recognizers  # overridable in tests
        self.landmarker_factory = None  # overridable in tests (live frames without MediaPipe)
        self._live_slots = threading.BoundedSemaphore(settings.live_max_sessions)
        self.sign_library = SignLibrary(settings.sign_refs_dir)
        self.fingerspell = FingerspellReader(settings.assets_dir)
        self.spelled_words = SpelledWords(settings.data_dir / "spelled_words.json")
        from ..vision.sign_model import STORED_POINTS

        self.learning = PersonalLearning(settings.personal_dir, STORED_POINTS) if settings.learn_from_corrections else None

    # ------------------------------------------------------------------ helpers
    def planner(self):
        return LLMPlanner(self.provider) if self.provider else RulePlanner()

    def planner_info(self) -> dict:
        if self.provider is None:
            return {"planner": "rule", "provider": None, "model": None,
                    "data_sent": "none (local rule planner)"}
        return {"planner": f"llm:{self.provider.name}", "provider": self.provider.name, "model": self.provider.model,
                "data_sent": "numeric recognition evidence and vocabulary labels only; never video, images or landmarks"}

    def _require(self, sid: str) -> dict:
        row = self.sessions.get(sid)
        if row is None:
            raise NotFound(sid)
        return row

    def _session_dir(self, sid: str) -> Path:
        # sid is a server-generated uuid hex; never derived from user input
        return self.settings.media_dir / sid

    def new_state(self, sid: str, info: dict, demo_scenario: str | None, prior: dict | None = None) -> AgentState:
        s = self.settings
        budget = Budget(max_iterations=s.agent_max_iterations, max_recognition_runs=s.agent_max_recognition_runs,
                        max_clarifications=s.agent_max_clarifications, request_timeout_s=s.request_timeout_s)
        st = AgentState(session_id=sid, input=info, budget=budget, demo_scenario=demo_scenario)
        if prior:
            st.budget.clarifications_used = prior.get("budget", {}).get("clarifications_used", 0)
            st.run_count = prior.get("run_count", 0)
            st.feedback = None
        return st

    # ------------------------------------------------------------------ sessions
    def create_session(self, retain_media: bool, demo_scenario: str | None) -> dict:
        if demo_scenario:
            if not self.settings.demo_mode:
                raise Conflict("Demo mode is off. Set ASL_DEMO_MODE=true to use demo scenarios.")
            if demo_scenario not in load_demo_scenarios()["scenarios"]:
                raise Conflict(f"Unknown demo scenario '{demo_scenario}'.")
        sid = uuid.uuid4().hex
        self.sessions.create(sid, retain_media and self.settings.retain_media_with_consent, demo_scenario)
        return self.get(sid)

    async def attach_media(self, sid: str, upload) -> dict:
        row = self._require(sid)
        if row["status"] in (SessionStatus.running.value, SessionStatus.queued.value):
            raise Conflict("Interpretation in progress.")
        d = self._session_dir(sid)
        if d.exists():
            shutil.rmtree(d)
        tmp = await media_service.save_upload(upload, d, int(self.settings.max_upload_mb * 1e6))
        path, info = media_service.validate_saved(tmp, upload.content_type or "", self.settings)
        info_d = info.as_dict()
        info_d["retained"] = row["retain_media"]
        self.sessions.update(sid, status=SessionStatus.media_ready.value, input=info_d, media_path=str(path), outcome=None, error=None)
        return self.get(sid)

    def start_interpretation(self, sid: str, mode: str = "agent", wait: bool = False) -> dict:
        row = self._require(sid)
        with self._lock:
            if row["status"] in (SessionStatus.running.value, SessionStatus.queued.value):
                raise Conflict("Interpretation already in progress.")
            if not row.get("media_path") or not Path(row["media_path"]).exists():
                raise Conflict("Upload an image or video first.")
            self.sessions.update(sid, status=SessionStatus.queued.value, mode=mode, outcome=None, error=None)
            t = threading.Thread(target=self._run, args=(sid, mode), daemon=True, name=f"run-{sid[:8]}")
            self._threads[sid] = t
            t.start()
        if wait:
            t.join(self.settings.request_timeout_s + 30)
        return self.get(sid)

    def _run(self, sid: str, mode: str) -> None:
        with self._run_slots:
            row = self.sessions.get(sid)
            if row is None:
                return
            self.sessions.update(sid, status=SessionStatus.running.value)
            tracer = Tracer(sid, sink=self.sessions.append_trace, start_seq=self.sessions.last_seq(sid))
            state = self.new_state(sid, row["input"], row["demo_scenario"], row.get("state"))
            persist = lambda st: self.sessions.update(sid, state=st.model_dump(mode="json"))  # noqa: E731
            try:
                media = media_service.build_context(Path(row["media_path"]), row["input"], self.settings)
                recs = self.recognizer_factory(self.settings, row["demo_scenario"])
                rc = RunContext(state=state, media=media, recognizers=recs, settings=self.settings, vocab=self.vocab)
                ctl = AgentController(self.registry, self.executor, self.planner(), tracer, persist)
                state = ctl.run(rc, mode=mode)
                status = SessionStatus.awaiting_clarification if state.outcome.type == "clarification" else SessionStatus.completed
                versions = sorted({a.model_version for a in state.attempts})
                self.sessions.update(sid, status=status.value, state=state.model_dump(mode="json"),
                                     outcome=state.outcome.model_dump(mode="json"), model_version=",".join(versions) or None,
                                     planner=state.planner, is_demo=state.is_demo)
            except Exception as e:  # never crash the server; report a failed session
                log.exception("run failed for %s", sid)
                tracer.emit("PRESENT_RESULT", "error", f"Run failed: {type(e).__name__}", result={"message": str(e)})
                outcome = {"type": "failed", "code": getattr(e, "code", "run_failed"), "message": str(e)}
                self.sessions.update(sid, status=SessionStatus.failed.value, outcome=outcome, state=state.model_dump(mode="json"),
                                     error={"type": type(e).__name__, "message": str(e)})
            finally:
                self._discard_media_unless_consented(sid)

    def _discard_media_unless_consented(self, sid: str) -> None:
        row = self.sessions.get(sid)
        if row and not row["retain_media"]:
            d = self._session_dir(sid)
            if d.exists():
                shutil.rmtree(d, ignore_errors=True)
            self.sessions.update(sid, media_path=None)

    def get(self, sid: str) -> dict:
        row = self._require(sid)
        st = row.get("state") or {}
        return {
            "id": row["id"], "created_at": row["created_at"], "updated_at": row["updated_at"], "status": row["status"],
            "mode": row["mode"], "input": row["input"], "outcome": row["outcome"], "model_version": row["model_version"],
            "planner": row["planner"], "is_demo": row["is_demo"] or bool(row.get("demo_scenario")), "retain_media": row["retain_media"],
            "feedback": st.get("feedback"), "budget": (st.get("budget") or None) and {
                k: st["budget"][k] for k in ("iterations_used", "max_iterations", "recognition_runs_used", "max_recognition_runs", "clarifications_used")},
            "current_action": st.get("current_action"), "phase": st.get("phase"), "attempts": st.get("attempts", []),
            "metrics": st.get("metrics"), "error": row["error"], "demo_scenario": row.get("demo_scenario"),
        }

    def trace(self, sid: str, after: int = 0) -> list[dict]:
        self._require(sid)
        return self.sessions.trace(sid, after)

    def list_sessions(self) -> list[dict]:
        out = []
        for r in self.sessions.list():
            o = Database.loads(r["outcome_json"]) or {}
            out.append({"id": r["id"], "created_at": r["created_at"], "status": r["status"], "mode": r["mode"],
                        "outcome_type": o.get("type"), "label": o.get("label"), "english": o.get("english"),
                        "model_version": r["model_version"], "is_demo": bool(r["is_demo"]),
                        "feedback_verdict": r["verdict"], "corrected_label": r["corrected_label"]})
        return out

    def delete_session(self, sid: str) -> None:
        self._require(sid)
        d = self._session_dir(sid)
        if d.exists():
            shutil.rmtree(d, ignore_errors=True)
        self.sessions.delete(sid)  # trace + feedback cascade

    def delete_all(self) -> dict:
        n = self.sessions.delete_all()
        shutil.rmtree(self.settings.media_dir, ignore_errors=True)
        self.settings.media_dir.mkdir(parents=True, exist_ok=True)
        return {"deleted_sessions": n}

    # ------------------------------------------------------------------ clarification & feedback
    def clarify(self, sid: str, answer: ClarificationIn) -> dict:
        row = self._require(sid)
        if row["status"] != SessionStatus.awaiting_clarification.value:
            raise Conflict("No clarification is pending for this session.")
        state = AgentState.model_validate(row["state"])
        tracer = Tracer(sid, sink=self.sessions.append_trace, start_seq=self.sessions.last_seq(sid))
        rc = RunContext(state=state, media=media_service.placeholder_context(row["input"]), recognizers={},
                        settings=self.settings, vocab=self.vocab)
        ctl = AgentController(self.registry, self.executor, self.planner(), tracer,
                              lambda st: self.sessions.update(sid, state=st.model_dump(mode="json")))
        try:
            state = ctl.resume_clarification(rc, answer)
        except ValueError as e:
            raise Conflict(str(e)) from e
        status = SessionStatus.created if answer.choice == "rerecord" else SessionStatus.completed
        self.sessions.update(sid, status=status.value, state=state.model_dump(mode="json"), outcome=state.outcome.model_dump(mode="json"))
        return self.get(sid)

    def submit_feedback(self, sid: str, fb: FeedbackIn) -> dict:
        row = self._require(sid)
        if row["status"] not in (SessionStatus.completed.value,):
            raise Conflict("Feedback can be given once an interpretation is complete.")
        if fb.corrected_label and fb.corrected_label not in self.vocab["by_label"]:
            raise Conflict(f"'{fb.corrected_label}' is not in the supported vocabulary.")
        outcome = row["outcome"] or {}
        state = AgentState.model_validate(row["state"])
        tracer = Tracer(sid, sink=self.sessions.append_trace, start_seq=self.sessions.last_seq(sid))
        tracer.emit("COLLECT_FEEDBACK", "observation", f"Signer feedback: {fb.verdict}", result=fb.model_dump())
        self.feedback.add(sid, fb.verdict, outcome.get("label"), fb.corrected_label, outcome.get("type"), row["mode"],
                          row["model_version"], row["is_demo"], fb.allow_evaluation_use)
        state.feedback = {**fb.model_dump(), "at": utcnow()}
        state.phase = "SAVE_EVALUATION"
        tracer.emit("SAVE_EVALUATION", "state_change", "Feedback saved to evaluation memory",
                    state_changes={"feedback": {"from": None, "to": fb.verdict}},
                    justification="stored for evaluation only; never used for automatic retraining")
        self.sessions.update(sid, state=state.model_dump(mode="json"))
        return self.get(sid)

    # ------------------------------------------------------------------ live translation
    def open_live(self) -> LiveTranslator | None:
        """A translator for one live stream, or None when the concurrent-stream limit is reached.
        Callers must pass it to :meth:`close_live` when the stream ends."""
        if not self._live_slots.acquire(blocking=False):
            return None
        try:
            return LiveTranslator(self.settings, self.vocab, self.recognizer_factory(self.settings, None), self.provider,
                                  landmarker_factory=self.landmarker_factory)
        except Exception:
            self._live_slots.release()
            raise

    def open_conversation(self) -> ConversationSession | None:
        """A signed conversation with the agent: a live translator plus a conversation agent with its own memory.
        Shares the live-stream limit; callers must pass it to :meth:`close_live` when the stream ends."""
        tr = self.open_live()
        if tr is None:
            return None
        rec = tr.recognizers.get(tr.method) if tr.method == "sign_transformer" else None
        vocab = extend_vocabulary(self.vocab, rec.label_pairs) if rec is not None else self.vocab
        agent = ConversationAgent(vocab, self.conversation_provider, max_steps=self.settings.conversation_max_steps,
                                  memory_path=self.settings.conversation_memory_path if self.settings.conversation_memory else None,
                                  accuracy=getattr(rec, "test_accuracy", None))
        return ConversationSession(tr, agent, self.sign_library, self.learning, self.fingerspell, self.spelled_words)

    def forget_conversations(self) -> None:
        """Delete what the conversation agent remembers between calls."""
        self.settings.conversation_memory_path.unlink(missing_ok=True)

    def close_live(self, tr: LiveTranslator | ConversationSession) -> None:
        try:
            tr.close()
        finally:
            self._live_slots.release()
            log.info("live stream ended: %s", tr.stats, extra={"session_id": tr.session_id})

    # ------------------------------------------------------------------ status & evaluation
    def recognizer_status(self) -> dict:
        recs = build_recognizers(self.settings, "clear_sign" if self.settings.demo_mode else None)
        return {name: r.status() for name, r in recs.items()}

    def evaluation_summary(self) -> dict:
        with self.db.connect() as c:
            rows = [dict(r) for r in c.execute("SELECT id, mode, status, outcome_json, state_json, is_demo FROM sessions").fetchall()]
        fbs = self.feedback.all()
        by_mode: dict[str, Any] = {}
        for mode in ("agent", "baseline"):
            rs = [r for r in rows if r["mode"] == mode and not r["is_demo"] and r["status"] in ("completed", "awaiting_clarification")]
            n = len(rs)
            outs = [(Database.loads(r["outcome_json"]) or {}).get("type") for r in rs]
            metrics = [(Database.loads(r["state_json"]) or {}).get("metrics") or {} for r in rs]
            mf = [f for f in fbs if f["mode"] == mode and f["outcome_type"] == "accepted" and f["verdict"] in ("correct", "incorrect")]
            correct = sum(1 for f in mf if f["verdict"] == "correct")
            by_mode[mode] = {
                "sessions": n,
                "completion_rate": _rate(sum(1 for o in outs if o == "accepted"), n),
                "clarification_rate": _rate(sum(1 for r in rs if ((Database.loads(r["state_json"]) or {}).get("budget") or {}).get("clarifications_used", 0) > 0), n),
                "abstention_rate": _rate(sum(1 for o in outs if o == "abstained"), n),
                "avg_tool_calls": _mean([m.get("tool_calls") for m in metrics]),
                "avg_recognition_runs": _mean([m.get("recognition_runs") for m in metrics]),
                "avg_latency_ms": _mean([m.get("latency_ms") for m in metrics]),
                "feedback_on_accepted": len(mf),
                "accepted_accuracy": _rate(correct, len(mf)),
            }
        return {
            "live_usage": by_mode,
            "live_usage_note": "Computed from your own non-demo sessions and feedback. Accuracy appears only after signers rate accepted interpretations.",
            "offline_evaluations": self.evaluations.latest(5),
        }

    # ------------------------------------------------------------------ training
    async def add_training_sample(self, upload, label: str, signer: str, consent: bool) -> dict:
        if not consent:
            raise Conflict("Consent is required to store landmark features for training.")
        if label not in self.vocab["by_label"]:
            raise Conflict(f"'{label}' is not in the vocabulary.")
        signer = (signer or "signer-1").strip()[:32] or "signer-1"
        d = self.settings.media_dir / f"train-{uuid.uuid4().hex}"
        try:
            tmp = await media_service.save_upload(upload, d, int(self.settings.max_upload_mb * 1e6))
            path, info = media_service.validate_saved(tmp, upload.content_type or "", self.settings)
            ctx = media_service.build_context(path, info.as_dict(), self.settings)
            if ctx.kind == "image":
                ctx.merge(ctx.detector.detect([0], 0.5))
                feats = F.static_features(ctx)
            else:
                ctx.merge(ctx.detector.detect(P.uniform_indices(0, ctx.n_frames - 1, self.settings.dense_sample_frames), 0.5))
                segs = P.detect_segments(ctx)
                if not segs:
                    raise InsufficientLandmarks("No hands detected in the clip.")
                seg = P.trim_to_motion(ctx, segs[0])
                feats = F.sequence_features(ctx, seg)
        except InsufficientLandmarks as e:
            raise Conflict(f"Could not extract landmarks: {e}") from e
        finally:
            shutil.rmtree(d, ignore_errors=True)  # raw media is never kept for training
        sid = self.samples.add(label, feats.kind, signer, F.FEATURE_VERSION, feats.vector, "teach_page")
        return {"id": sid, "label": label, "kind": feats.kind, "detected_frames": feats.detected_frames, "counts": self.samples.counts()}

    def train(self) -> dict:
        rows = self.samples.all(F.FEATURE_VERSION)
        samples = [Sample(r["label"], r["kind"], r["vector"], r["signer"]) for r in rows]
        bundle = train_bundle(samples, data_source="teach_page")
        self.settings.model_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(bundle, self.settings.model_dir / MODEL_FILE)
        return {"model_version": bundle["version"], "report": bundle["report"]}


def _rate(k: int, n: int) -> float | None:
    return round(k / n, 4) if n else None


def _mean(xs) -> float | None:
    xs = [x for x in xs if isinstance(x, (int, float))]
    return round(float(np.mean(xs)), 2) if xs else None

