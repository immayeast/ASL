"""Modular sign recognizers.

Every recognizer returns a :class:`RecognitionResult` built from real model output.
Three implementations ship:

* ``landmark_classifier`` - scikit-learn classifier over normalized MediaPipe
  landmark features, trained by ``scripts/train_recognizer.py`` or the Teach page.
  Probabilities are temperature-scaled on signer-grouped out-of-fold predictions when enough data exists.
* ``gesture_pretrained`` - Google's pretrained MediaPipe Gesture Recognizer. Only its
  ``ILoveYou`` category corresponds to an ASL sign (I_LOVE_YOU); its scores are not
  calibrated probabilities.
* ``demo_fixture`` - returns scripted candidates from evaluation/fixtures. Results are
  flagged ``is_demo`` and the UI labels them as demonstration output, never as recognition.
"""
from __future__ import annotations

import json
import logging
from abc import ABC, abstractmethod
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np

from ..config import REPO_DIR, Settings
from ..models.schemas import Candidate, RecognitionResult
from . import features as F
from .landmarks import recognize_gestures
from .preprocess import uniform_indices
from .types import MediaContext, Segment

log = logging.getLogger(__name__)

MODEL_FILE = "sign_classifier.joblib"


@lru_cache
def load_vocabulary(path: str) -> dict:
    data = json.loads(Path(path).read_text())
    data["by_label"] = {s["label"]: s for s in data["signs"]}
    return data


def english_for(vocab: dict, label: str) -> str | None:
    s = vocab["by_label"].get(label)
    return s["english"] if s else None


class RecognizerUnavailable(RuntimeError):
    pass


class Recognizer(ABC):
    name: str
    description: str

    @abstractmethod
    def status(self) -> dict:
        """{'available': bool, 'reason': str, 'model_version': str|None, ...}"""

    @abstractmethod
    def supports(self, kind: str) -> bool: ...

    @abstractmethod
    def recognize(
        self, ctx: MediaContext, segment: Segment, *, mirrored: bool, sampling: str, attempt_id: str
    ) -> RecognitionResult: ...


# ------------------------------------------------------------------ trained classifier
class LandmarkClassifierRecognizer(Recognizer):
    name = "landmark_classifier"
    description = "Calibrated classifier over MediaPipe hand/pose landmark features (trained locally)."

    def __init__(self, settings: Settings):
        self.settings = settings
        self.vocab = load_vocabulary(str(settings.vocabulary_path))
        self._bundle = None
        self._mtime = None

    @property
    def path(self) -> Path:
        return self.settings.model_dir / MODEL_FILE

    def bundle(self):
        if not self.path.exists():
            self._bundle = None
            return None
        mtime = self.path.stat().st_mtime
        if self._bundle is None or mtime != self._mtime:
            self._bundle = joblib.load(self.path)
            self._mtime = mtime
        return self._bundle

    def status(self) -> dict:
        b = self.bundle()
        if b is None:
            return {
                "available": False,
                "reason": "No trained model. Record samples on the Teach page or run scripts/train_recognizer.py.",
                "model_version": None,
            }
        return {
            "available": True,
            "reason": "ok",
            "model_version": b["version"],
            "heads": {k: {"labels": v["labels"], "calibrated": v["calibrated"], "metrics": v.get("metrics")} for k, v in b["heads"].items()},
            "trained_at": b.get("trained_at"),
            "data_source": b.get("data_source"),
        }

    def supports(self, kind: str) -> bool:
        b = self.bundle()
        if b is None:
            return False
        return ("sequence" if kind == "video" else "static") in b["heads"]

    def recognize(self, ctx, segment, *, mirrored, sampling, attempt_id):
        b = self.bundle()
        if b is None:
            raise RecognizerUnavailable(self.status()["reason"])
        head_name = "sequence" if ctx.kind == "video" else "static"
        head = b["heads"].get(head_name)
        if head is None:
            raise RecognizerUnavailable(f"The trained model has no '{head_name}' head for {ctx.kind} input.")
        feats = F.sequence_features(ctx, segment, mirrored) if head_name == "sequence" else F.static_features(ctx, segment, mirrored)
        x = feats.vector.reshape(1, -1)
        proba = head["model"].predict_proba(x)[0]
        labels = list(head["labels"])
        order = np.argsort(proba)[::-1][:5]
        cands = [Candidate(label=labels[i], score=float(proba[i]), english=english_for(self.vocab, labels[i])) for i in order]
        # Novelty: nearest-neighbour distance in standardized feature space, relative to the
        # typical nearest-neighbour spacing within the training set.
        z = (x - head["scaler_mean"]) / head["scaler_scale"]
        d = float(np.sqrt(((head["train_z"] - z) ** 2).sum(axis=1)).min())
        scale = head.get("novelty_scale") or head["nn_median"] * 3.0
        novelty = d / scale if scale > 0 else None
        return RecognitionResult(
            attempt_id=attempt_id,
            method=self.name,
            candidate_signs=cands,
            quality={"detected_frames": feats.detected_frames, "frames_considered": feats.frames_considered},
            model_version=b["version"],
            calibrated=bool(head["calibrated"]),
            novelty=round(novelty, 4) if novelty is not None else None,
            segment=list(feats.segment),
            mirrored=mirrored,
            sampling=sampling,
            notes=[f"head={head_name}", f"features={F.FEATURE_VERSION}"],
        )


# ------------------------------------------------------------------ MediaPipe pretrained
GESTURE_TO_SIGN = {"ILoveYou": "I_LOVE_YOU"}


class GesturePretrainedRecognizer(Recognizer):
    name = "gesture_pretrained"
    description = "Google MediaPipe pretrained gesture model; only 'ILoveYou' maps to an ASL sign (I_LOVE_YOU)."

    def __init__(self, settings: Settings):
        self.settings = settings
        self.vocab = load_vocabulary(str(settings.vocabulary_path))

    def status(self) -> dict:
        p = self.settings.mediapipe_dir / "gesture_recognizer.task"
        if not p.exists():
            return {"available": False, "reason": "gesture_recognizer.task missing; run scripts/download_models.py", "model_version": None}
        return {"available": True, "reason": "ok", "model_version": "mediapipe-gesture-float16", "supported_signs": list(GESTURE_TO_SIGN.values())}

    def supports(self, kind: str) -> bool:
        return self.status()["available"]

    def recognize(self, ctx, segment, *, mirrored, sampling, attempt_id):
        if not ctx.frames:
            raise RecognizerUnavailable("Pretrained gesture recognition needs decoded frames.")
        n = 12 if sampling == "uniform" else 24
        idx = uniform_indices(segment.start, segment.end, n)
        frames = ctx.frames
        if mirrored:
            frames = [f[:, ::-1].copy() if i in idx else f for i, f in enumerate(frames)]
        per_frame = recognize_gestures(frames, idx, self.settings.mediapipe_dir)
        with_hand = [r for r in per_frame if r]
        totals: dict[str, float] = {}
        seen_other: dict[str, int] = {}
        for r in with_hand:
            for name, score in r:
                if name in GESTURE_TO_SIGN:
                    totals[GESTURE_TO_SIGN[name]] = totals.get(GESTURE_TO_SIGN[name], 0.0) + score
                elif name != "None":
                    seen_other[name] = seen_other.get(name, 0) + 1
        denom = max(len(with_hand), 1)
        cands = [
            Candidate(label=lbl, score=min(1.0, tot / denom), english=english_for(self.vocab, lbl))
            for lbl, tot in sorted(totals.items(), key=lambda kv: -kv[1])
        ]
        notes = ["scores are MediaPipe gesture scores averaged over frames, not calibrated probabilities"]
        if seen_other:
            notes.append("non-ASL gesture categories also detected: " + ", ".join(sorted(seen_other)))
        return RecognitionResult(
            attempt_id=attempt_id,
            method=self.name,
            candidate_signs=cands,
            quality={"frames_with_hand": len(with_hand), "frames_checked": len(idx)},
            model_version="mediapipe-gesture-float16",
            calibrated=False,
            segment=[segment.start, segment.end],
            mirrored=mirrored,
            sampling=sampling,
            notes=notes,
        )


# ------------------------------------------------------------------ demo fixtures
DEMO_FIXTURES = REPO_DIR / "evaluation" / "fixtures" / "demo_scenarios.json"


@lru_cache
def load_demo_scenarios() -> dict:
    return json.loads(DEMO_FIXTURES.read_text())


class DemoFixtureRecognizer(Recognizer):
    """Scripted output for demonstrating the agent loop when no trained model exists.

    The chosen scenario's candidate lists are returned verbatim; results are flagged
    ``is_demo`` so the API and UI never present them as recognition."""

    name = "demo_fixture"
    description = "DEMO MODE: scripted candidates from evaluation/fixtures/demo_scenarios.json (not recognition)."

    def __init__(self, settings: Settings, scenario: str | None = None):
        self.settings = settings
        self.scenario = scenario
        self.vocab = load_vocabulary(str(settings.vocabulary_path))

    def status(self) -> dict:
        if not self.settings.demo_mode:
            return {"available": False, "reason": "Demo mode is off (ASL_DEMO_MODE=false).", "model_version": None}
        return {"available": True, "reason": "ok", "model_version": "demo-fixtures", "scenarios": sorted(load_demo_scenarios()["scenarios"])}

    def supports(self, kind: str) -> bool:
        return self.settings.demo_mode

    def recognize(self, ctx, segment, *, mirrored, sampling, attempt_id):
        scenarios = load_demo_scenarios()["scenarios"]
        sc = scenarios.get(self.scenario or "clear_sign")
        if sc is None:
            raise RecognizerUnavailable(f"Unknown demo scenario '{self.scenario}'.")
        key = "mirrored" if mirrored else ("dense" if sampling == "dense" else "default")
        if key not in sc["responses"]:
            key = "default"
        resp = sc["responses"][key]
        cands = [Candidate(label=c["label"], score=c["score"], english=english_for(self.vocab, c["label"])) for c in resp["candidates"]]
        return RecognitionResult(
            attempt_id=attempt_id,
            method=self.name,
            candidate_signs=cands,
            quality=resp.get("quality", {}),
            model_version="demo-fixtures",
            calibrated=True,
            is_demo=True,
            novelty=resp.get("novelty"),
            segment=[segment.start, segment.end],
            mirrored=mirrored,
            sampling=sampling,
            notes=[f"DEMO scenario '{self.scenario or 'clear_sign'}' response '{key}'"],
        )


def build_recognizers(settings: Settings, demo_scenario: str | None = None) -> dict[str, Recognizer]:
    from .sign_model import SignTransformerRecognizer

    recs: dict[str, Recognizer] = {
        "sign_transformer": SignTransformerRecognizer(settings, load_vocabulary(str(settings.vocabulary_path))),
        "landmark_classifier": LandmarkClassifierRecognizer(settings),
        "gesture_pretrained": GesturePretrainedRecognizer(settings),
    }
    # Demo fixtures are only reachable from a session that explicitly chose a demo scenario,
    # so they can never stand in for recognition on an ordinary session.
    if settings.demo_mode and demo_scenario:
        recs["demo_fixture"] = DemoFixtureRecognizer(settings, demo_scenario)
    return recs
