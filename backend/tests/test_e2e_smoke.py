"""End-to-end smoke test:
upload video -> start interpretation -> recognition candidates -> agent selects an action ->
tool executes -> result displayed (API) -> user submits feedback -> session state updated.

The recognizer is a real landmark classifier trained on the synthetic benchmark, and landmark
detection is synthetic (no camera in CI); upload validation and decoding are real."""
import time

import joblib
import numpy as np
from fastapi.testclient import TestClient

from app.main import create_app
from app.services import interpretation as svc_mod
from app.vision.recognizer import MODEL_FILE
from app.vision.training import Sample, train_bundle


def test_e2e_smoke(settings, video_file, monkeypatch):
    import agent_eval as E
    import synthetic as S

    samples: list[Sample] = E.synthetic_training_set(seed=1, reps=3)
    joblib.dump(train_bundle(samples, "synthetic-test"), settings.model_dir / MODEL_FILE)
    rng = np.random.default_rng(42)
    monkeypatch.setattr(svc_mod.media_service, "build_context",
                        lambda p, i, s: S.context_for(S.generate_clip("THANK_YOU", "idle_padding", S.make_signer("X", rng), rng)))
    c = TestClient(create_app(settings))

    sid = c.post("/api/sessions", json={}).json()["id"]
    with video_file.open("rb") as fh:
        assert c.post(f"/api/sessions/{sid}/media", files={"file": ("clip.mp4", fh, "video/mp4")}).json()["status"] == "media_ready"
    assert c.post(f"/api/sessions/{sid}/interpret", json={"mode": "agent"}).status_code == 202
    for _ in range(400):
        s = c.get(f"/api/sessions/{sid}").json()
        if s["status"] not in ("queued", "running"):
            break
        time.sleep(0.05)
    assert s["status"] in ("completed", "awaiting_clarification")
    assert s["attempts"] and s["attempts"][0]["candidate_signs"], "recognition candidates were produced"
    trace = c.get(f"/api/sessions/{sid}/trace").json()
    decisions = [e for e in trace if e["kind"] == "decision"]
    results = [e for e in trace if e["kind"] == "tool_result" and e["iteration"]]
    assert decisions and results, "the agent selected and executed at least one action"
    assert s["outcome"]["type"] in ("accepted", "clarification", "abstained")
    if s["status"] == "awaiting_clarification":
        opt = s["outcome"]["options"][0]["label"]
        s = c.post(f"/api/sessions/{sid}/clarification", json={"choice": "select", "label": opt}).json()
    r = c.post(f"/api/sessions/{sid}/feedback", json={"verdict": "incorrect", "corrected_label": "THANK_YOU"})
    assert r.status_code == 200 and r.json()["feedback"]["corrected_label"] == "THANK_YOU"
    phases = [e["phase"] for e in c.get(f"/api/sessions/{sid}/trace").json()]
    assert "COLLECT_FEEDBACK" in phases and "SAVE_EVALUATION" in phases
    hist = c.get("/api/sessions").json()
    assert hist[0]["id"] == sid and hist[0]["feedback_verdict"] == "incorrect"
