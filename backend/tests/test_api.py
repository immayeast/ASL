import time
from pathlib import Path

import pytest
from conftest import DATA, FakeRecognizer
from fastapi.testclient import TestClient

from app.main import create_app
from app.services import interpretation as svc_mod


@pytest.fixture
def client(settings, synthetic_ctx, monkeypatch):
    app = create_app(settings)
    service = app.state.service
    fake = FakeRecognizer({(False, "uniform"): [("THANK_YOU", 0.91), ("GOOD", 0.05)]})
    service.recognizer_factory = lambda s, scenario=None: {"landmark_classifier": fake}
    # Media decoding/validation are real; landmark detection is replaced by the synthetic detector.
    monkeypatch.setattr(svc_mod.media_service, "build_context", lambda path, info, s: synthetic_ctx("THANK_YOU"))
    c = TestClient(app)
    c.fake = fake
    return c


def wait(c, sid, timeout=20):
    t0 = time.time()
    while time.time() - t0 < timeout:
        s = c.get(f"/api/sessions/{sid}").json()
        if s["status"] not in ("queued", "running"):
            return s
        time.sleep(0.05)
    raise AssertionError("timeout")


def upload(c, sid, path: Path, mime="video/mp4"):
    with path.open("rb") as fh:
        return c.post(f"/api/sessions/{sid}/media", files={"file": (path.name, fh, mime)})


def test_health_and_system(client):
    h = client.get("/api/health").json()
    assert h["status"] == "ok" and h["planner"] == "rule"
    sysinfo = client.get("/api/system").json()
    assert len(sysinfo["vocabulary"]) >= 10 and sysinfo["privacy"]["raw_media_retained_by_default"] is False


def test_unknown_session_404(client):
    r = client.get("/api/sessions/doesnotexist")
    assert r.status_code == 404 and r.json()["error"]["code"] == "not_found"


def test_upload_rejects_bad_files(client, tmp_path):
    sid = client.post("/api/sessions", json={}).json()["id"]
    p = tmp_path / "x.mp4"
    p.write_bytes(b"not a video" * 100)
    r = upload(client, sid, p)
    assert r.status_code == 422 and r.json()["error"]["code"] == "unrecognized_format"
    r = upload(client, sid, DATA / "victory.jpg", mime="application/pdf")
    assert r.status_code == 422 and r.json()["error"]["code"] == "unsupported_type"


def test_interpret_requires_media(client):
    sid = client.post("/api/sessions", json={}).json()["id"]
    r = client.post(f"/api/sessions/{sid}/interpret", json={})
    assert r.status_code == 409


def test_raw_media_deleted_without_consent_and_kept_with_consent(client, video_file, settings):
    sid = client.post("/api/sessions", json={}).json()["id"]
    assert upload(client, sid, video_file).status_code == 200
    assert any((settings.media_dir / sid).iterdir())
    client.post(f"/api/sessions/{sid}/interpret", json={})
    wait(client, sid)
    assert not (settings.media_dir / sid).exists()

    sid2 = client.post("/api/sessions", json={"retain_media": True}).json()["id"]
    upload(client, sid2, video_file)
    client.post(f"/api/sessions/{sid2}/interpret", json={})
    out = wait(client, sid2)
    assert out["retain_media"] is True and (settings.media_dir / sid2).exists()


def test_delete_session_removes_trace_and_feedback(client, video_file, settings):
    sid = client.post("/api/sessions", json={}).json()["id"]
    upload(client, sid, video_file)
    client.post(f"/api/sessions/{sid}/interpret", json={})
    wait(client, sid)
    client.post(f"/api/sessions/{sid}/feedback", json={"verdict": "correct"})
    assert client.delete(f"/api/sessions/{sid}").status_code == 204
    assert client.get(f"/api/sessions/{sid}").status_code == 404
    svc = client.app.state.service
    assert svc.sessions.trace(sid) == []
    assert all(f["session_id"] != sid for f in svc.feedback.all(include_demo=True))
    assert client.delete("/api/sessions").json()["deleted_sessions"] == 0


def test_feedback_validation(client, video_file):
    sid = client.post("/api/sessions", json={}).json()["id"]
    upload(client, sid, video_file)
    assert client.post(f"/api/sessions/{sid}/feedback", json={"verdict": "correct"}).status_code == 409
    client.post(f"/api/sessions/{sid}/interpret", json={})
    wait(client, sid)
    r = client.post(f"/api/sessions/{sid}/feedback", json={"verdict": "incorrect", "corrected_label": "NOT_A_SIGN"})
    assert r.status_code == 409


def test_demo_scenarios_require_demo_mode(tmp_path):
    from app.config import Settings

    c = TestClient(create_app(Settings(data_dir=tmp_path / "d", demo_mode=False, llm_provider="rule")))
    r = c.post("/api/sessions", json={"demo_scenario": "clear_sign"})
    assert r.status_code == 409


def test_demo_results_are_flagged(settings, video_file, synthetic_ctx, monkeypatch):
    app = create_app(settings)
    monkeypatch.setattr(svc_mod.media_service, "build_context", lambda path, info, s: synthetic_ctx())
    c = TestClient(app)
    sid = c.post("/api/sessions", json={"demo_scenario": "clear_sign"}).json()["id"]
    upload(c, sid, video_file)
    c.post(f"/api/sessions/{sid}/interpret", json={})
    out = wait(c, sid)
    assert out["is_demo"] is True and out["outcome"]["is_demo"] is True
    assert all(a["is_demo"] for a in out["attempts"] if a["method"] == "demo_fixture")


def test_evaluation_summary_only_reports_collected_data(client, video_file):
    empty = client.get("/api/evaluation/summary").json()
    assert empty["live_usage"]["agent"]["sessions"] == 0 and empty["live_usage"]["agent"]["accepted_accuracy"] is None
    sid = client.post("/api/sessions", json={}).json()["id"]
    upload(client, sid, video_file)
    client.post(f"/api/sessions/{sid}/interpret", json={"mode": "baseline"})
    wait(client, sid)
    client.post(f"/api/sessions/{sid}/feedback", json={"verdict": "correct"})
    s = client.get("/api/evaluation/summary").json()["live_usage"]
    assert s["baseline"]["sessions"] == 1 and s["baseline"]["accepted_accuracy"] == 1.0 and s["agent"]["sessions"] == 0


def test_training_flow(settings, video_file, monkeypatch):
    """Teach page flow: samples (landmarks only) -> train -> classifier becomes available."""
    import numpy as np
    import synthetic as S

    rng = np.random.default_rng(0)
    clips = {}

    def fake_ctx(path, info, s):
        lbl = clips["label"]
        return S.context_for(S.generate_clip(lbl, "clear", S.make_signer(clips["signer"], rng), rng))

    app = create_app(settings)
    monkeypatch.setattr(svc_mod.media_service, "build_context", fake_ctx)
    c = TestClient(app)
    assert c.post("/api/training/samples", data={"label": "HELLO", "consent": "false"},
                  files={"file": ("v.mp4", video_file.open("rb"), "video/mp4")}).status_code == 409
    for signer in ("A", "B"):
        for label in ("HELLO", "THANK_YOU"):
            for _ in range(4):
                clips.update(label=label, signer=signer)
                r = c.post("/api/training/samples", data={"label": label, "signer": signer, "consent": "true"},
                           files={"file": ("v.mp4", video_file.open("rb"), "video/mp4")})
                assert r.status_code == 201, r.text
    assert not list(settings.media_dir.glob("train-*")), "raw training media must not be kept"
    r = c.post("/api/training/train").json()
    assert r["report"]["sequence"]["held_out"]["split"] == "signer_independent"
    assert c.get("/api/system").json()["recognizers"]["landmark_classifier"]["available"] is True


def test_hosted_mode_keeps_nothing_and_serves_the_web_app(tmp_path):
    from app.config import Settings

    web = tmp_path / "web"
    web.mkdir()
    (web / "index.html").write_text("<!doctype html><title>ASL Bridge</title>")
    s = Settings(data_dir=tmp_path / "data", llm_provider="rule", hosted=True, static_dir=web, refs_dir=tmp_path / "refs")
    assert not s.conversation_memory and not s.learn_from_corrections and not s.retain_media_with_consent
    assert not s.keep_spellings and s.sign_refs_dir == tmp_path / "refs"
    c = TestClient(create_app(s))
    assert c.get("/api/system").json()["hosted"] is True
    assert "ASL Bridge" in c.get("/").text
    for method, path in [("post", "/api/training/train"), ("delete", "/api/sessions"), ("delete", "/api/conversation/memory"),
                         ("delete", "/api/training/samples")]:
        assert getattr(c, method)(path).status_code == 403, path
