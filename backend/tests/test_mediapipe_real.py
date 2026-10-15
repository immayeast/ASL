"""Real MediaPipe inference on sample photos published by Google with MediaPipe."""
import pytest
from conftest import DATA, MEDIAPIPE_READY

from app.config import Settings
from app.services.media_service import build_context
from app.vision.media import validate_upload
from app.vision.recognizer import GesturePretrainedRecognizer
from app.vision.types import Segment

pytestmark = pytest.mark.skipif(not MEDIAPIPE_READY, reason="run scripts/download_models.py first")


def _ctx(name, settings):
    p = DATA / name
    info = validate_upload(p, "image/jpeg", 10**7).as_dict()
    return build_context(p, info, settings)


def test_hand_landmarks_detected(settings):
    ctx = _ctx("woman_hands.jpg", settings)
    ctx.merge(ctx.detector.detect([0], 0.5))
    assert len(ctx.track[0].hands) == 2
    assert ctx.track[0].hands[0].landmarks.shape == (21, 3)


def test_no_hands_on_blank_image(settings, tmp_path):
    import cv2
    import numpy as np

    p = tmp_path / "blank.png"
    cv2.imwrite(str(p), np.full((240, 320, 3), 128, np.uint8))
    info = validate_upload(p, "image/png", 10**7).as_dict()
    ctx = build_context(p, info, settings)
    ctx.merge(ctx.detector.detect([0], 0.5))
    assert ctx.track[0].hands == []


def test_pretrained_gesture_model_does_not_invent_asl(settings):
    """Thumbs-up is not an ASL vocabulary sign: the recognizer must return no ASL candidates."""
    ctx = _ctx("thumbs_up.jpg", settings)
    r = GesturePretrainedRecognizer(settings).recognize(ctx, Segment(0, 0, 0, 0), mirrored=False, sampling="uniform", attempt_id="r1")
    assert r.candidate_signs == []
    assert any("Thumb_Up" in n for n in r.notes)
    assert r.calibrated is False


def test_full_api_flow_on_real_photo(tmp_path):
    from fastapi.testclient import TestClient

    from app.main import create_app

    s = Settings(data_dir=tmp_path / "d", demo_mode=False, llm_provider="rule")
    c = TestClient(create_app(s))
    sid = c.post("/api/sessions", json={}).json()["id"]
    with open(DATA / "victory.jpg", "rb") as fh:
        assert c.post(f"/api/sessions/{sid}/media", files={"file": ("v.jpg", fh, "image/jpeg")}).status_code == 200
    c.app.state.service.start_interpretation(sid, wait=True)
    out = c.get(f"/api/sessions/{sid}").json()
    assert out["status"] == "completed"
    # Without a trained classifier, the only real recognizer is the pretrained gesture model,
    # whose 'Victory' category is not an ASL sign, so the agent must abstain.
    assert out["outcome"]["type"] == "abstained"
