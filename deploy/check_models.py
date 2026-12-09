"""Fail the image build when a bundled model is missing or will not load (run from backend/)."""
from app.config import Settings
from app.vision.fingerspell import FingerspellReader
from app.vision.recognizer import load_vocabulary
from app.vision.sign_model import SignTransformerRecognizer
from app.vision.landmarks import GESTURE_MODEL, HAND_MODEL, model_path

s = Settings()
for name in (HAND_MODEL, GESTURE_MODEL):
    model_path(s.mediapipe_dir, name)
for name in ("pose_landmarker_lite.task", "face_landmarker.task"):
    assert (s.mediapipe_dir / name).exists(), f"MediaPipe {name} missing"
signs = SignTransformerRecognizer(s, load_vocabulary(str(s.vocabulary_path)))
st = signs.status()
assert st["available"] and signs.finetuned, f"trained sign model did not load: {st.get('reason')}"
spell = FingerspellReader(s.assets_dir)
assert spell.available, "fingerspelling reader did not load"
refs = list(s.sign_refs_dir.glob("*.json"))
assert refs, f"no sign references in {s.sign_refs_dir}"
print(f"models ok: signs {st['model_version']} ({len(signs.signs)}), spelling {spell.info.get('version')}, {len(refs)} sign references")
