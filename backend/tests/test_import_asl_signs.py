"""The ASL Signs importer reads the Kaggle parquet layout and feeds the trainer.

Clips here are synthetic stand-ins written in the dataset's format; they test plumbing, not accuracy."""
import csv
import sys

import numpy as np
import pytest

from app.config import REPO_DIR
from app.vision import features as F
from app.vision.training import Sample, train_bundle

pd = pytest.importorskip("pandas")
pytest.importorskip("pyarrow")
sys.path.insert(0, str(REPO_DIR / "scripts"))
import import_asl_signs as IMP  # noqa: E402

SIGNS = {"hello": (0.012, 0.0), "thankyou": (0.0, 0.012), "water": (-0.012, 0.0)}
SHAPES = {d: np.random.default_rng(k).normal(0, 0.02, (21, 3)) for k, d in enumerate(SIGNS.values())}


def _clip(direction, rng, n=30):
    rows = []
    base = SHAPES[direction] + rng.normal(0, 0.003, (21, 3)) + np.array([0.5, 0.5, 0.0])
    base[9] += [0.0, -0.08, 0.0]  # palm length
    for f in range(n):
        hand = base + np.array([direction[0] * f, direction[1] * f, 0.0]) + rng.normal(0, 0.002, (21, 3))
        pose = np.tile([0.5, 0.6, 0.0], (33, 1))
        pose[11], pose[12] = [0.62, 0.7, 0.0], [0.38, 0.7, 0.0]
        for typ, arr in (("right_hand", hand), ("pose", pose), ("left_hand", np.full((21, 3), np.nan)),
                         ("face", np.full((468, 3), np.nan))):
            for i, (x, y, z) in enumerate(arr):
                rows.append((f + 20, f"{f}-{typ}-{i}", typ, i, x, y, z))
    return pd.DataFrame(rows, columns=["frame", "row_id", "type", "landmark_index", "x", "y", "z"])


@pytest.fixture
def dataset(tmp_path):
    rng = np.random.default_rng(0)
    entries = []
    for signer in ("101", "102", "103"):
        for sign, direction in SIGNS.items():
            for k in range(5):
                rel = f"train_landmark_files/{signer}/{sign}{k}.parquet"
                (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
                _clip(direction, rng).to_parquet(tmp_path / rel)
                entries.append({"path": rel, "participant_id": signer, "sequence_id": f"{sign}{k}", "sign": sign})
        entries.append({"path": "train_landmark_files/x/unused.parquet", "participant_id": signer, "sequence_id": "0", "sign": "zebra"})
    with (tmp_path / "train.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["path", "participant_id", "sequence_id", "sign"])
        w.writeheader()
        w.writerows(entries)
    return tmp_path


def test_clip_features_match_app_feature_layout(dataset):
    vecs = IMP.clip_features(dataset / "train_landmark_files/101/hello0.parquet", 48, mirror=True)
    assert len(vecs) == 2 and all(v.shape == (F.SEQUENCE_DIM,) for v in vecs)
    assert not np.allclose(vecs[0], vecs[1])  # mirrored copy differs


def test_import_maps_glosses_and_trains(dataset, tmp_path):
    out = tmp_path / "f.npz"
    assert IMP.main(["--root", str(dataset), "--out", str(out), "--workers", "1"]) == 0
    d = np.load(out, allow_pickle=True)
    assert set(d["y"]) == {"HELLO", "THANK_YOU", "WATER"}  # zebra is not in the vocabulary
    assert len(d["y"]) == 3 * 3 * 5 and str(d["feature_version"]) == F.FEATURE_VERSION
    samples = [Sample(str(lbl), str(k), np.asarray(v, dtype=np.float32), str(s))
               for v, lbl, s, k in zip(d["X"], d["y"], d["signer"], d["kind"])]
    head = train_bundle(samples, "unit")["heads"]["sequence"]
    assert head["metrics"]["split"] == "signer_independent"
    assert head["metrics"]["top1_accuracy"] > 0.9
