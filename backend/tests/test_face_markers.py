import numpy as np

from app.vision import face_markers as FM


def face(brow_up=0.0, inner_gap=0.0, rng=None, scale=1.0):
    """A face mesh 0.4 high: brows 0.04 above the eyelids, nudged up by ``brow_up`` (in face heights)."""
    f = np.full((478, 3), 0.5, np.float32)
    f[FM._FOREHEAD, :2], f[FM._CHIN, :2] = (0.5, 0.3), (0.5, 0.7)
    f[FM._CHEEKS[0], :2], f[FM._CHEEKS[1], :2] = (0.35, 0.5), (0.65, 0.5)
    for brow, lid, x in zip(FM._BROW, FM._UPPER_LID, (0.44, 0.56)):
        f[lid, :2] = (x, 0.45)
        f[brow, 0], f[brow, 1] = x, 0.45 - 0.4 * (0.1 + brow_up)
    f[FM._INNER_BROW[0], 0] = 0.47 + 0.3 * inner_gap / 2
    f[FM._INNER_BROW[1], 0] = 0.53 - 0.3 * inner_gap / 2
    if rng is not None:
        f[:, :2] += rng.normal(0, 0.0005, (478, 2))
    f[:, :2] = 0.5 + (f[:, :2] - 0.5) * scale  # further from the camera
    return f


def test_eyebrows_are_judged_against_the_signers_usual_face():
    rng = np.random.default_rng(0)
    t = FM.BrowTracker()
    usual = [FM.brow_measures(face(rng=rng)) for _ in range(10)]
    assert t.marker(usual) is None  # not enough seen yet to know what is usual
    assert t.marker([FM.brow_measures(face(rng=rng)) for _ in range(30)]) is None
    raised = [FM.brow_measures(face(0.03, rng=rng, scale=0.6)) for _ in range(8)]  # also smaller in the picture
    assert t.marker(raised) == {"eyebrows": "raised", "question": "yes/no"}
    lowered = [FM.brow_measures(face(-0.02, -0.04, rng=rng)) for _ in range(8)]
    assert t.marker(lowered) == {"eyebrows": "lowered", "question": "wh"}
    assert t.marker([FM.brow_measures(face(rng=rng)) for _ in range(8)]) is None


def test_no_face_no_measure():
    assert FM.brow_measures(None) is None
    assert FM.brow_measures(np.zeros((478, 3), np.float32)) is None
