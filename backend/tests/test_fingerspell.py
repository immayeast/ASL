import numpy as np

from app.vision import fingerspell as F


def _spelling(rng, frames=12, left=False):
    hol = np.full((frames, 543, 2), np.nan, np.float32)
    hand = 0.6 + rng.normal(0, 0.03, (frames, 21, 2))
    if left:
        hand[..., 0] = 1.0 - hand[..., 0]
    hol[:, slice(468, 489) if left else slice(522, 543)] = hand
    hol[:, 489] = (0.5, 0.3)  # nose
    hol[:, 500], hol[:, 501] = (0.65, 0.5), (0.35, 0.5)  # shoulders
    return hol


def test_left_and_right_handed_spelling_look_the_same():
    rng = np.random.default_rng(0)
    right = _spelling(rng)
    left = right.copy()
    left[:, 468:489], left[:, 522:543] = right[:, 522:543], np.nan
    left[..., 0] = 1.0 - left[..., 0]
    a = F.features(F.raw_from_holistic(right))
    b = F.features(F.raw_from_holistic(left))
    assert a.shape == (12, F.N_FEATURES)
    assert np.allclose(a, b, atol=1e-5)
    assert a[:, -1].all()  # the hand is seen


def test_frames_without_a_hand_are_zero():
    hol = _spelling(np.random.default_rng(1))
    hol[3, 522:543] = np.nan
    f = F.features(F.raw_from_holistic(hol))
    assert not f[3].any() and np.isfinite(f).all()


def test_greedy_decode_merges_repeats_and_keeps_blank_separated_letters():
    chars = list("abl")
    path = [1, 1, 0, 3, 3, 0, 3, 2]  # a a _ l l _ l b -> "allb"
    logits = np.full((len(path), 4), -5.0, np.float32)
    logits[np.arange(len(path)), path] = 5.0
    text, conf = F.greedy_decode(logits, chars)
    assert text == "allb" and conf > 0.9


def test_reader_without_a_model_reads_nothing(tmp_path):
    r = F.FingerspellReader(tmp_path)
    assert not r.available
    assert r.read(_spelling(np.random.default_rng(2))) == ("", 0.0)


def test_a_wide_webcam_is_made_to_look_like_the_tall_training_videos():
    rng = np.random.default_rng(1)
    raw = F.raw_from_holistic(_spelling(rng))
    # the same person filmed by a camera twice as tall as wide: y spans half as much of the frame
    tall = raw.copy()
    tall[..., 1] = (tall[..., 1] - 0.5) * 0.5 + 0.5
    a_wide, a_tall = F.frame_aspect(raw), F.frame_aspect(tall)
    assert a_wide and a_tall and np.isclose(a_tall / a_wide, 2.0, rtol=1e-3)
    assert np.allclose(F.match_aspect(raw, a_tall), tall, atol=1e-5, equal_nan=True)
    assert F.match_aspect(raw, None) is raw  # models without a recorded training aspect read the frames as they are
    no_pose = raw.copy()
    no_pose[:, F.NOSE:] = np.nan
    assert F.frame_aspect(no_pose) is None and F.match_aspect(no_pose, a_tall) is no_pose


def test_a_hand_whose_label_flips_is_kept_on_the_side_of_its_arm():
    rng = np.random.default_rng(2)
    hol = _spelling(rng, frames=10)  # the right hand spells, near the right wrist
    hol[:, 489 + 16] = hol[:, 522]  # pose right wrist at the hand's wrist
    hol[:, 489 + 15] = (0.2, 0.8)  # pose left wrist down at the side
    flipped = hol.copy()
    flipped[::2, 468:489], flipped[::2, 522:543] = hol[::2, 522:543], np.nan  # labelled "left" every other frame
    fixed = F.reslot_by_arm(flipped)
    assert np.isfinite(fixed[:, 522:543]).all() and np.isnan(fixed[:, 468:489]).all()
    assert np.allclose(fixed, hol, equal_nan=True)
    no_pose = flipped.copy()
    no_pose[:, 489:522] = np.nan
    assert np.allclose(F.reslot_by_arm(no_pose), no_pose, equal_nan=True)  # without the arms, labels are kept


def test_ctc_likelihood_and_known_words_fix_a_dropped_double_letter(tmp_path):
    from app.vision.fingerspell import SpelledWords, _log_softmax, ctc_nll, edit_distance, greedy_decode, snap_to_known

    chars = list("abcdefghijklmnopqrstuvwxyz")
    k, i = chars.index("k") + 1, chars.index("i") + 1
    # frames that read k-i-k-k-i, but with no blank between the two k's (greedy collapses them to "kiki")
    path = [k, k, 0, i, i, 0, k, k, k, k, 0, i, 0]
    logits = np.full((len(path), 27), -2.0, dtype=np.float32)
    for t, c in enumerate(path):
        logits[t, c] = 3.0
    logits[8, 0] = 2.5  # a weak hint of the pause between the two k's
    text, _ = greedy_decode(logits, chars)
    assert text == "kiki" and edit_distance(text, "kikki") == 1
    lp = _log_softmax(logits)
    assert ctc_nll(lp, "kiki", chars) < ctc_nll(lp, "kikki", chars) < ctc_nll(lp, "bob", chars)
    assert snap_to_known(logits, chars, text, ["Kikki", "bob"])[0] == "kikki"
    assert snap_to_known(logits, chars, text, ["bob"])[0] is None  # nothing close: the reading stays
    words = SpelledWords(tmp_path / "w.json")
    assert words.list() == [] and words.set(["Kikki", " kikki", "x", "New York!"]) == ["kikki", "new york"]
    words.add("Sam")
    assert words.list() == ["kikki", "new york", "sam"]


def test_a_held_letter_that_slides_is_read_twice_but_one_that_drops_to_rest_is_not():
    from app.vision.fingerspell import double_letters, greedy_decode

    chars = list("abcdefghijklmnopqrstuvwxyz")
    k, i = chars.index("k") + 1, chars.index("i") + 1
    path = [k, k, 0, i, i, 0, k, k, k, k, k, k, 0, i, i, 0]  # "kiki": one long K in the middle
    logits = np.full((len(path), 27), -2.0, dtype=np.float32)
    for t, c in enumerate(path):
        logits[t, c] = 3.0
    logits[9, 0] = 2.0  # the reader half-sees the pause between the two K's
    text, _ = greedy_decode(logits, chars)
    still = np.tile([[0.5, 0.8]], (len(path), 1)).astype(np.float32)
    assert double_letters(logits, chars, text, still)[0] == "kiki"  # held in place: one K
    slide = still.copy()
    slide[6:12, 0] += np.linspace(0, 0.3, 6)  # slid sideways while holding K
    got, checks = double_letters(logits, chars, text, slide)
    assert got == "kikki" and [c["doubled"] for c in checks] == [True]
    drop = still.copy()
    drop[6:12, 1] += np.linspace(0, 0.5, 6)  # going straight down is not a bounce
    assert double_letters(logits, chars, text, drop)[0] == "kiki"
