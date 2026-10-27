"""Look into fingerspelling attempts that were read wrong, without starting the app.

  backend/.venv/bin/python scripts/check_spelling.py

The app keeps the last 10 spellings as landmarks (no video) in backend/data/spelling_attempts/. For each one this
prints how many frames it had, how often a hand was seen and which one, the camera shape against the training
videos', and what the installed reader makes of it as recorded and as the app reads it now.

To compare the whole camera frame (the default) with a tall box that follows the signer, spell the same word a few
times as usual and a few times with ?frame=follow added to the call page's address, then compare the readings and
confidences here. "camera height / width" tells them apart: about 1.7 with the box, about 0.56 for a whole webcam frame.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BACKEND = ROOT / "backend"
sys.path.insert(0, str(BACKEND))

import numpy as np  # noqa: E402

from app.config import get_settings  # noqa: E402
from app.vision import fingerspell as F  # noqa: E402


def main() -> int:
    settings = get_settings()
    reader = F.FingerspellReader(settings.assets_dir)
    if not reader.available:
        print(f"No fingerspelling model in {reader.dir}; run scripts/train_fingerspelling.py first.")
        return 1
    target = reader.info.get("train_aspect")
    print(f"Model {reader.info.get('version')}, validation CER {reader.info.get('report', {}).get('val_cer')}, "
          f"training videos' height / width: {target or 'not measured (run train_fingerspelling.py --measure-aspect)'}")
    attempts = sorted((settings.data_dir / "spelling_attempts").glob("*.npy"))
    if not attempts:
        print(f"No attempts in {settings.data_dir / 'spelling_attempts'}: spell something with the ABC button first.")
        return 1
    sess, meta = reader._model
    known = F.SpelledWords(settings.data_dir / "spelled_words.json").list()
    print(f"Names you fingerspell: {', '.join(known) or 'none (add them on the conversation page)'}")
    for path in attempts:
        hol = np.load(path).astype(np.float32)
        raw = F.raw_from_holistic(hol)
        left, right = F._hand_seen(raw[:, :21]), F._hand_seen(raw[:, 21:42])
        fixed = F.raw_from_holistic(F.reslot_by_arm(hol))  # what the app reads: each hand on the side of its arm
        fl, fr = F._hand_seen(fixed[:, :21]), F._hand_seen(fixed[:, 21:42])
        aspect = F.frame_aspect(raw)

        def read(r):
            x = F.features(r)
            (logits,) = sess.run(None, {"x": x[None]})
            return F.greedy_decode(logits[0], meta["chars"]), logits[0], x

        (plain, _, _), (corrected, logits, x) = read(raw), read(F.match_aspect(fixed, target))
        doubled, checks = F.double_letters(logits, meta["chars"], corrected[0], x[:, 42:44])
        print(f"\n{path.stem}: {len(hol)} frames, left hand {left.mean():.0%}, right hand {right.mean():.0%}, "
              f"body {'seen' if aspect else 'not seen'}, camera height / width {aspect or '?'}")
        print(f"  by arm: left hand {fl.mean():.0%}, right hand {fr.mean():.0%}")
        print(f"  read as is:            {plain[0]!r} (confidence {plain[1]:.2f})")
        print(f"  as the app reads it:   {corrected[0]!r} (confidence {corrected[1]:.2f})  (hands by arm, camera shape corrected)")
        held = ", ".join(f"{c['letter']} moved {c['move']} (+{c['extra_nats']}){' doubled' if c['doubled'] else ''}"
                         for c in checks) or "none held long enough"
        print(f"  double letters:        {doubled!r}  (held letters: {held}; doubled from a move of "
              f"{F.DOUBLE_MOVE} up to +{F.DOUBLE_NATS})")
        if known:
            word, scores = F.snap_to_known(logits, meta["chars"], doubled, known)
            near = ", ".join(f"{d['word']} (+{d['extra_nats']})" for d in scores) or "none close enough"
            print(f"  with your names:       {(word or doubled)!r}  (close names, how much less likely: {near}; "
                  f"taken up to +{F.SNAP_NATS})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
