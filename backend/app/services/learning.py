"""Learning from the signer's corrections while the conversation goes on.

Every time the signer taps an alternative under a word (or types what a sign really was), two things happen:

* **Right away:** :class:`PersonalLearning` counts the correction ("WATER was really COFFEE") and each sign the
  signer confirmed. On later signs, :meth:`PersonalLearning.adjust` raises the score of candidates the signer has
  confirmed before and, when the recognizer's top guess is one it has misread before, of what it turned out to
  be. The agent then sees the adjusted candidates.
* **Next training run:** with learning on, the sign's landmarks (never video) are saved as a training clip in
  ``data/personal/`` in the format ``scripts/extract_sign_clips.py`` writes, labelled with what the signer meant.
  ``scripts/train_sign_model.py`` adds them to its training data, so the model learns this signer's signing,
  including new words they typed.
"""
from __future__ import annotations

import csv
import json
import logging
import re
import threading
import time
from collections import Counter
from pathlib import Path

import numpy as np

from ..agent.composer import UtteranceSign

log = logging.getLogger(__name__)

BOOST_CONFIRMED = 0.15  # per earlier confirmation of a label, up to MAX_COUNT
BOOST_CONFUSION = 0.5  # per earlier "top guess X was really Y", up to MAX_COUNT
MAX_COUNT = 4


class PersonalLearning:
    def __init__(self, root: Path, keep_points: np.ndarray | None = None):
        self.root = Path(root)
        self.keep_points = keep_points  # Holistic points to store per frame (the trainer's KEEP)
        self._lock = threading.Lock()
        self.confirmed: Counter[str] = Counter()
        self.confusions: Counter[str] = Counter()  # "X>Y"
        try:
            d = json.loads((self.root / "adaptation.json").read_text())
            self.confirmed.update(d.get("confirmed", {}))
            self.confusions.update(d.get("confusions", {}))
        except (OSError, ValueError):
            pass

    # ------------------------------------------------------------------ using what was learned
    def adjust(self, sign: UtteranceSign) -> UtteranceSign:
        """The sign with its candidates re-scored by this signer's history. A changed top guess is never
        'accepted': the agent infers it from context and the signer can still fix it."""
        if not sign.candidates or not (self.confirmed or self.confusions):
            return sign
        top = sign.label if sign.status == "accepted" else sign.candidates[0]["label"]
        cands = []
        for c in sign.candidates:
            f = 1.0 + BOOST_CONFIRMED * min(self.confirmed[c["label"]], MAX_COUNT)
            f += BOOST_CONFUSION * min(self.confusions[f"{top}>{c['label']}"], MAX_COUNT)
            cands.append({**c, "score": round(float(c["score"]) * f, 4), "learned": f > 1.0})
        cands.sort(key=lambda c: -c["score"])
        if cands[0]["label"] == top and sign.status == "accepted":
            return UtteranceSign(sign.segment_id, sign.status, sign.label, sign.english, sign.score, cands)
        return UtteranceSign(sign.segment_id, "uncertain", None, None, sign.score, cands)

    # ------------------------------------------------------------------ learning
    def record(self, before: str | None, after: str | None, holistic: np.ndarray | None = None,
               sign_name: str | None = None, save_clip: bool = True) -> str | None:
        """Count a confirmation or correction and, when ``save_clip``, store the sign's landmarks as a training
        clip labelled ``sign_name``. Returns the clip's file name, if one was written."""
        if not after:
            return None
        with self._lock:
            self.confirmed[after] += 1
            if before and before != after:
                self.confusions[f"{before}>{after}"] += 1
            self.root.mkdir(parents=True, exist_ok=True)
            (self.root / "adaptation.json").write_text(json.dumps(
                {"confirmed": dict(self.confirmed), "confusions": dict(self.confusions)}, indent=1))
            if not save_clip or holistic is None or not len(holistic) or not sign_name:
                return None
            clip = holistic[:, self.keep_points] if self.keep_points is not None else holistic
            name = re.sub(r"[^a-z0-9]+", "", sign_name.lower())[:40] or "sign"
            fname = f"{name}-{time.strftime('%Y%m%d-%H%M%S')}-{int(time.time() * 1000) % 1000:03d}.npy"
            (self.root / "train").mkdir(exist_ok=True)
            np.save(self.root / "train" / fname, clip.astype(np.float16))
            index = self.root / "train.csv"
            new = not index.exists()
            with index.open("a", newline="") as fh:
                w = csv.writer(fh)
                if new:
                    w.writerow(["file", "sign", "signer"])
                w.writerow([fname, sign_name, "me"])
            return fname

    def stats(self) -> dict:
        n = 0
        index = self.root / "train.csv"
        if index.exists():
            n = max(0, sum(1 for _ in index.open()) - 1)
        return {"corrections": sum(self.confusions.values()), "confirmed": sum(self.confirmed.values()), "saved_clips": n}
