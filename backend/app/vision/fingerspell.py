"""Reading fingerspelled letters (names, a word the sign model got wrong) from the holistic landmarks.

The reader is a small CTC model trained on Kaggle's asl-fingerspelling landmarks by
scripts/train_fingerspelling.py: it turns a stretch of frames into a string, so letters need no pauses between
them. Its input is the signing hand only (mirrored so left- and right-handed signers look alike), measured from
its wrist, plus where the wrist is relative to the nose and how the hand moves (see features()). The same code
builds the features in training and in the app.
"""
from __future__ import annotations

import json
import logging
from functools import cached_property
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

MODEL_FILE = "fingerspell.onnx"
INFO_FILE = "fingerspell.json"
INPUT = "spell-v1"

# raw layout: left hand 21, right hand 21, pose nose and both shoulders, as (x, y)
N_RAW = 45
NOSE, L_SHOULDER, R_SHOULDER = 42, 43, 44
_HOLISTIC = np.concatenate((np.arange(468, 489), np.arange(522, 543), [489, 500, 501]))  # app.vision.sign_model layout
N_FEATURES = 42 + 2 + 42 + 1


_L_HAND, _R_HAND, _POSE_WRISTS = slice(468, 489), slice(522, 543), (489 + 15, 489 + 16)  # holistic layout


def reslot_by_arm(frames: np.ndarray) -> np.ndarray:
    """Holistic frames with each hand moved to the side of the arm it is on (the pose's wrists).

    The hand model's left / right label flips from frame to frame for a hand seen face-on, as a spelling hand is, so
    one hand ends up split between both slots and the reader sees half its frames. The pose knows which arm is which,
    so each hand goes to the slot of the pose wrist it is nearest. Frames without the pose keep their labels."""
    f = np.array(frames, np.float32)
    left, right = f[:, _L_HAND, :2], f[:, _R_HAND, :2]
    pl, pr = f[:, _POSE_WRISTS[0], :2], f[:, _POSE_WRISTS[1], :2]
    for t in range(len(f)):
        hands = [h for h in (left[t], right[t]) if np.isfinite(h).all()]
        if not hands or not (np.isfinite(pl[t]).all() and np.isfinite(pr[t]).all()):
            continue
        slots = {}
        for h in sorted(hands, key=lambda h: -abs(np.linalg.norm(h[0] - pl[t]) - np.linalg.norm(h[0] - pr[t]))):
            side = "left" if np.linalg.norm(h[0] - pl[t]) <= np.linalg.norm(h[0] - pr[t]) else "right"
            if side in slots:  # both nearest the same wrist: the other one goes to the other side
                side = "right" if side == "left" else "left"
            slots[side] = h
        new = np.full((2, 21, 2), np.nan, np.float32)
        for i, side in enumerate(("left", "right")):
            if side in slots:
                new[i] = slots[side]
        f[t, _L_HAND, :2], f[t, _R_HAND, :2] = new[0], new[1]
        if f.shape[-1] > 2:
            f[t, _L_HAND, 2:], f[t, _R_HAND, 2:] = np.nan, np.nan  # depth is not used for spelling
    return f


def raw_from_holistic(frames: np.ndarray) -> np.ndarray:
    """(T, 543, >=2) holistic landmarks in the app's layout -> (T, 45, 2), NaN where not detected."""
    return np.asarray(frames, np.float32)[:, _HOLISTIC, :2]


POSE_ASPECT = 1.85  # a person's shoulder width / nose-to-shoulders height, in pixels (as in app.vision.sign_model)


def frame_aspect(raw: np.ndarray) -> float | None:
    """Estimated frame height / width of a recording, from the shoulders and the nose (None without them).

    Landmark x is a fraction of the frame's width and y of its height, so the same hand is measured differently by a
    tall phone video and a wide webcam: the reader corrects for that with this (see FingerspellReader.read)."""
    raw = np.asarray(raw, np.float32)
    nose, ls, rs = raw[:, NOSE], raw[:, L_SHOULDER], raw[:, R_SHOULDER]
    with np.errstate(invalid="ignore", divide="ignore"):
        h = (ls[:, 1] + rs[:, 1]) / 2 - nose[:, 1]
        r = np.abs(ls[:, 0] - rs[:, 0]) / np.where(h > 1e-3, h, np.nan) / POSE_ASPECT
    r = r[np.isfinite(r)]
    return float(np.clip(np.median(r), 0.3, 3.0)) if len(r) >= 2 else None


def match_aspect(raw: np.ndarray, target: float | None) -> np.ndarray:
    """Rescale y so a recording looks as if it came from a camera of the given height / width (the training videos')."""
    a = frame_aspect(raw) if target else None
    if not a:
        return raw
    raw = np.array(raw, np.float32)
    raw[..., 1] = (raw[..., 1] - 0.5) * (a / target) + 0.5
    return raw


def _hand_seen(hand: np.ndarray) -> np.ndarray:
    return np.isfinite(hand).all(axis=(1, 2))


def features(raw: np.ndarray) -> np.ndarray:
    """(T, 45, 2) raw landmarks -> (T, N_FEATURES) float32: the spelling hand's shape (21 points from the wrist,
    in hand sizes), its wrist from the nose (in shoulder widths), its frame-to-frame motion, and whether it is seen."""
    raw = np.asarray(raw, np.float32)
    left, right = raw[:, :21], raw[:, 21:42]
    seen_l, seen_r = _hand_seen(left), _hand_seen(right)
    mirror = seen_l.sum() > seen_r.sum()
    hand, seen = (left, seen_l) if mirror else (right, seen_r)
    hand = hand.copy()
    pose = raw[:, NOSE:].copy()
    if mirror:  # the left hand spells: mirror everything so it looks like a right hand
        hand[..., 0] = 1.0 - hand[..., 0]
        pose[..., 0] = 1.0 - pose[..., 0]
    wrist = hand[:, :1]
    scale = np.linalg.norm(hand[:, 9] - hand[:, 0], axis=-1)  # wrist to middle-finger knuckle
    scale = np.where(np.isfinite(scale) & (scale > 1e-4), scale, np.nan)
    shape = (hand - wrist) / scale[:, None, None]
    shoulders = np.linalg.norm(pose[:, 1] - pose[:, 2], axis=-1)
    fallback = np.nanmedian(scale) * 3.0 if np.isfinite(scale).any() else 1.0  # about a shoulder width
    shoulders = np.where(np.isfinite(shoulders) & (shoulders > 1e-4), shoulders, fallback)
    where = (hand[:, 0] - pose[:, 0]) / shoulders[:, None]
    shape = shape.reshape(len(raw), 42)
    motion = np.zeros_like(shape)
    motion[1:] = shape[1:] - shape[:-1]
    out = np.concatenate((shape, where, motion, seen[:, None].astype(np.float32)), axis=1)
    out[~seen] = 0.0
    return np.nan_to_num(np.clip(out, -10, 10), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def greedy_decode(logits: np.ndarray, chars: list[str]) -> tuple[str, float]:
    """CTC best path (blank = 0) -> (text, mean probability of the kept letters)."""
    z = logits - logits.max(axis=-1, keepdims=True)
    p = np.exp(z)
    p /= p.sum(axis=-1, keepdims=True)
    best = p.argmax(-1)
    text, conf, prev = [], [], 0
    for t, k in enumerate(best):
        if k != 0 and k != prev:
            text.append(chars[k - 1])
            conf.append(p[t, k])
        prev = k
    return "".join(text), float(np.mean(conf)) if conf else 0.0


def _log_softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=-1, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=-1, keepdims=True))


def ctc_nll(logp: np.ndarray, text: str, chars: list[str]) -> float:
    """-log P(text | frames) under CTC (blank = 0), summed over every alignment; inf for a letter the model lacks."""
    try:
        ids = [chars.index(c) + 1 for c in text]
    except ValueError:
        return float("inf")
    ext = [0]
    for k in ids:
        ext += [k, 0]
    S, T = len(ext), len(logp)
    if T == 0 or not ids:
        return float(-logp[:, 0].sum()) if not ids else float("inf")
    a = np.full(S, -np.inf)
    a[0], a[1] = logp[0, 0], logp[0, ext[1]]
    for t in range(1, T):
        prev = a
        a = prev.copy()
        a[1:] = np.logaddexp(a[1:], prev[:-1])
        skip = np.array([s >= 2 and ext[s] != 0 and ext[s] != ext[s - 2] for s in range(S)])
        a[2:] = np.where(skip[2:], np.logaddexp(a[2:], prev[:-2]), a[2:])
        a += logp[t, ext]
    return float(-np.logaddexp(a[-1], a[-2]))


def edit_distance(a: str, b: str) -> int:
    row = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        prev, row[0] = row[0], i
        for j, cb in enumerate(b, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (ca != cb))
    return row[-1]


# A double letter (the two K's of "kikki") is signed by holding the handshape and sliding it a little to the side or
# bouncing it. The reader rarely puts the pause between them that CTC needs, so it reads one K; a held letter whose
# wrist slides or bounces this far (in shoulder widths) while the reader stays on it is read twice, when the reader
# finds the double nearly as likely (DOUBLE_NATS).
DOUBLE_MOVE = 0.12
DOUBLE_MIN_FRAMES = 4
DOUBLE_NATS = 6.0


def letter_runs(logits: np.ndarray) -> list[tuple[int, int, int]]:
    """The best path's letters as (class, first frame, last frame + 1): one per letter greedy_decode keeps."""
    best = logits.argmax(-1)
    runs, prev = [], 0
    for t, k in enumerate(best):
        if k != 0 and k == prev and runs:
            runs[-1] = (k, runs[-1][1], t + 1)
        elif k != 0:
            runs.append((int(k), t, t + 1))
        prev = k
    return runs


def held_move(where: np.ndarray, t0: int, t1: int) -> float:
    """How far the wrist slid sideways or bounced (down and back up) while one letter was held. A hand dropping to
    rest after the last letter goes down without coming back, so it does not count as a bounce."""
    w = where[t0:t1]
    w = w[np.isfinite(w).all(axis=1) & (np.abs(w).sum(axis=1) > 0)]
    if len(w) < 2:
        return 0.0
    y = w[:, 1]
    bounce = np.ptp(y) - abs(float(y[-1] - y[0]))
    return float(max(np.ptp(w[:, 0]), bounce))


def double_letters(logits: np.ndarray, chars: list[str], text: str, where: np.ndarray) -> tuple[str, list[dict]]:
    """`text` with each held letter that slid or bounced read twice (see DOUBLE_MOVE). Returns the text and, for each
    letter held long enough, how far it moved and how much less likely the reader finds it doubled."""
    runs = letter_runs(logits)
    if len(runs) != len(text):
        return text, []
    logp = _log_softmax(logits)
    base = ctc_nll(logp, text, chars)
    out, checks, extra = list(text), [], 0
    for i, (_k, t0, t1) in enumerate(runs):
        if t1 - t0 < DOUBLE_MIN_FRAMES:
            continue
        move = held_move(where, t0, t1)
        doubled = text[: i + 1] + text[i] + text[i + 1:]
        cost = ctc_nll(logp, doubled, chars) - base
        take = move >= DOUBLE_MOVE and cost <= DOUBLE_NATS
        checks.append({"letter": text[i], "at": i, "frames": t1 - t0, "move": round(move, 3), "extra_nats": round(cost, 2),
                       "doubled": take})
        if take:
            out.insert(i + 1 + extra, text[i])
            extra += 1
    return "".join(out), checks


SNAP_NATS = 4.0  # a known word may be this much less likely than the plain reading and still be taken


def snap_to_known(logits: np.ndarray, chars: list[str], text: str, words: list[str]) -> tuple[str | None, list[dict]]:
    """The signer's known words (a name they spell often) that the plain reading `text` is close to, scored by how
    well each explains the frames. Returns the word to use instead of `text` (None: keep it) and the scores."""
    if not text or not words:
        return None, []
    logp = _log_softmax(logits)
    base = ctc_nll(logp, text, chars)
    scored = []
    for w in dict.fromkeys(x.lower() for x in words):
        if w != text and edit_distance(text, w) <= max(1, round(len(w) * 0.6)):
            scored.append({"word": w, "extra_nats": round(ctc_nll(logp, w, chars) - base, 2)})
    scored.sort(key=lambda d: d["extra_nats"])
    best = scored[0] if scored and scored[0]["extra_nats"] <= SNAP_NATS else None
    return (best["word"] if best else None), scored


class SpelledWords:
    """Names and words this signer spells often, kept in <data_dir>/spelled_words.json: readings close to one of
    them are snapped to it (see snap_to_known), since a double letter or a rushed letter is easily misread."""

    MAX = 50

    def __init__(self, path: Path):
        self.path = Path(path)

    def list(self) -> list[str]:
        try:
            words = json.loads(self.path.read_text())
        except (OSError, ValueError):
            return []
        return [str(w) for w in words if isinstance(w, str)] if isinstance(words, list) else []

    def set(self, words: list[str]) -> list[str]:
        clean = []
        for w in words:
            w = "".join(c for c in str(w).lower() if c.isalpha() or c in " '-").strip()[:30]
            if len(w) >= 2 and w not in clean:
                clean.append(w)
        clean = clean[-self.MAX:]
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(clean))
        except OSError as e:
            log.warning("could not save the spelled words: %s", e)
        return clean

    def add(self, word: str) -> None:
        words = self.list()
        if word.lower() not in words:
            self.set(words + [word])


class FingerspellReader:
    """Loads backend/assets/fingerspell/fingerspell.onnx when it has been trained; .available says whether it is."""

    def __init__(self, assets_dir: Path):
        self.dir = Path(assets_dir) / "fingerspell"

    @cached_property
    def _model(self):
        path, info = self.dir / MODEL_FILE, self.dir / INFO_FILE
        if not (path.exists() and info.exists()):
            return None
        try:
            import onnxruntime as ort

            meta = json.loads(info.read_text())
            if meta.get("input") != INPUT:
                log.warning("Fingerspelling model %s has input %r, this app reads %r; retrain it", path, meta.get("input"), INPUT)
                return None
            sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
            return sess, meta
        except Exception as e:  # noqa: BLE001 - a broken model must not stop the app
            log.warning("Could not load the fingerspelling model %s: %s", path, e)
            return None

    @property
    def available(self) -> bool:
        return self._model is not None

    @property
    def info(self) -> dict:
        return self._model[1] if self._model else {}

    def read(self, holistic_frames: np.ndarray, words: list[str] | None = None) -> tuple[str, float]:
        """Holistic frames (T, 543, 2 or 3) of someone spelling -> (letters, confidence). ("", 0.0) without a model.
        With `words` (the signer's known names and words), a reading close to one of them becomes that word."""
        if self._model is None or len(holistic_frames) < 3:
            return "", 0.0
        sess, meta = self._model
        # the camera's shape made to match the training videos' (train_aspect, measured by the training script)
        raw = match_aspect(raw_from_holistic(reslot_by_arm(holistic_frames)), meta.get("train_aspect"))
        x = features(raw)[None]
        (logits,) = sess.run(None, {"x": x})
        text, conf = greedy_decode(logits[0], meta["chars"])
        text, _ = double_letters(logits[0], meta["chars"], text, x[0, :, 42:44])
        known, _ = snap_to_known(logits[0], meta["chars"], text, words or [])
        return (known, conf) if known else (text, conf)
