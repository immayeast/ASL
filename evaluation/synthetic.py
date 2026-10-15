"""SYNTHETIC landmark benchmark for testing the agent harness.

This module procedurally generates hand-landmark sequences (no video) for each
vocabulary label from hand-designed motion/handshape prototypes, plus controlled
perturbations (poor lighting, occlusion, fast motion, blur, idle padding,
left-hand dominance, missing hands, unsupported signs, ambiguous blends).

IMPORTANT: the prototypes are simplified stand-ins, NOT linguistically accurate
ASL productions. Results on this benchmark measure whether the agent's decision
policy and tools behave sensibly under controlled conditions. They say nothing
about real-world ASL recognition accuracy.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from _paths import ensure_backend_path

ensure_backend_path()

from app.vision.types import FrameLandmarks, HandObservation, MediaContext  # noqa: E402

FPS = 30.0
SHOULDER_Y, SHOULDER_W = 0.72, 0.30


@dataclass
class Proto:
    curls: tuple  # thumb, index, middle, ring, pinky in [0, 1]
    path: str  # line | circle | nod | tap | shake | hold | snap | swap
    start: tuple  # wrist position (x, y) in shoulder-width units relative to shoulder centre
    end: tuple = (0.0, 0.0)
    radius: float = 0.12
    reps: int = 1
    rot: float = 0.0  # in-plane rotation, radians
    curls_alt: tuple | None = None  # second handshape for 'snap'
    nondom: tuple | None = None  # (x, y, curls) for a static non-dominant hand


FLAT = (0.0, 0.0, 0.0, 0.0, 0.0)
FIST = (0.3, 1.0, 1.0, 1.0, 1.0)

PROTOTYPES: dict[str, Proto] = {
    "HELLO": Proto(FLAT, "line", (0.15, -0.95), (0.55, -0.85), rot=0.3),
    "THANK_YOU": Proto(FLAT, "line", (0.0, -0.6), (0.05, -0.15)),
    "PLEASE": Proto(FLAT, "circle", (0.0, 0.15), radius=0.13, reps=2),
    "SORRY": Proto(FIST, "circle", (0.0, 0.15), radius=0.13, reps=2),
    "YES": Proto((0.4, 1, 1, 1, 1), "nod", (0.25, -0.1), radius=0.07, reps=3),
    "NO": Proto((0.0, 0.0, 0.0, 1, 1), "snap", (0.3, -0.35), curls_alt=(0.6, 0.7, 0.7, 1, 1), reps=2),
    "HELP": Proto((0.0, 1, 1, 1, 1), "line", (0.0, 0.35), (0.0, 0.0), nondom=(0.0, 0.42, FLAT)),
    "MORE": Proto((0.5, 0.55, 0.55, 0.55, 0.55), "tap", (0.15, 0.1), (-0.05, 0.1), reps=2, nondom=(-0.12, 0.1, (0.5, 0.55, 0.55, 0.55, 0.55))),
    "WATER": Proto((0.8, 0.0, 0.0, 0.0, 1.0), "tap", (0.05, -0.5), (0.0, -0.6), reps=2),
    "EAT": Proto((0.6, 0.65, 0.65, 0.65, 0.65), "tap", (0.05, -0.55), (0.0, -0.66), reps=2),
    "BATHROOM": Proto((0.5, 1, 1, 1, 1), "shake", (0.3, 0.0), radius=0.08, reps=3),
    "NAME": Proto((1.0, 0.0, 0.0, 1, 1), "tap", (0.1, 0.05), (0.0, 0.0), reps=2, rot=1.4, nondom=(-0.08, 0.05, (1.0, 0.0, 0.0, 1, 1))),
    "GOOD": Proto(FLAT, "line", (0.0, -0.6), (0.0, 0.2), nondom=(0.0, 0.3, FLAT)),
    "FRIEND": Proto((1.0, 0.5, 1, 1, 1), "swap", (0.05, -0.05), (-0.05, 0.05), reps=2, nondom=(-0.05, 0.05, (1.0, 0.5, 1, 1, 1))),
    "I_LOVE_YOU": Proto((0.0, 0.0, 1.0, 1.0, 0.0), "hold", (0.3, -0.25)),
}

# Out-of-vocabulary prototypes used only as "unsupported sign" test cases.
UNSUPPORTED: dict[str, Proto] = {
    "UNSEEN_CLAW_ZIGZAG": Proto((0.5, 0.5, 0.5, 0.5, 0.5), "shake", (-0.4, -0.9), radius=0.2, reps=4, rot=-0.8),
    "UNSEEN_POINT_ARC": Proto((1.0, 0.0, 1.0, 1.0, 1.0), "circle", (0.6, 0.4), radius=0.35, reps=1, rot=2.2),
}


# ---------------------------------------------------------------- hand geometry
_FINGER_X = [-0.33, -0.11, 0.1, 0.29]
_FINGER_LEN = [(0.42, 0.26, 0.22), (0.46, 0.3, 0.24), (0.43, 0.28, 0.22), (0.34, 0.22, 0.2)]


def hand_landmarks(curls, scale: float, rot: float, wrist_xy, rng: np.random.Generator, jitter: float) -> np.ndarray:
    """21x3 landmarks in normalized image coords for a right hand, palm facing camera."""
    pts = np.zeros((21, 3))
    # thumb: CMC, MCP, IP, TIP
    tc = curls[0]
    base = np.array([-0.32, -0.22, 0.0])
    pts[1] = base
    ang = math.radians(-130 + 70 * tc)  # swings across the palm as it curls
    seg = [0.33, 0.27, 0.22]
    cur = base.copy()
    for k, L in enumerate(seg):
        a = ang + k * tc * 0.5
        cur = cur + L * np.array([math.cos(a), math.sin(a), -0.15 * tc])
        pts[2 + k] = cur
    for f in range(4):
        c = curls[f + 1]
        mcp = np.array([_FINGER_X[f], -0.95 + 0.06 * abs(f - 1.3), 0.0])
        pts[5 + 4 * f] = mcp
        cur = mcp.copy()
        bend = 0.0
        for k, L in enumerate(_FINGER_LEN[f]):
            bend += c * (math.pi / 2) * (1.0 if k < 2 else 0.8)
            cur = cur + L * np.array([0.04 * (f - 1.5), -math.cos(bend), -math.sin(bend)])
            pts[6 + 4 * f + k] = cur
    cr, sr = math.cos(rot), math.sin(rot)
    R = np.array([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]])
    pts = pts @ R.T
    pts *= scale
    pts[:, 0] += wrist_xy[0]
    pts[:, 1] += wrist_xy[1]
    if jitter > 0:
        pts += rng.normal(0, jitter, pts.shape)
    return pts.astype(np.float32)


def _path(p: Proto, t: float) -> tuple[np.ndarray, tuple]:
    s, e = np.array(p.start), np.array(p.end)
    curls = p.curls
    if p.path == "line":
        pos = s + (e - s) * t
    elif p.path == "circle":
        a = 2 * math.pi * p.reps * t
        pos = s + p.radius * np.array([math.cos(a), math.sin(a)])
    elif p.path == "nod":
        pos = s + np.array([0.0, p.radius * math.sin(2 * math.pi * p.reps * t)])
    elif p.path == "shake":
        pos = s + np.array([p.radius * math.sin(2 * math.pi * p.reps * t), 0.0])
    elif p.path == "tap":
        k = 0.5 - 0.5 * math.cos(2 * math.pi * p.reps * t)
        pos = s + (e - s) * k
    elif p.path == "snap":
        pos = s
        k = 0.5 - 0.5 * math.cos(2 * math.pi * p.reps * t)
        curls = tuple(a + (b - a) * k for a, b in zip(p.curls, p.curls_alt))
    elif p.path == "swap":
        k = 0.5 - 0.5 * math.cos(math.pi * p.reps * t)
        pos = s + (e - s) * k
    else:  # hold
        pos = s + np.array([0.01 * math.sin(6 * t), 0.0])
    return pos, curls


# ---------------------------------------------------------------- signers and cases
@dataclass
class Signer:
    sid: str
    offset: np.ndarray
    scale: float
    speed: float
    rot: float
    left_handed: bool = False


def make_signer(sid: str, rng: np.random.Generator, left_handed: bool = False) -> Signer:
    return Signer(sid, rng.normal(0, 0.05, 2), float(rng.uniform(0.085, 0.11)), float(rng.uniform(0.85, 1.2)),
                  float(rng.normal(0, 0.12)), left_handed)


CASES = ["clear", "idle_padding", "poor_lighting", "occlusion", "fast_motion", "blurry", "left_handed",
         "missing_hands", "unsupported", "ambiguous"]


@dataclass
class SyntheticClip:
    label: str  # ground-truth label (or "UNSUPPORTED" for out-of-vocabulary)
    case: str
    signer: str
    latent: dict[int, tuple[FrameLandmarks, float]]  # frame -> (landmarks, detection confidence)
    n_frames: int
    brightness: np.ndarray
    sharpness: np.ndarray
    pixel_motion: np.ndarray
    meta: dict = field(default_factory=dict)


class SyntheticDetector:
    """Returns the latent landmarks of frames whose simulated detection confidence
    clears the requested threshold (lower thresholds recover more frames, as with MediaPipe)."""

    def __init__(self, clip: SyntheticClip):
        self.clip = clip

    def detect(self, frame_indices, min_confidence):
        out = {}
        for i in frame_indices:
            if i not in self.clip.latent:
                continue
            fl, conf = self.clip.latent[i]
            hands = [h for h in fl.hands if conf >= min_confidence]
            out[i] = FrameLandmarks(i, fl.timestamp_ms, hands, fl.pose, min_confidence)
        return out


def _pose(signer: Signer) -> np.ndarray:
    p = np.zeros((33, 3), dtype=np.float32)
    cx = 0.5 + signer.offset[0] * 0.5
    p[0] = (cx, SHOULDER_Y - 0.28, 0)
    p[11] = (cx + SHOULDER_W / 2, SHOULDER_Y, 0)
    p[12] = (cx - SHOULDER_W / 2, SHOULDER_Y, 0)
    return p


def generate_clip(label: str, case: str, signer: Signer, rng: np.random.Generator, jitter_scale: float = 1.0,
                  speed_jitter: float = 0.0) -> SyntheticClip:
    proto = UNSUPPORTED[label] if label in UNSUPPORTED else PROTOTYPES[label]
    blend = None
    if case == "ambiguous":
        # 55/45 handshape blend of two signs that share a movement (PLEASE vs SORRY)
        pair = {"PLEASE": "SORRY", "SORRY": "PLEASE"}.get(label, "SORRY")
        blend = (PROTOTYPES[pair], 0.45)
    duration = 1.4 / signer.speed * (1.0 + (rng.uniform(-speed_jitter, speed_jitter) if speed_jitter else 0.0))
    if case == "fast_motion":
        duration *= 0.4
    n_sign = max(8, int(duration * FPS))
    pad = int(0.9 * FPS) if case == "idle_padding" else int(rng.integers(2, 6))
    n = n_sign + 2 * pad
    jitter = {"blurry": 0.012, "fast_motion": 0.008, "poor_lighting": 0.006}.get(case, 0.003) * jitter_scale
    pose = _pose(signer)
    centre = np.array([0.5 + signer.offset[0] * 0.5, SHOULDER_Y])
    latent = {}
    wrists = []
    rest = centre + np.array([0.12, 0.25])
    for i in range(n):
        if pad <= i < pad + n_sign:
            t = (i - pad) / max(1, n_sign - 1)
            pos, curls = _path(proto, t)
            if blend is not None:
                _, c2 = _path(blend[0], t)
                curls = tuple((1 - blend[1]) * a + blend[1] * b for a, b in zip(curls, c2))
            wrist = centre + (pos + signer.offset) * SHOULDER_W
            rot = proto.rot + signer.rot
        else:
            wrist, curls, rot = rest, (0.3, 0.3, 0.3, 0.3, 0.3), 0.2 + signer.rot  # resting hand, visible
        hands = [HandObservation(hand_landmarks(curls, signer.scale, rot, wrist, rng, jitter), "Right", 0.95)]
        if proto.nondom is not None and pad <= i < pad + n_sign:
            nx, ny, nc = proto.nondom
            nw = centre + (np.array([nx, ny]) + signer.offset) * SHOULDER_W + np.array([-0.06, 0.0])
            hands.append(HandObservation(hand_landmarks(nc, signer.scale, -0.4, nw, rng, jitter), "Left", 0.93))
        if signer.left_handed or case == "left_handed":
            for h in hands:
                h.landmarks[:, 0] = 1.0 - h.landmarks[:, 0]
                h.handedness = "Left" if h.handedness == "Right" else "Right"
            pose_i = pose.copy()
            pose_i[:, 0] = 1.0 - pose_i[:, 0]
        else:
            pose_i = pose
        conf = float(rng.uniform(0.75, 0.98))
        if case == "poor_lighting" and rng.random() < 0.65:
            conf = float(rng.uniform(0.32, 0.48))  # missed at 0.5, recovered at 0.3
        if case == "blurry" and rng.random() < 0.3:
            conf = float(rng.uniform(0.35, 0.5))
        if case == "occlusion" and pad + int(0.3 * n_sign) <= i < pad + int(0.75 * n_sign):
            hands = hands[1:]  # dominant hand occluded
        if case == "missing_hands":
            hands = []
        latent[i] = (FrameLandmarks(i, i * 1000 / FPS, hands, pose_i, 0.5), conf)
        wrists.append(hands[0].landmarks[0, :2] if hands else (wrists[-1] if wrists else np.array([0.5, 0.9])))
    w = np.asarray(wrists)
    motion = np.concatenate([[0.0], np.linalg.norm(np.diff(w, axis=0), axis=1)]) * 2.0
    motion[motion < 0.004] = 0.0005
    brightness = np.full(n, 0.12 if case == "poor_lighting" else 0.5) + rng.normal(0, 0.01, n)
    sharp = np.full(n, 25.0 if case == "blurry" else (70.0 if case == "fast_motion" else 180.0)) + rng.normal(0, 5, n)
    truth = "UNSUPPORTED" if label in UNSUPPORTED else label
    return SyntheticClip(truth, case, signer.sid, latent, n, brightness, sharp, motion, {"source_proto": label, "pad": pad, "n_sign": n_sign})


def context_for(clip: SyntheticClip) -> MediaContext:
    return MediaContext(kind="video", fps=FPS, n_frames=clip.n_frames, width=640, height=480, detector=SyntheticDetector(clip),
                        frames=None, pixel_motion=clip.pixel_motion, brightness=clip.brightness, sharpness=clip.sharpness,
                        synthetic=True)


# ---------------------------------------------------------------- live streams
@dataclass
class SyntheticStream:
    """A continuous SYNTHETIC signing stream for the live segmenter: rest, then each sign with a
    short transition in and out of the rest position, separated by ``rest_ms`` of resting hands."""

    frames: list[tuple[float, FrameLandmarks]]  # (timestamp ms, landmarks)
    truth: list[tuple[str, float, float]]  # (label, start ms, end ms) of each sign's core movement


def _rest_hand(signer: Signer, rng: np.random.Generator, jitter: float) -> HandObservation:
    centre = np.array([0.5 + signer.offset[0] * 0.5, SHOULDER_Y])
    return HandObservation(hand_landmarks((0.3, 0.3, 0.3, 0.3, 0.3), signer.scale, 0.2 + signer.rot, centre + np.array([0.12, 0.25]), rng, jitter),
                           "Right", 0.95)


def generate_stream(labels: list[str], signer: Signer, rng: np.random.Generator, fps: float = FPS, rest_ms: float = 700.0,
                    transition_ms: float = 300.0, lead_ms: float = 600.0, tail_ms: float = 2500.0, rest_visible: bool = True) -> SyntheticStream:
    step = 1000.0 / fps
    pose = _pose(signer)
    out: list[tuple[float, FrameLandmarks]] = []
    truth: list[tuple[str, float, float]] = []
    t = 0.0

    def emit(hands: list[HandObservation]) -> None:
        nonlocal t
        out.append((t, FrameLandmarks(len(out), t, hands, pose, 0.5)))
        t += step

    def rest(ms: float) -> None:
        for _ in range(int(ms / step)):
            emit([_rest_hand(signer, rng, 0.003)] if rest_visible else [])

    rest(lead_ms)
    for label in labels:
        clip = generate_clip(label, "clear", signer, rng)
        pad, n_sign = clip.meta["pad"], clip.meta["n_sign"]
        # the sign itself, without the clip's resting pad, resampled from the clip's 30 fps to the stream rate
        core = [clip.latent[pad + int(round(k * FPS / fps))][0] for k in range(int(n_sign * fps / FPS))]
        rest_lm = _rest_hand(signer, rng, 0.0).landmarks
        n_tr = max(1, int(transition_ms / step))
        for k in range(n_tr):  # move from rest into the sign's first pose
            a = (k + 1) / (n_tr + 1)
            emit([HandObservation(((1 - a) * rest_lm + a * core[0].hands[0].landmarks).astype(np.float32), "Right", 0.95)])
        start = t
        for fl in core:
            emit(fl.hands)
        truth.append((label, start, t - step))
        last = core[-1].hands[0].landmarks if core[-1].hands else rest_lm
        for k in range(n_tr):  # back to rest
            a = (k + 1) / (n_tr + 1)
            emit([HandObservation(((1 - a) * last + a * rest_lm).astype(np.float32), "Right", 0.95)])
        rest(rest_ms)
    rest(tail_ms - rest_ms)
    return SyntheticStream(out, truth)
