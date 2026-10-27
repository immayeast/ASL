"""Live translation: recognize signs while the person is signing.

The browser streams webcam frames (JPEG) or ready-made hand landmarks over a WebSocket.
For each frame the translator

1. extracts landmarks (MediaPipe in streaming VIDEO mode, kept open for the session),
2. feeds them to the online :class:`StreamSegmenter`, which decides when a sign starts
   and ends,
3. while a sign is in progress, sends a tentative guess every ~0.5 s ("partial"),
4. when a sign ends, runs the recognizer on just that sign, retries mirrored when the
   first pass misses the acceptance bar (left-hand-dominant signers), and sends the
   caption with an accepted / uncertain / unrecognized status,
5. when the signer pauses for longer, hands the utterance to the composer (LLM or rule)
   to phrase the recognized signs as an English sentence.

Raw frames are held in memory only while the sign they belong to is being processed and
are never written to disk.
"""
from __future__ import annotations

import json
import logging
import struct
import time
import uuid
from dataclasses import dataclass, field

import cv2
import numpy as np

from ..agent import policies
from ..agent.composer import LLMComposer, RuleComposer, UtteranceSign
from ..config import Settings
from ..models.schemas import RecognitionResult
from ..vision import media as M
from ..vision.face_markers import BrowTracker, brow_measures
from ..vision.features import InsufficientLandmarks
from ..vision.landmarks import FACE_MODEL, HAND_MODEL, POSE_MODEL, _mp_image, model_path
from ..vision.recognizer import Recognizer, RecognizerUnavailable, english_for
from ..vision.streaming import SegmenterConfig, SegmentEvent, StreamFrame, StreamSegmenter
from ..vision.types import FrameLandmarks, HandObservation, MediaContext, Segment

log = logging.getLogger(__name__)

TIMELINE_FPS = 30.0  # segments are re-indexed on a uniform 30 fps time axis before feature extraction


class LiveInputError(ValueError):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


class _NoDetector:
    def detect(self, frame_indices, min_confidence):
        return {}


# What the call view draws: the upper body (pose 0-24) and, of the face mesh, its outline, eyebrows, eyes and lips,
# in the order the page joins them (see OVERLAY_FACE_PARTS in frontend/src/components/call.tsx).
OVERLAY_POSE = 25
_FACE_OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176,
              149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]
_BROWS = [70, 63, 105, 66, 107, 300, 293, 334, 296, 336]
_EYES = [33, 160, 158, 133, 153, 144, 362, 385, 387, 263, 373, 380]
_LIPS = [61, 40, 37, 0, 267, 270, 291, 321, 314, 17, 84, 91]
OVERLAY_FACE = np.array(_FACE_OVAL + _BROWS + _EYES + _LIPS)


class StreamingLandmarker:
    """MediaPipe hand (and optionally pose and face) landmarkers in VIDEO mode, kept open for one live session
    so tracking carries over from frame to frame.

    With ``parallel`` the pose and face models run on their own threads while the hand model runs (MediaPipe releases
    the GIL), so a frame takes about as long as the hand model alone instead of all three in a row. Extraction runs
    one landmarker per CPU core already and turns it off."""

    def __init__(self, model_dir, use_pose: bool = True, min_confidence: float = 0.5, use_face: bool = False,
                 parallel: bool = True):
        from mediapipe.tasks.python import BaseOptions, vision

        self._last_ts = -1
        # Finding a hand that is not tracked yet (the second hand coming up) uses a lower threshold than keeping one:
        # MediaPipe's palm detector sees the whole frame shrunk to 192 pixels, where a second hand is small.
        self.hands = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_path(model_dir, HAND_MODEL))),
            running_mode=vision.RunningMode.VIDEO, num_hands=2, min_hand_detection_confidence=min(min_confidence, 0.25),
            min_hand_presence_confidence=min_confidence, min_tracking_confidence=min_confidence))
        self.pose = None
        if use_pose and (model_dir / POSE_MODEL).exists():
            self.pose = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=str(model_dir / POSE_MODEL)), running_mode=vision.RunningMode.VIDEO, num_poses=1))
        self.face = None  # lip points for the pretrained sign model
        if use_face and (model_dir / FACE_MODEL).exists():
            self.face = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=str(model_dir / FACE_MODEL)), running_mode=vision.RunningMode.VIDEO, num_faces=1))
        self._pool = None
        if parallel and (self.pose is not None or self.face is not None):
            from concurrent.futures import ThreadPoolExecutor

            self._pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="mediapipe")

    def _pose(self, img, ts):
        pr = self.pose.detect_for_video(img, ts)
        return np.array([[p.x, p.y, p.z] for p in pr.pose_landmarks[0]], dtype=np.float32) if pr.pose_landmarks else None

    def _face(self, img, ts):
        fr = self.face.detect_for_video(img, ts)
        return np.array([[p.x, p.y, p.z] for p in fr.face_landmarks[0]], dtype=np.float32) if fr.face_landmarks else None

    def detect(self, frame_bgr: np.ndarray, t_ms: float, index: int) -> FrameLandmarks:
        ts = max(int(t_ms), self._last_ts + 1)  # MediaPipe needs strictly increasing timestamps
        self._last_ts = ts
        img = _mp_image(frame_bgr)
        pending = {}
        if self._pool is not None:  # pose and face alongside the hands
            pending = {name: self._pool.submit(fn, img, ts) for name, fn in (("pose", self._pose), ("face", self._face))
                       if getattr(self, name) is not None}
        res = self.hands.detect_for_video(img, ts)
        hands = [HandObservation(np.array([[p.x, p.y, p.z] for p in lm], dtype=np.float32), hd[0].category_name, float(hd[0].score))
                 for lm, hd in zip(res.hand_landmarks, res.handedness)]
        if pending:
            pose = pending["pose"].result() if "pose" in pending else None
            face = pending["face"].result() if "face" in pending else None
        else:
            pose = self._pose(img, ts) if self.pose is not None else None
            face = self._face(img, ts) if self.face is not None and hands else None
        if not hands:
            face = None  # the sign model only reads frames with a hand
        return FrameLandmarks(index, t_ms, hands, pose, 0.5, face)

    def close(self) -> None:
        if self._pool is not None:
            self._pool.shutdown(wait=True)
        self.hands.close()
        for m in (self.pose, self.face):
            if m is not None:
                m.close()


def decode_frame_packet(data: bytes, max_bytes: int) -> tuple[float, np.ndarray]:
    """Binary frame message: 8-byte little-endian float64 capture time (ms), then a JPEG/PNG/WebP image."""
    if len(data) > max_bytes:
        raise LiveInputError("frame_too_large", f"Frame is {len(data) / 1e6:.1f} MB; the limit is {max_bytes / 1e6:.1f} MB.")
    if len(data) < 16:
        raise LiveInputError("bad_frame", "Frame message is too short.")
    (t_ms,) = struct.unpack("<d", data[:8])
    sniffed = M.sniff_format(data[8:72])
    if not np.isfinite(t_ms) or sniffed is None or sniffed[0] != "image":
        raise LiveInputError("bad_frame", "Frame messages must be an 8-byte timestamp followed by a JPEG, PNG or WebP image.")
    img = cv2.imdecode(np.frombuffer(data, dtype=np.uint8, offset=8), cv2.IMREAD_COLOR)
    if img is None:
        raise LiveInputError("bad_frame", "The frame image could not be decoded.")
    h, w = img.shape[:2]
    scale = M.MAX_DECODE_SIDE / max(h, w)
    if scale < 1.0:
        img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    return float(t_ms), img


def parse_landmarks_message(msg: dict, index: int) -> tuple[float, FrameLandmarks]:
    """JSON landmarks message (for clients that run hand tracking on the device):
    {"type": "landmarks", "t": ms, "hands": [{"handedness": "Right", "score": 0.9, "landmarks": [[x, y, z] x 21]}],
     "pose": [[x, y, z] x 33] | null, "face": [[x, y, z] x 478] | null (optional)}. Coordinates are MediaPipe-normalized and not mirrored."""
    try:
        t_ms = float(msg["t"])
        hands = []
        for h in msg.get("hands") or []:
            lm = np.asarray(h["landmarks"], dtype=np.float32)
            if lm.shape != (21, 3) or not np.isfinite(lm).all():
                raise ValueError("each hand needs 21 [x, y, z] landmarks")
            label = "Left" if h.get("handedness") == "Left" else "Right"
            hands.append(HandObservation(lm, label, float(h.get("score", 1.0))))
        face = msg.get("face")
        face_arr = None
        if face is not None:
            face_arr = np.asarray(face, dtype=np.float32)
            if face_arr.ndim != 2 or face_arr.shape[0] < 468 or face_arr.shape[1] != 3 or not np.isfinite(face_arr).all():
                raise ValueError("face needs 468 or 478 [x, y, z] landmarks")
        pose = msg.get("pose")
        pose_arr = None
        if pose is not None:
            pose_arr = np.asarray(pose, dtype=np.float32)
            if pose_arr.shape != (33, 3) or not np.isfinite(pose_arr).all():
                raise ValueError("pose needs 33 [x, y, z] landmarks")
    except (KeyError, TypeError, ValueError) as e:
        raise LiveInputError("bad_landmarks", f"Invalid landmarks message: {e}") from e
    if not np.isfinite(t_ms) or len(hands) > 2:
        raise LiveInputError("bad_landmarks", "Invalid landmarks message: bad timestamp or more than two hands.")
    return t_ms, FrameLandmarks(index, t_ms, hands, pose_arr, 0.5, face_arr)


def segment_context(frames: list[StreamFrame]) -> tuple[MediaContext, Segment]:
    """A clip-shaped context for one live sign, so the recognizers see exactly what they see for an upload.
    Frames are placed on a uniform 30 fps time axis (live frames arrive at uneven intervals)."""
    t0 = frames[0].t_ms
    track: dict[int, FrameLandmarks] = {}
    for f in frames:
        idx = int(round((f.t_ms - t0) * TIMELINE_FPS / 1000.0))
        if idx in track and len(track[idx].hands) >= len(f.landmarks.hands):
            continue
        lm = f.landmarks
        track[idx] = FrameLandmarks(idx, f.t_ms - t0, lm.hands, lm.pose, lm.detection_confidence, lm.face)
    n = max(track) + 1
    images = None
    if all(f.image is not None for f in frames):
        # nearest captured image for every slot on the time axis (only the gesture recognizer reads pixels)
        times = np.array([f.t_ms - t0 for f in frames])
        images = [frames[int(np.abs(times - i * 1000.0 / TIMELINE_FPS).argmin())].image for i in range(n)]
    h, w = (frames[0].image.shape[:2] if frames[0].image is not None else (0, 0))
    ctx = MediaContext(kind="video", fps=TIMELINE_FPS, n_frames=n, width=w, height=h, detector=_NoDetector(), frames=images, track=track)
    return ctx, Segment(0, n - 1, 0.0, 1.0)


def judge(res: RecognitionResult) -> tuple[str, str]:
    """Per-sign acceptance, using the same thresholds as the agent's uncertainty policy
    (docs/architecture.md). Live captions cannot wait for multi-attempt agreement, so an
    uncalibrated score is accepted only at the stricter single-score bar."""
    c = res.candidate_signs
    if not c:
        return "unrecognized", "no supported sign candidates"
    top = c[0].score
    margin = top - (c[1].score if len(c) > 1 else 0.0)
    if res.novelty is not None and res.novelty > policies.NOVELTY_LIMIT:
        return "unrecognized", f"movement looks unlike the trained signs (novelty {res.novelty:.2f})"
    if res.calibrated and top >= policies.ACCEPT_PROB and margin >= policies.ACCEPT_MARGIN:
        return "accepted", f"probability {top:.2f}, margin {margin:.2f}"
    if not res.calibrated and top >= policies.UNCALIBRATED_ACCEPT:
        return "accepted", f"uncalibrated score {top:.2f}"
    if top >= policies.CLARIFY_MIN_TOP:
        return "uncertain", f"best guess {top:.2f}, margin {margin:.2f} is below the acceptance bar"
    return "unrecognized", f"best score {top:.2f} is too low"


# The sign transformers were trained on whole clips that include the hand rising into place, and they read holds
# and repetitions as part of a sign: open a sign as soon as a hand comes into view, keep more lead-in, and let a sign
# pause a little longer before closing it. Tuned on real WLASL clips (evaluation/wlasl_eval.py) with the published
# model: top-1 37% -> 46% (the whole-clip ceiling), one segment per single-sign clip 90% -> 98%.
# A segment this long may be two signs signed without a pause; it is split where the hands slow down most when the
# two halves are each read, as different signs, more confidently than the whole (SPLIT_GAIN times, and at least
# SPLIT_MIN_SCORE). Tuned on WLASL clips joined without a pause (evaluation/wlasl_pairs.py): both signs of a pair
# read 23% -> 36% of the time, while 90% of single clips stay one sign (97% without splitting).
SPLIT_MIN_MS = 900.0
SPLIT_GAIN = 1.3
SPLIT_MIN_SCORE = 0.3
# Faster endings (see SegmenterConfig): mid-sign guesses every 250 ms; a sign read confidently from its first frames
# (EARLY_ACCEPT on two guesses in a row) closes on a 150 ms pause instead of 350 ms, and the sentence then ends after
# 500 ms instead of 800 ms; lowered hands end the sentence 300 ms after they drop.
TRANSFORMER_SEGMENTER = SegmenterConfig(pre_roll_ms=600.0, hold_ms=350.0, hand_entry_gap_ms=300.0, utterance_gap_ms=800.0,
                                        partial_every_ms=250.0, confident_hold_ms=150.0, confident_utterance_gap_ms=500.0,
                                        rest_ms=300.0)
# Spelling ends by itself once the hands have been down (out of the picture, or at its bottom edge) this long.
SPELL_REST_MS = 700.0
SPELL_REST_Y = 0.9
EARLY_ACCEPT = 0.85  # an early guess this sure (and accepted by judge()), twice in a row, marks the sign confident

_RANK = {"accepted": 2, "uncertain": 1, "unrecognized": 0}


@dataclass
class LiveOutput:
    messages: list[dict] = field(default_factory=list)
    compose: list[tuple[int, list[UtteranceSign]]] = field(default_factory=list)  # utterances ready to phrase


class LiveTranslator:
    def __init__(self, settings: Settings, vocab: dict, recognizers: dict[str, Recognizer], provider=None,
                 landmarker_factory=None, segmenter_config: SegmenterConfig | None = None):
        self.settings = settings
        self.vocab = vocab
        self.recognizers = recognizers
        self.composer = LLMComposer(provider) if provider else RuleComposer()
        self.session_id = uuid.uuid4().hex
        self._landmarker_factory = landmarker_factory or (lambda: StreamingLandmarker(
            settings.mediapipe_dir, min_confidence=settings.live_hand_confidence,
            use_face=settings.live_face_landmarks and self.method == "sign_transformer"))
        self._landmarker = None
        self._index = 0
        self._last_t = -float("inf")
        self._utterance_id = 1
        self._utterance: list[UtteranceSign] = []
        # conversation mode: also pass low-confidence signs (with their candidates) on, so the agent can
        # infer them from context instead of losing them
        self.keep_low_confidence = False
        self.method = self._pick_method()
        if segmenter_config is None and self.method == "sign_transformer":
            segmenter_config = TRANSFORMER_SEGMENTER
        self.segmenter = StreamSegmenter(segmenter_config)
        self.keep_images = self.method == "gesture_pretrained"
        self.stats = {"frames": 0, "frames_with_hands": 0, "signs": 0, "accepted": 0}
        # landmarks of recent signs (Holistic layout), so a sign the signer corrects can become a training clip
        self.sign_frames: dict[int, np.ndarray] = {}
        # eyebrows during the utterance (raised: yes/no question, lowered: wh-question), against the signer's usual
        self.brows = BrowTracker()
        self._utterance_brows: list[tuple[float, float]] = []
        # while the signer fingerspells, frames are collected here (Holistic layout) instead of read as signs
        self.spelling: list[np.ndarray] | None = None
        self.spell_hand_t: float | None = None  # when a hand was last up while spelling
        self._early: tuple[int, str] | None = None  # (segment, label) of the last confident mid-sign guess

    # ------------------------------------------------------------------ status
    def _pick_method(self) -> str | None:
        for name in ("sign_transformer", "landmark_classifier", "gesture_pretrained"):
            r = self.recognizers.get(name)
            if r is not None and r.status()["available"] and r.supports("video"):
                return name
        return None

    def ready_message(self) -> dict:
        rec = self.recognizers.get(self.method) if self.method else None
        st = rec.status() if rec else {}
        notes = []
        if self.method is None:
            notes.append("No recognizer is available yet: signs will be detected but not translated. Train the classifier on the Teach page.")
        elif self.method == "gesture_pretrained":
            notes.append("No sign model: only the I LOVE YOU handshape can be recognized. Run scripts/download_sign_model.py or train the classifier on the Teach page.")
        labels = (st.get("heads", {}).get("sequence", {}) or {}).get("labels") if self.method == "landmark_classifier" else st.get("supported_signs")
        notes.append("Pause briefly between signs, and lower your hands when you are done to send the sentence. Captions cover isolated signs from the supported vocabulary only.")
        body = getattr(rec, "body_version", 0) if self.method == "sign_transformer" else 0
        return {"type": "ready", "session_id": self.session_id, "method": self.method, "model_version": st.get("model_version"),
                "model_input": f"body-v{body}" if body else None, "signs": labels or [], "composer": self.composer.name,
                "notes": notes}

    # ------------------------------------------------------------------ input
    def _next(self, t_ms: float) -> None:
        if t_ms <= self._last_t:
            raise LiveInputError("bad_timestamp", "Frame timestamps must increase.")
        self._last_t = t_ms
        self._index += 1

    def on_frame_packet(self, data: bytes) -> LiveOutput:
        t_ms, img = decode_frame_packet(data, self.settings.live_max_frame_bytes)
        self._next(t_ms)
        if self._landmarker is None:
            self._landmarker = self._landmarker_factory()
        fl = self._landmarker.detect(img, t_ms, self._index)
        return self._process(StreamFrame(t_ms, fl, img if self.keep_images else None), with_points=True)

    def on_landmarks(self, msg: dict) -> LiveOutput:
        t_ms, fl = parse_landmarks_message(msg, self._index + 1)
        self._next(t_ms)
        return self._process(StreamFrame(t_ms, fl))

    def flush(self) -> LiveOutput:
        out = LiveOutput()
        for ev in self.segmenter.flush():
            self._handle(ev, out)
        return out

    def close(self) -> None:
        if self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None

    # ------------------------------------------------------------------ processing
    def _process(self, frame: StreamFrame, with_points: bool = False) -> LiveOutput:
        out = LiveOutput()
        self.stats["frames"] += 1
        if frame.landmarks.hands:
            self.stats["frames_with_hands"] += 1
        if self.spelling is not None:
            from ..vision.sign_model import holistic_frame

            if frame.landmarks.hands:
                self.spelling.append(holistic_frame(frame.landmarks))
                del self.spelling[:-600]
                if not all(float(h.landmarks[0, 1]) >= SPELL_REST_Y for h in frame.landmarks.hands):
                    self.spell_hand_t = frame.t_ms
            events = []
        else:
            events = self.segmenter.push(frame)
        tracking = {"type": "tracking", "t": frame.t_ms, "hands": len(frame.landmarks.hands), "state": self.segmenter.state,
                    "activity": round(frame.activity or 0.0, 2)}
        if with_points:  # let the page draw what MediaPipe sees: hands (x, y, depth), upper body and face outline
            lm = frame.landmarks
            tracking["points"] = [np.round(h.landmarks[:, :3], 3).tolist() for h in lm.hands]
            if lm.pose is not None:
                tracking["pose"] = np.round(lm.pose[:OVERLAY_POSE, :2], 3).tolist()
            if lm.face is not None and len(lm.face) >= 468:
                tracking["face"] = np.round(lm.face[OVERLAY_FACE, :2], 3).tolist()
        out.messages.append(tracking)
        for ev in events:
            self._handle(ev, out)
        return out

    def _handle(self, ev: SegmentEvent, out: LiveOutput) -> None:
        if ev.kind == "opened":
            out.messages.append({"type": "sign_started", "segment_id": ev.segment_id, "start_ms": ev.start_ms})
        elif ev.kind == "progress":
            if self.method in ("sign_transformer", "landmark_classifier"):  # cheap enough to run mid-sign; the gesture model is not
                res = self._recognize(ev.frames, mirrored=False)
                if res is not None and res.candidate_signs:
                    msg = {"type": "partial", "segment_id": ev.segment_id, "candidates": self._cands(res, 3)}
                    if self._early_confident(ev.segment_id, res):
                        msg["confident"] = True
                    out.messages.append(msg)
        elif ev.kind == "discarded":
            out.messages.append({"type": "sign_discarded", "segment_id": ev.segment_id, "reason": "too short to be a sign"})
        elif ev.kind == "closed":
            for part in self._split(ev):
                out.messages.append(self._finish_sign(part))
        elif ev.kind == "utterance_end":
            self._early = None
            signs = [s for s in self._utterance if s.status in ("accepted", "uncertain")]
            if signs:
                out.compose.append((self._utterance_id, signs))
            face = self.brows.marker(self._utterance_brows)
            out.messages.append({"type": "utterance_end", "utterance_id": self._utterance_id, "signs": len(self._utterance),
                                 "composing": bool(signs), "face": face, "end_reason": ev.reason})
            self._utterance = []
            self._utterance_brows = []
            self._utterance_id += 1

    def _early_confident(self, segment_id: int, res: RecognitionResult) -> bool:
        """Whether a mid-sign guess is sure enough to show as the word and let the sign close on a short pause. It must
        pass judge() and EARLY_ACCEPT, and agree with the previous guess on this sign. The finished sign is still read
        in full, and that reading is the one that counts."""
        top = res.candidate_signs[0]
        sure = top.score >= EARLY_ACCEPT and judge(res)[0] == "accepted"
        if not sure:
            self._early = None
            return False
        if self._early == (segment_id, top.label):
            self.segmenter.mark_confident(segment_id)
            return True
        self._early = (segment_id, top.label)
        return False

    def _recognize(self, frames: list[StreamFrame], mirrored: bool) -> RecognitionResult | None:
        rec = self.recognizers.get(self.method) if self.method else None
        if rec is None:
            return None
        ctx, seg = segment_context(frames)
        try:
            return rec.recognize(ctx, seg, mirrored=mirrored, sampling="uniform", attempt_id=f"live{'-m' if mirrored else ''}")
        except (InsufficientLandmarks, RecognizerUnavailable) as e:
            log.info("live recognition skipped: %s", e)
            return None

    def _split(self, ev: SegmentEvent) -> list[SegmentEvent]:
        """One segment, or two when it holds two signs signed back to back (see SPLIT_MIN_MS)."""
        frames = ev.frames
        if self.method != "sign_transformer" or len(frames) < 10 or frames[-1].t_ms - frames[0].t_ms < SPLIT_MIN_MS:
            return [ev]
        whole = self._recognize(frames, mirrored=False)
        if whole is None or not whole.candidate_signs:
            return [ev]
        n = len(frames)
        act = np.array([f.activity or 0.0 for f in frames])
        lo, hi = int(n * 0.3), int(n * 0.7)
        cuts = {int(n * 0.4), int(n * 0.5), int(n * 0.6), lo + int(np.argmin(act[lo:hi]))}
        best = None
        for c in sorted(cuts):
            left, right = self._recognize(frames[:c], mirrored=False), self._recognize(frames[c:], mirrored=False)
            if not (left and right and left.candidate_signs and right.candidate_signs):
                continue
            a, b = left.candidate_signs[0], right.candidate_signs[0]
            score = min(a.score, b.score)
            if a.label != b.label and (best is None or score > best[0]):
                best = (score, c)
        if best is None or best[0] <= max(whole.candidate_signs[0].score * SPLIT_GAIN, SPLIT_MIN_SCORE):
            return [ev]
        c = best[1]
        return [SegmentEvent("closed", ev.segment_id, frames[:c], "split"),
                SegmentEvent("closed", self.segmenter.new_id(), frames[c:], ev.reason)]

    def _cands(self, res: RecognitionResult, n: int) -> list[dict]:
        return [{"label": c.label, "english": c.english or english_for(self.vocab, c.label) or c.label, "score": round(c.score, 4)}
                for c in res.candidate_signs[:n]]

    def _finish_sign(self, ev: SegmentEvent) -> dict:
        t0 = time.perf_counter()
        self.stats["signs"] += 1
        msg = {"type": "sign", "segment_id": ev.segment_id, "utterance_id": self._utterance_id, "start_ms": ev.start_ms,
               "end_ms": ev.end_ms, "end_reason": ev.reason, "method": self.method}
        self._utterance_brows += [b for b in (brow_measures(f.landmarks.face) for f in ev.frames) if b is not None]
        if self.method is None:
            msg.update(status="no_recognizer", reason="no recognizer is available", label=None, english=None, score=None, candidates=[])
            return msg
        if self.method == "sign_transformer" and ev.frames:
            from ..vision.sign_model import holistic_frame

            self.sign_frames[ev.segment_id] = np.stack([holistic_frame(f.landmarks) for f in ev.frames])
            for k in sorted(self.sign_frames)[:-40]:
                del self.sign_frames[k]
        attempts = []
        for mirrored in (False, True):
            res = self._recognize(ev.frames, mirrored)
            if res is not None:
                attempts.append((res, *judge(res)))
            if attempts and attempts[-1][1] == "accepted":
                break
            if self.method != "landmark_classifier":
                break  # the gesture model is handedness-agnostic; a mirrored pass adds nothing
        if not attempts:
            msg.update(status="unrecognized", reason="not enough hand landmarks in this sign", label=None, english=None,
                       score=None, candidates=[], latency_ms=round((time.perf_counter() - t0) * 1000, 1))
            return msg
        res, status, reason = max(attempts, key=lambda a: (_RANK[a[1]], a[0].candidate_signs[0].score if a[0].candidate_signs else 0))
        top = res.candidate_signs[0] if res.candidate_signs else None
        english = (top.english or english_for(self.vocab, top.label) or top.label) if top else None
        msg.update(status=status, reason=reason, label=top.label if top else None, english=english,
                   score=round(top.score, 4) if top else None, calibrated=res.calibrated, mirrored=res.mirrored,
                   novelty=res.novelty, attempts=len(attempts), candidates=self._cands(res, 3), model_version=res.model_version,
                   latency_ms=round((time.perf_counter() - t0) * 1000, 1))
        if status == "accepted":
            self.stats["accepted"] += 1
        if top is not None and (status in ("accepted", "uncertain") or (self.keep_low_confidence and not (res.novelty or 0) > policies.NOVELTY_LIMIT)):
            self._utterance.append(UtteranceSign(ev.segment_id, "accepted" if status == "accepted" else "uncertain", top.label,
                                                 english, top.score, self._cands(res, 5)))
        return msg

    def compose(self, utterance_id: int, signs: list[UtteranceSign]) -> dict:
        """Blocking (may call the LLM); the WebSocket handler runs it off the event loop."""
        t0 = time.perf_counter()
        comp = self.composer.compose(signs)
        return {"type": "sentence", "utterance_id": utterance_id, **comp.as_dict(),
                "latency_ms": round((time.perf_counter() - t0) * 1000, 1)}


def parse_text_message(text: str) -> dict:
    try:
        msg = json.loads(text)
    except json.JSONDecodeError as e:
        raise LiveInputError("bad_message", f"Messages must be JSON: {e.msg}") from e
    if not isinstance(msg, dict) or not isinstance(msg.get("type"), str):
        raise LiveInputError("bad_message", "Messages must be JSON objects with a 'type'.")
    return msg
