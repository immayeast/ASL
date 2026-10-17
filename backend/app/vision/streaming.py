"""Online sign segmentation for live translation.

Frames arrive one at a time while the person signs. The segmenter decides, as each
frame arrives, when a sign starts and when it ends, so recognition can run on each
sign as soon as it is finished instead of waiting for a whole recorded clip.

A sign is a burst of hand *activity* (wrist movement plus handshape change, measured
in palm lengths per second so it does not depend on distance to the camera):

* it opens once activity stays above ``start_activity`` for ``start_ms``;
* it closes when the hands hold still for ``hold_ms`` (a short pause or a held
  handshape), when the hands leave the frame for ``hand_gap_ms``, or after
  ``max_sign_ms`` (so continuous movement still produces captions);
* an utterance (one sentence) ends after ``utterance_gap_ms`` with no new sign.

This works for signs separated by a brief pause or hold. Fluent, co-articulated
signing with no pauses is a much harder research problem; there the
``max_sign_ms`` cut produces windows that may straddle two signs.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np

from .types import FrameLandmarks


@dataclass
class SegmenterConfig:
    start_activity: float = 2.2  # palm lengths / second needed to open a sign
    hold_activity: float = 0.9  # below this the hands count as still
    start_ms: float = 90.0  # activity must stay high this long before a sign opens
    hold_ms: float = 200.0  # stillness that ends a sign
    hold_keep_ms: float = 150.0  # how much of the final hold stays in the segment (held handshapes)
    hold_window_ms: float = 100.0  # pauses are judged on the median activity over this window
    hand_gap_ms: float = 400.0  # hands out of view this long ends a sign
    pre_roll_ms: float = 200.0  # frames kept from just before the sign opened
    min_sign_ms: float = 280.0
    max_sign_ms: float = 2600.0
    min_detected_frames: int = 5
    utterance_gap_ms: float = 1400.0  # no new sign this long ends the sentence
    partial_every_ms: float = 450.0  # how often an in-progress sign gets a tentative guess
    activity_ref_ms: float = 80.0  # activity is measured over roughly this interval
    shape_weight: float = 1.0  # handshape change counts this much relative to wrist travel
    smooth_ms: float = 50.0  # landmark smoothing time constant
    # Open a sign as soon as a hand comes into view after being out of view this long (a sign usually starts with
    # the hand rising into the picture, before it moves fast enough to pass start_activity). 0 = off.
    hand_entry_gap_ms: float = 0.0


@dataclass
class StreamFrame:
    t_ms: float
    landmarks: FrameLandmarks
    image: np.ndarray | None = None  # BGR, only kept when a recognizer needs pixels
    activity: float | None = None


@dataclass
class SegmentEvent:
    kind: str  # "opened" | "progress" | "closed" | "discarded" | "utterance_end"
    segment_id: int | None = None
    frames: list[StreamFrame] = field(default_factory=list)
    reason: str | None = None

    @property
    def start_ms(self) -> float | None:
        return self.frames[0].t_ms if self.frames else None

    @property
    def end_ms(self) -> float | None:
        return self.frames[-1].t_ms if self.frames else None


class StreamSegmenter:
    def __init__(self, cfg: SegmenterConfig | None = None):
        self.cfg = cfg or SegmenterConfig()
        self.state = "idle"  # idle | signing
        self._pre: deque[StreamFrame] = deque()
        self._cur: list[StreamFrame] = []
        self._hist: dict[str, deque] = {}  # handedness -> deque[(t, wrist_xy, shape, palm)]
        self._active_since: float | None = None
        self._still_since: float | None = None
        self._last_hand_t: float | None = None
        self._last_partial_t: float = 0.0
        self._last_sign_end: float | None = None
        self._utterance_open = False
        self._next_id = 1
        self._seg_id: int | None = None

    # ------------------------------------------------------------------ activity
    def activity(self, fl: FrameLandmarks, t: float) -> float | None:
        """Highest per-hand activity (palm lengths / s) in this frame, or None without hands.

        Landmarks are smoothed (exponential, time constant ``smooth_ms``) before differencing so
        detector jitter on a resting hand does not read as movement."""
        if not fl.hands:
            self._hist.clear()
            return None
        c = self.cfg
        best = 0.0
        seen = set()
        for h in sorted(fl.hands, key=lambda h: -h.score):
            if h.handedness in seen:
                continue
            seen.add(h.handedness)
            lm = h.landmarks
            palm = float(np.linalg.norm(lm[9, :2] - lm[0, :2])) + 1e-6
            shape = (lm[:, :2] - lm[0, :2]) / palm  # handshape in palm units
            hist = self._hist.setdefault(h.handedness, deque())
            if hist:
                pt, pw, ps, pp = hist[-1]
                a = 1.0 - float(np.exp(-max(t - pt, 1.0) / c.smooth_ms))
                wrist = pw + a * (lm[0, :2] - pw)
                shape = ps + a * (shape - ps)
                palm = pp + a * (palm - pp)
            else:
                wrist = lm[0, :2].astype(np.float64)
            hist.append((t, wrist, shape, palm))
            while len(hist) > 2 and t - hist[1][0] >= c.activity_ref_ms:
                hist.popleft()
            ref = hist[0]
            dt = (t - ref[0]) / 1000.0
            if dt < 0.04:
                continue
            travel = float(np.linalg.norm(wrist - ref[1])) / palm
            reshape = float(np.linalg.norm(shape - ref[2], axis=1).mean())
            best = max(best, (travel + c.shape_weight * reshape) / dt)
        for k in list(self._hist):
            if k not in seen:
                del self._hist[k]
        return best

    # ------------------------------------------------------------------ main step
    def new_id(self) -> int:
        """A fresh segment id (also used when one segment turns out to hold two signs)."""
        self._next_id += 1
        return self._next_id - 1

    def push(self, frame: StreamFrame) -> list[SegmentEvent]:
        c = self.cfg
        t = frame.t_ms
        has_hands = bool(frame.landmarks.hands)
        frame.activity = self.activity(frame.landmarks, t)
        act = frame.activity or 0.0
        prev_hand_t = self._last_hand_t
        if has_hands:
            self._last_hand_t = t
        entered = (has_hands and c.hand_entry_gap_ms > 0
                   and (prev_hand_t is None or t - prev_hand_t >= c.hand_entry_gap_ms))
        events: list[SegmentEvent] = []

        if self.state == "idle":
            self._pre.append(frame)
            while self._pre and t - self._pre[0].t_ms > c.pre_roll_ms + c.start_ms:
                self._pre.popleft()
            if entered:
                self._active_since = t
                self._open(events)
            elif has_hands and act >= c.start_activity:
                if self._active_since is None:
                    self._active_since = t
                if t - self._active_since >= c.start_ms:
                    self._open(events)
            else:
                self._active_since = None
            if (self.state == "idle" and self._utterance_open and self._last_sign_end is not None
                    and t - self._last_sign_end >= c.utterance_gap_ms):
                self._utterance_open = False
                events.append(SegmentEvent("utterance_end"))
            return events

        # signing
        self._cur.append(frame)
        duration = t - self._cur[0].t_ms
        if not has_hands:
            if self._last_hand_t is None or t - self._last_hand_t >= c.hand_gap_ms:
                self._close(events, "hands_lowered")
                return events
        elif self._recent_activity(t) < c.hold_activity:
            if self._still_since is None:
                self._still_since = t
            if t - self._still_since >= c.hold_ms:
                self._close(events, "hold")
                return events
        else:
            self._still_since = None
        if duration >= c.max_sign_ms:
            self._close(events, "max_length")
        elif t - self._last_partial_t >= c.partial_every_ms and duration >= c.min_sign_ms:
            self._last_partial_t = t
            events.append(SegmentEvent("progress", self._seg_id, list(self._cur)))
        return events

    def _recent_activity(self, t: float) -> float:
        """Median activity over the last ``hold_window_ms`` of the current sign: one jittery frame
        should neither end a sign nor interrupt a pause."""
        recent = [f.activity or 0.0 for f in self._cur[-8:] if t - f.t_ms <= self.cfg.hold_window_ms]
        return float(np.median(recent)) if recent else 0.0

    def flush(self) -> list[SegmentEvent]:
        """Close any open sign and end the utterance now (the user pressed "end sentence")."""
        events: list[SegmentEvent] = []
        if self.state == "signing":
            self._close(events, "flushed")
        if self._utterance_open:
            self._utterance_open = False
            events.append(SegmentEvent("utterance_end"))
        return events

    # ------------------------------------------------------------------ internals
    def _open(self, events: list[SegmentEvent]) -> None:
        start = (self._active_since or 0.0) - self.cfg.pre_roll_ms
        self._cur = [f for f in self._pre if f.t_ms >= start]
        self._pre.clear()
        self.state = "signing"
        self._still_since = None
        self._active_since = None
        self._seg_id = self.new_id()
        self._last_partial_t = self._cur[-1].t_ms if self._cur else 0.0
        events.append(SegmentEvent("opened", self._seg_id, list(self._cur)))

    def _close(self, events: list[SegmentEvent], reason: str) -> None:
        c = self.cfg
        frames = self._cur
        if reason == "hold" and self._still_since is not None:
            cut = self._still_since + c.hold_keep_ms
            frames = [f for f in frames if f.t_ms <= cut]
        # drop trailing frames without hands
        while frames and not frames[-1].landmarks.hands:
            frames = frames[:-1]
        detected = sum(1 for f in frames if f.landmarks.hands)
        duration = frames[-1].t_ms - frames[0].t_ms if frames else 0.0
        valid = detected >= c.min_detected_frames and duration >= c.min_sign_ms
        events.append(SegmentEvent("closed" if valid else "discarded", self._seg_id, frames, reason))
        last_t = self._cur[-1].t_ms if self._cur else 0.0
        self.state = "idle"
        self._cur = []
        self._still_since = None
        self._active_since = None
        self._pre.clear()
        if valid:
            self._last_sign_end = last_t
            self._utterance_open = True
        elif self._utterance_open:
            self._last_sign_end = max(self._last_sign_end or 0.0, last_t)
