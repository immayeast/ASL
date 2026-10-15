"""Structured, persisted execution trace (no hidden chain-of-thought: only observations,
actions, tool I/O, state changes and short decision justifications)."""
from __future__ import annotations

import logging
import threading
from typing import Any, Callable

from ..models.schemas import TraceEvent, utcnow

log = logging.getLogger("asl_bridge.trace")


class Tracer:
    def __init__(self, session_id: str, sink: Callable[[str, TraceEvent], None] | None = None, start_seq: int = 0):
        self.session_id = session_id
        self.sink = sink
        self.events: list[TraceEvent] = []
        self._seq = start_seq
        self._lock = threading.Lock()

    def emit(self, phase: str, kind: str, title: str, **fields: Any) -> TraceEvent:
        with self._lock:
            self._seq += 1
            ev = TraceEvent(seq=self._seq, ts=utcnow(), phase=phase, kind=kind, title=title, **fields)
            self.events.append(ev)
        log.info("trace", extra={"session_id": self.session_id, "seq": ev.seq, "phase": phase, "kind": kind, "title": title})
        if self.sink:
            self.sink(self.session_id, ev)
        return ev
