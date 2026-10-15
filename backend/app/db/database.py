"""SQLite persistence (sessions, traces, feedback, training samples, evaluation runs)."""
from __future__ import annotations

import json
import sqlite3
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    status TEXT NOT NULL,
    mode TEXT,
    retain_media INTEGER NOT NULL DEFAULT 0,
    demo_scenario TEXT,
    input_json TEXT,
    media_path TEXT,
    state_json TEXT,
    outcome_json TEXT,
    model_version TEXT,
    planner TEXT,
    is_demo INTEGER NOT NULL DEFAULT 0,
    error_json TEXT
);
CREATE TABLE IF NOT EXISTS trace_events (
    session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    seq INTEGER NOT NULL,
    event_json TEXT NOT NULL,
    PRIMARY KEY (session_id, seq)
);
CREATE TABLE IF NOT EXISTS feedback (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    created_at TEXT NOT NULL,
    verdict TEXT NOT NULL,
    predicted_label TEXT,
    corrected_label TEXT,
    outcome_type TEXT,
    mode TEXT,
    model_version TEXT,
    is_demo INTEGER NOT NULL DEFAULT 0,
    allow_evaluation_use INTEGER NOT NULL DEFAULT 1,
    verified INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS training_samples (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    label TEXT NOT NULL,
    kind TEXT NOT NULL,
    signer TEXT NOT NULL,
    feature_version TEXT NOT NULL,
    vector BLOB NOT NULL,
    source TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS evaluation_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    dataset TEXT NOT NULL,
    synthetic INTEGER NOT NULL,
    report_json TEXT NOT NULL
);
"""


class Database:
    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        with self.connect() as c:
            c.executescript(SCHEMA)

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            conn = sqlite3.connect(self.path, timeout=10)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA foreign_keys = ON")
            try:
                yield conn
                conn.commit()
            finally:
                conn.close()

    # ---------------------------------------------------------- helpers
    @staticmethod
    def dumps(v: Any) -> str | None:
        return None if v is None else json.dumps(v, default=str)

    @staticmethod
    def loads(v: str | None) -> Any:
        return None if v is None else json.loads(v)
