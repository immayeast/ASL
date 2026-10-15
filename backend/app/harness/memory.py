"""Two kinds of memory:

* Session memory - the AgentState and trace of one interpretation (``SessionStore``).
* Persistent feedback memory - anonymized verdicts/corrections used for evaluation
  (``FeedbackMemory``). Feedback is never used to retrain automatically; a correction only
  becomes training data if a person explicitly adds a verified sample on the Teach page.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from ..db.database import Database
from ..models.schemas import TraceEvent, utcnow


class SessionStore:
    def __init__(self, db: Database):
        self.db = db

    def create(self, sid: str, retain_media: bool, demo_scenario: str | None) -> None:
        now = utcnow()
        with self.db.connect() as c:
            c.execute(
                "INSERT INTO sessions (id, created_at, updated_at, status, retain_media, demo_scenario) VALUES (?,?,?,?,?,?)",
                (sid, now, now, "created", int(retain_media), demo_scenario),
            )

    def get(self, sid: str) -> dict[str, Any] | None:
        with self.db.connect() as c:
            row = c.execute("SELECT * FROM sessions WHERE id=?", (sid,)).fetchone()
        if row is None:
            return None
        d = dict(row)
        for k in ("input_json", "state_json", "outcome_json", "error_json"):
            d[k[:-5]] = Database.loads(d.pop(k))
        d["retain_media"] = bool(d["retain_media"])
        d["is_demo"] = bool(d["is_demo"])
        return d

    def update(self, sid: str, **fields: Any) -> None:
        cols, vals = [], []
        for k, v in fields.items():
            if k in ("input", "state", "outcome", "error"):
                cols.append(f"{k}_json=?")
                vals.append(Database.dumps(v))
            elif k in ("retain_media", "is_demo"):
                cols.append(f"{k}=?")
                vals.append(int(bool(v)))
            else:
                cols.append(f"{k}=?")
                vals.append(v)
        cols.append("updated_at=?")
        vals.append(utcnow())
        with self.db.connect() as c:
            c.execute(f"UPDATE sessions SET {', '.join(cols)} WHERE id=?", (*vals, sid))

    def list(self, limit: int = 100) -> list[dict[str, Any]]:
        with self.db.connect() as c:
            rows = c.execute(
                """SELECT s.id, s.created_at, s.status, s.mode, s.outcome_json, s.model_version, s.is_demo,
                          f.verdict, f.corrected_label
                   FROM sessions s LEFT JOIN feedback f ON f.id = (SELECT MAX(id) FROM feedback WHERE session_id = s.id)
                   ORDER BY s.created_at DESC LIMIT ?""",
                (limit,),
            ).fetchall()
        return [dict(r) for r in rows]

    def delete(self, sid: str) -> bool:
        with self.db.connect() as c:
            cur = c.execute("DELETE FROM sessions WHERE id=?", (sid,))
            return cur.rowcount > 0

    def delete_all(self) -> int:
        with self.db.connect() as c:
            return c.execute("DELETE FROM sessions").rowcount

    # ---------------------------------------------------------------- trace
    def append_trace(self, sid: str, ev: TraceEvent) -> None:
        with self.db.connect() as c:
            c.execute("INSERT OR REPLACE INTO trace_events (session_id, seq, event_json) VALUES (?,?,?)",
                      (sid, ev.seq, ev.model_dump_json()))

    def trace(self, sid: str, after: int = 0) -> list[dict]:
        with self.db.connect() as c:
            rows = c.execute("SELECT event_json FROM trace_events WHERE session_id=? AND seq>? ORDER BY seq", (sid, after)).fetchall()
        return [Database.loads(r["event_json"]) for r in rows]

    def last_seq(self, sid: str) -> int:
        with self.db.connect() as c:
            r = c.execute("SELECT MAX(seq) AS m FROM trace_events WHERE session_id=?", (sid,)).fetchone()
        return int(r["m"] or 0)


class FeedbackMemory:
    def __init__(self, db: Database):
        self.db = db

    def add(self, session_id: str, verdict: str, predicted_label: str | None, corrected_label: str | None,
            outcome_type: str | None, mode: str | None, model_version: str | None, is_demo: bool, allow_eval: bool) -> int:
        with self.db.connect() as c:
            cur = c.execute(
                """INSERT INTO feedback (session_id, created_at, verdict, predicted_label, corrected_label, outcome_type, mode,
                   model_version, is_demo, allow_evaluation_use) VALUES (?,?,?,?,?,?,?,?,?,?)""",
                (session_id, utcnow(), verdict, predicted_label, corrected_label, outcome_type, mode, model_version, int(is_demo), int(allow_eval)),
            )
            return int(cur.lastrowid)

    def all(self, include_demo: bool = False) -> list[dict]:
        q = "SELECT * FROM feedback WHERE allow_evaluation_use=1" + ("" if include_demo else " AND is_demo=0")
        with self.db.connect() as c:
            return [dict(r) for r in c.execute(q).fetchall()]

    def delete_all(self) -> int:
        with self.db.connect() as c:
            return c.execute("DELETE FROM feedback").rowcount


class SampleStore:
    """Labelled landmark feature vectors for training (no raw media)."""

    def __init__(self, db: Database):
        self.db = db

    def add(self, label: str, kind: str, signer: str, feature_version: str, vector: np.ndarray, source: str) -> int:
        with self.db.connect() as c:
            cur = c.execute(
                "INSERT INTO training_samples (created_at, label, kind, signer, feature_version, vector, source) VALUES (?,?,?,?,?,?,?)",
                (utcnow(), label, kind, signer, feature_version, vector.astype(np.float32).tobytes(), source),
            )
            return int(cur.lastrowid)

    def all(self, feature_version: str) -> list[dict]:
        with self.db.connect() as c:
            rows = c.execute("SELECT * FROM training_samples WHERE feature_version=?", (feature_version,)).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["vector"] = np.frombuffer(d["vector"], dtype=np.float32)
            out.append(d)
        return out

    def counts(self) -> list[dict]:
        with self.db.connect() as c:
            rows = c.execute("SELECT label, kind, COUNT(*) AS n, COUNT(DISTINCT signer) AS signers FROM training_samples GROUP BY label, kind").fetchall()
        return [dict(r) for r in rows]

    def delete(self, sample_id: int | None = None, label: str | None = None) -> int:
        with self.db.connect() as c:
            if sample_id is not None:
                return c.execute("DELETE FROM training_samples WHERE id=?", (sample_id,)).rowcount
            if label is not None:
                return c.execute("DELETE FROM training_samples WHERE label=?", (label,)).rowcount
            return c.execute("DELETE FROM training_samples").rowcount


class EvaluationStore:
    def __init__(self, db: Database):
        self.db = db

    def add(self, dataset: str, synthetic: bool, report: dict) -> int:
        with self.db.connect() as c:
            cur = c.execute("INSERT INTO evaluation_runs (created_at, dataset, synthetic, report_json) VALUES (?,?,?,?)",
                            (utcnow(), dataset, int(synthetic), Database.dumps(report)))
            return int(cur.lastrowid)

    def latest(self, limit: int = 10) -> list[dict]:
        with self.db.connect() as c:
            rows = c.execute("SELECT * FROM evaluation_runs ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["report"] = Database.loads(d.pop("report_json"))
            d["synthetic"] = bool(d["synthetic"])
            out.append(d)
        return out
