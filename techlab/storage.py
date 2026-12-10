"""SQLite session log: sessions, turns (with turn ids), state updates, feedback and raw LLM call metrics."""
from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    session_id TEXT PRIMARY KEY,
    created_at TEXT, updated_at TEXT,
    topic_id TEXT, profile_id TEXT, condition TEXT,
    provider TEXT, model TEXT, source TEXT,
    record_json TEXT
);
CREATE TABLE IF NOT EXISTS turns (
    session_id TEXT, turn_id INTEGER, role TEXT, text TEXT,
    latency_ms REAL, prompt_tokens INTEGER, output_tokens INTEGER,
    PRIMARY KEY (session_id, turn_id)
);
CREATE TABLE IF NOT EXISTS state_updates (
    session_id TEXT, after_turn INTEGER, accepted_json TEXT, rejected_json TEXT, state_json TEXT,
    PRIMARY KEY (session_id, after_turn)
);
CREATE TABLE IF NOT EXISTS feedback (
    session_id TEXT PRIMARY KEY, feedback_json TEXT, audit_json TEXT
);
CREATE TABLE IF NOT EXISTS llm_calls (
    id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT, ts REAL, purpose TEXT, model TEXT,
    latency_ms REAL, prompt_tokens INTEGER, output_tokens INTEGER, ok INTEGER, error TEXT
);
"""


class SessionStore:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._conn() as conn:
            conn.executescript(SCHEMA)

    def _conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.path)
        conn.row_factory = sqlite3.Row
        return conn

    def save_session(self, record: Dict[str, Any], source: str = "ui") -> None:
        sid = record["session_id"]
        now = time.strftime("%Y-%m-%dT%H:%M:%S")
        with self._conn() as conn:
            conn.execute(
                "INSERT INTO sessions VALUES (?,?,?,?,?,?,?,?,?,?) ON CONFLICT(session_id) DO UPDATE SET "
                "updated_at=excluded.updated_at, record_json=excluded.record_json",
                (sid, record["created_at"], now, record["topic_id"], record["profile_id"], record["condition"],
                 record.get("provider"), record.get("model"), source, json.dumps(record, ensure_ascii=False)),
            )
            for t in record["turns"]:
                conn.execute(
                    "INSERT OR REPLACE INTO turns VALUES (?,?,?,?,?,?,?)",
                    (sid, t["turn_id"], t["role"], t["text"], t.get("latency_ms"), t.get("prompt_tokens"), t.get("output_tokens")),
                )
            for s in record.get("state_log") or []:
                conn.execute(
                    "INSERT OR REPLACE INTO state_updates VALUES (?,?,?,?,?)",
                    (sid, s["after_turn"], json.dumps(s.get("accepted")), json.dumps(s.get("rejected")), json.dumps(s.get("state_after"))),
                )
            if record.get("feedback") is not None:
                conn.execute("INSERT OR REPLACE INTO feedback VALUES (?,?,?)",
                             (sid, json.dumps(record["feedback"]), json.dumps(record.get("audit"))))

    def log_call(self, session_id: Optional[str], rec: Any) -> None:
        with self._conn() as conn:
            conn.execute(
                "INSERT INTO llm_calls (session_id, ts, purpose, model, latency_ms, prompt_tokens, output_tokens, ok, error) VALUES (?,?,?,?,?,?,?,?,?)",
                (session_id, time.time(), rec.purpose, rec.model, rec.latency_ms, rec.prompt_tokens, rec.output_tokens, int(rec.ok), rec.error),
            )

    def list_sessions(self, limit: int = 50) -> List[Dict[str, Any]]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT s.session_id, s.created_at, s.topic_id, s.profile_id, s.condition, s.model, s.source, "
                "(SELECT COUNT(*) FROM turns t WHERE t.session_id = s.session_id) AS n_turns "
                "FROM sessions s ORDER BY s.updated_at DESC LIMIT ?", (limit,)).fetchall()
        return [dict(r) for r in rows]

    def load_session(self, session_id: str) -> Optional[Dict[str, Any]]:
        with self._conn() as conn:
            row = conn.execute("SELECT record_json FROM sessions WHERE session_id = ?", (session_id,)).fetchone()
        return json.loads(row["record_json"]) if row else None
