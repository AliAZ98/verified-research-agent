"""Memory: the current conversation, session history and an optional persistent SQLite store.

- `ConversationMemory` keeps the turns of the open conversation and turns the last few into context for the next
  request (smolagents agents are rebuilt per request because each request may get different tools, so the
  conversation is passed along as text instead of the agent's internal memory).
- `MemoryStore` saves sessions, messages and every tool execution to `cache/memory.sqlite` when
  agents.yaml -> memory.persistent is true (the default). Arguments and results are redacted before saving, and rows
  older than memory.retention_days are deleted on start-up.

Vector retrieval / long-term semantic memory is an optional extension: see exercises/08_memory.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
import uuid
from dataclasses import dataclass, field

from core.db import connect as db_connect
from config.settings import get_settings
from core.logging_setup import redact, redact_obj


@dataclass
class Turn:
    role: str  # user | assistant
    text: str
    timestamp: float = field(default_factory=time.time)


class ConversationMemory:
    def __init__(self, max_turns_in_context: int = 6, max_chars_per_turn: int = 2500):
        self.turns: list[Turn] = []
        self.max_turns = max_turns_in_context
        self.max_chars = max_chars_per_turn

    def add(self, role: str, text: str) -> None:
        self.turns.append(Turn(role, text))

    def clear(self) -> None:
        self.turns.clear()

    def as_context(self, new_request: str) -> str:
        """The request, preceded by the last turns of the conversation if there are any."""
        if not self.turns:
            return new_request
        lines = ["Conversation so far (for context; source ids from earlier answers are no longer valid):"]
        for turn in self.turns[-self.max_turns:]:
            text = turn.text if len(turn.text) <= self.max_chars else turn.text[: self.max_chars] + " [...]"
            lines.append(f"{'User' if turn.role == 'user' else 'Assistant'}: {text}")
        lines.append(f"\nNew request (answer this one):\n{new_request}")
        return "\n\n".join(lines)


class MemoryStore:
    """Persistent history in SQLite. Safe to share between threads (one connection per call)."""

    def __init__(self, path=None):
        settings = get_settings()
        cfg = settings.agents.get("memory", {})
        self.enabled = cfg.get("persistent", True)
        self.path = path or settings.cache_dir / "memory.sqlite"
        self._lock = threading.Lock()
        if self.enabled:
            self._init(int(cfg.get("retention_days", 90)))

    def _db(self) -> sqlite3.Connection:
        return db_connect(self.path, timeout=10)

    def _init(self, retention_days: int) -> None:
        with self._lock, self._db() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS sessions (id TEXT PRIMARY KEY, created REAL, title TEXT);
                CREATE TABLE IF NOT EXISTS messages (id INTEGER PRIMARY KEY AUTOINCREMENT, session TEXT,
                    role TEXT, text TEXT, created REAL, run_id TEXT, meta TEXT);
                CREATE TABLE IF NOT EXISTS tool_executions (id INTEGER PRIMARY KEY AUTOINCREMENT, session TEXT,
                    run_id TEXT, tool TEXT, category TEXT, success INTEGER, seconds REAL, arguments TEXT,
                    error TEXT, created REAL);
                CREATE TABLE IF NOT EXISTS facts (id INTEGER PRIMARY KEY AUTOINCREMENT, key TEXT UNIQUE,
                    value TEXT, created REAL);
            """)
            cutoff = time.time() - retention_days * 86400
            db.execute("DELETE FROM messages WHERE created < ?", (cutoff,))
            db.execute("DELETE FROM tool_executions WHERE created < ?", (cutoff,))

    def new_session(self, title: str = "") -> str:
        sid = uuid.uuid4().hex[:12]
        if self.enabled:
            with self._lock, self._db() as db:
                db.execute("INSERT INTO sessions VALUES (?,?,?)", (sid, time.time(), title[:200]))
        return sid

    def add_message(self, session: str, role: str, text: str, run_id: str = "", meta: dict | None = None) -> None:
        if not self.enabled:
            return
        with self._lock, self._db() as db:
            db.execute("INSERT INTO messages (session, role, text, created, run_id, meta) VALUES (?,?,?,?,?,?)",
                       (session, role, redact(text), time.time(), run_id,
                        json.dumps(redact_obj(meta or {}), default=str)))

    def add_tool_execution(self, session: str, run_id: str, observation) -> None:
        if not self.enabled:
            return
        with self._lock, self._db() as db:
            db.execute("INSERT INTO tool_executions (session, run_id, tool, category, success, seconds, arguments, "
                       "error, created) VALUES (?,?,?,?,?,?,?,?,?)",
                       (session, run_id, observation.tool_name, observation.category, int(observation.success),
                        observation.execution_time, json.dumps(redact_obj(observation.arguments), default=str),
                        redact(observation.error or ""), time.time()))

    def remember(self, key: str, value: str) -> None:
        """A tiny key-value long-term memory (e.g. 'preferred_citation_style' -> 'IEEE')."""
        if self.enabled:
            with self._lock, self._db() as db:
                db.execute("INSERT OR REPLACE INTO facts (key, value, created) VALUES (?,?,?)",
                           (key, redact(value), time.time()))

    def recall(self) -> dict:
        if not self.enabled:
            return {}
        with self._db() as db:
            return dict(db.execute("SELECT key, value FROM facts").fetchall())

    def history(self, session: str | None = None, limit: int = 50) -> list[dict]:
        if not self.enabled:
            return []
        with self._db() as db:
            q = "SELECT session, role, text, created FROM messages"
            rows = db.execute(q + (" WHERE session=?" if session else "") + " ORDER BY id DESC LIMIT ?",
                              ((session, limit) if session else (limit,))).fetchall()
        return [{"session": r[0], "role": r[1], "text": r[2], "created": r[3]} for r in reversed(rows)]

    def tool_stats(self) -> list[dict]:
        if not self.enabled:
            return []
        with self._db() as db:
            rows = db.execute("SELECT tool, COUNT(*), SUM(success), AVG(seconds) FROM tool_executions "
                              "GROUP BY tool ORDER BY COUNT(*) DESC").fetchall()
        return [{"tool": r[0], "calls": r[1], "succeeded": r[2], "avg_seconds": round(r[3] or 0, 2)} for r in rows]
