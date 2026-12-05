"""Small durable SQLite memory store; facts are explicit, not guessed."""
from __future__ import annotations

import sqlite3
from pathlib import Path


class MemoryStore:
    def __init__(self, path: str | Path = "data/eliza_memory.sqlite3"):
        self.path = str(path)
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as db:
            db.execute("""CREATE TABLE IF NOT EXISTS facts (
                id INTEGER PRIMARY KEY,
                subject TEXT NOT NULL,
                predicate TEXT NOT NULL,
                value TEXT NOT NULL,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                UNIQUE(subject, predicate, value)
            )""")
            db.execute("""CREATE TABLE IF NOT EXISTS corrections (
                id INTEGER PRIMARY KEY,
                user_text TEXT NOT NULL,
                preferred_response TEXT NOT NULL,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                UNIQUE(user_text, preferred_response)
            )""")

    def _connect(self):
        return sqlite3.connect(self.path)

    def remember(self, subject: str, predicate: str, value: str) -> None:
        with self._connect() as db:
            db.execute("INSERT OR IGNORE INTO facts(subject,predicate,value) VALUES(?,?,?)",
                       (subject.strip(), predicate.strip(), value.strip()))

    def recall(self, query: str = "", limit: int = 20) -> list[tuple[str, str, str]]:
        with self._connect() as db:
            if query.strip():
                needle = f"%{query.strip()}%"
                rows = db.execute(
                    "SELECT subject,predicate,value FROM facts "
                    "WHERE subject LIKE ? OR predicate LIKE ? OR value LIKE ? "
                    "ORDER BY id DESC LIMIT ?", (needle, needle, needle, limit)
                ).fetchall()
            else:
                rows = db.execute(
                    "SELECT subject,predicate,value FROM facts ORDER BY id DESC LIMIT ?",
                    (limit,)
                ).fetchall()
        return rows

    def correct(self, user_text: str, preferred_response: str) -> None:
        with self._connect() as db:
            db.execute("INSERT OR IGNORE INTO corrections(user_text,preferred_response) VALUES(?,?)",
                       (user_text.strip(), preferred_response.strip()))

    def corrections(self, limit: int = 1000) -> list[tuple[str, str]]:
        with self._connect() as db:
            return db.execute(
                "SELECT user_text,preferred_response FROM corrections ORDER BY id DESC LIMIT ?",
                (limit,)
            ).fetchall()
