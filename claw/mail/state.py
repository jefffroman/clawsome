"""Durable email state: handles, announced arrivals, thread origins.

One small SQLite file, shared by every mailbox:

- ``handles``: ``em:<mailbox>:<8 base32>`` ↔ the service's message id. A
  handle is derived (SHA-1 of the id), so the same message always gets the
  same one; the table is what lets a handle be resolved back.
- ``seen``: messages already announced by an arrival turn, so a reconnect's
  catch-up never announces one twice.
- ``screened``: local screening scores, so a message is scored once per
  classifier however often it is listed or read.
- ``origins``: the conversation a thread was started from (an opaque
  ``claw.ingress`` return address), so a reply lands back where it began.
"""

from __future__ import annotations

import base64
import hashlib
import sqlite3
import time
from pathlib import Path

_SCHEMA = """
CREATE TABLE IF NOT EXISTS handles (
    handle TEXT PRIMARY KEY, mailbox TEXT NOT NULL, message_id TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS seen (
    mailbox TEXT NOT NULL, message_id TEXT NOT NULL, at REAL NOT NULL,
    PRIMARY KEY (mailbox, message_id));
CREATE TABLE IF NOT EXISTS seeded (mailbox TEXT PRIMARY KEY, at REAL NOT NULL);
CREATE TABLE IF NOT EXISTS screened (
    mailbox TEXT NOT NULL, message_id TEXT NOT NULL, classifier TEXT NOT NULL,
    score REAL NOT NULL, coverage REAL NOT NULL, at REAL NOT NULL,
    PRIMARY KEY (mailbox, message_id, classifier));
CREATE TABLE IF NOT EXISTS origins (
    mailbox TEXT NOT NULL, thread_id TEXT NOT NULL, reply_to TEXT NOT NULL,
    at REAL NOT NULL, PRIMARY KEY (mailbox, thread_id));
"""


def make_handle(mailbox: str, message_id: str) -> str:
    digest = hashlib.sha1(f"{mailbox}\0{message_id}".encode()).digest()
    return f"em:{mailbox}:{base64.b32encode(digest).decode()[:8].lower()}"


class MailState:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.db = sqlite3.connect(path)
        self.db.executescript(_SCHEMA)
        self.db.commit()
        try:
            path.chmod(0o600)
        except OSError:
            pass

    def handle_for(self, mailbox: str, message_id: str) -> str:
        handle = make_handle(mailbox, message_id)
        self.db.execute("INSERT OR IGNORE INTO handles VALUES (?, ?, ?)",
                        (handle, mailbox, message_id))
        self.db.commit()
        return handle

    def resolve(self, handle: str) -> tuple[str, str] | None:
        """``(mailbox, message_id)`` for a handle this claw has issued."""
        row = self.db.execute("SELECT mailbox, message_id FROM handles WHERE handle = ?",
                              (handle,)).fetchone()
        return (row[0], row[1]) if row else None

    def is_seeded(self, mailbox: str) -> bool:
        return self.db.execute("SELECT 1 FROM seeded WHERE mailbox = ?",
                               (mailbox,)).fetchone() is not None

    def mark_seeded(self, mailbox: str) -> None:
        self.db.execute("INSERT OR IGNORE INTO seeded VALUES (?, ?)", (mailbox, time.time()))
        self.db.commit()

    def first_sight(self, mailbox: str, message_id: str) -> bool:
        """Record ``message_id`` as announced; True only the first time."""
        cur = self.db.execute("INSERT OR IGNORE INTO seen VALUES (?, ?, ?)",
                              (mailbox, message_id, time.time()))
        self.db.commit()
        return cur.rowcount == 1

    def set_origin(self, mailbox: str, thread_id: str, reply_to: str) -> None:
        self.db.execute("INSERT OR REPLACE INTO origins VALUES (?, ?, ?, ?)",
                        (mailbox, thread_id, reply_to, time.time()))
        self.db.commit()

    def origin(self, mailbox: str, thread_id: str) -> str | None:
        row = self.db.execute("SELECT reply_to FROM origins WHERE mailbox = ? AND thread_id = ?",
                              (mailbox, thread_id)).fetchone()
        return row[0] if row else None

    def screened(self, mailbox: str, message_id: str,
                 classifier: str) -> tuple[float, float] | None:
        """``(score, coverage)`` on record, or None."""
        row = self.db.execute(
            "SELECT score, coverage FROM screened "
            "WHERE mailbox = ? AND message_id = ? AND classifier = ?",
            (mailbox, message_id, classifier)).fetchone()
        return (row[0], row[1]) if row else None

    def set_screened(self, mailbox: str, message_id: str, classifier: str, score: float,
                     coverage: float = 1.0) -> None:
        self.db.execute("INSERT OR REPLACE INTO screened VALUES (?, ?, ?, ?, ?, ?)",
                        (mailbox, message_id, classifier, score, coverage, time.time()))
        self.db.commit()
