"""Local delivery queue for research alerts. No broker, no order path.

An alert is enqueued under a stable id before any delivery is attempted, so an
event that was logged as seen can no longer be lost by a failed push. Each
attempt is committed as SENDING *before* the sink is called:

* the sink returns sent=True   -> SENT, with its detail kept as the receipt;
* the sink returns sent=False  -> a definite local failure; retried until
  ``max_attempts``, then FAILED;
* the sink raises              -> UNKNOWN. The message may have left this
  process, so it is never resent automatically;
* a crash between the SENDING commit and the outcome leaves SENDING behind,
  which the next ``deliver`` turns into UNKNOWN for the same reason.

Verification uses a local recording sink (``RecordingSink``) and never an
external channel.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Callable
from contextlib import closing
from pathlib import Path
from typing import Any

from jarvis.core.clock import utc_now

STATES = ("QUEUED", "SENDING", "SENT", "FAILED", "UNKNOWN")


class Outbox:
    def __init__(self, path: Path, *, max_attempts: int = 3):
        if max_attempts < 1:
            raise ValueError("max_attempts must be positive")
        self.path = Path(path)
        self.max_attempts = max_attempts

    def _connect(self) -> sqlite3.Connection:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        db = sqlite3.connect(self.path, timeout=10)
        db.execute("PRAGMA synchronous=FULL")
        db.execute("""CREATE TABLE IF NOT EXISTS outbox (
            id TEXT PRIMARY KEY, title TEXT NOT NULL, body TEXT NOT NULL,
            queued_at TEXT NOT NULL, state TEXT NOT NULL, attempts INTEGER NOT NULL,
            updated_at TEXT NOT NULL, receipt TEXT)""")
        return db

    def enqueue(self, message_id: str, title: str, body: str) -> bool:
        """Idempotent: the same id is queued once, even across restarts."""
        if not message_id or not message_id.strip():
            raise ValueError("stable message id required")
        stamp = utc_now().isoformat()
        with closing(self._connect()) as db, db:
            return db.execute(
                "INSERT OR IGNORE INTO outbox VALUES (?,?,?,?,'QUEUED',0,?,NULL)",
                (message_id, title, body, stamp, stamp),
            ).rowcount == 1

    def _set(self, message_id: str, state: str, receipt: str | None = None) -> None:
        with closing(self._connect()) as db, db:
            db.execute("UPDATE outbox SET state=?, updated_at=?, receipt=? WHERE id=?",
                       (state, utc_now().isoformat(), receipt, message_id))

    def deliver(self, sink: Callable[[str, str], Any]) -> dict[str, int]:
        """One pass over the queue. Never resends an ambiguous attempt."""
        counts = dict.fromkeys(("sent", "retry", "failed", "unknown", "recovered"), 0)
        with closing(self._connect()) as db, db:
            counts["recovered"] = db.execute(
                "UPDATE outbox SET state='UNKNOWN', updated_at=?, "
                "receipt='interrupted after SENDING; delivery UNKNOWN' WHERE state='SENDING'",
                (utc_now().isoformat(),),
            ).rowcount
            rows = db.execute("SELECT id,title,body FROM outbox WHERE state='QUEUED' "
                              "ORDER BY queued_at, id").fetchall()
        for message_id, title, body in rows:
            with closing(self._connect()) as db, db:
                claimed = db.execute(
                    "UPDATE outbox SET state='SENDING', attempts=attempts+1, updated_at=? "
                    "WHERE id=? AND state='QUEUED'", (utc_now().isoformat(), message_id),
                ).rowcount
            if not claimed:
                continue  # another process took it
            try:
                result = sink(title, body)
            except Exception as exc:
                self._set(message_id, "UNKNOWN", f"sink raised {type(exc).__name__}")
                counts["unknown"] += 1
                continue
            detail = str(getattr(result, "detail", ""))[:200]
            if getattr(result, "sent", False) is True:
                self._set(message_id, "SENT", detail or "sent")
                counts["sent"] += 1
                continue
            with closing(self._connect()) as db, db:
                (attempts,) = db.execute("SELECT attempts FROM outbox WHERE id=?",
                                         (message_id,)).fetchone()
            if attempts >= self.max_attempts:
                self._set(message_id, "FAILED", detail or "not sent")
                counts["failed"] += 1
            else:
                self._set(message_id, "QUEUED", detail or "not sent")
                counts["retry"] += 1
        return counts

    def receipts(self) -> list[dict[str, Any]]:
        with closing(self._connect()) as db:
            cols = ("id", "state", "attempts", "queued_at", "updated_at", "receipt")
            return [dict(zip(cols, r, strict=True)) for r in db.execute(
                f"SELECT {','.join(cols)} FROM outbox ORDER BY queued_at, id")]


class RecordingSink:
    """Local verification sink: appends to a JSONL file, contacts nothing."""

    def __init__(self, path: Path):
        self.path = Path(path)

    def __call__(self, title: str, body: str):
        from jarvis.apex.notify import NotifyResult

        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as out:
            out.write(json.dumps({"title": title, "body": body,
                                  "recorded_at": utc_now().isoformat()}) + "\n")
        return NotifyResult("local-recording", True, f"recorded to {self.path.name}")
