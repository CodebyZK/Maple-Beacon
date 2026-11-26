"""SQLite cache of insights and the generation log used for rate limits."""

from __future__ import annotations

import json
import sqlite3
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

# A generation still marked pending after this long is assumed to have died.
PENDING_TIMEOUT = timedelta(minutes=5)

SCHEMA = """
CREATE TABLE IF NOT EXISTS insights (
    recipient_id TEXT PRIMARY KEY,
    status TEXT NOT NULL CHECK (status IN ('pending', 'ready', 'failed')),
    payload TEXT,
    error TEXT,
    model TEXT,
    prompt_version TEXT,
    dataset_version TEXT,
    started_at TEXT NOT NULL,
    completed_at TEXT
);
CREATE TABLE IF NOT EXISTS generations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    recipient_id TEXT NOT NULL,
    client_hash TEXT,
    origin TEXT NOT NULL CHECK (origin IN ('visitor', 'batch')),
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS generations_created ON generations (created_at);
"""


def _now() -> datetime:
    return datetime.now(UTC)


def _iso(value: datetime) -> str:
    return value.isoformat().replace("+00:00", "Z")


def _parse(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


@dataclass(frozen=True)
class InsightRow:
    recipient_id: str
    status: str
    payload: dict[str, Any] | None
    error: str | None
    model: str | None
    prompt_version: str | None
    dataset_version: str | None
    started_at: datetime
    completed_at: datetime | None

    def is_stale_pending(self, now: datetime | None = None) -> bool:
        return self.status == "pending" and (now or _now()) - self.started_at > PENDING_TIMEOUT


class Store:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._connection = sqlite3.connect(path, check_same_thread=False)
        self._connection.row_factory = sqlite3.Row
        self._lock = threading.Lock()
        with self._transaction() as connection:
            connection.execute("PRAGMA journal_mode=WAL")
            connection.executescript(SCHEMA)

    def close(self) -> None:
        self._connection.close()

    @contextmanager
    def _transaction(self) -> Iterator[sqlite3.Connection]:
        with self._lock, self._connection:
            yield self._connection

    def get(self, recipient_id: str) -> InsightRow | None:
        with self._transaction() as connection:
            row = connection.execute(
                "SELECT * FROM insights WHERE recipient_id = ?", (recipient_id,)
            ).fetchone()
        if row is None:
            return None
        return InsightRow(
            recipient_id=row["recipient_id"],
            status=row["status"],
            payload=json.loads(row["payload"]) if row["payload"] else None,
            error=row["error"],
            model=row["model"],
            prompt_version=row["prompt_version"],
            dataset_version=row["dataset_version"],
            started_at=_parse(row["started_at"]),
            completed_at=_parse(row["completed_at"]) if row["completed_at"] else None,
        )

    def try_start(
        self,
        recipient_id: str,
        *,
        origin: str,
        client_hash: str | None,
        global_limit: int,
        client_limit: int | None,
    ) -> tuple[str, str | None]:
        """Atomically claim a generation slot.

        Returns ``(outcome, token)``. The outcome is ``started``,
        ``in_progress``, ``global_limit`` or ``client_limit``; the token is set
        only when started and must be passed to ``complete`` or ``fail``, so a
        run that outlived its claim cannot overwrite a newer run's result. Limits count generations of the same ``origin``
        started in the current UTC day, so a batch run cannot use up the
        visitors' daily allowance.
        """
        now = _now()
        day_start = _iso(now.replace(hour=0, minute=0, second=0, microsecond=0))
        with self._transaction() as connection:
            existing = connection.execute(
                "SELECT status, started_at FROM insights WHERE recipient_id = ?",
                (recipient_id,),
            ).fetchone()
            if (
                existing is not None
                and existing["status"] == "pending"
                and now - _parse(existing["started_at"]) <= PENDING_TIMEOUT
            ):
                return "in_progress", None
            total_today = connection.execute(
                "SELECT count(*) FROM generations WHERE created_at >= ? AND origin = ?",
                (day_start, origin),
            ).fetchone()[0]
            if total_today >= global_limit:
                return "global_limit", None
            if client_limit is not None and client_hash is not None:
                client_today = connection.execute(
                    "SELECT count(*) FROM generations "
                    "WHERE created_at >= ? AND client_hash = ?",
                    (day_start, client_hash),
                ).fetchone()[0]
                if client_today >= client_limit:
                    return "client_limit", None
            connection.execute(
                "INSERT INTO generations (recipient_id, client_hash, origin, created_at) "
                "VALUES (?, ?, ?, ?)",
                (recipient_id, client_hash, origin, _iso(now)),
            )
            connection.execute(
                "INSERT INTO insights (recipient_id, status, started_at) "
                "VALUES (?, 'pending', ?) "
                "ON CONFLICT (recipient_id) DO UPDATE SET status = 'pending', "
                "started_at = excluded.started_at, error = NULL",
                (recipient_id, _iso(now)),
            )
        return "started", _iso(now)

    def complete(
        self,
        recipient_id: str,
        payload: dict[str, Any],
        *,
        token: str,
        model: str,
        prompt_version: str,
        dataset_version: str | None,
    ) -> None:
        with self._transaction() as connection:
            connection.execute(
                "UPDATE insights SET status = 'ready', payload = ?, error = NULL, "
                "model = ?, prompt_version = ?, dataset_version = ?, completed_at = ? "
                "WHERE recipient_id = ? AND status = 'pending' AND started_at = ?",
                (
                    json.dumps(payload, ensure_ascii=False, sort_keys=True),
                    model,
                    prompt_version,
                    dataset_version,
                    _iso(_now()),
                    recipient_id,
                    token,
                ),
            )

    def fail(self, recipient_id: str, error: str, *, token: str) -> None:
        """Mark a failed generation, keeping any earlier ready payload."""
        with self._transaction() as connection:
            connection.execute(
                "UPDATE insights SET "
                "status = CASE WHEN payload IS NULL THEN 'failed' ELSE 'ready' END, "
                "error = ?, completed_at = ? "
                "WHERE recipient_id = ? AND status = 'pending' AND started_at = ?",
                (error[:500], _iso(_now()), recipient_id, token),
            )

    def generations_today(self, origin: str = "visitor") -> int:
        now = _now()
        day_start = _iso(now.replace(hour=0, minute=0, second=0, microsecond=0))
        with self._transaction() as connection:
            return connection.execute(
                "SELECT count(*) FROM generations WHERE created_at >= ? AND origin = ?",
                (day_start, origin),
            ).fetchone()[0]
