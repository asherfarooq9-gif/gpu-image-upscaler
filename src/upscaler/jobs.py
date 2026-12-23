"""A durable SQLite job queue. Jobs survive a restart."""

import sqlite3
import time
import uuid
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

MAX_ATTEMPTS = 2

SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
  id TEXT PRIMARY KEY,
  status TEXT NOT NULL CHECK (status IN ('queued', 'running', 'done', 'failed')),
  attempts INTEGER NOT NULL DEFAULT 0,
  created REAL NOT NULL,
  seconds REAL,
  model TEXT,
  error TEXT,
  input BLOB,
  output BLOB
);
CREATE INDEX IF NOT EXISTS jobs_queue ON jobs (status, created);
"""


class QueueFull(RuntimeError):
    """Too many jobs are waiting."""


@dataclass(frozen=True)
class Job:
    id: str
    status: str
    attempts: int
    model: str | None
    seconds: float | None
    error: str | None


class JobStore:
    def __init__(self, path: Path, *, max_queued: int = 32) -> None:
        self.path = path
        self.max_queued = max_queued
        path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript(SCHEMA)

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.path, timeout=10, isolation_level=None)

    def recover(self) -> None:
        """After a crash, return interrupted jobs to the queue or fail them for good."""
        with closing(self._connect()) as db:
            db.execute(
                "UPDATE jobs SET status='failed', error='interrupted', input=NULL"
                " WHERE status='running' AND attempts >= ?", (MAX_ATTEMPTS,))
            db.execute("UPDATE jobs SET status='queued' WHERE status='running'")

    def add(self, image: bytes) -> str:
        job_id = uuid.uuid4().hex
        with closing(self._connect()) as db:
            # Check and insert in one statement, so parallel requests cannot pass the limit.
            added = db.execute(
                "INSERT INTO jobs (id, status, created, input) SELECT ?, 'queued', ?, ?"
                " WHERE (SELECT COUNT(*) FROM jobs WHERE status='queued') < ?",
                (job_id, time.time(), image, self.max_queued)).rowcount
        if not added:
            raise QueueFull
        return job_id

    def claim(self) -> tuple[str, bytes] | None:
        with closing(self._connect()) as db:
            return db.execute(
                "UPDATE jobs SET status='running', attempts=attempts+1 WHERE id ="
                " (SELECT id FROM jobs WHERE status='queued' ORDER BY created LIMIT 1)"
                " RETURNING id, input").fetchone()

    def finish(self, job_id: str, output: bytes, model: str, seconds: float) -> None:
        with closing(self._connect()) as db:
            db.execute(
                "UPDATE jobs SET status='done', output=?, model=?, seconds=?, input=NULL,"
                " error=NULL WHERE id=?", (output, model, seconds, job_id))

    def fail(self, job_id: str, error: str) -> None:
        """Retry until MAX_ATTEMPTS, then keep the job as failed."""
        with closing(self._connect()) as db:
            db.execute(
                "UPDATE jobs SET error=?, input=CASE WHEN attempts >= ? THEN NULL ELSE input END,"
                " status=CASE WHEN attempts >= ? THEN 'failed' ELSE 'queued' END WHERE id=?",
                (error, MAX_ATTEMPTS, MAX_ATTEMPTS, job_id))

    def get(self, job_id: str) -> Job | None:
        with closing(self._connect()) as db:
            row = db.execute(
                "SELECT id, status, attempts, model, seconds, error FROM jobs WHERE id=?",
                (job_id,)).fetchone()
        return Job(*row) if row else None

    def output(self, job_id: str) -> bytes | None:
        with closing(self._connect()) as db:
            row = db.execute("SELECT output FROM jobs WHERE id=?", (job_id,)).fetchone()
        return row[0] if row else None

    def purge(self, max_age_seconds: float) -> int:
        """Delete finished jobs, and the images in them, after the retention period."""
        with closing(self._connect()) as db:
            return db.execute(
                "DELETE FROM jobs WHERE status IN ('done', 'failed') AND created < ?",
                (time.time() - max_age_seconds,)).rowcount

    def stats(self) -> dict:
        with closing(self._connect()) as db:
            counts = dict(db.execute("SELECT status, COUNT(*) FROM jobs GROUP BY status"))
            times = [r[0] for r in db.execute(
                "SELECT seconds FROM jobs WHERE status='done' ORDER BY created DESC LIMIT 500")]
        times.sort()
        return {
            "jobs": {s: counts.get(s, 0) for s in ("queued", "running", "done", "failed")},
            "p50_seconds": _percentile(times, 0.50),
            "p95_seconds": _percentile(times, 0.95),
        }


def _percentile(ordered: list[float], share: float) -> float | None:
    if not ordered:
        return None
    return round(ordered[min(len(ordered) - 1, int(len(ordered) * share))], 4)
