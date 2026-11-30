"""SQLite persistence for runs and per-attribute results (thread-safe)."""
import json
import logging
import os
import sqlite3
import threading
from datetime import datetime, timezone

from pydantic import ValidationError

from app.schemas import AttributeResult, Recommendation, RunStatus, RunView

log = logging.getLogger(__name__)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY,
    assessment_id TEXT NOT NULL,
    callback_url TEXT,
    correlation_id TEXT,
    callback_sent INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_runs_assessment ON runs(assessment_id);
CREATE TABLE IF NOT EXISTS attribute_results (
    run_id TEXT NOT NULL REFERENCES runs(run_id),
    attribute_id TEXT NOT NULL,
    position INTEGER NOT NULL,
    status TEXT NOT NULL,
    recommendation TEXT,
    error TEXT,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (run_id, attribute_id)
);
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def derive_status(statuses: list[RunStatus]) -> RunStatus:
    """Aggregate attribute statuses into a run status."""
    if any(s in (RunStatus.queued, RunStatus.running) for s in statuses):
        return RunStatus.running if any(s != RunStatus.queued for s in statuses) else RunStatus.queued
    if RunStatus.needs_review in statuses:
        return RunStatus.needs_review
    if RunStatus.failed in statuses and RunStatus.completed not in statuses:
        return RunStatus.failed
    return RunStatus.completed


class Repository:
    def __init__(self, path: str):
        if path != ":memory:":
            os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            if path != ":memory:":
                self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.executescript(_SCHEMA)

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    # ----------------------------------------------------------------- writes
    def create_run(self, assessment_id: str, run_id: str, attribute_ids: list[str],
                   callback_url: str | None, correlation_id: str | None = None) -> None:
        now = _now()
        with self._lock:
            self._conn.execute("BEGIN")
            try:
                self._conn.execute(
                    "INSERT INTO runs (run_id, assessment_id, callback_url, correlation_id, created_at, updated_at)"
                    " VALUES (?, ?, ?, ?, ?, ?)",
                    (run_id, assessment_id, callback_url, correlation_id, now, now))
                self._conn.executemany(
                    "INSERT INTO attribute_results (run_id, attribute_id, position, status, updated_at)"
                    " VALUES (?, ?, ?, ?, ?)",
                    [(run_id, aid, i, RunStatus.queued.value, now) for i, aid in enumerate(attribute_ids)])
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def mark_attribute(self, run_id: str, attribute_id: str, status: RunStatus,
                       recommendation: dict | None = None, error: str | None = None) -> None:
        now = _now()
        rec = json.dumps(recommendation, default=str) if recommendation is not None else None
        with self._lock:
            self._conn.execute(
                "UPDATE attribute_results SET status = ?, recommendation = ?, error = ?, updated_at = ?"
                " WHERE run_id = ? AND attribute_id = ?",
                (RunStatus(status).value, rec, error, now, run_id, attribute_id))
            self._conn.execute("UPDATE runs SET updated_at = ? WHERE run_id = ?", (now, run_id))

    def mark_callback_sent(self, run_id: str) -> bool:
        """Atomically claim the callback; True only for the first caller."""
        with self._lock:
            cur = self._conn.execute(
                "UPDATE runs SET callback_sent = 1 WHERE run_id = ? AND callback_sent = 0", (run_id,))
            return cur.rowcount == 1

    # ------------------------------------------------------------------ reads
    def get_callback(self, run_id: str) -> tuple[str | None, str | None]:
        with self._lock:
            row = self._conn.execute(
                "SELECT callback_url, correlation_id FROM runs WHERE run_id = ?", (run_id,)).fetchone()
        return (row["callback_url"], row["correlation_id"]) if row else (None, None)

    def get_attribute(self, run_id: str, attribute_id: str) -> AttributeResult | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM attribute_results WHERE run_id = ? AND attribute_id = ?",
                (run_id, attribute_id)).fetchone()
        return _to_result(row) if row else None

    def get_run(self, assessment_id: str, run_id: str, include_results: bool = True) -> RunView | None:
        with self._lock:
            run = self._conn.execute(
                "SELECT * FROM runs WHERE run_id = ? AND assessment_id = ?", (run_id, assessment_id)).fetchone()
            if not run:
                return None
            rows = self._conn.execute(
                "SELECT * FROM attribute_results WHERE run_id = ? ORDER BY position", (run_id,)).fetchall()
        return _to_view(run, rows, include_results)

    def list_runs(self, assessment_id: str) -> list[RunView]:
        with self._lock:
            runs = self._conn.execute(
                "SELECT * FROM runs WHERE assessment_id = ? ORDER BY created_at DESC", (assessment_id,)).fetchall()
            per_run = {
                r["run_id"]: self._conn.execute(
                    "SELECT * FROM attribute_results WHERE run_id = ? ORDER BY position",
                    (r["run_id"],)).fetchall()
                for r in runs}
        return [_to_view(r, per_run[r["run_id"]], False) for r in runs]


def parse_recommendation(rec: dict | None) -> Recommendation | None:
    """Validate a stored recommendation dict; tolerate malformed partial data."""
    if not rec:
        return None
    try:
        return Recommendation.model_validate(rec)
    except ValidationError:
        log.warning("invalid recommendation for %s ignored", rec.get("attribute_id"), exc_info=True)
        return None


def _to_result(row: sqlite3.Row) -> AttributeResult:
    rec = json.loads(row["recommendation"]) if row["recommendation"] else None
    return AttributeResult(
        attribute_id=row["attribute_id"],
        status=RunStatus(row["status"]),
        recommendation=parse_recommendation(rec),
        error=row["error"],
        updated_at=datetime.fromisoformat(row["updated_at"]))


def _to_view(run: sqlite3.Row, rows: list[sqlite3.Row], include_results: bool) -> RunView:
    statuses = [RunStatus(r["status"]) for r in rows]
    return RunView(
        assessment_id=run["assessment_id"],
        run_id=run["run_id"],
        status=derive_status(statuses),
        total_attributes=len(statuses),
        completed_attributes=statuses.count(RunStatus.completed),
        needs_review_attributes=statuses.count(RunStatus.needs_review),
        failed_attributes=statuses.count(RunStatus.failed),
        created_at=datetime.fromisoformat(run["created_at"]),
        updated_at=datetime.fromisoformat(run["updated_at"]),
        results=[_to_result(r) for r in rows] if include_results else [])
