#!/usr/bin/env python3
"""
Persistent SQLite (WAL) state store for HCI_2.1 multi-agent MCP workflows.

Replaces volatile in-memory globals with durable storage for:
  - Async floorplan->IFC pipeline jobs and replayable SSE event logs
  - Human-in-the-loop correction ledger (for active learning)
  - QA & golden regression reports
  - Model registry & promotion audit history
"""
from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Canonical job lifecycle states
JOB_STATES = (
    "QUEUED",
    "INGESTED",
    "DETECTING",
    "CALIBRATING",
    "BUILDING_IFC",
    "VERIFYING",
    "REPAIRING",
    "COMPLETED",
    "NEEDS_HUMAN",
    "FAILED",
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _json_dumps(value: Any) -> str:
    return json.dumps(value if value is not None else {}, ensure_ascii=False)


def _json_loads(raw: str | None, default: Any = None) -> Any:
    if not raw:
        return {} if default is None else default
    try:
        return json.loads(raw)
    except Exception:
        return {} if default is None else default


class JobStore:
    """Thread-safe SQLite WAL store scoped to a dataset directory."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._init_schema()

    @classmethod
    def for_dataset(cls, dataset_dir: str | Path) -> "JobStore":
        return cls(Path(dataset_dir) / "state" / "hci21_state.db")

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        return conn

    def _init_schema(self) -> None:
        with self._lock, self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS jobs (
                    job_id TEXT PRIMARY KEY,
                    request_id TEXT NOT NULL,
                    basename TEXT,
                    original_filename TEXT,
                    stored_filename TEXT,
                    state TEXT NOT NULL,
                    retry_count INTEGER NOT NULL DEFAULT 0,
                    max_retries INTEGER NOT NULL DEFAULT 2,
                    meters_per_pixel REAL,
                    download_url TEXT,
                    error_code TEXT,
                    error_message TEXT,
                    stage_timings_json TEXT NOT NULL DEFAULT '{}',
                    qa_report_json TEXT NOT NULL DEFAULT '{}',
                    result_json TEXT NOT NULL DEFAULT '{}',
                    warnings_json TEXT NOT NULL DEFAULT '[]',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_jobs_state ON jobs(state);
                CREATE INDEX IF NOT EXISTS idx_jobs_basename ON jobs(basename);

                CREATE TABLE IF NOT EXISTS job_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    job_id TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    stage TEXT NOT NULL,
                    message TEXT NOT NULL,
                    payload_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL,
                    FOREIGN KEY(job_id) REFERENCES jobs(job_id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_job_events_job ON job_events(job_id, id);

                CREATE TABLE IF NOT EXISTS correction_ledger (
                    basename TEXT PRIMARY KEY,
                    corrected_at TEXT NOT NULL,
                    operator TEXT NOT NULL DEFAULT 'studio_ui',
                    action TEXT NOT NULL DEFAULT 'edit',
                    consumed_by_run_id TEXT
                );

                CREATE TABLE IF NOT EXISTS qa_reports (
                    report_id TEXT PRIMARY KEY,
                    report_kind TEXT NOT NULL DEFAULT 'job_qa',
                    job_id TEXT,
                    basename TEXT,
                    checkpoint_path TEXT,
                    passed INTEGER NOT NULL,
                    score REAL NOT NULL DEFAULT 0.0,
                    report_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_qa_reports_checkpoint ON qa_reports(checkpoint_path);

                CREATE TABLE IF NOT EXISTS model_registry (
                    version_id TEXT PRIMARY KEY,
                    checkpoint_path TEXT NOT NULL,
                    sha256 TEXT NOT NULL,
                    source TEXT NOT NULL,
                    qa_report_id TEXT,
                    metrics_json TEXT NOT NULL DEFAULT '{}',
                    is_active INTEGER NOT NULL DEFAULT 0,
                    promoted_at TEXT NOT NULL
                );
                """
            )

    # ── Jobs ──────────────────────────────────────────────────────────────────
    def create_job(
        self,
        *,
        original_filename: str | None = None,
        basename: str | None = None,
        meters_per_pixel: float | None = None,
        request_id: str | None = None,
        max_retries: int = 2,
        job_id: str | None = None,
    ) -> dict[str, Any]:
        now = _utc_now()
        jid = job_id or uuid.uuid4().hex
        rid = request_id or str(uuid.uuid4())
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO jobs (
                    job_id, request_id, basename, original_filename, state,
                    retry_count, max_retries, meters_per_pixel, created_at, updated_at
                ) VALUES (?, ?, ?, ?, 'QUEUED', 0, ?, ?, ?, ?)
                """,
                (jid, rid, basename, original_filename, int(max_retries), meters_per_pixel, now, now),
            )
        self.append_event(jid, "state_change", "QUEUED", "Job queued")
        return self.get_job(jid) or {}

    def update_job(self, job_id: str, **fields: Any) -> dict[str, Any]:
        allowed_direct = {
            "basename",
            "original_filename",
            "stored_filename",
            "state",
            "retry_count",
            "max_retries",
            "meters_per_pixel",
            "download_url",
            "error_code",
            "error_message",
        }
        json_map = {
            "stage_timings": "stage_timings_json",
            "qa_report": "qa_report_json",
            "result": "result_json",
            "warnings": "warnings_json",
        }
        sets: list[str] = ["updated_at = ?"]
        vals: list[Any] = [_utc_now()]

        for k, v in fields.items():
            if k in allowed_direct:
                if k == "state" and v not in JOB_STATES:
                    raise ValueError(f"Invalid job state: {v}")
                sets.append(f"{k} = ?")
                vals.append(v)
            elif k in json_map:
                sets.append(f"{json_map[k]} = ?")
                vals.append(_json_dumps(v))

        vals.append(job_id)
        with self._lock, self._connect() as conn:
            cur = conn.execute(f"UPDATE jobs SET {', '.join(sets)} WHERE job_id = ?", vals)
            if cur.rowcount == 0:
                raise KeyError(f"Unknown job_id: {job_id}")
        return self.get_job(job_id) or {}

    def _row_to_job(self, row: sqlite3.Row) -> dict[str, Any]:
        return {
            "job_id": row["job_id"],
            "request_id": row["request_id"],
            "basename": row["basename"],
            "original_filename": row["original_filename"],
            "stored_filename": row["stored_filename"],
            "state": row["state"],
            "retry_count": row["retry_count"],
            "max_retries": row["max_retries"],
            "meters_per_pixel": row["meters_per_pixel"],
            "download_url": row["download_url"],
            "error_code": row["error_code"],
            "error_message": row["error_message"],
            "stage_timings": _json_loads(row["stage_timings_json"], {}),
            "qa_report": _json_loads(row["qa_report_json"], {}),
            "result": _json_loads(row["result_json"], {}),
            "warnings": _json_loads(row["warnings_json"], []),
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
            return self._row_to_job(row) if row else None

    def list_jobs(self, *, state: str | None = None, limit: int = 50) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            if state:
                rows = conn.execute(
                    "SELECT * FROM jobs WHERE state = ? ORDER BY created_at DESC LIMIT ?",
                    (state, int(limit)),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM jobs ORDER BY created_at DESC LIMIT ?",
                    (int(limit),),
                ).fetchall()
            return [self._row_to_job(r) for r in rows]

    # ── Job Events (SSE / Audit) ──────────────────────────────────────────────
    def append_event(
        self,
        job_id: str,
        event_type: str,
        stage: str,
        message: str,
        payload: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        now = _utc_now()
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO job_events (job_id, event_type, stage, message, payload_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (job_id, event_type, stage, message, _json_dumps(payload or {}), now),
            )
            eid = cur.lastrowid
        return {
            "id": eid,
            "job_id": job_id,
            "event_type": event_type,
            "stage": stage,
            "message": message,
            "payload": payload or {},
            "created_at": now,
        }

    def get_events(self, job_id: str, *, after_id: int = 0) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM job_events WHERE job_id = ? AND id > ? ORDER BY id ASC",
                (job_id, int(after_id)),
            ).fetchall()
            return [
                {
                    "id": r["id"],
                    "job_id": r["job_id"],
                    "event_type": r["event_type"],
                    "stage": r["stage"],
                    "message": r["message"],
                    "payload": _json_loads(r["payload_json"], {}),
                    "created_at": r["created_at"],
                }
                for r in rows
            ]

    # ── HITL Correction Ledger ────────────────────────────────────────────────
    def record_correction(
        self,
        basename: str,
        *,
        operator: str = "studio_ui",
        action: str = "edit",
    ) -> dict[str, Any]:
        if not basename:
            raise ValueError("basename is required")
        now = _utc_now()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO correction_ledger (basename, corrected_at, operator, action, consumed_by_run_id)
                VALUES (?, ?, ?, ?, NULL)
                ON CONFLICT(basename) DO UPDATE SET
                    corrected_at = excluded.corrected_at,
                    operator = excluded.operator,
                    action = excluded.action,
                    consumed_by_run_id = NULL
                """,
                (basename, now, operator, action),
            )
        return {
            "basename": basename,
            "corrected_at": now,
            "operator": operator,
            "action": action,
            "consumed_by_run_id": None,
        }

    def list_corrections(self, *, unconsumed_only: bool = True) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            if unconsumed_only:
                rows = conn.execute(
                    "SELECT * FROM correction_ledger WHERE consumed_by_run_id IS NULL ORDER BY corrected_at ASC"
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM correction_ledger ORDER BY corrected_at DESC"
                ).fetchall()
            return [dict(r) for r in rows]

    def mark_corrections_consumed(self, basenames: list[str], run_id: str) -> int:
        if not basenames:
            return 0
        with self._lock, self._connect() as conn:
            placeholders = ",".join("?" for _ in basenames)
            cur = conn.execute(
                f"UPDATE correction_ledger SET consumed_by_run_id = ? WHERE basename IN ({placeholders})",
                [run_id, *basenames],
            )
            return int(cur.rowcount)

    # ── QA & Benchmark Reports ────────────────────────────────────────────────
    def save_qa_report(
        self,
        *,
        passed: bool,
        score: float,
        report: dict[str, Any],
        report_kind: str = "job_qa",
        job_id: str | None = None,
        basename: str | None = None,
        checkpoint_path: str | None = None,
        report_id: str | None = None,
    ) -> dict[str, Any]:
        rid = report_id or f"qa_{uuid.uuid4().hex[:12]}"
        now = _utc_now()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO qa_reports (
                    report_id, report_kind, job_id, basename, checkpoint_path,
                    passed, score, report_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    rid,
                    report_kind,
                    job_id,
                    basename,
                    checkpoint_path,
                    1 if passed else 0,
                    float(score),
                    _json_dumps(report),
                    now,
                ),
            )
        return self.get_qa_report(rid) or {}

    def get_qa_report(self, report_id: str) -> dict[str, Any] | None:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM qa_reports WHERE report_id = ?", (report_id,)
            ).fetchone()
            if not row:
                return None
            return {
                "report_id": row["report_id"],
                "report_kind": row["report_kind"],
                "job_id": row["job_id"],
                "basename": row["basename"],
                "checkpoint_path": row["checkpoint_path"],
                "passed": bool(row["passed"]),
                "score": float(row["score"]),
                "report": _json_loads(row["report_json"], {}),
                "created_at": row["created_at"],
            }

    # ── Model Registry ────────────────────────────────────────────────────────
    def register_model_promotion(
        self,
        *,
        checkpoint_path: str,
        sha256: str,
        source: str,
        qa_report_id: str | None = None,
        metrics: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        vid = f"hci21_{uuid.uuid4().hex[:10]}"
        now = _utc_now()
        with self._lock, self._connect() as conn:
            conn.execute("UPDATE model_registry SET is_active = 0")
            conn.execute(
                """
                INSERT INTO model_registry (
                    version_id, checkpoint_path, sha256, source, qa_report_id,
                    metrics_json, is_active, promoted_at
                ) VALUES (?, ?, ?, ?, ?, ?, 1, ?)
                """,
                (vid, checkpoint_path, sha256, source, qa_report_id, _json_dumps(metrics or {}), now),
            )
        return {
            "version_id": vid,
            "checkpoint_path": checkpoint_path,
            "sha256": sha256,
            "source": source,
            "qa_report_id": qa_report_id,
            "metrics": metrics or {},
            "is_active": True,
            "promoted_at": now,
        }

    def list_model_promotions(self, *, limit: int = 50) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM model_registry ORDER BY promoted_at DESC LIMIT ?",
                (int(limit),),
            ).fetchall()
            return [
                {
                    "version_id": r["version_id"],
                    "checkpoint_path": r["checkpoint_path"],
                    "sha256": r["sha256"],
                    "source": r["source"],
                    "qa_report_id": r["qa_report_id"],
                    "metrics": _json_loads(r["metrics_json"], {}),
                    "is_active": bool(r["is_active"]),
                    "promoted_at": r["promoted_at"],
                }
                for r in rows
            ]
