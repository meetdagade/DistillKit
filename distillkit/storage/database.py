"""SQLite persistence, schema migrations, and transactional recovery store."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from distillkit.core.exceptions import DatasetStorageError
from distillkit.core.models import (
    BatchStatus,
    DatasetRecord,
    JobStatus,
    RecordStatus,
    SetStatus,
)
from distillkit.utils.security import redact_secrets


def _utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


MIGRATIONS: list[tuple[int, str]] = [
    (
        1,
        """
        CREATE TABLE IF NOT EXISTS schema_migrations (
            version INTEGER PRIMARY KEY,
            applied_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS jobs (
            job_id TEXT PRIMARY KEY,
            domain TEXT NOT NULL,
            model TEXT NOT NULL,
            provider TEXT NOT NULL,
            total_batches INTEGER NOT NULL,
            sets_per_batch INTEGER NOT NULL,
            questions_per_set INTEGER NOT NULL,
            total_questions INTEGER NOT NULL,
            completed_questions INTEGER NOT NULL DEFAULT 0,
            failed_questions INTEGER NOT NULL DEFAULT 0,
            status TEXT NOT NULL,
            output_dir TEXT NOT NULL,
            config_json TEXT NOT NULL,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS batches (
            batch_id TEXT PRIMARY KEY,
            job_id TEXT NOT NULL,
            batch_number INTEGER NOT NULL,
            status TEXT NOT NULL,
            total_sets INTEGER NOT NULL,
            total_questions INTEGER NOT NULL,
            completed_questions INTEGER NOT NULL DEFAULT 0,
            failed_questions INTEGER NOT NULL DEFAULT 0,
            created_at TEXT NOT NULL,
            completed_at TEXT,
            FOREIGN KEY (job_id) REFERENCES jobs(job_id) ON DELETE CASCADE,
            UNIQUE (job_id, batch_number)
        );

        CREATE TABLE IF NOT EXISTS sets (
            set_id TEXT PRIMARY KEY,
            batch_id TEXT NOT NULL,
            job_id TEXT NOT NULL,
            set_number INTEGER NOT NULL,
            status TEXT NOT NULL,
            question_count INTEGER NOT NULL,
            created_at TEXT NOT NULL,
            FOREIGN KEY (batch_id) REFERENCES batches(batch_id) ON DELETE CASCADE,
            FOREIGN KEY (job_id) REFERENCES jobs(job_id) ON DELETE CASCADE,
            UNIQUE (batch_id, set_number)
        );

        CREATE TABLE IF NOT EXISTS records (
            record_id TEXT PRIMARY KEY,
            job_id TEXT NOT NULL,
            batch_id TEXT NOT NULL,
            set_id TEXT NOT NULL,
            batch_number INTEGER NOT NULL,
            set_number INTEGER NOT NULL,
            question TEXT NOT NULL,
            answer TEXT NOT NULL DEFAULT '',
            difficulty TEXT NOT NULL,
            question_type TEXT NOT NULL,
            teacher_model TEXT NOT NULL,
            status TEXT NOT NULL,
            retry_count INTEGER NOT NULL DEFAULT 0,
            error_message TEXT,
            source_reference TEXT,
            created_at TEXT NOT NULL,
            FOREIGN KEY (job_id) REFERENCES jobs(job_id) ON DELETE CASCADE,
            FOREIGN KEY (batch_id) REFERENCES batches(batch_id) ON DELETE CASCADE,
            FOREIGN KEY (set_id) REFERENCES sets(set_id) ON DELETE CASCADE
        );

        CREATE TABLE IF NOT EXISTS execution_logs (
            log_id INTEGER PRIMARY KEY AUTOINCREMENT,
            job_id TEXT NOT NULL,
            batch_id TEXT,
            level TEXT NOT NULL,
            message TEXT NOT NULL,
            timestamp TEXT NOT NULL,
            FOREIGN KEY (job_id) REFERENCES jobs(job_id) ON DELETE CASCADE
        );

        CREATE INDEX IF NOT EXISTS idx_batches_job_id ON batches(job_id);
        CREATE INDEX IF NOT EXISTS idx_sets_batch_id ON sets(batch_id);
        CREATE INDEX IF NOT EXISTS idx_records_job_id ON records(job_id);
        CREATE INDEX IF NOT EXISTS idx_records_batch_id ON records(batch_id);
        CREATE INDEX IF NOT EXISTS idx_records_status ON records(job_id, status);
        CREATE INDEX IF NOT EXISTS idx_logs_job_id ON execution_logs(job_id);
        """,
    ),
]


class Database:
    """SQLite database manager for DistillKit jobs, batches, sets, records, and logs."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    @contextmanager
    def connection(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute("PRAGMA journal_mode = WAL;")
        try:
            yield conn
            conn.commit()
        except Exception as exc:
            conn.rollback()
            raise DatasetStorageError(f"Database transaction failed: {exc}") from exc
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self.connection() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS schema_migrations (
                    version INTEGER PRIMARY KEY,
                    applied_at TEXT NOT NULL
                );
                """
            )
            applied = {
                row["version"]
                for row in conn.execute("SELECT version FROM schema_migrations").fetchall()
            }
            for version, sql in MIGRATIONS:
                if version not in applied:
                    conn.executescript(sql)
                    conn.execute(
                        "INSERT INTO schema_migrations (version, applied_at) VALUES (?, ?)",
                        (version, _utc_iso()),
                    )

    # ---- Jobs ----

    def create_job(
        self,
        *,
        job_id: str,
        domain: str,
        model: str,
        provider: str,
        total_batches: int,
        sets_per_batch: int,
        questions_per_set: int,
        total_questions: int,
        status: JobStatus,
        output_dir: str,
        config_json: str,
    ) -> None:
        now = _utc_iso()
        with self.connection() as conn:
            conn.execute(
                """
                INSERT INTO jobs (
                    job_id, domain, model, provider, total_batches, sets_per_batch,
                    questions_per_set, total_questions, completed_questions, failed_questions,
                    status, output_dir, config_json, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0, 0, ?, ?, ?, ?, ?)
                """,
                (
                    job_id,
                    domain,
                    model,
                    provider,
                    total_batches,
                    sets_per_batch,
                    questions_per_set,
                    total_questions,
                    status.value,
                    output_dir,
                    config_json,
                    now,
                    now,
                ),
            )

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        with self.connection() as conn:
            row = conn.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
            return dict(row) if row else None

    def list_jobs(self) -> list[dict[str, Any]]:
        with self.connection() as conn:
            rows = conn.execute("SELECT * FROM jobs ORDER BY created_at DESC").fetchall()
            return [dict(r) for r in rows]

    def update_job_status(self, job_id: str, status: JobStatus) -> None:
        with self.connection() as conn:
            conn.execute(
                "UPDATE jobs SET status = ?, updated_at = ? WHERE job_id = ?",
                (status.value, _utc_iso(), job_id),
            )

    def refresh_job_counts(self, job_id: str) -> tuple[int, int]:
        """Recompute completed and failed question counts from records table."""
        with self.connection() as conn:
            row = conn.execute(
                """
                SELECT
                    SUM(CASE WHEN status = ? THEN 1 ELSE 0 END) AS completed,
                    SUM(CASE WHEN status = ? THEN 1 ELSE 0 END) AS failed
                FROM records WHERE job_id = ?
                """,
                (RecordStatus.COMPLETED.value, RecordStatus.FAILED.value, job_id),
            ).fetchone()
            completed = int(row["completed"] or 0)
            failed = int(row["failed"] or 0)
            conn.execute(
                """
                UPDATE jobs SET completed_questions = ?, failed_questions = ?, updated_at = ?
                WHERE job_id = ?
                """,
                (completed, failed, _utc_iso(), job_id),
            )
            return completed, failed

    # ---- Batches ----

    def upsert_batch(
        self,
        *,
        batch_id: str,
        job_id: str,
        batch_number: int,
        status: BatchStatus,
        total_sets: int,
        total_questions: int,
    ) -> None:
        now = _utc_iso()
        with self.connection() as conn:
            conn.execute(
                """
                INSERT INTO batches (
                    batch_id, job_id, batch_number, status, total_sets, total_questions,
                    completed_questions, failed_questions, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, 0, 0, ?)
                ON CONFLICT(batch_id) DO UPDATE SET status = excluded.status
                """,
                (batch_id, job_id, batch_number, status.value, total_sets, total_questions, now),
            )

    def update_batch_status(
        self,
        batch_id: str,
        status: BatchStatus,
        *,
        completed: bool = False,
    ) -> None:
        with self.connection() as conn:
            completed_at = _utc_iso() if completed else None
            if completed_at:
                conn.execute(
                    "UPDATE batches SET status = ?, completed_at = ? WHERE batch_id = ?",
                    (status.value, completed_at, batch_id),
                )
            else:
                conn.execute(
                    "UPDATE batches SET status = ? WHERE batch_id = ?",
                    (status.value, batch_id),
                )

    def refresh_batch_counts(self, batch_id: str) -> tuple[int, int]:
        with self.connection() as conn:
            row = conn.execute(
                """
                SELECT
                    SUM(CASE WHEN status = ? THEN 1 ELSE 0 END) AS completed,
                    SUM(CASE WHEN status = ? THEN 1 ELSE 0 END) AS failed
                FROM records WHERE batch_id = ?
                """,
                (RecordStatus.COMPLETED.value, RecordStatus.FAILED.value, batch_id),
            ).fetchone()
            completed = int(row["completed"] or 0)
            failed = int(row["failed"] or 0)
            conn.execute(
                "UPDATE batches SET completed_questions = ?, failed_questions = ? WHERE batch_id = ?",
                (completed, failed, batch_id),
            )
            return completed, failed

    def get_batches(self, job_id: str) -> list[dict[str, Any]]:
        with self.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM batches WHERE job_id = ? ORDER BY batch_number ASC",
                (job_id,),
            ).fetchall()
            return [dict(r) for r in rows]

    # ---- Sets ----

    def upsert_set(
        self,
        *,
        set_id: str,
        batch_id: str,
        job_id: str,
        set_number: int,
        status: SetStatus,
        question_count: int,
    ) -> None:
        with self.connection() as conn:
            conn.execute(
                """
                INSERT INTO sets (set_id, batch_id, job_id, set_number, status, question_count, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(set_id) DO UPDATE SET status = excluded.status
                """,
                (set_id, batch_id, job_id, set_number, status.value, question_count, _utc_iso()),
            )

    def update_set_status(self, set_id: str, status: SetStatus) -> None:
        with self.connection() as conn:
            conn.execute("UPDATE sets SET status = ? WHERE set_id = ?", (status.value, set_id))

    def get_sets_for_batch(self, batch_id: str) -> list[dict[str, Any]]:
        with self.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM sets WHERE batch_id = ? ORDER BY set_number ASC",
                (batch_id,),
            ).fetchall()
            return [dict(r) for r in rows]

    # ---- Records ----

    def upsert_record(
        self,
        *,
        record: DatasetRecord,
        job_id: str,
        batch_id: str,
        set_id: str,
    ) -> None:
        with self.connection() as conn:
            conn.execute(
                """
                INSERT INTO records (
                    record_id, job_id, batch_id, set_id, batch_number, set_number,
                    question, answer, difficulty, question_type, teacher_model,
                    status, retry_count, error_message, source_reference, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(record_id) DO UPDATE SET
                    answer = excluded.answer,
                    status = excluded.status,
                    retry_count = excluded.retry_count,
                    error_message = excluded.error_message,
                    teacher_model = excluded.teacher_model
                """,
                (
                    record.id,
                    job_id,
                    batch_id,
                    set_id,
                    record.batch,
                    record.set,
                    record.question,
                    record.answer,
                    record.difficulty,
                    record.question_type,
                    record.teacher_model,
                    record.status.value,
                    record.retry_count,
                    record.error_message,
                    record.source_reference,
                    record.created_at.isoformat(),
                ),
            )

    def get_records(
        self,
        job_id: str,
        *,
        batch_id: str | None = None,
        set_id: str | None = None,
        status: RecordStatus | None = None,
    ) -> list[dict[str, Any]]:
        query = "SELECT * FROM records WHERE job_id = ?"
        params: list[Any] = [job_id]
        if batch_id is not None:
            query += " AND batch_id = ?"
            params.append(batch_id)
        if set_id is not None:
            query += " AND set_id = ?"
            params.append(set_id)
        if status is not None:
            query += " AND status = ?"
            params.append(status.value)
        query += " ORDER BY batch_number ASC, set_number ASC, record_id ASC"
        with self.connection() as conn:
            rows = conn.execute(query, params).fetchall()
            return [dict(r) for r in rows]

    def get_all_questions(self, job_id: str) -> list[str]:
        with self.connection() as conn:
            rows = conn.execute(
                "SELECT question FROM records WHERE job_id = ?", (job_id,)
            ).fetchall()
            return [row["question"] for row in rows]

    # ---- Execution Logs ----

    def add_log(
        self,
        job_id: str,
        level: str,
        message: str,
        *,
        batch_id: str | None = None,
        extra_secrets: list[str] | None = None,
    ) -> None:
        safe_msg = redact_secrets(message, extra_secrets)
        with self.connection() as conn:
            conn.execute(
                """
                INSERT INTO execution_logs (job_id, batch_id, level, message, timestamp)
                VALUES (?, ?, ?, ?, ?)
                """,
                (job_id, batch_id, level.upper(), safe_msg, _utc_iso()),
            )

    def get_logs(self, job_id: str, limit: int = 100) -> list[dict[str, Any]]:
        with self.connection() as conn:
            rows = conn.execute(
                """
                SELECT * FROM execution_logs
                WHERE job_id = ?
                ORDER BY log_id DESC
                LIMIT ?
                """,
                (job_id, limit),
            ).fetchall()
            return [dict(r) for r in reversed(rows)]

    # ---- Helpers ----

    def load_job_config(self, job_id: str) -> dict[str, Any]:
        job = self.get_job(job_id)
        if not job:
            raise DatasetStorageError(f"Job {job_id!r} not found in database.")
        return json.loads(job["config_json"])
