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
from distillkit.generators.deduplication import (
    hash_normalized_question,
    normalize_question_text,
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
    (
        2,
        """
        CREATE INDEX IF NOT EXISTS idx_records_job_order
            ON records(job_id, batch_number, set_number, record_id);
        CREATE INDEX IF NOT EXISTS idx_records_batch_order
            ON records(batch_id, set_number, record_id);
        CREATE INDEX IF NOT EXISTS idx_records_set_id ON records(set_id);
        CREATE INDEX IF NOT EXISTS idx_records_batch_status ON records(batch_id, status);
        """,
    ),
    (3, "ALTER TABLE jobs ADD COLUMN duplicate_rejections INTEGER;"),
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
            conn.execute("PRAGMA journal_mode = WAL;")
            conn.execute("PRAGMA synchronous = NORMAL;")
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
                    if version == 2:
                        cols = {
                            row["name"]
                            for row in conn.execute("PRAGMA table_info(records)").fetchall()
                        }
                        if "q_hash" not in cols:
                            conn.execute("ALTER TABLE records ADD COLUMN q_hash BLOB;")
                        conn.execute(
                            "CREATE INDEX IF NOT EXISTS idx_records_job_qhash ON records(job_id, q_hash);"
                        )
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
                    status, output_dir, config_json, created_at, updated_at, duplicate_rejections
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0, 0, ?, ?, ?, ?, ?, 0)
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

    def add_duplicate_rejections(self, job_id: str, count: int) -> None:
        """Accumulate across resumes. Legacy jobs with unknown history stay NULL."""
        with self.connection() as conn:
            conn.execute(
                "UPDATE jobs SET duplicate_rejections = duplicate_rejections + ? WHERE job_id = ?",
                (count, job_id),
            )

    def diff_jobs(self, baseline_job_id: str, candidate_job_id: str) -> dict[str, Any]:
        """Compare two jobs in one read snapshot without loading question text into memory."""
        with self.connection() as conn:
            conn.execute("BEGIN")
            conn.create_function("question_hash", 1, self._compute_q_hash)

            def metrics(job_id: str) -> dict[str, Any]:
                job = conn.execute(
                    "SELECT total_questions, duplicate_rejections FROM jobs WHERE job_id = ?",
                    (job_id,),
                ).fetchone()
                if job is None:
                    raise ValueError(f"Unknown job: {job_id}")
                total, rejected = job
                stored, completed, failed = conn.execute(
                    """SELECT COUNT(*), COUNT(CASE WHEN status = ? THEN 1 END),
                              COUNT(CASE WHEN status = ? THEN 1 END)
                       FROM records WHERE job_id = ?""",
                    (RecordStatus.COMPLETED.value, RecordStatus.FAILED.value, job_id),
                ).fetchone()
                attempts = stored + rejected if rejected is not None else None
                return {
                    "job_id": job_id, "target": total, "stored": stored,
                    "completed": completed, "failed": failed,
                    "completion_rate": completed / total if total else None,
                    "duplicate_rejections": rejected,
                    "duplicate_rejection_rate": rejected / attempts if attempts else None,
                }

            baseline = metrics(baseline_job_id)
            candidate = metrics(candidate_job_id)
            # Use distinct normalized questions, even for legacy records without a cached hash.
            shared, left, right = conn.execute(
                """
                WITH membership AS (
                    SELECT COALESCE(q_hash, question_hash(question)) AS digest,
                           MAX(job_id = ?) AS in_left, MAX(job_id = ?) AS in_right
                    FROM records WHERE job_id IN (?, ?)
                    GROUP BY digest
                )
                SELECT COUNT(*) FILTER (WHERE in_left AND in_right),
                       COUNT(*) FILTER (WHERE in_left AND NOT in_right),
                       COUNT(*) FILTER (WHERE in_right AND NOT in_left)
                FROM membership WHERE digest IS NOT NULL
                """,
                (baseline_job_id, candidate_job_id, baseline_job_id, candidate_job_id),
            ).fetchone()
        union = shared + left + right
        return {
            "baseline": baseline,
            "candidate": candidate,
            "delta": {
                key: candidate[key] - value if value is not None and candidate[key] is not None else None
                for key, value in baseline.items() if key != "job_id"
            },
            "overlap": {
                "shared": shared, "baseline_only": left, "candidate_only": right,
                "jaccard": shared / union if union else None,
            },
        }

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

    def get_batch_by_number(self, job_id: str, batch_number: int) -> dict[str, Any] | None:
        with self.connection() as conn:
            row = conn.execute(
                "SELECT * FROM batches WHERE job_id = ? AND batch_number = ?",
                (job_id, batch_number),
            ).fetchone()
            return dict(row) if row else None

    def increment_counts(
        self,
        *,
        job_id: str,
        batch_id: str,
        completed_delta: int = 0,
        failed_delta: int = 0,
    ) -> None:
        """Update batch and job completed/failed counters in O(1) without scanning records."""
        if completed_delta == 0 and failed_delta == 0:
            return
        now = _utc_iso()
        with self.connection() as conn:
            conn.execute(
                """
                UPDATE batches
                SET completed_questions = MAX(0, completed_questions + ?),
                    failed_questions = MAX(0, failed_questions + ?)
                WHERE batch_id = ?
                """,
                (completed_delta, failed_delta, batch_id),
            )
            conn.execute(
                """
                UPDATE jobs
                SET completed_questions = MAX(0, completed_questions + ?),
                    failed_questions = MAX(0, failed_questions + ?),
                    updated_at = ?
                WHERE job_id = ?
                """,
                (completed_delta, failed_delta, now, job_id),
            )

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

    def get_incomplete_sets_for_batch(self, batch_id: str) -> list[dict[str, Any]]:
        """Return only sets in a batch that have not yet finished (for O(1) lazy resume)."""
        with self.connection() as conn:
            rows = conn.execute(
                """
                SELECT * FROM sets
                WHERE batch_id = ? AND status NOT IN (?, ?)
                ORDER BY set_number ASC
                """,
                (
                    batch_id,
                    SetStatus.COMPLETED.value,
                    SetStatus.COMPLETED_WITH_ERRORS.value,
                ),
            ).fetchall()
            return [dict(r) for r in rows]

    def get_max_set_number(self, batch_id: str) -> int:
        with self.connection() as conn:
            row = conn.execute(
                "SELECT COALESCE(MAX(set_number), 0) AS max_set FROM sets WHERE batch_id = ?",
                (batch_id,),
            ).fetchone()
            return int(row["max_set"] or 0)

    # ---- Records ----

    @staticmethod
    def _compute_q_hash(question: str) -> bytes | None:
        norm = normalize_question_text(question)
        if not norm:
            return None
        return hash_normalized_question(norm)

    def upsert_record(
        self,
        *,
        record: DatasetRecord,
        job_id: str,
        batch_id: str,
        set_id: str,
    ) -> None:
        q_hash = self._compute_q_hash(record.question)
        with self.connection() as conn:
            conn.execute(
                """
                INSERT INTO records (
                    record_id, job_id, batch_id, set_id, batch_number, set_number,
                    question, answer, difficulty, question_type, teacher_model,
                    status, retry_count, error_message, source_reference, created_at, q_hash
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(record_id) DO UPDATE SET
                    answer = excluded.answer,
                    status = excluded.status,
                    retry_count = excluded.retry_count,
                    error_message = excluded.error_message,
                    teacher_model = excluded.teacher_model,
                    q_hash = excluded.q_hash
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
                    q_hash,
                ),
            )

    def upsert_records_batch(
        self,
        *,
        records: list[DatasetRecord],
        job_id: str,
        batch_id: str,
        set_id: str,
    ) -> None:
        """Insert or update multiple records in a single SQLite transaction."""
        if not records:
            return
        rows = [
            (
                r.id,
                job_id,
                batch_id,
                set_id,
                r.batch,
                r.set,
                r.question,
                r.answer,
                r.difficulty,
                r.question_type,
                r.teacher_model,
                r.status.value,
                r.retry_count,
                r.error_message,
                r.source_reference,
                r.created_at.isoformat(),
                self._compute_q_hash(r.question),
            )
            for r in records
        ]
        with self.connection() as conn:
            conn.executemany(
                """
                INSERT INTO records (
                    record_id, job_id, batch_id, set_id, batch_number, set_number,
                    question, answer, difficulty, question_type, teacher_model,
                    status, retry_count, error_message, source_reference, created_at, q_hash
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(record_id) DO UPDATE SET
                    answer = excluded.answer,
                    status = excluded.status,
                    retry_count = excluded.retry_count,
                    error_message = excluded.error_message,
                    teacher_model = excluded.teacher_model,
                    q_hash = excluded.q_hash
                """,
                rows,
            )

    def has_question_hash(self, job_id: str, q_hash: bytes) -> bool:
        """Check in O(log N) via SQLite index whether a normalized question hash already exists."""
        with self.connection() as conn:
            row = conn.execute(
                "SELECT 1 FROM records WHERE job_id = ? AND q_hash = ? LIMIT 1",
                (job_id, q_hash),
            ).fetchone()
            return row is not None

    def backfill_question_hashes(self, job_id: str, chunk_size: int = 2000) -> int:
        """Populate missing q_hash values for legacy rows in bounded streaming chunks."""
        updated = 0
        with self.connection() as conn:
            while True:
                rows = conn.execute(
                    """
                    SELECT record_id, question FROM records
                    WHERE job_id = ? AND q_hash IS NULL AND TRIM(question) != ''
                    LIMIT ?
                    """,
                    (job_id, chunk_size),
                ).fetchall()
                if not rows:
                    break
                updates: list[tuple[bytes, str]] = []
                for row in rows:
                    q_hash = self._compute_q_hash(row["question"])
                    updates.append((q_hash if q_hash is not None else b"", row["record_id"]))
                conn.executemany(
                    "UPDATE records SET q_hash = ? WHERE record_id = ?",
                    updates,
                )
                updated += len(updates)
        return updated

    def iter_records(
        self,
        job_id: str,
        *,
        batch_id: str | None = None,
        set_id: str | None = None,
        status: RecordStatus | None = None,
        chunk_size: int = 2000,
    ) -> Iterator[dict[str, Any]]:
        """Stream records from SQLite using cursor fetchmany() in O(1) memory."""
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
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        try:
            cursor = conn.execute(query, params)
            while True:
                rows = cursor.fetchmany(chunk_size)
                if not rows:
                    break
                for row in rows:
                    yield dict(row)
        finally:
            conn.close()

    def get_records(
        self,
        job_id: str,
        *,
        batch_id: str | None = None,
        set_id: str | None = None,
        status: RecordStatus | None = None,
    ) -> list[dict[str, Any]]:
        return list(
            self.iter_records(job_id, batch_id=batch_id, set_id=set_id, status=status)
        )

    def count_records(
        self,
        job_id: str,
        *,
        batch_id: str | None = None,
        status: RecordStatus | None = None,
    ) -> int:
        query = "SELECT COUNT(*) AS cnt FROM records WHERE job_id = ?"
        params: list[Any] = [job_id]
        if batch_id is not None:
            query += " AND batch_id = ?"
            params.append(batch_id)
        if status is not None:
            query += " AND status = ?"
            params.append(status.value)
        with self.connection() as conn:
            row = conn.execute(query, params).fetchone()
            return int(row["cnt"] or 0)

    def get_recent_questions(self, job_id: str, limit: int = 500) -> list[str]:
        """Fetch only the most recent `limit` questions for bounded similarity context."""
        if limit <= 0:
            return []
        with self.connection() as conn:
            rows = conn.execute(
                """
                SELECT question FROM records
                WHERE job_id = ?
                ORDER BY batch_number DESC, set_number DESC, record_id DESC
                LIMIT ?
                """,
                (job_id, limit),
            ).fetchall()
            return [row["question"] for row in reversed(rows)]

    def get_all_questions(self, job_id: str) -> list[str]:
        with self.connection() as conn:
            rows = conn.execute(
                "SELECT question FROM records WHERE job_id = ?", (job_id,)
            ).fetchall()
            return [row["question"] for row in rows]

    def get_record_statistics(self, job_id: str) -> dict[str, Any]:
        """Compute record count, retry, and length averages purely via SQL aggregation."""
        with self.connection() as conn:
            row = conn.execute(
                """
                SELECT
                    COUNT(*) AS total_records,
                    SUM(CASE WHEN status = ? THEN 1 ELSE 0 END) AS completed_records,
                    SUM(CASE WHEN status = ? THEN 1 ELSE 0 END) AS failed_records,
                    COALESCE(SUM(retry_count), 0) AS total_retries,
                    COALESCE(AVG(LENGTH(question)), 0.0) AS avg_question_length,
                    COALESCE(AVG(CASE WHEN status = ? THEN LENGTH(answer) END), 0.0) AS avg_answer_length
                FROM records
                WHERE job_id = ?
                """,
                (
                    RecordStatus.COMPLETED.value,
                    RecordStatus.FAILED.value,
                    RecordStatus.COMPLETED.value,
                    job_id,
                ),
            ).fetchone()
            return {
                "total_records": int(row["total_records"] or 0),
                "completed_records": int(row["completed_records"] or 0),
                "failed_records": int(row["failed_records"] or 0),
                "total_retries": int(row["total_retries"] or 0),
                "avg_question_length": round(float(row["avg_question_length"] or 0.0), 2),
                "avg_answer_length": round(float(row["avg_answer_length"] or 0.0), 2),
            }

    def get_validation_aggregates(
        self,
        job_id: str,
        *,
        issue_limit: int = 1000,
    ) -> dict[str, Any]:
        """Compute dataset validation totals and bounded issues via SQL without loading records."""
        self.backfill_question_hashes(job_id)
        with self.connection() as conn:
            agg = conn.execute(
                """
                WITH ranked AS (
                    SELECT
                        record_id,
                        status,
                        answer,
                        q_hash,
                        CASE
                            WHEN q_hash IS NOT NULL AND LENGTH(q_hash) > 0
                            THEN ROW_NUMBER() OVER (
                                PARTITION BY q_hash
                                ORDER BY batch_number ASC, set_number ASC, record_id ASC
                            )
                            ELSE 1
                        END AS q_occ
                    FROM records
                    WHERE job_id = ?
                )
                SELECT
                    COUNT(*) AS total_records,
                    COUNT(*) - COUNT(DISTINCT record_id) AS duplicate_ids,
                    COALESCE(SUM(CASE WHEN q_occ > 1 THEN 1 ELSE 0 END), 0) AS duplicate_questions,
                    COALESCE(SUM(
                        CASE
                            WHEN q_occ > 1
                                 OR q_hash IS NULL
                                 OR LENGTH(q_hash) = 0
                                 OR (status = ? AND TRIM(answer) = '')
                                 OR status = ?
                            THEN 1
                            ELSE 0
                        END
                    ), 0) AS invalid_records
                FROM ranked
                """,
                (job_id, RecordStatus.COMPLETED.value, RecordStatus.FAILED.value),
            ).fetchone()

            issue_rows = conn.execute(
                """
                WITH ranked AS (
                    SELECT
                        record_id,
                        status,
                        answer,
                        difficulty,
                        error_message,
                        q_hash,
                        CASE
                            WHEN q_hash IS NOT NULL AND LENGTH(q_hash) > 0
                            THEN ROW_NUMBER() OVER (
                                PARTITION BY q_hash
                                ORDER BY batch_number ASC, set_number ASC, record_id ASC
                            )
                            ELSE 1
                        END AS q_occ
                    FROM records
                    WHERE job_id = ?
                )
                SELECT record_id, status, answer, difficulty, error_message, q_hash, q_occ
                FROM ranked
                WHERE q_occ > 1
                   OR q_hash IS NULL
                   OR LENGTH(q_hash) = 0
                   OR (status = ? AND TRIM(answer) = '')
                   OR status = ?
                   OR LOWER(difficulty) NOT IN ('beginner', 'intermediate', 'advanced', 'expert')
                LIMIT ?
                """,
                (
                    job_id,
                    RecordStatus.COMPLETED.value,
                    RecordStatus.FAILED.value,
                    issue_limit,
                ),
            ).fetchall()

            return {
                "total_records": int(agg["total_records"] or 0),
                "duplicate_ids": int(agg["duplicate_ids"] or 0),
                "duplicate_questions": int(agg["duplicate_questions"] or 0),
                "invalid_records": int(agg["invalid_records"] or 0),
                "issue_rows": [dict(r) for r in issue_rows],
            }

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
