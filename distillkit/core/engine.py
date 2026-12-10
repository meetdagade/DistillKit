"""Batch execution engine with checkpointing, concurrency, cancellation, and resume."""

from __future__ import annotations

import asyncio
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

from distillkit.core.config import AppSettings, GenerationConfig
from distillkit.core.exceptions import BatchExecutionError, ConfigurationError
from distillkit.core.models import (
    BatchStatus,
    DatasetRecord,
    DatasetStatistics,
    GeneratedQuestion,
    JobMetadata,
    JobStatus,
    RecordStatus,
    SetStatus,
)
from distillkit.generators import (
    AnswerGenerator,
    QuestionDeduplicator,
    QuestionGenerator,
)
from distillkit.providers import BaseModelProvider, ModelRegistry
from distillkit.storage.database import Database
from distillkit.storage.exporter import DatasetStorage
from distillkit.validators import DatasetValidator, ValidationReport


def _row_to_record(row: dict[str, Any]) -> DatasetRecord:
    return DatasetRecord(
        id=row["record_id"],
        domain=row.get("domain", ""),
        batch=row["batch_number"],
        set=row["set_number"],
        question=row["question"],
        answer=row["answer"],
        difficulty=row["difficulty"],
        question_type=row["question_type"],
        teacher_model=row["teacher_model"],
        status=RecordStatus(row["status"]),
        retry_count=row["retry_count"],
        error_message=row["error_message"],
        source_reference=row["source_reference"],
        created_at=datetime.fromisoformat(row["created_at"]),
    )


class BatchExecutionEngine:
    """Orchestrates synthetic dataset generation across batches and sets with SQLite recovery."""

    def __init__(
        self,
        settings: AppSettings | None = None,
        *,
        db: Database | None = None,
        registry: ModelRegistry | None = None,
    ) -> None:
        self.settings = settings or AppSettings()
        self.settings.ensure_directories()
        self.db = db or Database(self.settings.resolved_db_path())
        self.registry = registry or ModelRegistry(self.settings)
        self._control_flags: dict[str, str] = {}  # job_id -> "PAUSE" | "STOP"

    def request_pause(self, job_id: str) -> None:
        self._control_flags[job_id] = "PAUSE"
        self.db.add_log(job_id, "INFO", "Pause requested by user.")

    def request_stop(self, job_id: str) -> None:
        self._control_flags[job_id] = "STOP"
        self.db.update_job_status(job_id, JobStatus.STOPPING)
        self.db.add_log(job_id, "INFO", "Safe stop requested by user.")

    def create_job(self, config: GenerationConfig, *, job_id: str | None = None) -> JobMetadata:
        """Persist a new configured job and initialize its batches, sets, and output directory."""
        jid = job_id or uuid.uuid4().hex[:12]
        storage = DatasetStorage(Path(config.output_directory))
        job_dir = storage.get_job_dir(config.domain_slug(), jid)

        metadata = JobMetadata(
            job_id=jid,
            domain=config.domain,
            model=config.model,
            provider=config.provider,
            total_batches=config.number_of_batches,
            sets_per_batch=config.sets_per_batch,
            questions_per_set=config.questions_per_set,
            total_sets=config.total_sets,
            total_questions=config.total_questions,
            status=JobStatus.CONFIGURED,
            output_dir=str(job_dir),
        )

        self.db.create_job(
            job_id=jid,
            domain=config.domain,
            model=config.model,
            provider=config.provider,
            total_batches=config.number_of_batches,
            sets_per_batch=config.sets_per_batch,
            questions_per_set=config.questions_per_set,
            total_questions=config.total_questions,
            status=JobStatus.CONFIGURED,
            output_dir=str(job_dir),
            config_json=config.model_dump_json(),
        )

        for b_num in range(1, config.number_of_batches + 1):
            batch_id = f"{jid}_batch_{b_num:03d}"
            self.db.upsert_batch(
                batch_id=batch_id,
                job_id=jid,
                batch_number=b_num,
                status=BatchStatus.PENDING,
                total_sets=config.sets_per_batch,
                total_questions=config.sets_per_batch * config.questions_per_set,
            )
            for s_num in range(1, config.sets_per_batch + 1):
                set_id = f"{batch_id}_set_{s_num:03d}"
                self.db.upsert_set(
                    set_id=set_id,
                    batch_id=batch_id,
                    job_id=jid,
                    set_number=s_num,
                    status=SetStatus.PENDING,
                    question_count=config.questions_per_set,
                )

        storage.init_job_dir(config, metadata)
        self.db.add_log(
            jid,
            "INFO",
            f"Job configured: domain={config.domain}, batches={config.number_of_batches}, "
            f"sets_per_batch={config.sets_per_batch}, questions_per_set={config.questions_per_set}, "
            f"total_questions={config.total_questions}, model={config.model}, provider={config.provider}.",
        )
        return metadata

    def _load_job_and_config(self, job_id: str) -> tuple[dict[str, Any], GenerationConfig]:
        job_row = self.db.get_job(job_id)
        if not job_row:
            raise ConfigurationError(f"Job {job_id!r} not found.")
        config = GenerationConfig.model_validate_json(job_row["config_json"])
        return job_row, config

    def _build_metadata(self, job_id: str) -> JobMetadata:
        row = self.db.get_job(job_id)
        if not row:
            raise ConfigurationError(f"Job {job_id!r} not found.")
        return JobMetadata(
            job_id=row["job_id"],
            domain=row["domain"],
            model=row["model"],
            provider=row["provider"],
            total_batches=row["total_batches"],
            sets_per_batch=row["sets_per_batch"],
            questions_per_set=row["questions_per_set"],
            total_sets=row["total_batches"] * row["sets_per_batch"],
            total_questions=row["total_questions"],
            completed_questions=row["completed_questions"],
            failed_questions=row["failed_questions"],
            status=JobStatus(row["status"]),
            output_dir=row["output_dir"],
            created_at=datetime.fromisoformat(row["created_at"]),
            updated_at=datetime.fromisoformat(row["updated_at"]),
        )

    async def run_job(
        self,
        job_id: str,
        *,
        provider: BaseModelProvider | None = None,
    ) -> JobMetadata:
        """Execute or resume a configured dataset generation job."""
        job_row, config = self._load_job_and_config(job_id)
        storage = DatasetStorage(Path(config.output_directory))
        job_dir = Path(job_row["output_dir"])
        self._control_flags.pop(job_id, None)

        active_provider = provider or self.registry.get_provider(
            config.provider,
            config.provider_config,
            allow_private_network=config.execution.allow_private_network_endpoints,
        )

        self.db.update_job_status(job_id, JobStatus.RUNNING)
        self.db.add_log(job_id, "INFO", "Starting/resuming batch execution.")
        storage.write_progress(job_dir, self._build_metadata(job_id))

        existing_questions = self.db.get_all_questions(job_id)
        deduplicator = QuestionDeduplicator(
            similarity_threshold=config.execution.similarity_threshold,
            enable_similarity=config.execution.enable_similarity_dedup,
            existing_questions=existing_questions,
        )
        q_gen = QuestionGenerator(active_provider, config, deduplicator=deduplicator)
        a_gen = AnswerGenerator(active_provider, config)
        semaphore = asyncio.Semaphore(config.execution.max_concurrent_requests)

        try:
            batches = self.db.get_batches(job_id)
            for batch_row in batches:
                if self._check_interrupted(job_id, storage, job_dir):
                    return self._build_metadata(job_id)

                batch_id = batch_row["batch_id"]
                batch_num = batch_row["batch_number"]
                if batch_row["status"] in (
                    BatchStatus.COMPLETED.value,
                    BatchStatus.COMPLETED_WITH_ERRORS.value,
                ):
                    continue

                self.db.add_log(job_id, "INFO", f"Starting batch {batch_num}.", batch_id=batch_id)
                sets = self.db.get_sets_for_batch(batch_id)

                for set_row in sets:
                    if self._check_interrupted(job_id, storage, job_dir):
                        return self._build_metadata(job_id)

                    set_id = set_row["set_id"]
                    set_num = set_row["set_number"]
                    if set_row["status"] in (
                        SetStatus.COMPLETED.value,
                        SetStatus.COMPLETED_WITH_ERRORS.value,
                    ):
                        continue

                    await self._execute_set_with_fallback(
                        job_id=job_id,
                        batch_id=batch_id,
                        set_id=set_id,
                        batch_num=batch_num,
                        set_num=set_num,
                        config=config,
                        q_gen=q_gen,
                        a_gen=a_gen,
                        semaphore=semaphore,
                    )
                    self.db.refresh_batch_counts(batch_id)
                    self.db.refresh_job_counts(job_id)
                    storage.write_progress(job_dir, self._build_metadata(job_id))

                # Save batch files atomically after all sets in the batch finish
                self.db.update_batch_status(batch_id, BatchStatus.SAVING)
                batch_rows = self.db.get_records(job_id, batch_id=batch_id)
                batch_records = [
                    _row_to_record({**r, "domain": config.domain_slug()}) for r in batch_rows
                ]
                storage.write_batch_artifacts(
                    job_dir=job_dir,
                    domain_slug=config.domain_slug(),
                    batch_number=batch_num,
                    records=batch_records,
                    output_formats=config.output_formats,
                )

                _, batch_failed = self.db.refresh_batch_counts(batch_id)
                final_batch_status = (
                    BatchStatus.COMPLETED_WITH_ERRORS
                    if batch_failed > 0
                    else BatchStatus.COMPLETED
                )
                self.db.update_batch_status(batch_id, final_batch_status, completed=True)
                self.db.add_log(
                    job_id,
                    "INFO",
                    f"Completed batch {batch_num} with status {final_batch_status.value}.",
                    batch_id=batch_id,
                )

            _, total_failed = self.db.refresh_job_counts(job_id)
            final_status = (
                JobStatus.COMPLETED_WITH_ERRORS if total_failed > 0 else JobStatus.COMPLETED
            )
            self.db.update_job_status(job_id, final_status)
            self.export_job(
                job_id,
                extra_stats={
                    "duplicate_questions_rejected": deduplicator.rejected_count,
                    "retry_count": q_gen.retry_count + a_gen.retry_count,
                    "total_inference_duration_seconds": round(
                        q_gen.total_duration_seconds + a_gen.total_duration_seconds, 3
                    ),
                },
            )
            self.db.add_log(job_id, "INFO", f"Job finished with status {final_status.value}.")
            return self._build_metadata(job_id)

        except Exception as exc:
            self.db.update_job_status(job_id, JobStatus.FAILED)
            self.db.add_log(job_id, "ERROR", f"Job failed: {exc}")
            storage.write_progress(job_dir, self._build_metadata(job_id))
            raise BatchExecutionError(f"Job {job_id} failed: {exc}") from exc

    def _check_interrupted(
        self, job_id: str, storage: DatasetStorage, job_dir: Path
    ) -> bool:
        flag = self._control_flags.get(job_id)
        if flag == "PAUSE":
            self.db.update_job_status(job_id, JobStatus.PAUSED)
            storage.write_progress(job_dir, self._build_metadata(job_id))
            return True
        if flag == "STOP":
            self.db.update_job_status(job_id, JobStatus.STOPPED)
            storage.write_progress(job_dir, self._build_metadata(job_id))
            return True
        return False

    async def _execute_set_with_fallback(
        self,
        *,
        job_id: str,
        batch_id: str,
        set_id: str,
        batch_num: int,
        set_num: int,
        config: GenerationConfig,
        q_gen: QuestionGenerator,
        a_gen: AnswerGenerator,
        semaphore: asyncio.Semaphore,
    ) -> None:
        """Execute a set, shifting to configured fallback_models if the active model fails."""
        candidates = [config.model] + [
            m for m in config.fallback_models if m and m != config.model
        ]
        last_exc: Exception | None = None
        for idx, candidate_model in enumerate(candidates):
            config.model = candidate_model
            q_gen.config.model = candidate_model
            a_gen.config.model = candidate_model
            try:
                await self._execute_set(
                    job_id=job_id,
                    batch_id=batch_id,
                    set_id=set_id,
                    batch_num=batch_num,
                    set_num=set_num,
                    config=config,
                    q_gen=q_gen,
                    a_gen=a_gen,
                    semaphore=semaphore,
                )
                return
            except Exception as exc:
                last_exc = exc
                if idx + 1 < len(candidates):
                    next_model = candidates[idx + 1]
                    self.db.add_log(
                        job_id,
                        "WARNING",
                        f"Batch {batch_num}, set {set_num} failed with model "
                        f"'{candidate_model}': {exc}. Falling back to '{next_model}'.",
                    )
                    continue
                raise
        if last_exc is not None:
            raise last_exc

    async def _execute_set(
        self,
        *,
        job_id: str,
        batch_id: str,
        set_id: str,
        batch_num: int,
        set_num: int,
        config: GenerationConfig,
        q_gen: QuestionGenerator,
        a_gen: AnswerGenerator,
        semaphore: asyncio.Semaphore,
    ) -> None:
        existing_rows = self.db.get_records(job_id, set_id=set_id)

        if not existing_rows:
            self.db.update_batch_status(batch_id, BatchStatus.GENERATING_QUESTIONS)
            self.db.update_set_status(set_id, SetStatus.GENERATING_QUESTIONS)
            questions = await q_gen.generate_set(batch_number=batch_num, set_number=set_num)

            self.db.update_batch_status(batch_id, BatchStatus.VALIDATING_QUESTIONS)
            for q in questions:
                pending = DatasetRecord(
                    id=q.question_id,
                    domain=config.domain_slug(),
                    batch=batch_num,
                    set=set_num,
                    question=q.question,
                    answer="",
                    difficulty=q.difficulty,
                    question_type=q.type,
                    teacher_model=config.effective_teacher_model,
                    status=RecordStatus.PENDING,
                    source_reference=q.source_reference,
                )
                self.db.upsert_record(
                    record=pending, job_id=job_id, batch_id=batch_id, set_id=set_id
                )
            existing_rows = self.db.get_records(job_id, set_id=set_id)

        # Answer only PENDING records (preserves completed records on resume)
        pending_questions = [
            GeneratedQuestion(
                question_id=r["record_id"],
                question=r["question"],
                type=r["question_type"],
                difficulty=r["difficulty"],
                source_reference=r["source_reference"],
            )
            for r in existing_rows
            if r["status"] == RecordStatus.PENDING.value
        ]

        if pending_questions:
            self.db.update_batch_status(batch_id, BatchStatus.GENERATING_ANSWERS)
            self.db.update_set_status(set_id, SetStatus.GENERATING_ANSWERS)

            async def _answer_one(q: GeneratedQuestion) -> None:
                async with semaphore:
                    rec = await a_gen.generate_answer(
                        q, batch_number=batch_num, set_number=set_num
                    )
                    self.db.upsert_record(
                        record=rec, job_id=job_id, batch_id=batch_id, set_id=set_id
                    )

            await asyncio.gather(*(_answer_one(q) for q in pending_questions))
            self.db.update_batch_status(batch_id, BatchStatus.VALIDATING_ANSWERS)

        final_rows = self.db.get_records(job_id, set_id=set_id)
        has_failures = any(r["status"] != RecordStatus.COMPLETED.value for r in final_rows)
        self.db.update_set_status(
            set_id,
            SetStatus.COMPLETED_WITH_ERRORS if has_failures else SetStatus.COMPLETED,
        )

    async def resume_job(
        self,
        job_id: str,
        *,
        provider: BaseModelProvider | None = None,
    ) -> JobMetadata:
        """Resume an interrupted, paused, or stopped job."""
        return await self.run_job(job_id, provider=provider)

    async def retry_failed_records(
        self,
        job_id: str,
        *,
        provider: BaseModelProvider | None = None,
    ) -> dict[str, int]:
        """Retry all FAILED records in a job without regenerating completed ones."""
        job_row, config = self._load_job_and_config(job_id)
        failed_rows = self.db.get_records(job_id, status=RecordStatus.FAILED)
        if not failed_rows:
            return {"retried": 0, "recovered": 0, "still_failed": 0}

        active_provider = provider or self.registry.get_provider(
            config.provider,
            config.provider_config,
            allow_private_network=config.execution.allow_private_network_endpoints,
        )
        a_gen = AnswerGenerator(active_provider, config)
        semaphore = asyncio.Semaphore(config.execution.max_concurrent_requests)
        affected_batches: set[tuple[str, int]] = set()

        async def _retry_one(row: dict[str, Any]) -> None:
            async with semaphore:
                q = GeneratedQuestion(
                    question_id=row["record_id"],
                    question=row["question"],
                    type=row["question_type"],
                    difficulty=row["difficulty"],
                    source_reference=row["source_reference"],
                )
                rec = await a_gen.generate_answer(
                    q, batch_number=row["batch_number"], set_number=row["set_number"]
                )
                self.db.upsert_record(
                    record=rec,
                    job_id=job_id,
                    batch_id=row["batch_id"],
                    set_id=row["set_id"],
                )
                affected_batches.add((row["batch_id"], row["batch_number"]))

        await asyncio.gather(*(_retry_one(r) for r in failed_rows))

        storage = DatasetStorage(Path(config.output_directory))
        job_dir = Path(job_row["output_dir"])
        for batch_id, batch_num in affected_batches:
            b_rows = self.db.get_records(job_id, batch_id=batch_id)
            b_recs = [_row_to_record({**r, "domain": config.domain_slug()}) for r in b_rows]
            storage.write_batch_artifacts(
                job_dir=job_dir,
                domain_slug=config.domain_slug(),
                batch_number=batch_num,
                records=b_recs,
                output_formats=config.output_formats,
            )
            _, b_failed = self.db.refresh_batch_counts(batch_id)
            self.db.update_batch_status(
                batch_id,
                BatchStatus.COMPLETED_WITH_ERRORS if b_failed > 0 else BatchStatus.COMPLETED,
                completed=True,
            )

        _, total_failed = self.db.refresh_job_counts(job_id)
        self.db.update_job_status(
            job_id,
            JobStatus.COMPLETED_WITH_ERRORS if total_failed > 0 else JobStatus.COMPLETED,
        )
        self.export_job(job_id)
        recovered = len(failed_rows) - total_failed
        return {
            "retried": len(failed_rows),
            "recovered": max(0, recovered),
            "still_failed": total_failed,
        }

    def validate_job_dataset(self, job_id: str) -> ValidationReport:
        """Run deterministic rule-based validation on all records of a job."""
        _, config = self._load_job_and_config(job_id)
        rows = self.db.get_records(job_id)
        records = [_row_to_record({**r, "domain": config.domain_slug()}) for r in rows]
        return DatasetValidator().validate_records(records)

    def get_statistics(
        self,
        job_id: str,
        *,
        extra_stats: dict[str, Any] | None = None,
    ) -> DatasetStatistics:
        """Compute dataset statistics directly from persisted SQLite records."""
        _, config = self._load_job_and_config(job_id)
        rows = self.db.get_records(job_id)
        records = [_row_to_record({**r, "domain": config.domain_slug()}) for r in rows]
        completed = [r for r in records if r.status == RecordStatus.COMPLETED]
        failed = [r for r in records if r.status == RecordStatus.FAILED]

        avg_q = (
            round(sum(len(r.question) for r in records) / len(records), 2)
            if records
            else 0.0
        )
        avg_a = (
            round(sum(len(r.answer) for r in completed) / len(completed), 2)
            if completed
            else 0.0
        )
        val_report = DatasetValidator().validate_records(records)
        extra = extra_stats or {}

        return DatasetStatistics(
            job_id=job_id,
            domain=config.domain,
            total_questions_generated=len(records),
            total_answers_generated=len(completed),
            completed_records=len(completed),
            failed_records=len(failed),
            duplicate_questions_rejected=int(extra.get("duplicate_questions_rejected", 0)),
            retry_count=int(extra.get("retry_count", sum(r.retry_count for r in records))),
            average_question_length=avg_q,
            average_answer_length=avg_a,
            total_inference_duration_seconds=float(
                extra.get("total_inference_duration_seconds", 0.0)
            ),
            validation_summary={
                "valid_records": val_report.valid_records,
                "invalid_records": val_report.invalid_records,
                "duplicate_ids": val_report.duplicate_ids,
                "duplicate_questions": val_report.duplicate_questions,
                "factually_verified": val_report.factually_verified,
            },
        )

    def export_job(
        self,
        job_id: str,
        *,
        extra_stats: dict[str, Any] | None = None,
    ) -> Path:
        """Export consolidated JSON, JSONL, instruction_format.jsonl, and statistics.json."""
        job_row, config = self._load_job_and_config(job_id)
        rows = self.db.get_records(job_id)
        records = [_row_to_record({**r, "domain": config.domain_slug()}) for r in rows]
        stats = self.get_statistics(job_id, extra_stats=extra_stats)

        storage = DatasetStorage(Path(config.output_directory))
        job_dir = Path(job_row["output_dir"])
        storage.write_progress(job_dir, self._build_metadata(job_id))
        return storage.export_final_dataset(
            job_dir=job_dir,
            domain_slug=config.domain_slug(),
            records=records,
            statistics=stats,
            output_formats=config.output_formats,
        )
