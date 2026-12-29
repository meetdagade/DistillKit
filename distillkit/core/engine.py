"""Batch execution engine with checkpointing, concurrency, cancellation, and resume."""

from __future__ import annotations

import asyncio
import uuid
from datetime import datetime
from functools import partial
from pathlib import Path
from typing import Any

from distillkit.core.config import AppSettings, GenerationConfig
from distillkit.core.exceptions import (
    BatchExecutionError,
    ConfigurationError,
    QuestionValidationError,
)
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
from distillkit.core.source_grounding import (
    StreamingSourceCorpus,
    iter_source_chunks,
    resolve_source_reference,
)
from distillkit.generators import (
    AnswerGenerator,
    QuestionDeduplicator,
    QuestionGenerator,
)
from distillkit.providers import BaseModelProvider, ModelRegistry
from distillkit.storage.database import Database
from distillkit.storage.exporter import DatasetStorage
from distillkit.validators import DatasetValidator, ValidationIssue, ValidationReport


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
        """Persist a new configured job lazily (without pre-inserting millions of empty rows)."""
        if config.has_source_grounding:
            first_chunk = next(
                iter_source_chunks(
                    source_file=config.source_file,
                    source_files=config.source_files,
                    source_dir=config.source_dir,
                ),
                None,
            )
            if first_chunk is None:
                raise ConfigurationError("Configured source corpus contains no records.")
        jid = job_id or config.batch_label or uuid.uuid4().hex[:12]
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

        # Reconcile counts/hashes on resume before incremental tracking
        if job_row["status"] != JobStatus.CONFIGURED.value or self.db.count_records(job_id) > 0:
            self.db.backfill_question_hashes(job_id)
            self.db.refresh_job_counts(job_id)

        self.db.update_job_status(job_id, JobStatus.RUNNING)
        self.db.add_log(job_id, "INFO", "Starting/resuming batch execution.")
        storage.write_progress(job_dir, self._build_metadata(job_id))

        recent_questions = self.db.get_recent_questions(
            job_id, limit=config.execution.similarity_window_size
        )
        deduplicator = QuestionDeduplicator(
            similarity_threshold=config.execution.similarity_threshold,
            enable_similarity=config.execution.enable_similarity_dedup,
            similarity_window_size=config.execution.similarity_window_size,
            existing_questions=recent_questions,
            db=self.db,
            job_id=job_id,
        )
        record_usage = partial(self.db.record_token_usage, job_id)
        q_gen = QuestionGenerator(
            active_provider, config, deduplicator=deduplicator, record_usage=record_usage
        )
        a_gen = AnswerGenerator(active_provider, config, record_usage=record_usage)
        semaphore = asyncio.Semaphore(config.execution.max_concurrent_requests)
        source_corpus = (
            StreamingSourceCorpus(
                source_file=config.source_file,
                source_files=config.source_files,
                source_dir=config.source_dir,
            )
            if config.has_source_grounding
            else None
        )

        try:
            existing_batches = {b["batch_number"]: b for b in self.db.get_batches(job_id)}
            any_failed_sets = False
            for b_idx in range(1, config.number_of_batches + 1):
                if self._check_interrupted(job_id, storage, job_dir):
                    return self._build_metadata(job_id)

                effective_batch_num = b_idx + config.batch_number_offset
                batch_row = existing_batches.get(effective_batch_num)
                batch_id = (
                    batch_row["batch_id"]
                    if batch_row is not None
                    else f"{job_id}_batch_{effective_batch_num:03d}"
                )
                if batch_row is not None and batch_row["status"] in (
                    BatchStatus.COMPLETED.value,
                    BatchStatus.COMPLETED_WITH_ERRORS.value,
                ):
                    continue

                if batch_row is None:
                    self.db.upsert_batch(
                        batch_id=batch_id,
                        job_id=job_id,
                        batch_number=effective_batch_num,
                        status=BatchStatus.PENDING,
                        total_sets=config.sets_per_batch,
                        total_questions=config.sets_per_batch * config.questions_per_set,
                    )
                else:
                    self.db.refresh_batch_counts(batch_id)

                self.db.add_log(
                    job_id,
                    "INFO",
                    f"Starting batch {effective_batch_num}.",
                    batch_id=batch_id,
                )

                incomplete_sets = self.db.get_incomplete_sets_for_batch(batch_id)
                max_existing_set = self.db.get_max_set_number(batch_id)
                pending_set_nums: list[int] = [s["set_number"] for s in incomplete_sets]

                async def _run_one_set(
                    set_num: int,
                    is_new: bool,
                    *,
                    cur_batch_id: str = batch_id,
                    cur_batch_idx: int = b_idx,
                    cur_effective_batch: int = effective_batch_num,
                ) -> bool:
                    if self._check_interrupted(job_id, storage, job_dir):
                        return False
                    set_id = f"{cur_batch_id}_set_{set_num:03d}"
                    if is_new:
                        self.db.upsert_set(
                            set_id=set_id,
                            batch_id=cur_batch_id,
                            job_id=job_id,
                            set_number=set_num,
                            status=SetStatus.PENDING,
                            question_count=config.questions_per_set,
                        )
                    deltas = await self._execute_set(
                        job_id=job_id,
                        batch_id=cur_batch_id,
                        set_id=set_id,
                        batch_idx=cur_batch_idx,
                        batch_num=cur_effective_batch,
                        set_num=set_num,
                        config=config,
                        q_gen=q_gen,
                        a_gen=a_gen,
                        semaphore=semaphore,
                        source_corpus=source_corpus,
                    )
                    if deltas is None:
                        self.db.refresh_batch_counts(cur_batch_id)
                        self.db.refresh_job_counts(job_id)
                    else:
                        delta_c, delta_f = deltas
                        self.db.increment_counts(
                            job_id=job_id,
                            batch_id=cur_batch_id,
                            completed_delta=delta_c,
                            failed_delta=delta_f,
                        )
                    storage.write_progress(job_dir, self._build_metadata(job_id))
                    return True

                set_queue: list[tuple[int, bool]] = [(sn, False) for sn in pending_set_nums] + [
                    (sn, True) for sn in range(max_existing_set + 1, config.sets_per_batch + 1)
                ]
                set_concurrency = max(1, config.execution.max_concurrent_requests)
                if set_concurrency == 1:
                    for set_num, is_new in set_queue:
                        if not await _run_one_set(set_num, is_new=is_new):
                            return self._build_metadata(job_id)
                else:
                    set_sem = asyncio.Semaphore(set_concurrency)

                    async def _run_bounded(
                        sn: int,
                        is_new_flag: bool,
                        sem: asyncio.Semaphore = set_sem,
                        runner: Any = _run_one_set,
                    ) -> bool:
                        async with sem:
                            return await runner(sn, is_new=is_new_flag)

                    results = await asyncio.gather(
                        *(_run_bounded(sn, is_new_flag) for sn, is_new_flag in set_queue)
                    )
                    if not all(results):
                        return self._build_metadata(job_id)

                # Stream batch artifacts to disk in O(1) RAM after all sets in the batch finish
                self.db.update_batch_status(batch_id, BatchStatus.SAVING)
                domain_slug = config.domain_slug()
                batch_records_iter = (
                    _row_to_record({**r, "domain": domain_slug})
                    for r in self.db.iter_records(job_id, batch_id=batch_id)
                )
                storage.write_batch_artifacts_stream(
                    job_dir=job_dir,
                    domain_slug=domain_slug,
                    batch_number=effective_batch_num,
                    records_iter=batch_records_iter,
                    output_formats=config.output_formats,
                    shard_size=config.jsonl_shard_size,
                    total_hint=config.sets_per_batch * config.questions_per_set,
                )

                batch_sets = self.db.get_sets_for_batch(batch_id)
                has_failed_sets = any(
                    s["status"] == SetStatus.FAILED.value for s in batch_sets
                )
                any_failed_sets = any_failed_sets or has_failed_sets
                _, batch_failed = self.db.refresh_batch_counts(batch_id)
                final_batch_status = (
                    BatchStatus.COMPLETED_WITH_ERRORS
                    if batch_failed > 0 or has_failed_sets
                    else BatchStatus.COMPLETED
                )
                self.db.update_batch_status(batch_id, final_batch_status, completed=True)
                self.db.add_log(
                    job_id,
                    "INFO",
                    f"Completed batch {effective_batch_num} with status {final_batch_status.value}.",
                    batch_id=batch_id,
                )

            _, total_failed = self.db.refresh_job_counts(job_id)
            final_status = (
                JobStatus.COMPLETED_WITH_ERRORS
                if total_failed > 0 or any_failed_sets
                else JobStatus.COMPLETED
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

    async def _execute_set(
        self,
        *,
        job_id: str,
        batch_id: str,
        set_id: str,
        batch_idx: int = 1,
        batch_num: int,
        set_num: int,
        config: GenerationConfig,
        q_gen: QuestionGenerator,
        a_gen: AnswerGenerator,
        semaphore: asyncio.Semaphore,
        source_corpus: StreamingSourceCorpus | None = None,
    ) -> tuple[int, int]:
        source_context: str | None = None
        slice_refs: list[str] = []
        if source_corpus is not None:
            source_context, slice_refs = source_corpus.slice_for_set(
                batch_number=batch_idx,
                set_number=set_num,
                sets_per_batch=config.sets_per_batch,
                records_per_set=config.source_records_per_set,
                source_offset=config.source_offset,
            )

        existing_rows = self.db.get_records(job_id, set_id=set_id)
        prev_completed = sum(
            1 for r in existing_rows if r["status"] == RecordStatus.COMPLETED.value
        )
        prev_failed = sum(1 for r in existing_rows if r["status"] == RecordStatus.FAILED.value)

        if not existing_rows:
            self.db.update_batch_status(batch_id, BatchStatus.GENERATING_QUESTIONS)
            self.db.update_set_status(set_id, SetStatus.GENERATING_QUESTIONS)
            try:
                async with semaphore:
                    questions = await q_gen.generate_set(
                        batch_number=batch_idx,
                        set_number=set_num,
                        source_context=source_context,
                    )
            except QuestionValidationError as exc:
                self.db.update_set_status(set_id, SetStatus.FAILED)
                self.db.add_log(
                    job_id,
                    "ERROR",
                    f"Set {set_num} (batch {batch_num}) failed question generation: {exc}",
                    batch_id=batch_id,
                )
                return 0, 0

            self.db.update_batch_status(batch_id, BatchStatus.VALIDATING_QUESTIONS)
            pending_records: list[DatasetRecord] = []
            for q in questions:
                resolved_ref = resolve_source_reference(q.source_reference, slice_refs)
                pending_records.append(
                    DatasetRecord(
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
                        source_reference=resolved_ref,
                    )
                )
            self.db.upsert_records_batch(
                records=pending_records, job_id=job_id, batch_id=batch_id, set_id=set_id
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
                        q,
                        batch_number=batch_num,
                        set_number=set_num,
                        source_context=source_context,
                    )
                    self.db.upsert_record(
                        record=rec, job_id=job_id, batch_id=batch_id, set_id=set_id
                    )

            await asyncio.gather(*(_answer_one(q) for q in pending_questions))
            self.db.update_batch_status(batch_id, BatchStatus.VALIDATING_ANSWERS)

        final_rows = self.db.get_records(job_id, set_id=set_id)
        new_completed = sum(
            1 for r in final_rows if r["status"] == RecordStatus.COMPLETED.value
        )
        new_failed = sum(1 for r in final_rows if r["status"] == RecordStatus.FAILED.value)
        has_failures = any(r["status"] != RecordStatus.COMPLETED.value for r in final_rows)
        self.db.update_set_status(
            set_id,
            SetStatus.COMPLETED_WITH_ERRORS if has_failures else SetStatus.COMPLETED,
        )
        return new_completed - prev_completed, new_failed - prev_failed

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
        a_gen = AnswerGenerator(
            active_provider, config, record_usage=partial(self.db.record_token_usage, job_id)
        )
        semaphore = asyncio.Semaphore(config.execution.max_concurrent_requests)
        source_corpus = (
            StreamingSourceCorpus(
                source_file=config.source_file,
                source_files=config.source_files,
                source_dir=config.source_dir,
            )
            if config.has_source_grounding
            else None
        )
        affected_batches: set[tuple[str, int]] = set()

        async def _retry_one(row: dict[str, Any]) -> None:
            async with semaphore:
                row_context: str | None = None
                if source_corpus is not None:
                    b_idx = max(1, row["batch_number"] - config.batch_number_offset)
                    row_context, _ = source_corpus.slice_for_set(
                        batch_number=b_idx,
                        set_number=row["set_number"],
                        sets_per_batch=config.sets_per_batch,
                        records_per_set=config.source_records_per_set,
                        source_offset=config.source_offset,
                    )
                q = GeneratedQuestion(
                    question_id=row["record_id"],
                    question=row["question"],
                    type=row["question_type"],
                    difficulty=row["difficulty"],
                    source_reference=row["source_reference"],
                )
                rec = await a_gen.generate_answer(
                    q,
                    batch_number=row["batch_number"],
                    set_number=row["set_number"],
                    source_context=row_context,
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
        domain_slug = config.domain_slug()
        for batch_id, batch_num in affected_batches:
            b_iter = (
                _row_to_record({**r, "domain": domain_slug})
                for r in self.db.iter_records(job_id, batch_id=batch_id)
            )
            storage.write_batch_artifacts_stream(
                job_dir=job_dir,
                domain_slug=domain_slug,
                batch_number=batch_num,
                records_iter=b_iter,
                output_formats=config.output_formats,
                shard_size=config.jsonl_shard_size,
                total_hint=config.sets_per_batch * config.questions_per_set,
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
        """Run deterministic rule-based validation via SQL aggregation in O(1) RAM."""
        self._load_job_and_config(job_id)
        agg = self.db.get_validation_aggregates(job_id, issue_limit=1000)
        issues: list[ValidationIssue] = []
        valid_diffs = DatasetValidator.VALID_DIFFICULTIES
        for row in agg["issue_rows"]:
            rid = row["record_id"]
            q_hash = row["q_hash"]
            if q_hash is None or len(q_hash) == 0:
                issues.append(
                    ValidationIssue(
                        record_id=rid,
                        rule="non_empty_question",
                        severity="error",
                        message="Question text is empty.",
                    )
                )
            elif int(row["q_occ"]) > 1:
                issues.append(
                    ValidationIssue(
                        record_id=rid,
                        rule="unique_question",
                        severity="error",
                        message="Duplicate question text detected.",
                    )
                )
            if row["status"] == RecordStatus.COMPLETED.value and not str(row["answer"]).strip():
                issues.append(
                    ValidationIssue(
                        record_id=rid,
                        rule="non_empty_answer",
                        severity="error",
                        message="Completed record has an empty answer.",
                    )
                )
            elif row["status"] == RecordStatus.FAILED.value:
                issues.append(
                    ValidationIssue(
                        record_id=rid,
                        rule="record_status",
                        severity="warning",
                        message=f"Record failed generation: {row['error_message'] or 'unknown'}",
                    )
                )
            if str(row["difficulty"]).lower() not in valid_diffs:
                issues.append(
                    ValidationIssue(
                        record_id=rid,
                        rule="valid_difficulty",
                        severity="warning",
                        message=f"Unexpected difficulty value {row['difficulty']!r}.",
                    )
                )

        total_records = agg["total_records"]
        invalid_records = agg["invalid_records"]
        return ValidationReport(
            total_records=total_records,
            valid_records=max(0, total_records - invalid_records),
            invalid_records=invalid_records,
            duplicate_ids=agg["duplicate_ids"],
            duplicate_questions=agg["duplicate_questions"],
            issues=issues,
            factually_verified=False,
        )

    def get_statistics(
        self,
        job_id: str,
        *,
        extra_stats: dict[str, Any] | None = None,
    ) -> DatasetStatistics:
        """Compute dataset statistics via SQL aggregation in O(1) RAM."""
        _, config = self._load_job_and_config(job_id)
        rec_stats = self.db.get_record_statistics(job_id)
        val_report = self.validate_job_dataset(job_id)
        extra = extra_stats or {}

        return DatasetStatistics(
            job_id=job_id,
            domain=config.domain,
            token_usage=self.db.get_token_usage(job_id),
            total_questions_generated=rec_stats["total_records"],
            total_answers_generated=rec_stats["completed_records"],
            completed_records=rec_stats["completed_records"],
            failed_records=rec_stats["failed_records"],
            duplicate_questions_rejected=int(extra.get("duplicate_questions_rejected", 0)),
            retry_count=int(extra.get("retry_count", rec_stats["total_retries"])),
            average_question_length=rec_stats["avg_question_length"],
            average_answer_length=rec_stats["avg_answer_length"],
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
        """Stream-export sharded JSONL, instruction_format JSONL, optional JSON, and statistics.json."""
        job_row, config = self._load_job_and_config(job_id)
        stats = self.get_statistics(job_id, extra_stats=extra_stats)

        storage = DatasetStorage(Path(config.output_directory))
        job_dir = Path(job_row["output_dir"])
        storage.write_progress(job_dir, self._build_metadata(job_id))
        domain_slug = config.domain_slug()
        records_iter = (
            _row_to_record({**r, "domain": domain_slug})
            for r in self.db.iter_records(job_id)
        )
        return storage.export_final_dataset_stream(
            job_dir=job_dir,
            domain_slug=domain_slug,
            records_iter=records_iter,
            statistics=stats,
            output_formats=config.output_formats,
            shard_size=config.jsonl_shard_size,
        )
