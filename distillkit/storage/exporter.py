"""Atomic JSON and JSONL storage and fine-tuning export utilities."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

from distillkit.core.config import GenerationConfig
from distillkit.core.exceptions import DatasetStorageError
from distillkit.core.models import (
    DatasetRecord,
    DatasetStatistics,
    JobMetadata,
    OutputFormat,
    RecordStatus,
)
from distillkit.utils.security import safe_resolve_path


def atomic_write_text(target_path: Path, content: str, encoding: str = "utf-8") -> None:
    """Write content to a temporary file in the same directory and atomically replace target."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(target_path.parent), prefix=f".{target_path.name}.", suffix=".tmp"
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding=encoding) as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, target_path)
    except Exception as exc:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise DatasetStorageError(f"Atomic write failed for {target_path}: {exc}") from exc


def atomic_write_json(target_path: Path, payload: Any) -> None:
    """Serialize payload as formatted JSON and write atomically."""
    atomic_write_text(target_path, json.dumps(payload, indent=2, ensure_ascii=False) + "\n")


class DatasetStorage:
    """Manages job directories, batch artifacts, and consolidated final exports."""

    def __init__(self, base_output_dir: Path) -> None:
        self.base_output_dir = Path(base_output_dir).resolve()
        self.base_output_dir.mkdir(parents=True, exist_ok=True)

    def get_job_dir(self, domain_slug: str, job_id: str) -> Path:
        folder_name = job_id if job_id.startswith("job_") else f"job_{job_id}"
        return safe_resolve_path(self.base_output_dir, domain_slug, folder_name)

    def init_job_dir(self, config: GenerationConfig, metadata: JobMetadata) -> Path:
        job_dir = Path(metadata.output_dir)
        job_dir.mkdir(parents=True, exist_ok=True)
        atomic_write_json(job_dir / "metadata.json", metadata.model_dump(mode="json"))
        # Exclude any raw api_key from saved config
        safe_cfg = config.model_dump(mode="json")
        if "provider_config" in safe_cfg and isinstance(safe_cfg["provider_config"], dict):
            safe_cfg["provider_config"].pop("api_key", None)
        atomic_write_json(job_dir / "config.json", safe_cfg)
        self.write_progress(job_dir, metadata)
        return job_dir

    def write_progress(self, job_dir: Path, metadata: JobMetadata) -> None:
        pct = (
            round((metadata.completed_questions / metadata.total_questions) * 100, 2)
            if metadata.total_questions > 0
            else 0.0
        )
        progress = {
            "job_id": metadata.job_id,
            "status": metadata.status.value,
            "total_batches": metadata.total_batches,
            "sets_per_batch": metadata.sets_per_batch,
            "questions_per_set": metadata.questions_per_set,
            "total_questions": metadata.total_questions,
            "completed_questions": metadata.completed_questions,
            "failed_questions": metadata.failed_questions,
            "completion_percentage": pct,
            "updated_at": metadata.updated_at.isoformat(),
        }
        atomic_write_json(job_dir / "progress.json", progress)
        atomic_write_json(job_dir / "metadata.json", metadata.model_dump(mode="json"))

    def write_batch_artifacts(
        self,
        *,
        job_dir: Path,
        domain_slug: str,
        batch_number: int,
        records: list[DatasetRecord],
        output_formats: list[OutputFormat],
    ) -> Path:
        """Persist questions.json, answers.json, dataset.json, and dataset.jsonl for one batch."""
        batch_id = f"batch_{batch_number:03d}"
        batch_dir = safe_resolve_path(job_dir, batch_id)
        batch_dir.mkdir(parents=True, exist_ok=True)

        questions_payload = {
            "batch_id": batch_id,
            "questions": [
                {
                    "question_id": r.id,
                    "set": r.set,
                    "question": r.question,
                    "type": r.question_type,
                    "difficulty": r.difficulty,
                }
                for r in records
            ],
        }
        atomic_write_json(batch_dir / "questions.json", questions_payload)

        answers_payload = {
            "batch_id": batch_id,
            "answers": [
                {
                    "question_id": r.id,
                    "set": r.set,
                    "answer": r.answer,
                    "teacher_model": r.teacher_model,
                    "status": r.status.value,
                    **({"error": r.error_message} if r.error_message else {}),
                }
                for r in records
            ],
        }
        atomic_write_json(batch_dir / "answers.json", answers_payload)

        if OutputFormat.JSON in output_formats:
            dataset_payload = {
                "dataset_name": domain_slug,
                "batch_id": batch_id,
                "records": [r.model_dump(mode="json") for r in records],
            }
            atomic_write_json(batch_dir / "dataset.json", dataset_payload)

        if OutputFormat.JSONL in output_formats:
            jsonl_lines = [
                json.dumps(r.model_dump(mode="json"), ensure_ascii=False)
                for r in records
            ]
            atomic_write_text(
                batch_dir / "dataset.jsonl",
                ("\n".join(jsonl_lines) + "\n") if jsonl_lines else "",
            )

        return batch_dir

    def export_final_dataset(
        self,
        *,
        job_dir: Path,
        domain_slug: str,
        records: list[DatasetRecord],
        statistics: DatasetStatistics,
        output_formats: list[OutputFormat],
    ) -> Path:
        """Write consolidated final_dataset/ JSON, JSONL, instruction_format.jsonl, and statistics.json."""
        final_dir = safe_resolve_path(job_dir, "final_dataset")
        final_dir.mkdir(parents=True, exist_ok=True)

        if OutputFormat.JSON in output_formats:
            atomic_write_json(
                final_dir / "dataset.json",
                {
                    "dataset_name": domain_slug,
                    "job_id": statistics.job_id,
                    "total_records": len(records),
                    "records": [r.model_dump(mode="json") for r in records],
                },
            )

        if OutputFormat.JSONL in output_formats:
            meta_lines = [
                json.dumps(r.model_dump(mode="json"), ensure_ascii=False)
                for r in records
            ]
            atomic_write_text(
                final_dir / "dataset.jsonl",
                ("\n".join(meta_lines) + "\n") if meta_lines else "",
            )

        # Clean fine-tuning instruction/output export (completed records only, no mixed metadata)
        clean_lines = [
            json.dumps(
                {"instruction": r.question, "output": r.answer},
                ensure_ascii=False,
            )
            for r in records
            if r.status == RecordStatus.COMPLETED and r.answer.strip()
        ]
        atomic_write_text(
            final_dir / "instruction_format.jsonl",
            ("\n".join(clean_lines) + "\n") if clean_lines else "",
        )

        atomic_write_json(
            final_dir / "statistics.json",
            statistics.model_dump(mode="json"),
        )
        return final_dir
