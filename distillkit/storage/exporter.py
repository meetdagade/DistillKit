"""Atomic JSON and JSONL storage and fine-tuning export utilities."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import IO, Any

import yaml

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


@contextmanager
def atomic_file_writer(target_path: Path, encoding: str = "utf-8") -> Iterator[IO[str]]:
    """Yield an open temporary file handle in target_path.parent and atomically replace target on exit."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(target_path.parent), prefix=f".{target_path.name}.", suffix=".tmp"
    )
    tmp_path = Path(tmp_name)
    handle: IO[str] | None = None
    try:
        handle = os.fdopen(fd, "w", encoding=encoding)
        yield handle
        handle.flush()
        os.fsync(handle.fileno())
        handle.close()
        handle = None
        os.replace(tmp_path, target_path)
    except Exception as exc:
        if handle is not None:
            try:
                handle.close()
            except OSError:
                pass
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise DatasetStorageError(f"Atomic write failed for {target_path}: {exc}") from exc


def atomic_write_text(target_path: Path, content: str, encoding: str = "utf-8") -> None:
    """Write content to a temporary file in the same directory and atomically replace target."""
    with atomic_file_writer(target_path, encoding=encoding) as handle:
        handle.write(content)


def atomic_write_json(target_path: Path, payload: Any) -> None:
    """Serialize payload as formatted JSON and write atomically."""
    atomic_write_text(target_path, json.dumps(payload, indent=2, ensure_ascii=False) + "\n")


def _dataset_card(manifest: dict[str, Any]) -> str:
    """Keep the two row schemas separate and exclude single-file aliases."""
    configs = []
    rows = []
    for name, paths, count in (
        ("records", manifest["dataset_shards"], manifest["total_records"]),
        ("instructions", manifest["instruction_shards"], manifest["instruction_records"]),
    ):
        if not paths:
            continue
        rows.append(f"| {name} | {count} | {len(paths)} |")
        if count:
            configs.append({
                "config_name": name,
                "data_files": [{"split": "train", "path": paths}],
            })
    metadata: dict[str, Any] = {"tags": ["synthetic"]}
    if configs:
        configs[-1]["default"] = True
        metadata["configs"] = configs
    header = yaml.safe_dump(metadata, sort_keys=False)
    return (
        f"---\n{header}---\n\n# DistillKit dataset\n\n"
        "The records view includes every exported question. The instructions view "
        "contains only completed questions with a nonempty answer.\n\n"
        "| View | Rows | JSONL shards |\n| --- | ---: | ---: |\n"
        + "\n".join(rows) + "\n"
    )


class _JsonlShardStream:
    """Streams JSONL lines into numbered atomic shard files in O(1) memory."""

    def __init__(self, target_dir: Path, prefix: str, shard_size: int) -> None:
        self.target_dir = target_dir
        self.prefix = prefix
        self.shard_size = max(1, shard_size)
        self.shard_index = 0
        self.count_in_shard = 0
        self.total_written = 0
        self.shard_paths: list[Path] = []
        self._cm: Any = None
        self._handle: IO[str] | None = None

    def _open_next_shard(self) -> None:
        self._close_current_shard()
        self.shard_index += 1
        self.count_in_shard = 0
        path = self.target_dir / f"{self.prefix}{self.shard_index:05d}.jsonl"
        self._cm = atomic_file_writer(path)
        self._handle = self._cm.__enter__()
        self.shard_paths.append(path)

    def _close_current_shard(self) -> None:
        if self._cm is not None:
            cm = self._cm
            self._cm = None
            self._handle = None
            cm.__exit__(None, None, None)

    def write_line(self, line: str) -> None:
        if self._handle is None or self.count_in_shard >= self.shard_size:
            self._open_next_shard()
        assert self._handle is not None
        self._handle.write(line)
        self._handle.write("\n")
        self.count_in_shard += 1
        self.total_written += 1

    def finish(self) -> list[Path]:
        if self.total_written == 0 and not self.shard_paths:
            self._open_next_shard()
        self._close_current_shard()
        return self.shard_paths

    def abort(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        if self._cm is not None:
            cm = self._cm
            self._cm = None
            self._handle = None
            cm.__exit__(exc_type, exc_val, exc_tb)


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
        shard_size: int = 50_000,
    ) -> Path:
        """Persist artifacts for one batch from an in-memory record list."""
        return self.write_batch_artifacts_stream(
            job_dir=job_dir,
            domain_slug=domain_slug,
            batch_number=batch_number,
            records_iter=records,
            output_formats=output_formats,
            shard_size=shard_size,
            total_hint=len(records),
        )

    def write_batch_artifacts_stream(
        self,
        *,
        job_dir: Path,
        domain_slug: str,
        batch_number: int,
        records_iter: Iterable[DatasetRecord],
        output_formats: list[OutputFormat],
        shard_size: int = 50_000,
        total_hint: int | None = None,
    ) -> Path:
        """Stream batch artifacts to disk in O(1) memory, sharding JSONL for large batches."""
        batch_id = f"batch_{batch_number:03d}"
        batch_dir = safe_resolve_path(job_dir, batch_id)
        batch_dir.mkdir(parents=True, exist_ok=True)

        write_monolithic_json = (
            OutputFormat.JSON in output_formats
            or (total_hint is not None and total_hint <= shard_size)
        )

        if not write_monolithic_json and OutputFormat.JSONL in output_formats:
            shard_stream = _JsonlShardStream(batch_dir, "part_", shard_size)
            try:
                for rec in records_iter:
                    shard_stream.write_line(
                        json.dumps(rec.model_dump(mode="json"), ensure_ascii=False)
                    )
                shard_stream.finish()
            except BaseException as exc:
                shard_stream.abort(type(exc), exc, exc.__traceback__)
                raise
            return batch_dir

        q_cm = atomic_file_writer(batch_dir / "questions.json")
        a_cm = atomic_file_writer(batch_dir / "answers.json")
        ds_cm = (
            atomic_file_writer(batch_dir / "dataset.json")
            if OutputFormat.JSON in output_formats
            else None
        )
        jl_stream = (
            _JsonlShardStream(batch_dir, "part_", shard_size)
            if OutputFormat.JSONL in output_formats
            else None
        )

        q_f = q_cm.__enter__()
        a_f = a_cm.__enter__()
        ds_f = ds_cm.__enter__() if ds_cm is not None else None
        try:
            q_f.write(f'{{\n  "batch_id": {json.dumps(batch_id)},\n  "questions": [\n')
            a_f.write(f'{{\n  "batch_id": {json.dumps(batch_id)},\n  "answers": [\n')
            if ds_f is not None:
                ds_f.write(
                    f'{{\n  "dataset_name": {json.dumps(domain_slug)},\n'
                    f'  "batch_id": {json.dumps(batch_id)},\n  "records": [\n'
                )

            first = True
            for r in records_iter:
                sep = "" if first else ",\n"
                first = False

                q_item = {
                    "question_id": r.id,
                    "set": r.set,
                    "question": r.question,
                    "type": r.question_type,
                    "difficulty": r.difficulty,
                }
                q_f.write(sep + "    " + json.dumps(q_item, ensure_ascii=False))

                a_item: dict[str, Any] = {
                    "question_id": r.id,
                    "set": r.set,
                    "answer": r.answer,
                    "teacher_model": r.teacher_model,
                    "status": r.status.value,
                }
                if r.error_message:
                    a_item["error"] = r.error_message
                a_f.write(sep + "    " + json.dumps(a_item, ensure_ascii=False))

                rec_dict = r.model_dump(mode="json")
                if ds_f is not None:
                    ds_f.write(sep + "    " + json.dumps(rec_dict, ensure_ascii=False))
                if jl_stream is not None:
                    jl_stream.write_line(json.dumps(rec_dict, ensure_ascii=False))

            q_f.write("\n  ]\n}\n")
            a_f.write("\n  ]\n}\n")
            if ds_f is not None:
                ds_f.write("\n  ]\n}\n")

            if jl_stream is not None:
                shards = jl_stream.finish()
                if len(shards) == 1 and jl_stream.total_written <= shard_size:
                    shutil.copyfile(shards[0], batch_dir / "dataset.jsonl")
        except BaseException as exc:
            if jl_stream is not None:
                jl_stream.abort(type(exc), exc, exc.__traceback__)
            if ds_cm is not None:
                ds_cm.__exit__(type(exc), exc, exc.__traceback__)
            a_cm.__exit__(type(exc), exc, exc.__traceback__)
            q_cm.__exit__(type(exc), exc, exc.__traceback__)
            raise

        if ds_cm is not None:
            ds_cm.__exit__(None, None, None)
        a_cm.__exit__(None, None, None)
        q_cm.__exit__(None, None, None)
        return batch_dir

    def export_final_dataset(
        self,
        *,
        job_dir: Path,
        domain_slug: str,
        records: list[DatasetRecord],
        statistics: DatasetStatistics,
        output_formats: list[OutputFormat],
        shard_size: int = 50_000,
    ) -> Path:
        """Write consolidated final_dataset/ artifacts from an in-memory record list."""
        return self.export_final_dataset_stream(
            job_dir=job_dir,
            domain_slug=domain_slug,
            records_iter=records,
            statistics=statistics,
            output_formats=output_formats,
            shard_size=shard_size,
        )

    def export_final_dataset_stream(
        self,
        *,
        job_dir: Path,
        domain_slug: str,
        records_iter: Iterable[DatasetRecord],
        statistics: DatasetStatistics,
        output_formats: list[OutputFormat],
        shard_size: int = 50_000,
    ) -> Path:
        """Stream final_dataset/ sharded JSONL, instruction shards, optional JSON, and statistics in O(1) RAM."""
        final_dir = safe_resolve_path(job_dir, "final_dataset")
        final_dir.mkdir(parents=True, exist_ok=True)

        ds_cm = (
            atomic_file_writer(final_dir / "dataset.json")
            if OutputFormat.JSON in output_formats
            else None
        )
        full_shards = (
            _JsonlShardStream(final_dir, "part_", shard_size)
            if OutputFormat.JSONL in output_formats
            else None
        )
        instr_shards = _JsonlShardStream(final_dir, "instruction_format_part_", shard_size)

        ds_f = ds_cm.__enter__() if ds_cm is not None else None
        total_streamed = 0
        try:
            if ds_f is not None:
                ds_f.write(
                    f'{{\n  "dataset_name": {json.dumps(domain_slug)},\n'
                    f'  "job_id": {json.dumps(statistics.job_id)},\n'
                    f'  "total_records": {statistics.total_questions_generated},\n'
                    '  "records": [\n'
                )

            first = True
            for r in records_iter:
                total_streamed += 1
                rec_dict = r.model_dump(mode="json")
                rec_json = json.dumps(rec_dict, ensure_ascii=False)
                if ds_f is not None:
                    sep = "" if first else ",\n"
                    first = False
                    ds_f.write(sep + "    " + rec_json)
                if full_shards is not None:
                    full_shards.write_line(rec_json)
                if r.status == RecordStatus.COMPLETED and r.answer.strip():
                    instr_shards.write_line(
                        json.dumps(
                            {"instruction": r.question, "output": r.answer},
                            ensure_ascii=False,
                        )
                    )

            if ds_f is not None:
                ds_f.write("\n  ]\n}\n")

            full_paths = full_shards.finish() if full_shards is not None else []
            instr_paths = instr_shards.finish()
        except BaseException as exc:
            instr_shards.abort(type(exc), exc, exc.__traceback__)
            if full_shards is not None:
                full_shards.abort(type(exc), exc, exc.__traceback__)
            if ds_cm is not None:
                ds_cm.__exit__(type(exc), exc, exc.__traceback__)
            raise

        if ds_cm is not None:
            ds_cm.__exit__(None, None, None)

        # Backwards-compatible single-file aliases for small (<= shard_size) exports
        if full_paths and len(full_paths) == 1 and total_streamed <= shard_size:
            shutil.copyfile(full_paths[0], final_dir / "dataset.jsonl")
        if instr_paths and len(instr_paths) == 1 and instr_shards.total_written <= shard_size:
            shutil.copyfile(instr_paths[0], final_dir / "instruction_format.jsonl")

        manifest = {
            "job_id": statistics.job_id,
            "domain": domain_slug,
            "shard_size": shard_size,
            "total_records": total_streamed,
            "instruction_records": instr_shards.total_written,
            "dataset_shards": [p.name for p in full_paths],
            "instruction_shards": [p.name for p in instr_paths],
        }
        atomic_write_json(final_dir / "export_manifest.json", manifest)
        atomic_write_text(final_dir / "README.md", _dataset_card(manifest))
        atomic_write_json(
            final_dir / "statistics.json",
            statistics.model_dump(mode="json"),
        )
        return final_dir
