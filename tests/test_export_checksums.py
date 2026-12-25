"""Checksums cover the final JSONL shards from the current export."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from distillkit.cli.main import app
from distillkit.core.models import DatasetRecord, DatasetStatistics, OutputFormat, RecordStatus
from distillkit.storage.exporter import DatasetStorage


def _export(job_dir: Path, count: int, *, jsonl: bool = True) -> Path:
    records = (
        DatasetRecord(
            id=str(i),
            domain="test",
            batch=1,
            set=1,
            question="What is café?",
            answer="A café.",
            difficulty="easy",
            question_type="short",
            teacher_model="fixture",
            status=RecordStatus.COMPLETED,
        )
        for i in range(count)
    )
    return DatasetStorage(job_dir).export_final_dataset_stream(
        job_dir=job_dir,
        domain_slug="test",
        records_iter=records,
        statistics=DatasetStatistics(job_id="job", domain="test", total_questions_generated=count),
        output_formats=[OutputFormat.JSONL] if jsonl else [OutputFormat.JSON],
        shard_size=2,
    )


def test_checksum_manifest_matches_final_shard_bytes(tmp_path: Path) -> None:
    final = _export(tmp_path, 3)
    manifest = json.loads((final / "export_manifest.json").read_text(encoding="utf-8"))
    names = manifest["dataset_shards"] + manifest["instruction_shards"]
    assert len(names) == 4
    assert (final / "checksums.sha256").read_text(encoding="utf-8").splitlines() == [
        f"{hashlib.sha256((final / name).read_bytes()).hexdigest()}  {name}" for name in names
    ]
    assert CliRunner().invoke(app, ["verify-export", str(final)]).exit_code == 0


def test_reexport_replaces_checksums_and_excludes_old_files(tmp_path: Path) -> None:
    _export(tmp_path, 3)
    final = _export(tmp_path, 0, jsonl=False)
    assert (final / "checksums.sha256").read_text(encoding="utf-8") == (
        f"{hashlib.sha256(b'').hexdigest()}  instruction_format_part_00001.jsonl\n"
    )
    assert CliRunner().invoke(app, ["verify-export", str(final)]).exit_code == 0


@pytest.mark.parametrize("change", ["modified", "missing", "missing checksum"])
def test_verify_export_detects_incomplete_or_changed_shards(tmp_path: Path, change: str) -> None:
    final = _export(tmp_path, 3)
    shard = final / "instruction_format_part_00002.jsonl"
    if change == "modified":
        shard.write_bytes(b"changed\n")
    elif change == "missing":
        shard.unlink()
    else:
        checksums = final / "checksums.sha256"
        lines = checksums.read_text(encoding="utf-8").splitlines(keepends=True)
        checksums.write_text("".join(lines[:-1]), encoding="utf-8")
    result = CliRunner().invoke(app, ["verify-export", str(final)])
    assert result.exit_code == 1
    assert shard.name in result.output


def test_verify_export_rejects_an_unlisted_checksum(tmp_path: Path) -> None:
    final = _export(tmp_path, 1)
    with (final / "checksums.sha256").open("a", encoding="utf-8") as handle:
        handle.write(f"{'0' * 64}  part_00002.jsonl\n")
    result = CliRunner().invoke(app, ["verify-export", str(final)])
    assert result.exit_code == 1
    assert "Unexpected entry" in result.output


def test_verify_export_rejects_paths_in_the_shard_list(tmp_path: Path) -> None:
    final = _export(tmp_path, 1)
    path = final / "export_manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["dataset_shards"] = ["../part_00001.jsonl"]
    path.write_text(json.dumps(manifest), encoding="utf-8")
    result = CliRunner().invoke(app, ["verify-export", str(final)])
    assert result.exit_code == 1
    assert "Invalid shard name" in result.output
