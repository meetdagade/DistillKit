from pathlib import Path

import yaml

from distillkit.core.models import DatasetRecord, DatasetStatistics, OutputFormat, RecordStatus
from distillkit.storage.exporter import DatasetStorage


def test_dataset_card_tracks_exported_shards(tmp_path: Path) -> None:
    storage = DatasetStorage(tmp_path)
    record = DatasetRecord(
        id="one", domain="example", batch=1, set=1, question="What?", answer="This.",
        difficulty="easy", question_type="conceptual", teacher_model="demo",
        status=RecordStatus.COMPLETED,
    )
    pending = record.model_copy(update={"id": "two", "status": RecordStatus.PENDING})

    def export(formats: list[OutputFormat]) -> str:
        directory = storage.export_final_dataset_stream(
            job_dir=tmp_path,
            domain_slug="example",
            records_iter=iter([record, pending]),
            statistics=DatasetStatistics(job_id="example", domain="example"),
            output_formats=formats,
            shard_size=1,
        )
        return (directory / "README.md").read_text(encoding="utf-8")

    _, header, body = export([OutputFormat.JSONL]).split("---\n", 2)
    assert yaml.safe_load(header)["configs"] == [
        {"config_name": "records", "data_files": [
            {"split": "train", "path": ["part_00001.jsonl", "part_00002.jsonl"]},
        ]},
        {"config_name": "instructions", "default": True, "data_files": [
            {"split": "train", "path": ["instruction_format_part_00001.jsonl"]},
        ]},
    ]
    assert "| records | 2 | 2 |" in body
    assert "| instructions | 1 | 1 |" in body

    _, updated, _ = export([OutputFormat.JSON]).split("---\n", 2)
    assert [c["config_name"] for c in yaml.safe_load(updated)["configs"]] == ["instructions"]
