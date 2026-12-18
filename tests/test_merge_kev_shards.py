"""Unit tests for scripts/merge_kev_shards.py."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

from scripts.merge_kev_shards import merge_shards


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")


def test_merge_kev_shards_dedups_reindexes_and_validates(tmp_path: Path) -> None:
    in_dir = tmp_path / "kaggle_zips"
    in_dir.mkdir()
    out_dir = tmp_path / "merged_20k"

    # Build 2 mock Kaggle output zips with overlapping normalized duplicate question
    q_dup = "How should responders triage CVE-2024-0001 on Acme Appliance?"
    zip1_src = tmp_path / "z1_src"
    _write_jsonl(
        zip1_src / "out_shard_1" / "job1" / "final_dataset" / "part_0001.jsonl",
        [
            {
                "id": "orig_1",
                "domain": "cisa_kev",
                "batch": 1,
                "set": 1,
                "question": q_dup,
                "answer": "Verify affected asset inventory and apply vendor mitigation immediately.",
                "difficulty": "intermediate",
                "question_type": "scenario_based",
                "teacher_model": "Qwen/Qwen3-8B-AWQ",
                "status": "COMPLETED",
                "source_reference": "CVE-2024-0001",
            },
            {
                "id": "orig_2",
                "domain": "cisa_kev",
                "batch": 1,
                "set": 1,
                "question": "What forensic artifact should be checked for CVE-2024-0002?",
                "answer": "Inspect authentication and system logs for unexpected access per vendor guidance.",
                "difficulty": "advanced",
                "question_type": "technical",
                "teacher_model": "Qwen/Qwen3-8B-AWQ",
                "status": "COMPLETED",
                "source_reference": "CVE-2024-0002",
            },
        ],
    )
    _write_jsonl(
        zip1_src / "out_shard_1" / "job1" / "final_dataset" / "instruction_format_part_0001.jsonl",
        [
            {
                "id": "orig_1",
                "instruction": q_dup,
                "input": "",
                "output": "Verify affected asset inventory and apply vendor mitigation immediately.",
            },
            {
                "id": "orig_2",
                "instruction": "What forensic artifact should be checked for CVE-2024-0002?",
                "input": "",
                "output": "Inspect authentication and system logs for unexpected access per vendor guidance.",
            },
        ],
    )

    with zipfile.ZipFile(in_dir / "meetdagade_output.zip", "w") as zf:
        for p in zip1_src.rglob("*"):
            if p.is_file():
                zf.write(p, arcname=str(p.relative_to(zip1_src)))

    zip2_src = tmp_path / "z2_src"
    _write_jsonl(
        zip2_src / "out_shard_3" / "job3" / "final_dataset" / "part_0001.jsonl",
        [
            {
                "id": "orig_3",
                "domain": "cisa_kev",
                "batch": 1,
                "set": 1,
                "question": q_dup.lower().replace("?", ""),  # normalized duplicate across shards
                "answer": "Duplicate entry that should be removed.",
                "difficulty": "intermediate",
                "question_type": "scenario_based",
                "teacher_model": "Qwen/Qwen3-8B-AWQ",
                "status": "COMPLETED",
                "source_reference": "CVE-2024-0001",
            },
            {
                "id": "orig_4",
                "domain": "cisa_kev",
                "batch": 1,
                "set": 2,
                "question": "Why does ransomware use affect KEV remediation priority for CVE-2024-0003?",
                "answer": "Known ransomware campaign use signals active destructive risk requiring urgent remediation.",
                "difficulty": "beginner",
                "question_type": "analytical",
                "teacher_model": "Qwen/Qwen3-8B-AWQ",
                "status": "COMPLETED",
                "source_reference": "CVE-2024-0003",
            },
        ],
    )
    with zipfile.ZipFile(in_dir / "meetdagadetech2025_output.zip", "w") as zf:
        for p in zip2_src.rglob("*"):
            if p.is_file():
                zf.write(p, arcname=str(p.relative_to(zip2_src)))

    stats = merge_shards(in_dir, out_dir)
    assert stats["raw_records_seen"] == 4
    assert stats["duplicate_questions_removed"] == 1
    assert stats["total_merged_records"] == 3
    assert stats["validation"]["passed"] is True

    dataset_lines = [
        json.loads(line)
        for line in (out_dir / "dataset.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert [r["id"] for r in dataset_lines] == ["kev_000001", "kev_000002", "kev_000003"]

    instr_lines = [
        json.loads(line)
        for line in (out_dir / "instruction_format.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert [r["id"] for r in instr_lines] == ["kev_000001", "kev_000002", "kev_000003"]
    assert (out_dir / "statistics.json").exists()


def test_merge_all_sources_rejects_corrupt_and_reads_sqlite_db(tmp_path: Path) -> None:
    from distillkit.core.config import GenerationConfig
    from distillkit.core.models import (
        BatchStatus,
        DatasetRecord,
        JobStatus,
        RecordStatus,
        SetStatus,
    )
    from distillkit.storage.database import Database
    from scripts.merge_kev_shards import merge_all_sources

    # 1. Kaggle zip with 1 valid + 1 failed + 1 empty-answer row
    kaggle_dir = tmp_path / "kaggle_outputs"
    kaggle_dir.mkdir()
    z_src = tmp_path / "z_src"
    _write_jsonl(
        z_src / "out_shard_3" / "job3" / "final_dataset" / "part_00001.jsonl",
        [
            {
                "id": "k1",
                "question": "Valid Kaggle KEV question for CVE-2024-1001?",
                "answer": "Valid Kaggle KEV answer referencing vendor patch.",
                "difficulty": "beginner",
                "question_type": "technical",
                "status": "COMPLETED",
                "source_reference": "CVE-2024-1001",
            },
            {
                "id": "k_fail",
                "question": "Failed Kaggle question that must be rejected?",
                "answer": "",
                "difficulty": "beginner",
                "question_type": "technical",
                "status": "FAILED",
            },
            {
                "id": "k_empty_ans",
                "question": "Completed but empty answer must be rejected?",
                "answer": "   ",
                "difficulty": "beginner",
                "question_type": "technical",
                "status": "COMPLETED",
            },
        ],
    )
    with zipfile.ZipFile(kaggle_dir / "out.zip", "w") as zf:
        for p in z_src.rglob("*"):
            if p.is_file():
                zf.write(p, arcname=str(p.relative_to(z_src)))

    # 2. Preserved Groq shard_1 SQLite DB with 1 completed + 1 pending record
    groq_db_dir = tmp_path / ".distillkit_groq" / "shard_1"
    groq_out_dir = tmp_path / "generated_datasets_groq" / "shard_1"
    db = Database(groq_db_dir / "distillkit.db")
    cfg = GenerationConfig(
        domain="CISA Known Exploited Vulnerabilities & Incident Triage",
        number_of_batches=1,
        sets_per_batch=1,
        questions_per_set=2,
        model="qwen/qwen3.8-27b",
    )
    db.create_job(
        job_id="5dbcf4ec0f8f",
        domain=cfg.domain,
        model=cfg.model,
        provider="openai_compatible",
        total_batches=1,
        sets_per_batch=1,
        questions_per_set=2,
        total_questions=2,
        status=JobStatus.RUNNING,
        output_dir=str(groq_out_dir),
        config_json=cfg.model_dump_json(),
    )
    db.upsert_batch(
        batch_id="b1",
        job_id="5dbcf4ec0f8f",
        batch_number=1,
        status=BatchStatus.GENERATING_ANSWERS,
        total_sets=1,
        total_questions=2,
    )
    db.upsert_set(
        set_id="s1",
        batch_id="b1",
        job_id="5dbcf4ec0f8f",
        set_number=1,
        status=SetStatus.COMPLETED,
        question_count=2,
    )
    db.upsert_records_batch(
        records=[
            DatasetRecord(
                id="groq_1",
                domain="cisa_kev",
                batch=1,
                set=1,
                question="Preserved Groq shard_1 question for CVE-2024-2001?",
                answer="Apply CISA KEV required action by due date.",
                difficulty="intermediate",
                question_type="analytical",
                teacher_model="qwen/qwen3.8-27b",
                status=RecordStatus.COMPLETED,
                source_reference="CVE-2024-2001",
            ),
            DatasetRecord(
                id="groq_pending",
                domain="cisa_kev",
                batch=1,
                set=1,
                question="Unanswered pending Groq question?",
                answer="",
                difficulty="intermediate",
                question_type="analytical",
                teacher_model="qwen/qwen3.8-27b",
                status=RecordStatus.PENDING,
                source_reference="CVE-2024-2002",
            ),
        ],
        job_id="5dbcf4ec0f8f",
        batch_id="b1",
        set_id="s1",
    )

    # 3. Pool chunk with 1 valid row + 1 malformed JSON line
    pool_dir = tmp_path / "generated_datasets_pool"
    chunk_final = pool_dir / "shard_1_s0006_s0025" / "cisa_kev" / "job_1" / "final_dataset"
    chunk_final.mkdir(parents=True)
    (chunk_final / "part_00001.jsonl").write_text(
        json.dumps(
            {
                "id": "pool_1",
                "question": "Pool chunk KEV question for CVE-2024-3001?",
                "answer": "Pool chunk KEV answer grounded in source record.",
                "difficulty": "advanced",
                "question_type": "problem_solving",
                "teacher_model": "gemini-3.5-flash-lite",
                "status": "COMPLETED",
                "source_reference": "CVE-2024-3001",
            }
        )
        + "\n{corrupt_json_line\n",
        encoding="utf-8",
    )

    # 4. Gap API pool chunk
    gap_dir = tmp_path / "generated_datasets_gap_api"
    gap_final = gap_dir / "gap_1_s0001_s0020" / "cisa_kev" / "job_2" / "final_dataset"
    gap_final.mkdir(parents=True)
    (gap_final / "part_00001.jsonl").write_text(
        json.dumps(
            {
                "id": "gap_1",
                "question": "Gap API KEV question for CVE-2024-4001?",
                "answer": "Gap API KEV answer grounded in source record.",
                "difficulty": "intermediate",
                "question_type": "technical",
                "teacher_model": "meta/llama-3.3-70b-instruct",
                "status": "COMPLETED",
                "source_reference": "CVE-2024-4001",
            }
        )
        + "\n",
        encoding="utf-8",
    )

    out_dir = tmp_path / "merged_20k"
    stats = merge_all_sources(
        kaggle_dir=kaggle_dir,
        groq_db_dir=groq_db_dir,
        groq_output_dir=groq_out_dir,
        pool_dir=pool_dir,
        gap_pool_dir=gap_dir,
        output_dir=out_dir,
    )
    assert stats["total_merged_records"] == 4
    assert stats["malformed_json_skipped"] == 1
    assert stats["incomplete_or_failed_skipped"] == 2
    assert stats["validation"]["passed"] is True
