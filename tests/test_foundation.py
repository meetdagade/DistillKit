"""Unit tests for Episode 1: foundation, config, security, and SQLite database."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from distillkit.core.config import (
    DEFAULT_SETS_PER_BATCH,
    AppSettings,
    DifficultyDistribution,
    GenerationConfig,
)
from distillkit.core.exceptions import SecurityError
from distillkit.core.models import (
    BatchStatus,
    DatasetRecord,
    JobStatus,
    QuestionType,
    RecordStatus,
    SetStatus,
)
from distillkit.storage.database import Database
from distillkit.utils.security import redact_secrets, safe_resolve_path, validate_http_url


def test_batch_and_question_calculations() -> None:
    cfg = GenerationConfig(
        domain="Cybersecurity",
        number_of_batches=10,
        questions_per_set=10,
        model="qwen3:8b",
    )
    assert cfg.sets_per_batch == DEFAULT_SETS_PER_BATCH == 10
    assert cfg.total_sets == 100
    assert cfg.total_questions == 1000
    assert cfg.estimated_question_calls == 100
    assert cfg.estimated_answer_calls == 1000
    assert cfg.effective_teacher_model == "qwen3:8b"
    assert cfg.domain_slug() == "cybersecurity"


def test_difficulty_distribution_must_sum_to_100() -> None:
    valid = DifficultyDistribution(beginner=20, intermediate=30, advanced=30, expert=20)
    assert "beginner: 20%" in valid.to_prompt_string()

    with pytest.raises(ValidationError):
        DifficultyDistribution(beginner=50, intermediate=50, advanced=10, expert=0)


def test_generation_config_validation() -> None:
    with pytest.raises(ValidationError):
        GenerationConfig(
            domain="   ",
            number_of_batches=1,
            questions_per_set=5,
            model="qwen3:8b",
        )

    with pytest.raises(ValidationError):
        GenerationConfig(
            domain="AI",
            number_of_batches=0,
            questions_per_set=5,
            model="qwen3:8b",
        )

    with pytest.raises(ValidationError):
        GenerationConfig(
            domain="AI",
            number_of_batches=1,
            questions_per_set=5,
            model="qwen3:8b",
            question_types=[],
        )


def test_preview_summary_contains_required_fields() -> None:
    cfg = GenerationConfig(
        domain="Cybersecurity",
        number_of_batches=2,
        questions_per_set=3,
        model="qwen3:8b",
        question_types=[QuestionType.CONCEPTUAL, QuestionType.TECHNICAL],
    )
    summary = cfg.preview_summary()
    assert "Domain: Cybersecurity" in summary
    assert "Batches: 2" in summary
    assert "Sets per batch: 10" in summary
    assert "Questions per set: 3" in summary
    assert "Total sets: 20" in summary
    assert "Total questions: 60" in summary
    assert "Status: Awaiting confirmation" in summary


def test_security_redaction_and_paths(tmp_path: Path) -> None:
    raw = (
        "Authorization: Bearer sk-abc1234567890xyz api_key=my_secret_value "
        "nvidia=nvapi-AbCdEf1234567890xyz openrouter=sk-or-v1-1234567890abcdef "
        "zai=0123456789abcdef0123456789abcdef.AbCdEf1234567890 "
        "url=https://generativelanguage.googleapis.com/v1beta"
    )
    redacted = redact_secrets(raw, extra_secrets=["my_secret_value"])
    assert "sk-abc1234567890xyz" not in redacted
    assert "my_secret_value" not in redacted
    assert "nvapi-AbCdEf1234567890xyz" not in redacted
    assert "sk-or-v1-1234567890abcdef" not in redacted
    assert "0123456789abcdef0123456789abcdef.AbCdEf1234567890" not in redacted
    assert "generativelanguage.googleapis.com" in redacted
    assert "[REDACTED]" in redacted

    safe = safe_resolve_path(tmp_path, "cybersecurity", "job_1")
    assert str(safe).startswith(str(tmp_path.resolve()))

    with pytest.raises(SecurityError):
        safe_resolve_path(tmp_path, "..", "escape")


def test_ssrf_url_validation() -> None:
    assert validate_http_url("https://api.example.com/v1/generate") == "https://api.example.com/v1/generate"
    with pytest.raises(SecurityError):
        validate_http_url("http://127.0.0.1:8080/v1", allow_private_network=False)
    with pytest.raises(SecurityError):
        validate_http_url("http://169.254.169.254/latest/meta-data", allow_private_network=False)
    with pytest.raises(SecurityError):
        validate_http_url("file:///etc/passwd")
    assert validate_http_url("http://127.0.0.1:11434/api/tags", allow_private_network=True)


def test_sqlite_database_crud_and_recovery(tmp_path: Path) -> None:
    db = Database(tmp_path / "distillkit.db")
    cfg = GenerationConfig(
        domain="Cybersecurity",
        number_of_batches=1,
        questions_per_set=2,
        model="qwen3:8b",
    )
    db.create_job(
        job_id="job_test01",
        domain=cfg.domain,
        model=cfg.model,
        provider=cfg.provider,
        total_batches=cfg.number_of_batches,
        sets_per_batch=cfg.sets_per_batch,
        questions_per_set=cfg.questions_per_set,
        total_questions=cfg.total_questions,
        status=JobStatus.CONFIGURED,
        output_dir=str(tmp_path / "out"),
        config_json=cfg.model_dump_json(),
    )
    job = db.get_job("job_test01")
    assert job is not None
    assert job["total_questions"] == 20
    assert json.loads(job["config_json"])["domain"] == "Cybersecurity"

    db.upsert_batch(
        batch_id="batch_001",
        job_id="job_test01",
        batch_number=1,
        status=BatchStatus.PENDING,
        total_sets=10,
        total_questions=20,
    )
    db.upsert_set(
        set_id="set_001",
        batch_id="batch_001",
        job_id="job_test01",
        set_number=1,
        status=SetStatus.PENDING,
        question_count=2,
    )
    rec = DatasetRecord(
        id="cyber_000001",
        domain="cybersecurity",
        batch=1,
        set=1,
        question="What is SQL injection?",
        answer="SQL injection is an injection vulnerability.",
        difficulty="beginner",
        question_type="conceptual",
        teacher_model="qwen3:8b",
        status=RecordStatus.COMPLETED,
    )
    db.upsert_record(record=rec, job_id="job_test01", batch_id="batch_001", set_id="set_001")
    completed, failed = db.refresh_job_counts("job_test01")
    assert (completed, failed) == (1, 0)

    db.add_log("job_test01", "INFO", "Bearer sk-1234567890abcdef token test")
    logs = db.get_logs("job_test01")
    assert len(logs) == 1
    assert "sk-1234567890abcdef" not in logs[0]["message"]


def test_app_settings_directories(tmp_path: Path) -> None:
    settings = AppSettings(
        data_dir=tmp_path / ".distillkit",
        output_directory=tmp_path / "generated_datasets",
    )
    settings.ensure_directories()
    assert settings.data_dir.is_dir()
    assert settings.output_directory.is_dir()
    assert settings.resolved_db_path() == tmp_path / ".distillkit" / "distillkit.db"
