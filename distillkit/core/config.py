"""Configuration models, validation, and settings management for DistillKit."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator

from distillkit.core.exceptions import ConfigurationError
from distillkit.core.models import OutputFormat, QuestionType

DEFAULT_SETS_PER_BATCH = 10


class DifficultyDistribution(BaseModel):
    """Percentage distribution across difficulty levels (must sum to 100)."""

    beginner: int = Field(default=25, ge=0, le=100)
    intermediate: int = Field(default=35, ge=0, le=100)
    advanced: int = Field(default=25, ge=0, le=100)
    expert: int = Field(default=15, ge=0, le=100)

    @model_validator(mode="after")
    def check_total_percentage(self) -> DifficultyDistribution:
        total = self.beginner + self.intermediate + self.advanced + self.expert
        if total != 100:
            raise ValueError(
                f"Difficulty distribution percentages must sum to 100, got {total}."
            )
        return self

    def to_prompt_string(self) -> str:
        parts = []
        for level in ("beginner", "intermediate", "advanced", "expert"):
            pct = getattr(self, level)
            if pct > 0:
                parts.append(f"{level}: {pct}%")
        return ", ".join(parts)


class ProviderConfig(BaseModel):
    """Configuration for a model inference provider."""

    name: str = Field(default="ollama", min_length=1)
    preset: Literal["lm_studio"] | None = None
    base_url: str | None = None
    api_key_env: str | None = None
    api_key: str | None = Field(default=None, exclude=True)
    timeout_seconds: float = Field(default=120.0, gt=0)
    max_retries: int = Field(default=3, ge=0, le=10)
    retry_delay_seconds: float = Field(default=2.0, ge=0)
    context_length: int = Field(default=4096, ge=256)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    max_tokens: int = Field(default=2048, ge=64)
    min_request_interval_seconds: float = Field(default=0.0, ge=0.0)
    # Custom HTTP provider fields
    method: str = "POST"
    headers: dict[str, str] = Field(default_factory=dict)
    request_mapping: dict[str, Any] = Field(default_factory=dict)
    response_mapping: dict[str, str] = Field(default_factory=dict)
    # Hugging Face specific fields
    device: str = "auto"
    torch_dtype: str = "auto"
    local_only: bool = False
    # Ollama specific reliability fields
    keep_alive: str | int | float | None = "10m"
    think: bool | None = None

    def resolve_api_key(self) -> str | None:
        """Resolve API key from environment variable or direct value."""
        if self.api_key_env:
            val = os.environ.get(self.api_key_env)
            return val.strip() if val else val
        return self.api_key.strip() if self.api_key else self.api_key


class ExecutionConfig(BaseModel):
    """Concurrency, retry, and deduplication settings for batch execution."""

    max_concurrent_requests: int = Field(default=1, ge=1, le=32)
    max_retries: int = Field(default=3, ge=0, le=10)
    request_timeout_seconds: float = Field(default=120.0, gt=0)
    retry_delay_seconds: float = Field(default=2.0, ge=0)
    similarity_threshold: float = Field(default=0.85, ge=0.0, le=1.0)
    enable_similarity_dedup: bool = True
    similarity_window_size: int = Field(default=500, ge=0, le=10000)
    max_question_regeneration_attempts: int = Field(default=3, ge=1, le=10)
    allow_private_network_endpoints: bool = False


class GenerationConfig(BaseModel):
    """Complete user configuration for a synthetic dataset generation job."""

    domain: str = Field(min_length=1, max_length=200)
    number_of_batches: int = Field(ge=1)
    questions_per_set: int = Field(ge=1)
    sets_per_batch: int = Field(default=DEFAULT_SETS_PER_BATCH, ge=1)
    model: str = Field(min_length=1)
    provider: str = Field(default="ollama", min_length=1)
    provider_config: ProviderConfig = Field(default_factory=lambda: ProviderConfig(name="ollama"))
    difficulty_distribution: DifficultyDistribution = Field(
        default_factory=DifficultyDistribution
    )
    question_types: list[QuestionType] = Field(
        default_factory=lambda: [
            QuestionType.CONCEPTUAL,
            QuestionType.TECHNICAL,
            QuestionType.SCENARIO_BASED,
        ]
    )
    custom_instructions: str = ""
    topics_to_include: list[str] = Field(default_factory=list)
    topics_to_exclude: list[str] = Field(default_factory=list)
    language: str = "English"
    question_length: str = "medium"
    expected_answer_length: str = "detailed"
    output_formats: list[OutputFormat] = Field(
        default_factory=lambda: [OutputFormat.JSON, OutputFormat.JSONL]
    )
    output_directory: str = "generated_datasets"
    execution: ExecutionConfig = Field(default_factory=ExecutionConfig)
    # Optional future extension: separate teacher model (defaults to same model)
    teacher_model: str | None = None
    # Optional local source grounding configuration
    source_file: str | None = None
    source_files: list[str] = Field(default_factory=list)
    source_dir: str | None = None
    source_records_per_set: int = Field(default=1, ge=1, le=20)
    source_offset: int = Field(default=0, ge=0)
    # Sharding and batch-isolation settings
    jsonl_shard_size: int = Field(default=50_000, ge=1)
    batch_number_offset: int = Field(default=0, ge=0)
    batch_label: str | None = None

    @field_validator("source_file", "source_dir", "batch_label")
    @classmethod
    def normalize_optional_str(cls, v: str | None) -> str | None:
        if v is None:
            return None
        cleaned = v.strip()
        return cleaned or None

    @field_validator("source_files")
    @classmethod
    def normalize_source_files(cls, v: list[str]) -> list[str]:
        return [item.strip() for item in v if item and item.strip()]

    @field_validator("domain")
    @classmethod
    def normalize_domain(cls, v: str) -> str:
        cleaned = v.strip()
        if not cleaned:
            raise ValueError("Domain cannot be empty.")
        return cleaned

    @field_validator("question_types")
    @classmethod
    def ensure_question_types(cls, v: list[QuestionType]) -> list[QuestionType]:
        if not v:
            raise ValueError("At least one question type must be selected.")
        return v

    @field_validator("output_formats")
    @classmethod
    def ensure_output_formats(cls, v: list[OutputFormat]) -> list[OutputFormat]:
        if not v:
            raise ValueError("At least one output format must be selected.")
        return v

    @model_validator(mode="after")
    def sync_provider_name(self) -> GenerationConfig:
        if self.provider_config.name != self.provider:
            self.provider_config.name = self.provider
        return self

    @property
    def effective_teacher_model(self) -> str:
        """Return the model used for answering (defaults to the primary model)."""
        return self.teacher_model or self.model

    @property
    def total_sets(self) -> int:
        return self.number_of_batches * self.sets_per_batch

    @property
    def total_questions(self) -> int:
        return self.number_of_batches * self.sets_per_batch * self.questions_per_set

    @property
    def estimated_question_calls(self) -> int:
        """One question-generation call per set (minimum, excluding retries)."""
        return self.total_sets

    @property
    def estimated_answer_calls(self) -> int:
        """One answer-generation call per question (minimum, excluding retries)."""
        return self.total_questions

    @property
    def has_source_grounding(self) -> bool:
        """Return True if any local source file, file list, or directory is configured."""
        return bool(self.source_file or self.source_files or self.source_dir)

    def for_batch_shard(self, batch_index: int) -> GenerationConfig:
        """Return an independent single-batch shard configuration (1-based batch_index)."""
        if batch_index < 1 or batch_index > self.number_of_batches:
            raise ValueError(
                f"batch_index must be between 1 and {self.number_of_batches}, got {batch_index}."
            )
        offset_batches = batch_index - 1
        return self.model_copy(
            update={
                "number_of_batches": 1,
                "batch_number_offset": self.batch_number_offset + offset_batches,
                "source_offset": (
                    self.source_offset
                    + offset_batches * self.sets_per_batch * self.source_records_per_set
                ),
                "batch_label": f"batch_{batch_index}",
            }
        )

    def domain_slug(self) -> str:
        """Return a filesystem-safe slug for the domain name."""
        slug = "".join(c.lower() if c.isalnum() else "_" for c in self.domain).strip("_")
        while "__" in slug:
            slug = slug.replace("__", "_")
        return slug or "custom_domain"

    @staticmethod
    def _format_bytes(num_bytes: float) -> str:
        units = ["B", "KB", "MB", "GB", "TB", "PB"]
        value = float(num_bytes)
        for unit in units:
            if value < 1024.0 or unit == units[-1]:
                return f"{value:,.2f} {unit}"
            value /= 1024.0
        return f"{value:,.2f} PB"

    @staticmethod
    def _format_duration(seconds: float) -> str:
        if seconds < 60:
            return f"{seconds:.1f}s"
        minutes = seconds / 60.0
        if minutes < 60:
            return f"{minutes:.1f}m"
        hours = minutes / 60.0
        if hours < 24:
            return f"{hours:.1f}h"
        days = hours / 24.0
        return f"{days:,.1f} days ({hours:,.0f} hours)"

    def preview_summary(
        self,
        *,
        seconds_per_question: float | None = None,
        bytes_per_record: int | None = None,
        source_chunk_count: int | None = None,
    ) -> str:
        """Render the human-readable configuration confirmation and scale estimate summary."""
        q_types = "\n".join(f"- {qt.value}" for qt in self.question_types)
        formats = "\n".join(f"- {fmt.value.upper()}" for fmt in self.output_formats)

        source_lines: list[str] = []
        if self.source_file:
            source_lines.append(f"Source file: {self.source_file}")
        if self.source_files:
            source_lines.append(f"Source files: {len(self.source_files)} file(s)")
        if self.source_dir:
            source_lines.append(f"Source dir: {self.source_dir}")
        if source_lines:
            source_lines.append(f"Source records/set: {self.source_records_per_set}")
            if source_chunk_count is not None and source_chunk_count > 0:
                rep_ratio = self.total_questions / source_chunk_count
                source_lines.append(
                    f"Source chunks loaded: {source_chunk_count:,} (~{rep_ratio:,.1f} questions/chunk)"
                )
        source_block = ("\n".join(source_lines) + "\n\n") if source_lines else ""

        total_calls = self.estimated_question_calls + self.estimated_answer_calls
        est_bytes_per_rec = bytes_per_record if bytes_per_record and bytes_per_record > 0 else 2200
        est_jsonl_bytes = self.total_questions * est_bytes_per_rec
        est_instr_bytes = int(est_jsonl_bytes * 0.75)
        est_db_bytes = int(est_jsonl_bytes * 1.3)
        est_total_bytes = est_jsonl_bytes + est_instr_bytes + est_db_bytes
        if OutputFormat.JSON in self.output_formats:
            est_total_bytes += int(est_jsonl_bytes * 1.15)

        scale_lines = [
            "Scale & resource estimate:",
            f"- Total LLM calls (minimum): {total_calls:,}",
            (
                f"- Estimated disk space (~{est_bytes_per_rec:,} B/record): "
                f"{self._format_bytes(est_total_bytes)} "
                f"(JSONL: {self._format_bytes(est_jsonl_bytes)}, "
                f"Instruction JSONL: {self._format_bytes(est_instr_bytes)}, "
                f"SQLite: {self._format_bytes(est_db_bytes)})"
            ),
        ]
        if OutputFormat.JSONL in self.output_formats:
            shard_count = max(
                1, (self.total_questions + self.jsonl_shard_size - 1) // self.jsonl_shard_size
            )
            scale_lines.append(
                f"- JSONL shards ({self.jsonl_shard_size:,} records/shard): {shard_count:,} part file(s)"
            )
        if seconds_per_question is not None and seconds_per_question > 0:
            concurrency = max(1, self.execution.max_concurrent_requests)
            wall_seconds = (self.total_questions * seconds_per_question) / concurrency
            scale_lines.append(
                f"- Projected wall-clock time (@ {seconds_per_question:.2f}s/question, "
                f"concurrency={concurrency}): {self._format_duration(wall_seconds)}"
            )
        scale_block = "\n".join(scale_lines) + "\n\n"

        return (
            "DISTILLKIT GENERATION CONFIGURATION\n\n"
            f"Domain: {self.domain}\n\n"
            f"{source_block}"
            f"Batches: {self.number_of_batches}\n"
            f"Sets per batch: {self.sets_per_batch}\n"
            f"Questions per set: {self.questions_per_set}\n\n"
            f"Total sets: {self.total_sets}\n"
            f"Total questions: {self.total_questions:,}\n\n"
            f"Model: {self.model}\n"
            f"Provider: {self.provider}\n\n"
            f"Difficulty: {self.difficulty_distribution.to_prompt_string()}\n"
            f"Question types:\n{q_types}\n\n"
            f"Storage:\n{formats}\n\n"
            "Estimated model calls (minimum, excluding retries):\n"
            f"- Question generation calls: {self.estimated_question_calls:,}\n"
            f"- Answer generation calls: {self.estimated_answer_calls:,}\n\n"
            f"{scale_block}"
            "Status: Awaiting confirmation"
        )


class AppSettings(BaseModel):
    """Global application settings for DistillKit."""

    data_dir: Path = Field(default_factory=lambda: Path.cwd() / ".distillkit")
    db_path: Path | None = None
    output_directory: Path = Field(default_factory=lambda: Path.cwd() / "generated_datasets")
    ollama_base_url: str = Field(
        default_factory=lambda: os.environ.get("OLLAMA_HOST", "http://localhost:11434")
    )
    log_level: str = Field(default="INFO")

    def resolved_db_path(self) -> Path:
        return self.db_path or (self.data_dir / "distillkit.db")

    def ensure_directories(self) -> None:
        try:
            self.data_dir.mkdir(parents=True, exist_ok=True)
            self.output_directory.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise ConfigurationError(f"Failed to initialize DistillKit directories: {exc}") from exc
