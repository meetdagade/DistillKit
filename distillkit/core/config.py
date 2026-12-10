"""Configuration models, validation, and settings management for DistillKit."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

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
    base_url: str | None = None
    api_key_env: str | None = None
    api_key: str | None = Field(default=None, exclude=True)
    timeout_seconds: float = Field(default=120.0, gt=0)
    max_retries: int = Field(default=3, ge=0, le=10)
    retry_delay_seconds: float = Field(default=2.0, ge=0)
    context_length: int = Field(default=4096, ge=256)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    max_tokens: int = Field(default=2048, ge=64)
    # Custom HTTP provider fields
    method: str = "POST"
    headers: dict[str, str] = Field(default_factory=dict)
    request_mapping: dict[str, Any] = Field(default_factory=dict)
    response_mapping: dict[str, str] = Field(default_factory=dict)
    # Hugging Face specific fields
    device: str = "auto"
    torch_dtype: str = "auto"
    local_only: bool = False

    def resolve_api_key(self) -> str | None:
        """Resolve API key from environment variable or direct value."""
        if self.api_key_env:
            return os.environ.get(self.api_key_env)
        return self.api_key


class ExecutionConfig(BaseModel):
    """Concurrency, retry, and deduplication settings for batch execution."""

    max_concurrent_requests: int = Field(default=1, ge=1, le=32)
    max_retries: int = Field(default=3, ge=0, le=10)
    request_timeout_seconds: float = Field(default=120.0, gt=0)
    retry_delay_seconds: float = Field(default=2.0, ge=0)
    similarity_threshold: float = Field(default=0.85, ge=0.0, le=1.0)
    enable_similarity_dedup: bool = True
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
    fallback_models: list[str] = Field(default_factory=list)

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

    def domain_slug(self) -> str:
        """Return a filesystem-safe slug for the domain name."""
        slug = "".join(c.lower() if c.isalnum() else "_" for c in self.domain).strip("_")
        while "__" in slug:
            slug = slug.replace("__", "_")
        return slug or "custom_domain"

    def preview_summary(self) -> str:
        """Render the human-readable configuration confirmation summary."""
        q_types = "\n".join(f"- {qt.value}" for qt in self.question_types)
        formats = "\n".join(f"- {fmt.value.upper()}" for fmt in self.output_formats)
        return (
            "DISTILLKIT GENERATION CONFIGURATION\n\n"
            f"Domain: {self.domain}\n\n"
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
