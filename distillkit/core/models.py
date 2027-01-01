"""Core domain models, enums, and state definitions for DistillKit."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


def utc_now() -> datetime:
    """Return the current timezone-aware UTC timestamp."""
    return datetime.now(timezone.utc)


class JobStatus(str, Enum):
    """Lifecycle states for a dataset generation job."""

    CREATED = "CREATED"
    CONFIGURED = "CONFIGURED"
    RUNNING = "RUNNING"
    PAUSED = "PAUSED"
    STOPPING = "STOPPING"
    STOPPED = "STOPPED"
    COMPLETED = "COMPLETED"
    COMPLETED_WITH_ERRORS = "COMPLETED_WITH_ERRORS"
    FAILED = "FAILED"


class BatchStatus(str, Enum):
    """Lifecycle states for an individual batch."""

    PENDING = "PENDING"
    GENERATING_QUESTIONS = "GENERATING_QUESTIONS"
    VALIDATING_QUESTIONS = "VALIDATING_QUESTIONS"
    GENERATING_ANSWERS = "GENERATING_ANSWERS"
    VALIDATING_ANSWERS = "VALIDATING_ANSWERS"
    SAVING = "SAVING"
    COMPLETED = "COMPLETED"
    COMPLETED_WITH_ERRORS = "COMPLETED_WITH_ERRORS"
    FAILED = "FAILED"


class SetStatus(str, Enum):
    """Lifecycle states for a question set inside a batch."""

    PENDING = "PENDING"
    GENERATING_QUESTIONS = "GENERATING_QUESTIONS"
    GENERATING_ANSWERS = "GENERATING_ANSWERS"
    COMPLETED = "COMPLETED"
    COMPLETED_WITH_ERRORS = "COMPLETED_WITH_ERRORS"
    FAILED = "FAILED"


class RecordStatus(str, Enum):
    """Status of an individual question-answer record."""

    PENDING = "pending"
    COMPLETED = "completed"
    FAILED = "failed"
    REJECTED = "rejected"


class DifficultyLevel(str, Enum):
    """Supported question difficulty levels."""

    BEGINNER = "beginner"
    INTERMEDIATE = "intermediate"
    ADVANCED = "advanced"
    EXPERT = "expert"


class QuestionType(str, Enum):
    """Supported synthetic question types."""

    CONCEPTUAL = "conceptual"
    TECHNICAL = "technical"
    PRACTICAL = "practical"
    SCENARIO_BASED = "scenario_based"
    PROBLEM_SOLVING = "problem_solving"
    ANALYTICAL = "analytical"
    APPLICATION_BASED = "application_based"
    RESEARCH_ORIENTED = "research_oriented"
    MULTIPLE_CHOICE = "multiple_choice"
    CODING = "coding"
    MATHEMATICAL = "mathematical"


class OutputFormat(str, Enum):
    """Supported dataset export formats."""

    JSON = "json"
    JSONL = "jsonl"


class ModelInfo(BaseModel):
    """Metadata describing a discovered model."""

    name: str
    identifier: str
    provider: str
    available: bool = True
    context_window: int | None = None
    size_bytes: int | None = None
    family: str | None = None
    details: dict[str, Any] = Field(default_factory=dict)


class GeneratedQuestion(BaseModel):
    """A single generated question validated by Pydantic."""

    question_id: str = Field(min_length=1)
    question: str = Field(min_length=5)
    type: str = Field(min_length=1)
    difficulty: str = Field(min_length=1)
    source_reference: str | None = None


class QuestionBatchResponse(BaseModel):
    """Structured response expected from the question generator."""

    questions: list[GeneratedQuestion]


class GeneratedAnswer(BaseModel):
    """A single generated answer validated by Pydantic."""

    question_id: str = Field(min_length=1)
    answer: str = Field(min_length=1)
    status: str = "completed"
    teacher_model: str | None = None


class DatasetRecord(BaseModel):
    """A complete question-answer record stored in batch and final datasets."""

    id: str
    domain: str
    batch: int
    set: int
    question: str
    answer: str = ""
    difficulty: str
    question_type: str
    teacher_model: str
    status: RecordStatus = RecordStatus.PENDING
    retry_count: int = 0
    error_message: str | None = None
    source_reference: str | None = None
    created_at: datetime = Field(default_factory=utc_now)


class JobMetadata(BaseModel):
    """Top-level metadata persisted for each generation job."""

    job_id: str
    domain: str
    model: str
    provider: str
    total_batches: int
    sets_per_batch: int = 10
    questions_per_set: int
    total_sets: int
    total_questions: int
    completed_questions: int = 0
    failed_questions: int = 0
    status: JobStatus = JobStatus.CREATED
    output_dir: str
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)


class TokenUsage(BaseModel):
    """Known token sums and how many generation responses reported each counter."""

    responses: int = 0
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    prompt_responses: int = 0
    completion_responses: int = 0


class DatasetStatistics(BaseModel):
    """Aggregated quality and execution statistics for a job."""

    job_id: str
    domain: str
    total_questions_generated: int = 0
    total_answers_generated: int = 0
    completed_records: int = 0
    failed_records: int = 0
    duplicate_questions_rejected: int = 0
    retry_count: int = 0
    average_question_length: float = 0.0
    average_answer_length: float = 0.0
    total_inference_duration_seconds: float = 0.0
    token_usage: TokenUsage = Field(default_factory=TokenUsage)
    validation_summary: dict[str, Any] = Field(default_factory=dict)
