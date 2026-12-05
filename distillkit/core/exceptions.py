"""Structured exception hierarchy for DistillKit."""

from __future__ import annotations


class DistillKitError(Exception):
    """Base exception for all DistillKit errors."""

    def __init__(self, message: str, *, details: dict | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.details = details or {}


class ConfigurationError(DistillKitError):
    """Raised when configuration or user input is invalid."""


class ProviderConnectionError(DistillKitError):
    """Raised when connecting to a model provider fails."""


class ModelUnavailableError(DistillKitError):
    """Raised when a requested model is not installed or cannot be loaded."""


class ModelGenerationError(DistillKitError):
    """Raised when model inference fails or times out."""


class QuestionValidationError(DistillKitError):
    """Raised when generated questions fail schema, count, or quality validation."""


class AnswerValidationError(DistillKitError):
    """Raised when a generated answer fails validation or ID matching."""


class BatchExecutionError(DistillKitError):
    """Raised when batch orchestration encounters an unrecoverable error."""


class DatasetStorageError(DistillKitError):
    """Raised when reading, writing, or exporting dataset files fails."""


class SecurityError(DistillKitError):
    """Raised when a security policy (e.g., path traversal, SSRF) is violated."""
