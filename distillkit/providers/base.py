"""Base model provider abstraction for DistillKit."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from pydantic import BaseModel, Field

from distillkit.core.models import ModelInfo


class ProviderResult(BaseModel):
    """Normalized response returned by any model provider."""

    content: str
    model: str
    provider: str
    duration_seconds: float = 0.0
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    raw_metadata: dict[str, Any] = Field(default_factory=dict)


class BaseModelProvider(ABC):
    """Abstract base class for local and remote LLM providers."""

    name: str = "base"

    @abstractmethod
    async def list_models(self) -> list[ModelInfo]:
        """Discover available models from this provider."""
        raise NotImplementedError

    @abstractmethod
    async def check_connection(self) -> bool:
        """Verify that the provider endpoint or runtime is reachable."""
        raise NotImplementedError

    @abstractmethod
    async def load_model(self, model_name: str) -> None:
        """Prepare or load a model into memory if supported."""
        raise NotImplementedError

    @abstractmethod
    async def generate(
        self,
        model_name: str,
        messages: list[dict[str, str]],
        temperature: float = 0.7,
        max_tokens: int = 2048,
        **kwargs: Any,
    ) -> ProviderResult:
        """Run chat/text generation and return a normalized ProviderResult."""
        raise NotImplementedError

    @abstractmethod
    async def unload_model(self, model_name: str) -> None:
        """Unload a model from memory if supported."""
        raise NotImplementedError

    async def check_model_available(self, model_name: str) -> ModelInfo | None:
        """Return ModelInfo if the model is available, else None."""
        models = await self.list_models()
        for m in models:
            if m.name == model_name or m.identifier == model_name:
                return m
        return None
