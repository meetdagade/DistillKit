"""OpenAI-compatible API provider implementation."""

from __future__ import annotations

import os
import time
from typing import Any

import httpx

from distillkit.core.config import ProviderConfig
from distillkit.core.exceptions import (
    ConfigurationError,
    ModelGenerationError,
    ModelUnavailableError,
    ProviderConnectionError,
)
from distillkit.core.models import ModelInfo
from distillkit.providers.base import BaseModelProvider, ProviderResult
from distillkit.utils.security import redact_secrets


class OpenAICompatibleProvider(BaseModelProvider):
    """Provider adapter for OpenAI-compatible chat completion APIs."""

    name = "openai_compatible"

    def __init__(self, config: ProviderConfig | None = None) -> None:
        self.config = config or ProviderConfig(name="openai_compatible")
        self.base_url = (
            self.config.base_url
            or os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
        ).rstrip("/")

    def _headers(self) -> dict[str, str]:
        api_key = self.config.resolve_api_key() or os.environ.get("OPENAI_API_KEY")
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        return headers

    def _client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(
            base_url=self.base_url,
            headers=self._headers(),
            timeout=httpx.Timeout(self.config.timeout_seconds, connect=10.0),
        )

    async def check_connection(self) -> bool:
        try:
            async with self._client() as client:
                resp = await client.get("/models")
                return resp.status_code == 200
        except httpx.HTTPError:
            return False

    async def list_models(self) -> list[ModelInfo]:
        try:
            async with self._client() as client:
                resp = await client.get("/models")
                resp.raise_for_status()
                data = resp.json()
        except httpx.HTTPError as exc:
            safe_err = redact_secrets(str(exc), [self.config.resolve_api_key() or ""])
            raise ProviderConnectionError(
                f"Cannot list models from {self.base_url}: {safe_err}"
            ) from exc

        models: list[ModelInfo] = []
        for item in data.get("data", []):
            mid = item.get("id", "")
            if mid:
                models.append(
                    ModelInfo(
                        name=mid,
                        identifier=mid,
                        provider=self.name,
                        available=True,
                        details={"owned_by": item.get("owned_by")},
                    )
                )
        return models

    async def load_model(self, model_name: str) -> None:
        if not model_name:
            raise ConfigurationError("Model name is required.")

    async def unload_model(self, model_name: str) -> None:
        return None

    async def generate(
        self,
        model_name: str,
        messages: list[dict[str, str]],
        temperature: float = 0.7,
        max_tokens: int = 2048,
        **kwargs: Any,
    ) -> ProviderResult:
        payload: dict[str, Any] = {
            "model": model_name,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if kwargs.get("json_mode"):
            payload["response_format"] = {"type": "json_object"}

        start = time.perf_counter()
        secret = self.config.resolve_api_key() or ""
        try:
            async with self._client() as client:
                resp = await client.post("/chat/completions", json=payload)
                if resp.status_code == 404:
                    raise ModelUnavailableError(f"Model {model_name!r} not found at {self.base_url}.")
                if resp.status_code in (401, 403):
                    raise ProviderConnectionError(
                        f"Authentication failed for {self.base_url} (HTTP {resp.status_code})."
                    )
                resp.raise_for_status()
                data = resp.json()
        except (ModelUnavailableError, ProviderConnectionError):
            raise
        except httpx.TimeoutException as exc:
            raise ModelGenerationError(f"OpenAI-compatible request timed out: {exc}") from exc
        except httpx.HTTPError as exc:
            raise ModelGenerationError(
                f"OpenAI-compatible request failed: {redact_secrets(str(exc), [secret])}"
            ) from exc

        duration = time.perf_counter() - start
        choices = data.get("choices", [])
        if not choices:
            raise ModelGenerationError("Provider returned empty choices list.")
        content = choices[0].get("message", {}).get("content", "")
        usage = data.get("usage", {})
        return ProviderResult(
            content=content,
            model=model_name,
            provider=self.name,
            duration_seconds=duration,
            prompt_tokens=usage.get("prompt_tokens"),
            completion_tokens=usage.get("completion_tokens"),
            raw_metadata={"finish_reason": choices[0].get("finish_reason")},
        )
