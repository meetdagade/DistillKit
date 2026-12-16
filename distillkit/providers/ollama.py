"""Ollama model provider implementation."""

from __future__ import annotations

import json
import re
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


class OllamaProvider(BaseModelProvider):
    """Provider adapter for local or remote Ollama servers."""

    name = "ollama"

    def __init__(self, config: ProviderConfig | None = None) -> None:
        self.config = config or ProviderConfig(name="ollama")
        self.base_url = (self.config.base_url or "http://localhost:11434").rstrip("/")

    def _client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(
            base_url=self.base_url,
            timeout=httpx.Timeout(self.config.timeout_seconds, connect=10.0),
        )

    async def check_connection(self) -> bool:
        try:
            async with self._client() as client:
                resp = await client.get("/api/tags")
                return resp.status_code == 200
        except httpx.HTTPError:
            return False

    async def list_models(self) -> list[ModelInfo]:
        try:
            async with self._client() as client:
                resp = await client.get("/api/tags")
                resp.raise_for_status()
                data = resp.json()
        except httpx.HTTPError as exc:
            raise ProviderConnectionError(
                f"Cannot connect to Ollama at {self.base_url}: {exc}"
            ) from exc

        models: list[ModelInfo] = []
        for item in data.get("models", []):
            name = item.get("name", "")
            details = item.get("details", {})
            models.append(
                ModelInfo(
                    name=name,
                    identifier=name,
                    provider=self.name,
                    available=True,
                    size_bytes=item.get("size"),
                    family=details.get("family"),
                    details=details,
                )
            )
        return models

    async def get_model_details(self, model_name: str) -> dict[str, Any]:
        """Query /api/show for context window and parameter details."""
        try:
            async with self._client() as client:
                resp = await client.post("/api/show", json={"model": model_name})
                if resp.status_code == 404:
                    raise ModelUnavailableError(f"Ollama model {model_name!r} is not installed.")
                resp.raise_for_status()
                return resp.json()
        except httpx.HTTPError as exc:
            raise ProviderConnectionError(f"Ollama /api/show failed: {exc}") from exc

    async def pull_model(self, model_name: str, *, confirm: bool = False) -> dict[str, Any]:
        """Pull a missing Ollama model. Requires explicit confirm=True."""
        if not confirm:
            raise ConfigurationError(
                f"Refusing to pull Ollama model {model_name!r} without explicit user confirmation (confirm=True)."
            )
        try:
            async with self._client() as client:
                resp = await client.post(
                    "/api/pull",
                    json={"model": model_name, "stream": False},
                    timeout=httpx.Timeout(600.0, connect=10.0),
                )
                resp.raise_for_status()
                return resp.json()
        except httpx.HTTPError as exc:
            raise ModelUnavailableError(
                f"Failed to pull Ollama model {model_name!r}: {exc}"
            ) from exc

    async def load_model(self, model_name: str) -> None:
        """Warm/load the model into Ollama memory."""
        info = await self.check_model_available(model_name)
        if info is None:
            raise ModelUnavailableError(
                f"Model {model_name!r} is not available in Ollama. Pull it first with confirmation."
            )
        keep_alive = self.config.keep_alive if self.config.keep_alive is not None else "10m"
        try:
            async with self._client() as client:
                resp = await client.post(
                    "/api/chat",
                    json={"model": model_name, "messages": [], "keep_alive": keep_alive},
                )
                resp.raise_for_status()
        except httpx.HTTPError as exc:
            raise ModelGenerationError(f"Failed to load Ollama model {model_name!r}: {exc}") from exc

    async def unload_model(self, model_name: str) -> None:
        """Unload a model from Ollama memory by setting keep_alive to 0."""
        try:
            async with self._client() as client:
                resp = await client.post(
                    "/api/chat",
                    json={"model": model_name, "messages": [], "keep_alive": 0},
                )
                resp.raise_for_status()
        except httpx.HTTPError:
            # Unload is best-effort
            pass

    @staticmethod
    def _clean_content(text: str) -> str:
        return re.sub(r"<think>[\s\S]*?</think>", "", text, flags=re.IGNORECASE).strip()

    async def generate(
        self,
        model_name: str,
        messages: list[dict[str, str]],
        temperature: float = 0.7,
        max_tokens: int = 2048,
        **kwargs: Any,
    ) -> ProviderResult:
        stream = bool(kwargs.get("stream", False))
        context_length = int(kwargs.get("context_length", self.config.context_length))
        payload: dict[str, Any] = {
            "model": model_name,
            "messages": messages,
            "stream": stream,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
                "num_ctx": context_length,
            },
        }
        keep_alive = kwargs.get("keep_alive", self.config.keep_alive)
        if keep_alive is not None:
            payload["keep_alive"] = keep_alive
        think = kwargs.get("think", self.config.think)
        if think is not None:
            payload["think"] = bool(think)
        if kwargs.get("json_mode"):
            payload["format"] = "json"

        start = time.perf_counter()
        try:
            async with self._client() as client:
                if not stream:
                    resp = await client.post("/api/chat", json=payload)
                    if resp.status_code == 404:
                        raise ModelUnavailableError(
                            f"Ollama model {model_name!r} not found."
                        )
                    resp.raise_for_status()
                    data = resp.json()
                    msg = data.get("message", {})
                    content = self._clean_content(msg.get("content", ""))
                    duration = time.perf_counter() - start
                    meta: dict[str, Any] = {"done_reason": data.get("done_reason")}
                    if msg.get("thinking"):
                        meta["thinking_present"] = True
                    return ProviderResult(
                        content=content,
                        model=model_name,
                        provider=self.name,
                        duration_seconds=duration,
                        prompt_tokens=data.get("prompt_eval_count"),
                        completion_tokens=data.get("eval_count"),
                        raw_metadata=meta,
                    )

                chunks: list[str] = []
                last_meta: dict[str, Any] = {}
                async with client.stream("POST", "/api/chat", json=payload) as resp:
                    if resp.status_code == 404:
                        raise ModelUnavailableError(
                            f"Ollama model {model_name!r} not found."
                        )
                    resp.raise_for_status()
                    async for line in resp.aiter_lines():
                        if not line:
                            continue
                        obj = json.loads(line)
                        part = obj.get("message", {}).get("content", "")
                        if part:
                            chunks.append(part)
                        if obj.get("done"):
                            last_meta = obj
                duration = time.perf_counter() - start
                return ProviderResult(
                    content=self._clean_content("".join(chunks)),
                    model=model_name,
                    provider=self.name,
                    duration_seconds=duration,
                    prompt_tokens=last_meta.get("prompt_eval_count"),
                    completion_tokens=last_meta.get("eval_count"),
                    raw_metadata={"done_reason": last_meta.get("done_reason")},
                )
        except ModelUnavailableError:
            raise
        except httpx.TimeoutException as exc:
            raise ModelGenerationError(
                f"Ollama request timed out after {self.config.timeout_seconds}s: {exc}"
            ) from exc
        except httpx.HTTPError as exc:
            raise ModelGenerationError(f"Ollama generation error: {exc}") from exc
