"""Native Anthropic Messages API provider implementation."""

from __future__ import annotations

import asyncio
import os
import random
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
from distillkit.providers.openai_compat import parse_retry_after
from distillkit.utils.security import redact_secrets

ANTHROPIC_DEFAULT_BASE_URL = "https://api.anthropic.com/v1"
ANTHROPIC_DEFAULT_VERSION = "2023-06-01"
RETRYABLE_STATUS_CODES = frozenset({429, 500, 502, 503, 504, 529})


class AnthropicProvider(BaseModelProvider):
    """Native Anthropic Messages API provider using x-api-key and anthropic-version."""

    name = "anthropic"
    _BASE_BACKOFF_SECONDS = 2.0
    _MAX_BACKOFF_SECONDS = 60.0
    _JITTER_MAX_SECONDS = 1.0

    def __init__(self, config: ProviderConfig | None = None) -> None:
        self.config = config or ProviderConfig(name="anthropic")
        self.base_url = (
            self.config.base_url
            or os.environ.get("ANTHROPIC_BASE_URL", ANTHROPIC_DEFAULT_BASE_URL)
        ).rstrip("/")
        self.anthropic_version = os.environ.get("ANTHROPIC_VERSION", ANTHROPIC_DEFAULT_VERSION)

    def _compute_backoff(self, attempt: int, retry_after: float | None = None) -> float:
        if retry_after is not None:
            base = min(self._MAX_BACKOFF_SECONDS, max(1.0, retry_after))
        else:
            base = min(self._MAX_BACKOFF_SECONDS, self._BASE_BACKOFF_SECONDS * (2**attempt))
        return base + random.uniform(0.0, self._JITTER_MAX_SECONDS)

    def _resolve_key(self) -> str:
        """Resolve Anthropic API key strictly from environment variables."""
        env_var = self.config.api_key_env or "ANTHROPIC_API_KEY"
        return (os.environ.get(env_var) or "").strip()

    def _headers(self) -> dict[str, str]:
        headers = {
            "Content-Type": "application/json",
            "anthropic-version": self.anthropic_version,
        }
        api_key = self._resolve_key()
        if api_key:
            headers["x-api-key"] = api_key
        return headers

    def _client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(
            base_url=self.base_url,
            headers=self._headers(),
            timeout=httpx.Timeout(self.config.timeout_seconds, connect=10.0),
        )

    def _hard_timeout(self) -> float:
        return float(self.config.timeout_seconds) + 5.0

    @staticmethod
    def _messages_to_anthropic(
        messages: list[dict[str, str]],
    ) -> tuple[str | None, list[dict[str, str]]]:
        system_parts: list[str] = []
        converted: list[dict[str, str]] = []
        for msg in messages:
            role = (msg.get("role") or "user").strip().lower()
            text = (msg.get("content") or "").strip()
            if not text:
                continue
            if role == "system":
                system_parts.append(text)
            elif role == "assistant":
                converted.append({"role": "assistant", "content": text})
            else:
                converted.append({"role": "user", "content": text})

        system_prompt = "\n\n".join(system_parts) if system_parts else None
        if not converted:
            fallback = system_prompt or "Generate response."
            converted = [{"role": "user", "content": fallback}]
            system_prompt = None
        return system_prompt, converted

    async def check_connection(self) -> bool:
        try:
            async with self._client() as client:
                resp = await asyncio.wait_for(
                    client.get("/models"), timeout=self._hard_timeout()
                )
                return resp.status_code == 200
        except (httpx.HTTPError, asyncio.TimeoutError):
            return False

    async def list_models(self) -> list[ModelInfo]:
        secret = self._resolve_key()
        secrets = [secret] if secret else []
        try:
            async with self._client() as client:
                resp = await asyncio.wait_for(
                    client.get("/models"), timeout=self._hard_timeout()
                )
                if resp.status_code in (401, 403):
                    raise ProviderConnectionError(
                        f"Authentication failed for {self.base_url} (HTTP {resp.status_code})."
                    )
                resp.raise_for_status()
                data = resp.json()
        except ProviderConnectionError:
            raise
        except (httpx.HTTPError, asyncio.TimeoutError, ValueError) as exc:
            safe_err = redact_secrets(str(exc), secrets)
            raise ProviderConnectionError(
                f"Cannot list Anthropic models from {self.base_url}: {safe_err}"
            ) from exc

        models: list[ModelInfo] = []
        for item in data.get("data", []):
            mid = str(item.get("id", "")).strip()
            if mid:
                models.append(
                    ModelInfo(
                        name=mid,
                        identifier=mid,
                        provider=self.name,
                        available=True,
                        details={
                            "display_name": item.get("display_name"),
                            "created_at": item.get("created_at"),
                        },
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
        mid = model_name.strip()
        if not mid:
            raise ConfigurationError("Model name is required.")

        system_prompt, converted_messages = self._messages_to_anthropic(messages)
        payload: dict[str, Any] = {
            "model": mid,
            "max_tokens": int(max_tokens),
            "temperature": temperature,
            "messages": converted_messages,
        }
        if system_prompt is not None:
            payload["system"] = system_prompt

        start = time.perf_counter()
        secret = self._resolve_key()
        secrets = [secret] if secret else []
        max_retries = max(0, int(self.config.max_retries))
        data: dict[str, Any] | None = None

        for attempt in range(max_retries + 1):
            try:
                async with self._client() as client:
                    resp = await asyncio.wait_for(
                        client.post("/messages", json=payload),
                        timeout=self._hard_timeout(),
                    )

                if resp.status_code == 400:
                    body_text = redact_secrets(resp.text or "", secrets)
                    raise ModelGenerationError(
                        f"Anthropic invalid request for model {mid!r} (HTTP 400): {body_text[:400]}",
                        details={"error_code": "invalid_request", "status_code": 400, "model": mid},
                    )
                if resp.status_code == 404:
                    body_text = redact_secrets(resp.text or "", secrets)
                    raise ModelUnavailableError(
                        f"Model {mid!r} not found at {self.base_url}: {body_text[:300]}"
                    )
                if resp.status_code in (401, 403):
                    raise ProviderConnectionError(
                        f"Authentication failed for {self.base_url} (HTTP {resp.status_code})."
                    )

                if resp.status_code in RETRYABLE_STATUS_CODES:
                    body_text = redact_secrets(resp.text or "", secrets)
                    retry_after = parse_retry_after(resp.headers.get("Retry-After"), body_text)
                    if attempt < max_retries:
                        delay = self._compute_backoff(attempt, retry_after=retry_after)
                        await asyncio.sleep(delay)
                        continue
                    excerpt = body_text.strip().replace("\n", " ")[:400]
                    code = "rate_limit_exhausted" if resp.status_code == 429 else "http_retry_exhausted"
                    raise ModelGenerationError(
                        f"Anthropic request failed after {attempt + 1} attempts "
                        f"(HTTP {resp.status_code}): {excerpt}",
                        details={
                            "error_code": code,
                            "status_code": resp.status_code,
                            "retryable": True,
                            "attempts": attempt + 1,
                            "model": mid,
                        },
                    )

                resp.raise_for_status()
                try:
                    parsed = resp.json()
                except ValueError as exc:
                    raise ModelGenerationError(
                        f"Anthropic returned malformed JSON for model {mid!r}: {redact_secrets(str(exc), secrets)}",
                        details={"error_code": "malformed_json", "model": mid},
                    ) from exc

                if not isinstance(parsed, dict):
                    raise ModelGenerationError(
                        f"Anthropic returned unexpected JSON payload type for model {mid!r}.",
                        details={"error_code": "malformed_json", "model": mid},
                    )

                data = parsed
                break
            except (ModelUnavailableError, ProviderConnectionError, ModelGenerationError):
                raise
            except (asyncio.TimeoutError, httpx.TimeoutException, httpx.TransportError) as exc:
                safe_err = redact_secrets(str(exc) or type(exc).__name__, secrets)
                if attempt < max_retries:
                    delay = self._compute_backoff(attempt)
                    await asyncio.sleep(delay)
                    continue
                raise ModelGenerationError(
                    f"Anthropic request failed after {attempt + 1} attempts: {safe_err}",
                    details={
                        "error_code": "network_retry_exhausted",
                        "retryable": True,
                        "attempts": attempt + 1,
                        "model": mid,
                    },
                ) from exc
            except httpx.HTTPError as exc:
                safe_err = redact_secrets(str(exc), secrets)
                raise ModelGenerationError(f"Anthropic request failed: {safe_err}") from exc

        if data is None:
            raise ModelGenerationError(
                f"Anthropic request failed for model {mid!r} with no response."
            )

        duration = time.perf_counter() - start
        content_blocks = data.get("content") or []
        text_chunks = [
            str(block.get("text", ""))
            for block in content_blocks
            if isinstance(block, dict) and block.get("type") == "text" and block.get("text")
        ]
        content = "".join(text_chunks).strip()
        usage = data.get("usage") or {}

        return ProviderResult(
            content=content,
            model=mid,
            provider=self.name,
            duration_seconds=duration,
            prompt_tokens=usage.get("input_tokens"),
            completion_tokens=usage.get("output_tokens"),
            raw_metadata={
                "stop_reason": data.get("stop_reason"),
                "usage": usage,
            },
        )
