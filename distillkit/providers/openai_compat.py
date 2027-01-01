"""OpenAI-compatible API provider implementation."""

from __future__ import annotations

import asyncio
import os
import random
import re
import threading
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

RETRYABLE_STATUS_CODES = frozenset({429, 500, 502, 503, 504})
_DAILY_QUOTA_RE = re.compile(
    r"(\bTPD\b|\bRPD\b|tokens per day|requests per day|free-models-per-day|per[- ]day|"
    r"daily limit|daily quota|insufficient_quota|insufficient balance|no resource package)",
    re.IGNORECASE,
)
_TRY_AGAIN_RE = re.compile(
    r"try again in\s*(?:(\d+)h)?(?:(\d+)m)?(\d+(?:\.\d+)?)(ms|s)?",
    re.IGNORECASE,
)


def parse_retry_after(header_value: str | None, body_text: str = "") -> float | None:
    """Parse retry delay in seconds from Retry-After header or provider message."""
    if header_value:
        raw = header_value.strip()
        try:
            return max(0.0, float(raw))
        except ValueError:
            pass
    if body_text:
        match = _TRY_AGAIN_RE.search(body_text)
        if match:
            hours = float(match.group(1) or 0)
            minutes = float(match.group(2) or 0)
            val = float(match.group(3))
            unit = (match.group(4) or "s").lower()
            if unit == "ms":
                seconds = val / 1000.0
            else:
                seconds = hours * 3600.0 + minutes * 60.0 + val
            return max(0.0, seconds)
    return None


def is_daily_quota_error(status_code: int, body_text: str) -> bool:
    """Return True when an HTTP 429 indicates daily quota exhaustion (TPD/RPD)."""
    if status_code != 429 or not body_text:
        return False
    return bool(_DAILY_QUOTA_RE.search(body_text))


class OpenAICompatibleProvider(BaseModelProvider):
    """Provider adapter for OpenAI-compatible chat completion APIs."""

    name = "openai_compatible"
    _BASE_BACKOFF_SECONDS = 1.0
    _MAX_BACKOFF_SECONDS = 60.0
    _JITTER_MAX_SECONDS = 0.5
    _RATE_LIMIT_LOCK = threading.Lock()
    _NEXT_ALLOWED_AT: dict[str, float] = {}

    def __init__(self, config: ProviderConfig | None = None) -> None:
        self.config = config or ProviderConfig(name="openai_compatible")
        if self.config.preset == "lm_studio":
            default_url = os.environ.get("LM_STUDIO_BASE_URL") or "http://localhost:1234/v1"
            if not self.config.api_key_env and self.config.api_key is None:
                self.config = self.config.model_copy(update={"api_key_env": "LM_STUDIO_API_KEY"})
        else:
            default_url = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
        self.base_url = (self.config.base_url or default_url).rstrip("/")

    def _compute_backoff(self, attempt: int, retry_after: float | None = None) -> float:
        if retry_after is not None:
            base = min(self._MAX_BACKOFF_SECONDS, max(0.0, retry_after))
        else:
            base = min(self._MAX_BACKOFF_SECONDS, self._BASE_BACKOFF_SECONDS * (2**attempt))
        return base + random.uniform(0.0, self._JITTER_MAX_SECONDS)

    def _headers(self) -> dict[str, str]:
        api_key = self.config.resolve_api_key()
        if not api_key and self.config.preset is None:
            api_key = os.environ.get("OPENAI_API_KEY")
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

    def _hard_timeout(self) -> float:
        return float(self.config.timeout_seconds) + 5.0

    async def _respect_rpm_pacing(self) -> None:
        interval = float(getattr(self.config, "min_request_interval_seconds", 0.0) or 0.0)
        if interval <= 0.0:
            return
        bucket = f"{self.base_url}|{self.config.api_key_env or 'default'}"
        wait_s = 0.0
        with self._RATE_LIMIT_LOCK:
            now = time.monotonic()
            next_at = self._NEXT_ALLOWED_AT.get(bucket, 0.0)
            if now < next_at:
                wait_s = next_at - now
                self._NEXT_ALLOWED_AT[bucket] = next_at + interval
            else:
                self._NEXT_ALLOWED_AT[bucket] = now + interval
        if wait_s > 0.0:
            await asyncio.sleep(wait_s)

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
        try:
            async with self._client() as client:
                resp = await asyncio.wait_for(
                    client.get("/models"), timeout=self._hard_timeout()
                )
                resp.raise_for_status()
                data = resp.json()
        except (httpx.HTTPError, asyncio.TimeoutError) as exc:
            safe_err = redact_secrets(str(exc) or type(exc).__name__, [self.config.resolve_api_key() or ""])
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
        if self.config.think is False and (
            "api.z.ai" in self.base_url or "bigmodel.cn" in self.base_url
        ):
            payload["thinking"] = {"type": "disabled"}

        start = time.perf_counter()
        secret = self.config.resolve_api_key() or ""
        secrets = [secret] if secret else []
        max_retries = max(0, int(self.config.max_retries))
        data: dict[str, Any] | None = None

        for attempt in range(max_retries + 1):
            try:
                await self._respect_rpm_pacing()
                async with self._client() as client:
                    resp = await asyncio.wait_for(
                        client.post("/chat/completions", json=payload),
                        timeout=self._hard_timeout(),
                    )

                if resp.status_code == 404:
                    raise ModelUnavailableError(
                        f"Model {model_name!r} not found at {self.base_url}."
                    )
                if resp.status_code in (401, 403):
                    raise ProviderConnectionError(
                        f"Authentication failed for {self.base_url} (HTTP {resp.status_code})."
                    )
                if resp.status_code == 402:
                    body_text = redact_secrets(resp.text or "", secrets)
                    raise ModelGenerationError(
                        f"[DAILY_QUOTA_EXHAUSTED] Insufficient balance/credits for model {model_name!r} "
                        f"(HTTP 402): {body_text[:300]}",
                        details={
                            "error_code": "insufficient_balance",
                            "status_code": 402,
                            "retryable": False,
                            "model": model_name,
                        },
                    )

                if resp.status_code == 400 and "thinking" in payload:
                    body_text = redact_secrets(resp.text or "", secrets)
                    if "thinking" in body_text.lower():
                        payload.pop("thinking", None)
                        if attempt < max_retries:
                            continue
                if resp.status_code in RETRYABLE_STATUS_CODES:
                    body_text = redact_secrets(resp.text or "", secrets)
                    retry_after = parse_retry_after(resp.headers.get("Retry-After"), body_text)
                    if is_daily_quota_error(resp.status_code, body_text):
                        excerpt = body_text.strip().replace("\n", " ")[:400]
                        raise ModelGenerationError(
                            f"[DAILY_QUOTA_EXHAUSTED] Model {model_name!r} hit daily quota "
                            f"(HTTP 429): {excerpt}",
                            details={
                                "error_code": "daily_quota_exhausted",
                                "status_code": 429,
                                "retryable": False,
                                "model": model_name,
                                "retry_after_seconds": retry_after,
                            },
                        )
                    if attempt < max_retries:
                        delay = self._compute_backoff(attempt, retry_after=retry_after)
                        await asyncio.sleep(delay)
                        continue
                    excerpt = body_text.strip().replace("\n", " ")[:400]
                    code = "rate_limit_exhausted" if resp.status_code == 429 else "http_retry_exhausted"
                    raise ModelGenerationError(
                        f"OpenAI-compatible request failed after {attempt + 1} attempts "
                        f"(HTTP {resp.status_code}): {excerpt}",
                        details={
                            "error_code": code,
                            "status_code": resp.status_code,
                            "retryable": True,
                            "attempts": attempt + 1,
                            "model": model_name,
                        },
                    )

                resp.raise_for_status()
                data = resp.json()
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
                    f"OpenAI-compatible request failed after {attempt + 1} attempts: {safe_err}",
                    details={
                        "error_code": "network_retry_exhausted",
                        "retryable": True,
                        "attempts": attempt + 1,
                        "model": model_name,
                    },
                ) from exc
            except httpx.HTTPError as exc:
                safe_err = redact_secrets(str(exc), secrets)
                raise ModelGenerationError(
                    f"OpenAI-compatible request failed: {safe_err}"
                ) from exc

        if data is None:
            raise ModelGenerationError(
                f"OpenAI-compatible request failed for model {model_name!r} with no response."
            )

        duration = time.perf_counter() - start
        choices = data.get("choices", [])
        if not choices:
            raise ModelGenerationError("Provider returned empty choices list.")
        content = choices[0].get("message", {}).get("content") or ""
        usage = data.get("usage") or {}
        return ProviderResult(
            content=content,
            model=model_name,
            provider=self.name,
            duration_seconds=duration,
            prompt_tokens=usage.get("prompt_tokens"),
            completion_tokens=usage.get("completion_tokens"),
            raw_metadata={"finish_reason": choices[0].get("finish_reason")},
        )
