"""Native Google Gemini REST API provider implementation (supports AI Studio AQ. keys)."""

from __future__ import annotations

import asyncio
import os
import random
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
from distillkit.providers.openai_compat import parse_retry_after
from distillkit.utils.security import redact_secrets

GEMINI_DEFAULT_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
RETRYABLE_STATUS_CODES = frozenset({429, 500, 502, 503, 504})

_GEMINI_DAILY_QUOTA_RE = re.compile(
    r"(DAILY_QUOTA_EXHAUSTED|daily_quota_exhausted|PerDay|RequestsPerDay|TokensPerDay|"
    r"\bTPD\b|\bRPD\b|tokens per day|requests per day|daily limit|daily quota)",
    re.IGNORECASE,
)
_GEMINI_RETRY_DELAY_RE = re.compile(r'"retryDelay"\s*:\s*"(\d+(?:\.\d+)?)s"', re.IGNORECASE)


def parse_gemini_retry_after(header_value: str | None, body_text: str = "") -> float | None:
    """Extract retry delay seconds from headers or Gemini JSON error body."""
    parsed = parse_retry_after(header_value, body_text)
    if parsed is not None:
        return parsed
    if body_text:
        m = _GEMINI_RETRY_DELAY_RE.search(body_text)
        if m:
            try:
                return max(0.0, float(m.group(1)))
            except ValueError:
                pass
    return None


def is_gemini_daily_quota_error(status_code: int, body_text: str) -> bool:
    """Return True when HTTP 429 indicates daily quota exhaustion rather than per-minute limit."""
    if status_code != 429 or not body_text:
        return False
    return bool(_GEMINI_DAILY_QUOTA_RE.search(body_text))


class GeminiProvider(BaseModelProvider):
    """Native Gemini REST provider using x-goog-api-key and generateContent."""

    name = "gemini"
    _BASE_BACKOFF_SECONDS = 2.0
    _MAX_BACKOFF_SECONDS = 60.0
    _JITTER_MAX_SECONDS = 1.0

    def __init__(self, config: ProviderConfig | None = None) -> None:
        self.config = config or ProviderConfig(name="gemini")
        self.base_url = (
            self.config.base_url
            or os.environ.get("GEMINI_BASE_URL", GEMINI_DEFAULT_BASE_URL)
        ).rstrip("/")

    def _compute_backoff(self, attempt: int, retry_after: float | None = None) -> float:
        if retry_after is not None:
            base = min(self._MAX_BACKOFF_SECONDS, max(1.0, retry_after))
        else:
            base = min(self._MAX_BACKOFF_SECONDS, self._BASE_BACKOFF_SECONDS * (2**attempt))
        return base + random.uniform(0.0, self._JITTER_MAX_SECONDS)

    def _resolve_key(self) -> str:
        return (
            self.config.resolve_api_key()
            or os.environ.get("GEMINI_API_KEY")
            or os.environ.get("GOOGLE_API_KEY")
            or ""
        ).strip()

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        api_key = self._resolve_key()
        if api_key:
            headers["x-goog-api-key"] = api_key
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
    def _normalize_model_id(model_name: str) -> str:
        cleaned = model_name.strip()
        if cleaned.startswith("models/"):
            return cleaned[len("models/") :]
        return cleaned

    @staticmethod
    def _messages_to_gemini(
        messages: list[dict[str, str]],
    ) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
        system_parts: list[str] = []
        contents: list[dict[str, Any]] = []
        for msg in messages:
            role = (msg.get("role") or "user").strip().lower()
            text = (msg.get("content") or "").strip()
            if not text:
                continue
            if role == "system":
                system_parts.append(text)
            elif role == "assistant":
                contents.append({"role": "model", "parts": [{"text": text}]})
            else:
                contents.append({"role": "user", "parts": [{"text": text}]})

        system_instruction = (
            {"parts": [{"text": "\n\n".join(system_parts)}]} if system_parts else None
        )
        if not contents:
            fallback = "\n\n".join(system_parts) or "Generate response."
            contents = [{"role": "user", "parts": [{"text": fallback}]}]
            system_instruction = None
        return system_instruction, contents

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
        except (httpx.HTTPError, asyncio.TimeoutError) as exc:
            safe_err = redact_secrets(str(exc), secrets)
            raise ProviderConnectionError(
                f"Cannot list Gemini models from {self.base_url}: {safe_err}"
            ) from exc

        models: list[ModelInfo] = []
        for item in data.get("models", []):
            raw_name = str(item.get("name", ""))
            mid = self._normalize_model_id(raw_name)
            if mid:
                models.append(
                    ModelInfo(
                        name=mid,
                        identifier=mid,
                        provider=self.name,
                        available=True,
                        details={
                            "displayName": item.get("displayName"),
                            "supportedGenerationMethods": item.get("supportedGenerationMethods"),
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
        mid = self._normalize_model_id(model_name)
        system_instruction, contents = self._messages_to_gemini(messages)

        # Ensure sufficient output headroom when thinking models emit JSON.
        effective_max_tokens = int(max_tokens)
        if kwargs.get("json_mode") and effective_max_tokens < 2048:
            effective_max_tokens = 2048

        gen_config: dict[str, Any] = {
            "temperature": temperature,
            "maxOutputTokens": effective_max_tokens,
        }
        if kwargs.get("json_mode"):
            gen_config["responseMimeType"] = "application/json"

        # Gemini 2.5 models support thinkingBudget=0 to prevent thinking tokens from truncating JSON.
        # Gemini 3.x models reject thinkingBudget=0 with 400 INVALID_ARGUMENT; allow fallback stripping.
        explicit_thinking = kwargs.get("thinking_config")
        if isinstance(explicit_thinking, dict):
            gen_config["thinkingConfig"] = dict(explicit_thinking)
        elif self.config.think is False or mid.startswith("gemini-2.5-"):
            gen_config["thinkingConfig"] = {"thinkingBudget": 0}

        payload: dict[str, Any] = {
            "contents": contents,
            "generationConfig": gen_config,
        }
        if system_instruction is not None:
            payload["systemInstruction"] = system_instruction

        start = time.perf_counter()
        secret = self._resolve_key()
        secrets = [secret] if secret else []
        max_retries = max(0, int(self.config.max_retries))
        data: dict[str, Any] | None = None
        endpoint = f"/models/{mid}:generateContent"

        for attempt in range(max_retries + 1):
            try:
                async with self._client() as client:
                    resp = await asyncio.wait_for(
                        client.post(endpoint, json=payload),
                        timeout=self._hard_timeout(),
                    )

                if resp.status_code == 400:
                    body_text = redact_secrets(resp.text or "", secrets)
                    # Retry once without thinkingConfig if the model rejects it.
                    if "thinkingConfig" in payload.get("generationConfig", {}):
                        payload["generationConfig"].pop("thinkingConfig", None)
                        if attempt < max_retries:
                            continue
                    raise ModelGenerationError(
                        f"Gemini invalid request for model {mid!r} (HTTP 400): {body_text[:400]}",
                        details={"error_code": "invalid_argument", "status_code": 400, "model": mid},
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
                    retry_after = parse_gemini_retry_after(resp.headers.get("Retry-After"), body_text)
                    if is_gemini_daily_quota_error(resp.status_code, body_text):
                        excerpt = body_text.strip().replace("\n", " ")[:400]
                        raise ModelGenerationError(
                            f"[DAILY_QUOTA_EXHAUSTED] Gemini model {mid!r} hit daily quota "
                            f"(HTTP 429): {excerpt}",
                            details={
                                "error_code": "daily_quota_exhausted",
                                "status_code": 429,
                                "retryable": False,
                                "model": mid,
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
                        f"Gemini request failed after {attempt + 1} attempts "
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
                candidate_data = resp.json()

                # Guard against MAX_TOKENS truncation when JSON is requested.
                candidates = candidate_data.get("candidates") or []
                if candidates and candidates[0].get("finishReason") == "MAX_TOKENS":
                    cur_max = int(payload["generationConfig"].get("maxOutputTokens", 2048))
                    if attempt < max_retries and cur_max < 8192:
                        payload["generationConfig"]["maxOutputTokens"] = min(8192, cur_max * 2)
                        await asyncio.sleep(0.5)
                        continue
                    raise ModelGenerationError(
                        f"Gemini response truncated at MAX_TOKENS ({cur_max}) for model {mid!r}.",
                        details={
                            "error_code": "max_tokens_truncated",
                            "retryable": True,
                            "model": mid,
                        },
                    )

                data = candidate_data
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
                    f"Gemini request failed after {attempt + 1} attempts: {safe_err}",
                    details={
                        "error_code": "network_retry_exhausted",
                        "retryable": True,
                        "attempts": attempt + 1,
                        "model": mid,
                    },
                ) from exc
            except httpx.HTTPError as exc:
                safe_err = redact_secrets(str(exc), secrets)
                raise ModelGenerationError(f"Gemini request failed: {safe_err}") from exc

        if data is None:
            raise ModelGenerationError(
                f"Gemini request failed for model {mid!r} with no response."
            )

        duration = time.perf_counter() - start
        candidates = data.get("candidates") or []
        if not candidates:
            feedback = data.get("promptFeedback") or {}
            raise ModelGenerationError(
                f"Gemini returned no candidates (promptFeedback={feedback})."
            )

        parts = candidates[0].get("content", {}).get("parts") or []
        text_chunks = [
            str(p.get("text", ""))
            for p in parts
            if isinstance(p, dict) and not p.get("thought") and p.get("text")
        ]
        content = "".join(text_chunks).strip()
        usage = data.get("usageMetadata") or {}

        return ProviderResult(
            content=content,
            model=mid,
            provider=self.name,
            duration_seconds=duration,
            prompt_tokens=usage.get("promptTokenCount"),
            completion_tokens=usage.get("candidatesTokenCount"),
            raw_metadata={
                "finish_reason": candidates[0].get("finishReason"),
                "usage": usage,
            },
        )
