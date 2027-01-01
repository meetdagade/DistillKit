"""Custom HTTP endpoint provider with configurable request/response mapping."""

from __future__ import annotations

import asyncio
import os
import re
import time
from typing import Any

import httpx

from distillkit.core.config import ProviderConfig
from distillkit.core.exceptions import (
    ConfigurationError,
    ModelGenerationError,
    ProviderConnectionError,
    SecurityError,
)
from distillkit.core.models import ModelInfo
from distillkit.providers.base import BaseModelProvider, ProviderResult
from distillkit.utils.security import redact_secrets, validate_http_url

_ENV_VAR_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


def _resolve_env_placeholders(value: str) -> tuple[str, list[str]]:
    secrets: list[str] = []

    def _repl(match: re.Match[str]) -> str:
        var_name = match.group(1)
        resolved = os.environ.get(var_name, "")
        if resolved:
            secrets.append(resolved)
        return resolved

    return _ENV_VAR_RE.sub(_repl, value), secrets


def _extract_path(data: Any, path: str) -> Any:
    """Extract a nested value from JSON using dot-separated keys/indices."""
    current = data
    for part in path.split("."):
        if isinstance(current, dict):
            if part not in current:
                raise ModelGenerationError(
                    f"Response mapping path {path!r} missing key {part!r}."
                )
            current = current[part]
        elif isinstance(current, list):
            try:
                idx = int(part)
                current = current[idx]
            except (ValueError, IndexError) as exc:
                raise ModelGenerationError(
                    f"Response mapping path {path!r} invalid list index {part!r}."
                ) from exc
        else:
            raise ModelGenerationError(
                f"Response mapping path {path!r} cannot traverse {type(current).__name__}."
            )
    return current


def _render_template(template: Any, variables: dict[str, Any]) -> Any:
    """Recursively substitute {{var}} placeholders inside a dict/list/str payload."""
    if isinstance(template, dict):
        return {k: _render_template(v, variables) for k, v in template.items()}
    if isinstance(template, list):
        return [_render_template(item, variables) for item in template]
    if isinstance(template, str):
        for key, val in variables.items():
            placeholder = f"{{{{{key}}}}}"
            if template == placeholder:
                return val
            if placeholder in template:
                template = template.replace(placeholder, str(val))
        return template
    return template


class CustomHTTPProvider(BaseModelProvider):
    """Configurable HTTP provider supporting arbitrary request/response JSON schemas."""

    name = "custom_http"

    def __init__(
        self,
        config: ProviderConfig,
        *,
        allow_private_network: bool = False,
    ) -> None:
        if not config.base_url:
            raise ConfigurationError("CustomHTTPProvider requires `base_url` (endpoint URL).")
        validate_http_url(config.base_url, allow_private_network=allow_private_network)
        self.config = config
        self.endpoint = config.base_url
        self.allow_private_network = allow_private_network

    def _build_headers(self) -> tuple[dict[str, str], list[str]]:
        headers: dict[str, str] = {"Content-Type": "application/json"}
        secrets: list[str] = []
        for k, v in self.config.headers.items():
            resolved, found = _resolve_env_placeholders(v)
            headers[k] = resolved
            secrets.extend(found)
        api_key = self.config.resolve_api_key()
        if api_key and "Authorization" not in headers:
            headers["Authorization"] = f"Bearer {api_key}"
            secrets.append(api_key)
        return headers, secrets

    async def check_connection(self) -> bool:
        try:
            validate_http_url(self.endpoint, allow_private_network=self.allow_private_network)
            return True
        except Exception:
            return False

    async def list_models(self) -> list[ModelInfo]:
        return []

    async def load_model(self, model_name: str) -> None:
        return None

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
        prompt = "\n".join(f"{m['role'].upper()}: {m['content']}" for m in messages)
        variables = {
            "prompt": prompt,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "model": model_name,
        }
        mapping = self.config.request_mapping or {
            "model": "{{model}}",
            "prompt": "{{prompt}}",
            "temperature": "{{temperature}}",
            "max_tokens": "{{max_tokens}}",
        }
        payload = _render_template(mapping, variables)
        headers, secrets = self._build_headers()
        answer_path = self.config.response_mapping.get("answer", "output")
        method = self.config.method.upper()

        last_exc: Exception | None = None
        for attempt in range(self.config.max_retries + 1):
            start = time.perf_counter()
            try:
                async with httpx.AsyncClient(
                    timeout=httpx.Timeout(self.config.timeout_seconds, connect=10.0),
                    follow_redirects=False,
                ) as client:
                    resp = await client.request(
                        method, self.endpoint, headers=headers, json=payload
                    )
                    if resp.status_code in (301, 302, 303, 307, 308):
                        location = resp.headers.get("Location", "")
                        if not self.allow_private_network:
                            raise SecurityError(
                                f"Automatic redirect blocked by SSRF policy (HTTP {resp.status_code} -> {location!r})."
                            )
                        raise ModelGenerationError(
                            f"Custom HTTP endpoint returned unsupported redirect (HTTP {resp.status_code})."
                        )
                    if resp.status_code in (401, 403):
                        raise ProviderConnectionError(
                            f"Custom HTTP authentication failed (HTTP {resp.status_code})."
                        )
                    resp.raise_for_status()
                    data = resp.json()
                answer = _extract_path(data, answer_path)
                return ProviderResult(
                    content=str(answer),
                    model=model_name,
                    provider=self.name,
                    duration_seconds=time.perf_counter() - start,
                )
            except (ProviderConnectionError, SecurityError):
                raise
            except (httpx.HTTPError, ValueError) as exc:
                last_exc = exc
                if attempt < self.config.max_retries:
                    await asyncio.sleep(self.config.retry_delay_seconds)
                    continue
                break

        safe_msg = redact_secrets(str(last_exc), secrets)
        raise ModelGenerationError(f"Custom HTTP generation failed: {safe_msg}")
