"""Unit tests for Episode 2: model providers and registry."""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

from distillkit.core.config import ProviderConfig
from distillkit.core.exceptions import (
    ConfigurationError,
    ModelGenerationError,
    ModelUnavailableError,
    ProviderConnectionError,
    SecurityError,
)
from distillkit.providers import (
    CustomHTTPProvider,
    HuggingFaceProvider,
    ModelRegistry,
    OllamaProvider,
    OpenAICompatibleProvider,
)
from distillkit.providers.openai_compat import is_daily_quota_error, parse_retry_after


def _mock_async_client(handler: Any):
    transport = httpx.MockTransport(handler)

    class _PatchedClient(httpx.AsyncClient):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            kwargs["transport"] = transport
            super().__init__(*args, **kwargs)

    return _PatchedClient


async def test_ollama_provider_list_and_generate(monkeypatch: pytest.MonkeyPatch) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            return httpx.Response(
                200,
                json={
                    "models": [
                        {"name": "qwen3:8b", "size": 5000000000, "details": {"family": "qwen3"}}
                    ]
                },
            )
        if request.url.path == "/api/chat":
            return httpx.Response(
                200,
                json={
                    "message": {"role": "assistant", "content": '{"ok": true}'},
                    "prompt_eval_count": 15,
                    "eval_count": 8,
                    "done_reason": "stop",
                },
            )
        return httpx.Response(404)

    monkeypatch.setattr(httpx, "AsyncClient", _mock_async_client(handler))
    provider = OllamaProvider(ProviderConfig(name="ollama", base_url="http://localhost:11434"))
    assert await provider.check_connection() is True
    models = await provider.list_models()
    assert len(models) == 1
    assert models[0].name == "qwen3:8b"

    result = await provider.generate("qwen3:8b", [{"role": "user", "content": "hi"}])
    assert result.content == '{"ok": true}'
    assert result.prompt_tokens == 15
    assert result.completion_tokens == 8

    # Pull without confirmation must fail
    with pytest.raises(ConfigurationError):
        await provider.pull_model("llama3:8b", confirm=False)


async def test_openai_compatible_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [{"id": "gpt-4o-mini", "owned_by": "openai"}]})
        if request.url.path.endswith("/chat/completions"):
            return httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": "hello"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 5},
                },
            )
        return httpx.Response(404)

    monkeypatch.setattr(httpx, "AsyncClient", _mock_async_client(handler))
    provider = OpenAICompatibleProvider(
        ProviderConfig(name="openai_compatible", base_url="https://api.example.com/v1", api_key="sk-test1234567890")
    )
    models = await provider.list_models()
    assert models[0].identifier == "gpt-4o-mini"
    res = await provider.generate("gpt-4o-mini", [{"role": "user", "content": "hi"}])
    assert res.content == "hello"


async def test_openai_auth_error(monkeypatch: pytest.MonkeyPatch) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"error": "unauthorized"})

    monkeypatch.setattr(httpx, "AsyncClient", _mock_async_client(handler))
    provider = OpenAICompatibleProvider(
        ProviderConfig(name="openai_compatible", base_url="https://api.example.com/v1", api_key="sk-secret")
    )
    with pytest.raises(ProviderConnectionError):
        await provider.generate("gpt-4o-mini", [{"role": "user", "content": "hi"}])


async def test_custom_http_provider_mapping_and_ssrf(monkeypatch: pytest.MonkeyPatch) -> None:
    # Private IP blocked by default
    with pytest.raises(SecurityError):
        CustomHTTPProvider(ProviderConfig(name="custom_http", base_url="http://127.0.0.1:9000/gen"))

    monkeypatch.setenv("CUSTOM_API_KEY", "super_secret_token_999")

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode())
        assert body["temperature"] == 0.3
        assert request.headers["Authorization"] == "Bearer super_secret_token_999"
        return httpx.Response(200, json={"data": {"output": "custom response"}})

    monkeypatch.setattr(httpx, "AsyncClient", _mock_async_client(handler))
    provider = CustomHTTPProvider(
        ProviderConfig(
            name="custom_http",
            base_url="https://api.example.com/v1/generate",
            headers={"Authorization": "Bearer ${CUSTOM_API_KEY}"},
            request_mapping={"prompt": "{{prompt}}", "temperature": "{{temperature}}"},
            response_mapping={"answer": "data.output"},
        )
    )
    res = await provider.generate("custom", [{"role": "user", "content": "test"}], temperature=0.3)
    assert res.content == "custom response"


async def test_huggingface_local_guard_and_registry() -> None:
    hf = HuggingFaceProvider(ProviderConfig(name="huggingface", local_only=True))
    with pytest.raises(ConfigurationError):
        await hf.load_model("meta-llama/Llama-3-8B", confirm=False)
    with pytest.raises(ModelUnavailableError):
        await hf.generate("meta-llama/Llama-3-8B", [{"role": "user", "content": "hi"}])

    registry = ModelRegistry()
    assert isinstance(registry.get_provider("ollama"), OllamaProvider)
    with pytest.raises(ConfigurationError):
        registry.get_provider("unknown_provider")


def test_parse_retry_after_and_daily_quota_detection() -> None:
    assert parse_retry_after("3.5") == 3.5
    assert parse_retry_after(None, "Please try again in 2.4s.") == 2.4
    assert parse_retry_after(None, "Please try again in 250ms.") == pytest.approx(0.25)
    assert parse_retry_after(None, "Please try again in 1m15.5s.") == pytest.approx(75.5)
    assert parse_retry_after("invalid", "no hint here") is None

    assert is_daily_quota_error(429, "Rate limit reached for TPD limit") is True
    assert is_daily_quota_error(429, "tokens per day exceeded") is True
    assert is_daily_quota_error(429, "requests per day exceeded (RPD)") is True
    assert is_daily_quota_error(429, "tokens per minute exceeded") is False
    assert is_daily_quota_error(500, "tokens per day exceeded") is False


async def test_openai_retries_429_and_respects_retry_after(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = 0
    sleeps: list[float] = []

    async def fake_sleep(delay: float) -> None:
        sleeps.append(delay)

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(
                429,
                headers={"Retry-After": "1.2"},
                json={"error": {"message": "Rate limit reached. Please try again in 1.2s."}},
            )
        if calls == 2:
            return httpx.Response(503, json={"error": "temporary outage"})
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "recovered"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 2},
            },
        )

    monkeypatch.setattr(httpx, "AsyncClient", _mock_async_client(handler))
    monkeypatch.setattr("distillkit.providers.openai_compat.asyncio.sleep", fake_sleep)

    provider = OpenAICompatibleProvider(
        ProviderConfig(
            name="openai_compatible",
            base_url="https://api.groq.com/openai/v1",
            api_key="gsk-test-secret",
            max_retries=4,
        )
    )
    res = await provider.generate("qwen/qwen3.8-27b", [{"role": "user", "content": "hi"}])
    assert res.content == "recovered"
    assert calls == 3
    assert len(sleeps) == 2
    assert 1.2 <= sleeps[0] <= 1.75


async def test_openai_daily_quota_exhaustion_fails_fast(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(
            429,
            json={
                "error": {
                    "message": "Rate limit reached on tokens per day (TPD). Please try again in 1h."
                }
            },
        )

    monkeypatch.setattr(httpx, "AsyncClient", _mock_async_client(handler))
    provider = OpenAICompatibleProvider(
        ProviderConfig(
            name="openai_compatible",
            base_url="https://api.groq.com/openai/v1",
            api_key="gsk-test-secret",
            max_retries=5,
        )
    )
    with pytest.raises(ModelGenerationError) as exc_info:
        await provider.generate("qwen/qwen3.8-27b", [{"role": "user", "content": "hi"}])
    assert calls == 1
    assert exc_info.value.details.get("error_code") == "daily_quota_exhausted"
    assert exc_info.value.details.get("retryable") is False
    assert "DAILY_QUOTA_EXHAUSTED" in str(exc_info.value)


async def test_openai_retries_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = 0

    async def fake_sleep(delay: float) -> None:
        return None

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise httpx.ReadTimeout("timed out")
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "ok after timeout"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 3, "completion_tokens": 3},
            },
        )

    monkeypatch.setattr(httpx, "AsyncClient", _mock_async_client(handler))
    monkeypatch.setattr("distillkit.providers.openai_compat.asyncio.sleep", fake_sleep)

    provider = OpenAICompatibleProvider(
        ProviderConfig(
            name="openai_compatible",
            base_url="https://api.groq.com/openai/v1",
            api_key="gsk-test-secret",
            max_retries=3,
        )
    )
    res = await provider.generate("qwen/qwen3.8-27b", [{"role": "user", "content": "hi"}])
    assert res.content == "ok after timeout"
    assert calls == 2


async def test_gemini_provider_auth_json_thinking_and_thought_filter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from distillkit.providers.gemini import GeminiProvider

    seen_headers: dict[str, str] = {}
    seen_payloads: list[dict[str, Any]] = []
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        seen_headers.update(dict(request.headers))
        if request.url.path.endswith("/models"):
            return httpx.Response(
                200,
                json={"models": [{"name": "models/gemini-3.5-flash-lite"}]},
            )
        if request.url.path.endswith(":generateContent"):
            body = json.loads(request.content.decode())
            seen_payloads.append(body)
            # First call simulates a model rejecting thinkingConfig
            if calls == 2 and "thinkingConfig" in body.get("generationConfig", {}):
                return httpx.Response(
                    400,
                    json={"error": {"code": 400, "message": "Request contains an invalid argument."}},
                )
            return httpx.Response(
                200,
                json={
                    "candidates": [
                        {
                            "finishReason": "STOP",
                            "content": {
                                "parts": [
                                    {"text": "internal thought", "thought": True},
                                    {"text": '{"questions": [{"question_id": "1"}]}'},
                                ]
                            },
                        }
                    ],
                    "usageMetadata": {"promptTokenCount": 12, "candidatesTokenCount": 9},
                },
            )
        return httpx.Response(404)

    monkeypatch.setattr(httpx, "AsyncClient", _mock_async_client(handler))
    provider = GeminiProvider(
        ProviderConfig(
            name="gemini",
            api_key="AQ.Ab8TestSecretKeyValue123456",
            think=False,
            max_retries=3,
        )
    )
    models = await provider.list_models()
    assert models[0].identifier == "gemini-3.5-flash-lite"
    assert seen_headers.get("x-goog-api-key") == "AQ.Ab8TestSecretKeyValue123456"
    assert "authorization" not in {k.lower() for k in seen_headers}

    res = await provider.generate(
        "gemini-3.5-flash-lite",
        [
            {"role": "system", "content": "Return JSON only."},
            {"role": "user", "content": "Hello"},
        ],
        max_tokens=512,
        json_mode=True,
    )
    assert res.content == '{"questions": [{"question_id": "1"}]}'
    assert res.prompt_tokens == 12
    assert res.completion_tokens == 9
    assert seen_payloads[-1]["generationConfig"]["responseMimeType"] == "application/json"
    assert seen_payloads[-1]["generationConfig"]["maxOutputTokens"] >= 2048
    assert "thinkingConfig" not in seen_payloads[-1]["generationConfig"]


async def test_gemini_daily_quota_and_max_tokens_protection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from distillkit.providers.gemini import GeminiProvider, is_gemini_daily_quota_error

    assert is_gemini_daily_quota_error(429, "GenerateRequestsPerDayPerProjectPerModel") is True
    assert is_gemini_daily_quota_error(429, "GenerateRequestsPerMinutePerProject") is False

    def quota_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            429,
            json={"error": {"code": 429, "message": "Quota exceeded for metric: RequestsPerDay"}},
        )

    monkeypatch.setattr(httpx, "AsyncClient", _mock_async_client(quota_handler))
    provider = GeminiProvider(
        ProviderConfig(name="gemini", api_key="AQ.Ab8TestSecretKeyValue123456", max_retries=3)
    )
    with pytest.raises(ModelGenerationError) as exc_info:
        await provider.generate("gemini-3.5-flash-lite", [{"role": "user", "content": "hi"}])
    assert exc_info.value.details.get("error_code") == "daily_quota_exhausted"
    assert exc_info.value.details.get("retryable") is False


async def test_gemini_truncation_raises_instead_of_returning_partial_json(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from distillkit.providers.gemini import GeminiProvider

    async def fake_sleep(_delay: float) -> None:
        return None

    def trunc_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "finishReason": "MAX_TOKENS",
                        "content": {"parts": [{"text": '{"questions": ['}]},
                    }
                ]
            },
        )

    monkeypatch.setattr(httpx, "AsyncClient", _mock_async_client(trunc_handler))
    monkeypatch.setattr("distillkit.providers.gemini.asyncio.sleep", fake_sleep)
    provider = GeminiProvider(
        ProviderConfig(name="gemini", api_key="AQ.Ab8TestSecretKeyValue123456", max_retries=1)
    )
    with pytest.raises(ModelGenerationError) as exc_info:
        await provider.generate(
            "gemini-3.5-flash-lite",
            [{"role": "user", "content": "hi"}],
            json_mode=True,
        )
    assert exc_info.value.details.get("error_code") == "max_tokens_truncated"


def test_registry_supports_gemini_and_secret_redaction() -> None:
    from distillkit.providers.gemini import GeminiProvider
    from distillkit.utils.security import redact_secrets

    registry = ModelRegistry()
    assert "gemini" in registry.SUPPORTED_PROVIDERS
    assert isinstance(registry.get_provider("gemini"), GeminiProvider)

    redacted = redact_secrets(
        "Failed with gsk_1234567890abcdef and AQ.Ab8SecretToken1234567890",
    )
    assert "gsk_1234567890abcdef" not in redacted
    assert "AQ.Ab8SecretToken1234567890" not in redacted


async def test_anthropic_provider_200_ok(monkeypatch: pytest.MonkeyPatch) -> None:
    from distillkit.providers.anthropic import AnthropicProvider

    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-api03-test-secret-1234567890")
    captured_headers: dict[str, str] = {}
    captured_payload: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured_headers.update(dict(request.headers))
        if request.url.path.endswith("/models"):
            return httpx.Response(
                200,
                json={"data": [{"id": "claude-3-5-sonnet-20241022", "display_name": "Claude 3.5 Sonnet"}]},
            )
        if request.url.path.endswith("/messages"):
            captured_payload.update(json.loads(request.content.decode("utf-8")))
            return httpx.Response(
                200,
                json={
                    "id": "msg_123",
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "text", "text": "Hello from Claude"}],
                    "stop_reason": "end_turn",
                    "usage": {"input_tokens": 12, "output_tokens": 5},
                },
            )
        return httpx.Response(404)

    monkeypatch.setattr(httpx, "AsyncClient", _mock_async_client(handler))
    provider = AnthropicProvider(ProviderConfig(name="anthropic"))

    assert await provider.check_connection() is True
    assert captured_headers.get("x-api-key") == "sk-ant-api03-test-secret-1234567890"
    assert captured_headers.get("anthropic-version") == "2023-06-01"

    models = await provider.list_models()
    assert len(models) == 1
    assert models[0].identifier == "claude-3-5-sonnet-20241022"

    result = await provider.generate(
        "claude-3-5-sonnet-20241022",
        [
            {"role": "system", "content": "Be concise."},
            {"role": "user", "content": "Hi"},
        ],
    )
    assert result.content == "Hello from Claude"
    assert result.provider == "anthropic"
    assert result.prompt_tokens == 12
    assert result.completion_tokens == 5
    assert captured_payload["system"] == "Be concise."
    assert captured_payload["messages"] == [{"role": "user", "content": "Hi"}]


async def test_anthropic_provider_rate_limit_429(monkeypatch: pytest.MonkeyPatch) -> None:
    from distillkit.providers.anthropic import AnthropicProvider

    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-api03-test-secret-1234567890")
    attempts = 0

    async def fake_sleep(_seconds: float) -> None:
        return None

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(
            429,
            headers={"Retry-After": "1"},
            json={"type": "error", "error": {"type": "rate_limit_error", "message": "Rate limited"}},
        )

    monkeypatch.setattr(httpx, "AsyncClient", _mock_async_client(handler))
    monkeypatch.setattr("distillkit.providers.anthropic.asyncio.sleep", fake_sleep)

    provider = AnthropicProvider(ProviderConfig(name="anthropic", max_retries=2))
    with pytest.raises(ModelGenerationError) as exc_info:
        await provider.generate("claude-3-5-sonnet-20241022", [{"role": "user", "content": "hi"}])

    assert attempts == 3
    assert exc_info.value.details.get("error_code") == "rate_limit_exhausted"
    assert exc_info.value.details.get("status_code") == 429


async def test_anthropic_provider_malformed_json(monkeypatch: pytest.MonkeyPatch) -> None:
    from distillkit.providers.anthropic import AnthropicProvider

    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-api03-test-secret-1234567890")

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"{not-valid-json")

    monkeypatch.setattr(httpx, "AsyncClient", _mock_async_client(handler))
    provider = AnthropicProvider(ProviderConfig(name="anthropic", max_retries=0))

    with pytest.raises(ModelGenerationError) as exc_info:
        await provider.generate("claude-3-5-sonnet-20241022", [{"role": "user", "content": "hi"}])

    assert exc_info.value.details.get("error_code") == "malformed_json"


def test_registry_supports_anthropic_and_sk_ant_redaction(monkeypatch: pytest.MonkeyPatch) -> None:
    from distillkit.providers.anthropic import AnthropicProvider
    from distillkit.utils.security import redact_secrets

    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    registry = ModelRegistry()
    assert "anthropic" in registry.SUPPORTED_PROVIDERS
    provider = registry.get_provider(
        "anthropic",
        ProviderConfig(name="anthropic", api_key="sk-ant-should-be-ignored-if-not-in-env"),
    )
    assert isinstance(provider, AnthropicProvider)
    assert provider._resolve_key() == ""

    redacted = redact_secrets(
        "Error with sk-ant-api03-secretkey123456 and x-api-key: my-secret-header-val"
    )
    assert "sk-ant-api03-secretkey123456" not in redacted
    assert "my-secret-header-val" not in redacted

