"""Unit tests for Episode 2: model providers and registry."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from distillkit.core.config import AppSettings, ExecutionConfig, GenerationConfig, ProviderConfig
from distillkit.core.engine import BatchExecutionEngine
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


async def test_lm_studio_local_models(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "unrelated-test-key")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://unrelated.example/v1")
    monkeypatch.delenv("LM_STUDIO_BASE_URL", raising=False)
    monkeypatch.delenv("LM_STUDIO_API_KEY", raising=False)

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "GET"
        assert str(request.url) == "http://localhost:1234/v1/models"
        assert "authorization" not in request.headers
        return httpx.Response(200, json={"data": [{"id": "local-demo"}]})

    monkeypatch.setattr(httpx, "AsyncClient", _mock_async_client(handler))
    config = ProviderConfig(name="openai_compatible", preset="lm_studio")
    provider = ModelRegistry().get_provider("openai_compatible", config)
    assert [model.identifier for model in await provider.list_models()] == ["local-demo"]


async def test_lm_studio_remote_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LM_STUDIO_BASE_URL", "http://localhost:1234/v1")
    monkeypatch.setenv("LM_STUDIO_API_KEY", "test-studio-token")

    def handler(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == "https://studio.example/proxy/v1/models"
        assert request.headers["authorization"] == "Bearer test-studio-token"
        return httpx.Response(401)

    monkeypatch.setattr(httpx, "AsyncClient", _mock_async_client(handler))
    config = ProviderConfig(
        name="openai_compatible", preset="lm_studio", base_url="https://studio.example/proxy/v1/"
    )
    with pytest.raises(ProviderConnectionError, match="401"):
        await OpenAICompatibleProvider(config).list_models()


async def test_lm_studio_generation_with_custom_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LM_STUDIO_BASE_URL", "https://studio.example/v1/")
    monkeypatch.setenv("LM_STUDIO_API_KEY", "unused-test-key")
    monkeypatch.setenv("CUSTOM_STUDIO_TOKEN", "explicit-test-token")

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "POST"
        assert str(request.url) == "https://studio.example/v1/chat/completions"
        assert request.headers["authorization"] == "Bearer explicit-test-token"
        return httpx.Response(
            200, json={"choices": [{"message": {"content": "hello"}, "finish_reason": "stop"}]}
        )

    monkeypatch.setattr(httpx, "AsyncClient", _mock_async_client(handler))
    config = ProviderConfig(
        name="openai_compatible", preset="lm_studio", api_key_env="CUSTOM_STUDIO_TOKEN"
    )
    provider = OpenAICompatibleProvider(config)
    result = await provider.generate("tiny-demo", [{"role": "user", "content": "hi"}])
    assert result.content == "hello"


def test_lm_studio_model_list_command(monkeypatch: pytest.MonkeyPatch) -> None:
    from typer.testing import CliRunner

    from distillkit.cli.main import app

    monkeypatch.setenv("LM_STUDIO_BASE_URL", "https://studio.example/v1/")
    monkeypatch.delenv("LM_STUDIO_API_KEY", raising=False)

    def handler(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == "https://studio.example/v1/models"
        return httpx.Response(200, json={"data": [{"id": "tiny-demo"}]})

    monkeypatch.setattr(httpx, "AsyncClient", _mock_async_client(handler))
    args = ["models", "--provider", "openai_compatible", "--preset", "lm_studio"]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 0, result.output
    assert "tiny-demo" in result.output
    assert CliRunner().invoke(app, ["models", "--preset", "lm_studio"]).exit_code == 2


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


@pytest.mark.parametrize("name", ["openai_compatible", "gemini"])
async def test_job_usage_survives_retry_and_reexport(
    name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from distillkit.providers.gemini import GeminiProvider

    question = {
        "question_id": "q1",
        "question": "How are sequences ordered?",
        "type": "conceptual",
        "difficulty": "beginner",
    }
    responses = iter(
        [
            (json.dumps({"questions": [question]}), None),
            ("invalid answer", (10, 5)),
            (json.dumps({"question_id": "math_000001", "answer": "By index."}), (0, 0)),
        ]
    )

    def handler(request: httpx.Request) -> httpx.Response:
        text, counts = next(responses)
        if name == "gemini":
            payload: dict[str, Any] = {"candidates": [{"content": {"parts": [{"text": text}]}}]}
            if counts is not None:
                payload["usageMetadata"] = {
                    "promptTokenCount": counts[0],
                    "candidatesTokenCount": counts[1],
                }
        else:
            payload = {"choices": [{"message": {"content": text}}]}
            if counts is not None:
                payload["usage"] = {"prompt_tokens": counts[0], "completion_tokens": counts[1]}
        return httpx.Response(200, json=payload)

    monkeypatch.setattr(httpx, "AsyncClient", _mock_async_client(handler))
    settings = AppSettings(data_dir=tmp_path / "db", output_directory=tmp_path / "out")
    engine = BatchExecutionEngine(settings)
    config = GenerationConfig(
        domain="math",
        number_of_batches=1,
        sets_per_batch=1,
        questions_per_set=1,
        model="example",
        provider=name,
        output_directory=str(settings.output_directory),
        execution=ExecutionConfig(max_retries=0, retry_delay_seconds=0),
    )
    provider_config = ProviderConfig(name=name, base_url="https://api.example.com/v1")
    provider = (
        GeminiProvider(provider_config)
        if name == "gemini"
        else OpenAICompatibleProvider(provider_config)
    )
    job = engine.create_job(config)
    await engine.run_job(job.job_id, provider=provider)
    stats = Path(job.output_dir) / "final_dataset" / "statistics.json"
    initial = json.loads(stats.read_text(encoding="utf-8"))
    assert initial["failed_records"] == 1
    assert initial["token_usage"] == {
        "responses": 2,
        "prompt_tokens": 10,
        "completion_tokens": 5,
        "prompt_responses": 1,
        "completion_responses": 1,
    }

    restarted = BatchExecutionEngine(settings)
    assert (await restarted.retry_failed_records(job.job_id, provider=provider))["recovered"] == 1
    restarted.export_job(job.job_id)
    assert json.loads(stats.read_text(encoding="utf-8"))["token_usage"] == {
        "responses": 3,
        "prompt_tokens": 10,
        "completion_tokens": 5,
        "prompt_responses": 2,
        "completion_responses": 2,
    }


async def test_null_usage_is_not_a_generation_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, json={"choices": [{"message": {"content": "ok"}}], "usage": None}
        )

    monkeypatch.setattr(httpx, "AsyncClient", _mock_async_client(handler))
    provider = OpenAICompatibleProvider(
        ProviderConfig(name="openai_compatible", base_url="https://api.example.com/v1")
    )
    result = await provider.generate("example", [{"role": "user", "content": "hi"}])
    assert result.content == "ok"
    assert result.prompt_tokens is None
    assert result.completion_tokens is None
