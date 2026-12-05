"""Unit tests for Episode 2: model providers and registry."""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

from distillkit.core.config import ProviderConfig
from distillkit.core.exceptions import (
    ConfigurationError,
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
