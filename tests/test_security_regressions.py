"""Regression tests for SSRF, redirect, credential redaction, and MCP serialization fixes."""

from __future__ import annotations

import json
import socket
from pathlib import Path
from unittest.mock import patch

import httpx
import pytest

from distillkit.core.config import AppSettings, GenerationConfig, ProviderConfig
from distillkit.core.engine import BatchExecutionEngine
from distillkit.core.exceptions import SecurityError
from distillkit.core.models import BatchStatus, DatasetRecord, RecordStatus, SetStatus
from distillkit.mcp.server import create_mcp_server
from distillkit.providers.custom_http import CustomHTTPProvider
from distillkit.utils.security import redact_secrets, validate_http_url


@pytest.mark.parametrize(
    "url",
    [
        "http://2130706433:8000/v1",       # decimal 127.0.0.1
        "http://0x7f000001:8000/v1",       # hex 127.0.0.1
        "http://0177.0.0.1:8000/v1",       # octal 127.0.0.1
        "http://127.1:8000/v1",            # shortened dotted 127.0.0.1
        "http://0x7f.1:8000/v1",           # mixed hex/short loopback
        "http://[::1]:8000/v1",            # IPv6 loopback
        "http://[::ffff:127.0.0.1]:8000/v1",  # IPv4-mapped IPv6 loopback
        "http://0.0.0.0:8000/v1",          # IPv4 unspecified
        "http://100.64.0.1:8000/v1",       # CGNAT RFC 6598
    ],
)
def test_ssrf_blocks_legacy_and_special_ip_spellings(url: str) -> None:
    with pytest.raises(SecurityError):
        validate_http_url(url, allow_private_network=False)


def test_ssrf_blocks_hostname_resolving_to_private_ip() -> None:
    fake_addr = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("10.20.30.40", 0))]
    with patch("distillkit.utils.security.socket.getaddrinfo", return_value=fake_addr):
        with pytest.raises(SecurityError):
            validate_http_url("https://evil.example.test/api", allow_private_network=False)


@pytest.mark.asyncio
async def test_custom_http_blocks_redirect_without_following() -> None:
    called_urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        called_urls.append(str(request.url))
        return httpx.Response(
            302,
            headers={"Location": "http://127.0.0.1:8000/internal"},
        )

    transport = httpx.MockTransport(handler)
    cfg = ProviderConfig(
        name="custom_http",
        base_url="https://93.184.216.34/api",
        response_mapping={"answer": "output"},
    )
    provider = CustomHTTPProvider(cfg, allow_private_network=False)

    orig_async_client = httpx.AsyncClient

    def patched_client(*args, **kwargs):
        kwargs["transport"] = transport
        return orig_async_client(*args, **kwargs)

    with patch("distillkit.providers.custom_http.httpx.AsyncClient", side_effect=patched_client):
        with pytest.raises(SecurityError, match="redirect blocked"):
            await provider.generate(
                model_name="test-model",
                messages=[{"role": "user", "content": "hi"}],
            )

    assert called_urls == ["https://93.184.216.34/api"]


def test_redact_aws_akia_and_asia_keys() -> None:
    raw = "key1=AKIAIOSFODNN7EXAMPLE key2=ASIAIOSFODNN7EXAMPL2 cve=CVE-2024-9474"
    out = redact_secrets(raw)
    assert "AKIAIOSFODNN7EXAMPLE" not in out
    assert "ASIAIOSFODNN7EXAMPL2" not in out
    assert out.count("[REDACTED]") == 2
    assert "CVE-2024-9474" in out


@pytest.mark.asyncio
async def test_mcp_resource_job_dataset_serializes_bytes_as_hex(tmp_path: Path) -> None:
    settings = AppSettings(
        data_dir=tmp_path / ".distillkit",
        output_directory=tmp_path / "out",
    )
    engine = BatchExecutionEngine(settings)
    cfg = GenerationConfig(
        domain="Cybersecurity",
        number_of_batches=1,
        sets_per_batch=1,
        questions_per_set=1,
        model="qwen3:8b",
        provider="ollama",
        output_directory=str(settings.output_directory),
    )
    meta = engine.create_job(cfg, job_id="job_hex_test")
    engine.db.upsert_batch(
        batch_id="b1",
        job_id=meta.job_id,
        batch_number=1,
        status=BatchStatus.COMPLETED,
        total_sets=1,
        total_questions=1,
    )
    engine.db.upsert_set(
        set_id="s1",
        batch_id="b1",
        job_id=meta.job_id,
        set_number=1,
        status=SetStatus.COMPLETED,
        question_count=1,
    )
    rec = DatasetRecord(
        id="rec_001",
        domain="cybersecurity",
        batch=1,
        set=1,
        question="What is CWE-918?",
        answer="Server-Side Request Forgery.",
        difficulty="beginner",
        question_type="conceptual",
        teacher_model="qwen3:8b",
        status=RecordStatus.COMPLETED,
    )
    engine.db.upsert_record(record=rec, job_id=meta.job_id, batch_id="b1", set_id="s1")

    server = create_mcp_server(settings)
    contents = await server.read_resource(f"distillkit://jobs/{meta.job_id}/dataset")
    text = contents[0].content if isinstance(contents, (list, tuple)) else str(contents)
    payload = json.loads(text)
    assert payload["record_count"] == 1
    assert isinstance(payload["records"][0]["q_hash"], str)
    assert len(payload["records"][0]["q_hash"]) == 32  # 16-byte BLAKE2b hex
