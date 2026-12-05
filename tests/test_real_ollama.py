"""Optional real-model integration test (Part 16.3) using a live Ollama server."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from distillkit.core.config import AppSettings, ExecutionConfig, GenerationConfig
from distillkit.core.engine import BatchExecutionEngine
from distillkit.core.models import JobStatus
from distillkit.providers import OllamaProvider


@pytest.mark.real_model
async def test_real_ollama_small_generation(tmp_path: Path) -> None:
    """Checks Ollama connectivity and runs a tiny real-model job if available; skips otherwise."""
    model_name = os.environ.get("DISTILLKIT_TEST_MODEL", "qwen3:8b")
    provider = OllamaProvider()
    if not await provider.check_connection():
        pytest.skip("Ollama server is not running at http://localhost:11434.")
    if await provider.check_model_available(model_name) is None:
        pytest.skip(f"Ollama model {model_name!r} is not installed.")

    settings = AppSettings(
        data_dir=tmp_path / ".distillkit",
        output_directory=tmp_path / "generated_datasets",
    )
    engine = BatchExecutionEngine(settings)
    cfg = GenerationConfig(
        domain="Cybersecurity",
        number_of_batches=1,
        sets_per_batch=1,
        questions_per_set=2,
        provider="ollama",
        model=model_name,
        output_directory=str(settings.output_directory),
        execution=ExecutionConfig(max_concurrent_requests=1),
    )
    meta = engine.create_job(cfg, job_id="real_ollama_test")
    result = await engine.run_job(meta.job_id, provider=provider)
    assert result.status in (JobStatus.COMPLETED, JobStatus.COMPLETED_WITH_ERRORS)
    assert (Path(result.output_dir) / "final_dataset" / "dataset.json").is_file()
    assert (Path(result.output_dir) / "final_dataset" / "instruction_format.jsonl").is_file()
