"""Standards-compliant MCP server for DistillKit using the official Python MCP SDK."""

from __future__ import annotations

import asyncio
import itertools
import json
from decimal import Decimal
from pathlib import Path
from typing import Any

from mcp.server.fastmcp import FastMCP
from pydantic import NonNegativeFloat, NonNegativeInt, PositiveInt

from distillkit.core.config import (
    DEFAULT_SETS_PER_BATCH,
    AppSettings,
    DifficultyDistribution,
    GenerationConfig,
    ProviderConfig,
)
from distillkit.core.engine import BatchExecutionEngine
from distillkit.core.models import OutputFormat, QuestionType
from distillkit.providers import ModelRegistry, OllamaProvider


def _parse_difficulty(difficulty_distribution: dict[str, int] | None) -> DifficultyDistribution:
    if not difficulty_distribution:
        return DifficultyDistribution()
    return DifficultyDistribution(**difficulty_distribution)


def _parse_question_types(question_types: list[str] | None) -> list[QuestionType]:
    if not question_types:
        return [
            QuestionType.CONCEPTUAL,
            QuestionType.TECHNICAL,
            QuestionType.SCENARIO_BASED,
        ]
    return [QuestionType(qt.lower().strip()) for qt in question_types]


def _parse_output_formats(output_format: list[str] | str | None) -> list[OutputFormat]:
    if not output_format:
        return [OutputFormat.JSON, OutputFormat.JSONL]
    if isinstance(output_format, str):
        return [OutputFormat(output_format.lower().strip())]
    return [OutputFormat(fmt.lower().strip()) for fmt in output_format]


def create_mcp_server(settings: AppSettings | None = None) -> FastMCP:
    """Create and configure the DistillKit MCP server."""
    app_settings = settings or AppSettings()
    app_settings.ensure_directories()
    engine = BatchExecutionEngine(app_settings)
    registry = ModelRegistry(app_settings)
    background_tasks: dict[str, asyncio.Task[Any]] = {}

    mcp = FastMCP(
        "distillkit",
        instructions=(
            "DistillKit synthetic dataset generation & knowledge distillation server. "
            "Always discover models first, ask the user for domain, batches, questions per set, "
            "model, and preferences, preview the configuration, and wait for explicit confirmation "
            "before calling start_generation."
        ),
    )

    # ---------------- Model Management Tools ----------------

    @mcp.tool()
    async def list_models(provider: str = "ollama") -> dict[str, Any]:
        """Discover models available from a configured inference provider."""
        try:
            models = await registry.discover_models(provider)
            return {
                "provider": provider,
                "count": len(models),
                "models": [m.model_dump(mode="json") for m in models],
            }
        except Exception as exc:
            return {"error": str(exc), "provider": provider, "models": []}

    @mcp.tool()
    async def check_model(model: str, provider: str = "ollama") -> dict[str, Any]:
        """Verify whether a selected model is available on the specified provider."""
        try:
            prov = registry.get_provider(provider)
            connected = await prov.check_connection()
            if not connected:
                return {
                    "available": False,
                    "connected": False,
                    "provider": provider,
                    "model": model,
                    "error": f"Provider {provider!r} is not reachable.",
                }
            info = await prov.check_model_available(model)
            return {
                "available": info is not None,
                "connected": True,
                "provider": provider,
                "model": model,
                "details": info.model_dump(mode="json") if info else None,
            }
        except Exception as exc:
            return {"available": False, "error": str(exc), "provider": provider, "model": model}

    @mcp.tool()
    async def pull_model(model: str, confirm: bool = False) -> dict[str, Any]:
        """Pull a missing Ollama model. Requires explicit user confirmation (confirm=True)."""
        if not confirm:
            return {
                "status": "confirmation_required",
                "model": model,
                "message": "Explicit user confirmation (confirm=True) is required before downloading a model.",
            }
        try:
            ollama = registry.get_provider("ollama")
            if not isinstance(ollama, OllamaProvider):
                return {"error": "Ollama provider not configured."}
            res = await ollama.pull_model(model, confirm=True)
            return {"status": "pulled", "model": model, "result": res}
        except Exception as exc:
            return {"error": str(exc), "model": model}

    @mcp.tool()
    async def list_providers() -> dict[str, Any]:
        """List configured inference providers and their connection status."""
        statuses = await registry.list_providers_status()
        return {"providers": statuses}

    # ---------------- Configuration & Preview Tools ----------------

    @mcp.tool()
    async def distillkit_estimate_cost(
        chunk_count: NonNegativeInt,
        pairs_per_chunk: PositiveInt,
        input_tokens_per_pair: NonNegativeInt,
        output_tokens_per_pair: NonNegativeInt,
        input_usd_per_million: NonNegativeFloat,
        output_usd_per_million: NonNegativeFloat,
        chunks_per_batch: PositiveInt = DEFAULT_SETS_PER_BATCH,
    ) -> dict[str, Any]:
        """Estimate batches, tokens and USD from per-pair averages without calling a model.

        Count one set per chunk. Include prompt overhead in the input token estimate.
        Prices are USD per million tokens. Retries are excluded.
        """
        pairs = chunk_count * pairs_per_chunk
        input_tokens = pairs * input_tokens_per_pair
        output_tokens = pairs * output_tokens_per_pair
        cost = (
            input_tokens * Decimal(str(input_usd_per_million))
            + output_tokens * Decimal(str(output_usd_per_million))
        ) / 1_000_000
        return {
            "total_batches": (chunk_count + chunks_per_batch - 1) // chunks_per_batch,
            "total_pairs": pairs,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": input_tokens + output_tokens,
            "estimated_cost_usd": float(cost),
        }

    @mcp.tool()
    async def preview_dataset(
        domain: str,
        number_of_batches: int,
        questions_per_set: int,
        model: str,
        provider: str = "ollama",
        sets_per_batch: int = DEFAULT_SETS_PER_BATCH,
        difficulty_distribution: dict[str, int] | None = None,
        question_types: list[str] | None = None,
        custom_instructions: str = "",
        output_format: list[str] | str | None = None,
        output_directory: str | None = None,
    ) -> dict[str, Any]:
        """Calculate sets, questions, model calls, and preview configuration without starting generation."""
        try:
            cfg = GenerationConfig(
                domain=domain,
                number_of_batches=number_of_batches,
                questions_per_set=questions_per_set,
                sets_per_batch=sets_per_batch,
                model=model,
                provider=provider,
                provider_config=ProviderConfig(name=provider),
                difficulty_distribution=_parse_difficulty(difficulty_distribution),
                question_types=_parse_question_types(question_types),
                custom_instructions=custom_instructions,
                output_formats=_parse_output_formats(output_format),
                output_directory=output_directory or str(app_settings.output_directory),
            )
            return {
                "total_batches": cfg.number_of_batches,
                "sets_per_batch": cfg.sets_per_batch,
                "questions_per_set": cfg.questions_per_set,
                "total_sets": cfg.total_sets,
                "total_questions": cfg.total_questions,
                "estimated_question_calls": cfg.estimated_question_calls,
                "estimated_answer_calls": cfg.estimated_answer_calls,
                "summary": cfg.preview_summary(),
            }
        except Exception as exc:
            return {"error": str(exc)}

    @mcp.tool()
    async def configure_dataset(
        domain: str,
        number_of_batches: int,
        questions_per_set: int,
        model: str,
        provider: str = "ollama",
        sets_per_batch: int = DEFAULT_SETS_PER_BATCH,
        difficulty_distribution: dict[str, int] | None = None,
        question_types: list[str] | None = None,
        custom_instructions: str = "",
        output_format: list[str] | str | None = None,
        output_directory: str | None = None,
    ) -> dict[str, Any]:
        """Create and persist a new dataset generation job configuration (does not start execution)."""
        try:
            cfg = GenerationConfig(
                domain=domain,
                number_of_batches=number_of_batches,
                questions_per_set=questions_per_set,
                sets_per_batch=sets_per_batch,
                model=model,
                provider=provider,
                provider_config=ProviderConfig(name=provider),
                difficulty_distribution=_parse_difficulty(difficulty_distribution),
                question_types=_parse_question_types(question_types),
                custom_instructions=custom_instructions,
                output_formats=_parse_output_formats(output_format),
                output_directory=output_directory or str(app_settings.output_directory),
            )
            meta = engine.create_job(cfg)
            return {
                "job_id": meta.job_id,
                "status": meta.status.value,
                "output_dir": meta.output_dir,
                "total_sets": meta.total_sets,
                "total_questions": meta.total_questions,
                "summary": cfg.preview_summary(),
            }
        except Exception as exc:
            return {"error": str(exc)}

    # ---------------- Generation Lifecycle Tools ----------------

    @mcp.tool()
    async def start_generation(
        job_id: str,
        confirm: bool = False,
        background: bool = False,
    ) -> dict[str, Any]:
        """Start a configured dataset generation job after explicit user confirmation."""
        if not confirm:
            return {
                "job_id": job_id,
                "status": "confirmation_required",
                "message": "Explicit user confirmation (confirm=True) is required to start generation.",
            }
        try:
            if background:
                if job_id in background_tasks and not background_tasks[job_id].done():
                    return {"job_id": job_id, "status": "RUNNING", "message": "Job already running."}
                task = asyncio.create_task(engine.run_job(job_id))
                background_tasks[job_id] = task
                return {
                    "job_id": job_id,
                    "status": "RUNNING",
                    "message": "Generation started in background. Use get_job_status to monitor progress.",
                }
            meta = await engine.run_job(job_id)
            return meta.model_dump(mode="json")
        except Exception as exc:
            return {"error": str(exc), "job_id": job_id}

    @mcp.tool()
    async def pause_generation(job_id: str) -> dict[str, Any]:
        """Request pausing a running generation job."""
        engine.request_pause(job_id)
        return {"job_id": job_id, "status": "PAUSE_REQUESTED"}

    @mcp.tool()
    async def resume_generation(job_id: str, background: bool = False) -> dict[str, Any]:
        """Resume an interrupted, paused, or stopped generation job."""
        try:
            if background:
                task = asyncio.create_task(engine.resume_job(job_id))
                background_tasks[job_id] = task
                return {"job_id": job_id, "status": "RUNNING"}
            meta = await engine.resume_job(job_id)
            return meta.model_dump(mode="json")
        except Exception as exc:
            return {"error": str(exc), "job_id": job_id}

    @mcp.tool()
    async def stop_generation(job_id: str) -> dict[str, Any]:
        """Request safe cancellation of a running generation job."""
        engine.request_stop(job_id)
        return {"job_id": job_id, "status": "STOPPING"}

    # ---------------- Monitoring Tools ----------------

    @mcp.tool()
    async def get_job_status(job_id: str) -> dict[str, Any]:
        """Return job-level status and progress."""
        job = engine.db.get_job(job_id)
        if not job:
            return {"error": f"Job {job_id!r} not found."}
        job.pop("config_json", None)
        return job

    @mcp.tool()
    async def get_batch_status(job_id: str) -> dict[str, Any]:
        """Return batch-level status and progress for a job."""
        batches = engine.db.get_batches(job_id)
        return {"job_id": job_id, "batches": batches}

    @mcp.tool()
    async def get_generation_logs(job_id: str, limit: int = 50) -> dict[str, Any]:
        """Return redacted execution logs for a job."""
        logs = engine.db.get_logs(job_id, limit=limit)
        return {"job_id": job_id, "logs": logs}

    # ---------------- Dataset Operations Tools ----------------

    @mcp.tool()
    async def validate_dataset(job_id: str) -> dict[str, Any]:
        """Run deterministic schema and quality validation on a job's dataset."""
        try:
            report = engine.validate_job_dataset(job_id)
            return report.model_dump(mode="json")
        except Exception as exc:
            return {"error": str(exc), "job_id": job_id}

    @mcp.tool()
    async def retry_failed_records(job_id: str) -> dict[str, Any]:
        """Retry eligible failed records in a job without regenerating completed ones."""
        try:
            return await engine.retry_failed_records(job_id)
        except Exception as exc:
            return {"error": str(exc), "job_id": job_id}

    @mcp.tool()
    async def export_dataset(job_id: str) -> dict[str, Any]:
        """Generate consolidated JSON, JSONL, and instruction_format.jsonl exports."""
        try:
            final_dir = engine.export_job(job_id)
            return {
                "job_id": job_id,
                "final_dataset_dir": str(final_dir),
                "files": sorted(p.name for p in final_dir.iterdir() if p.is_file()),
            }
        except Exception as exc:
            return {"error": str(exc), "job_id": job_id}

    @mcp.tool()
    async def get_dataset_statistics(job_id: str) -> dict[str, Any]:
        """Return dataset statistics for a job."""
        try:
            stats = engine.get_statistics(job_id)
            return stats.model_dump(mode="json")
        except Exception as exc:
            return {"error": str(exc), "job_id": job_id}

    @mcp.tool()
    async def distillkit_diff_jobs(baseline_job_id: str, candidate_job_id: str) -> dict[str, Any]:
        """Compare completion, duplicate rejection and normalized question overlap (candidate minus baseline)."""
        try:
            return await asyncio.to_thread(engine.db.diff_jobs, baseline_job_id, candidate_job_id)
        except Exception as exc:
            return {"error": str(exc)}

    # ---------------- MCP Resources (Read-Only) ----------------

    @mcp.resource("distillkit://models")
    async def resource_models() -> str:
        models = await registry.discover_models("ollama")
        return json.dumps([m.model_dump(mode="json") for m in models], indent=2)

    @mcp.resource("distillkit://providers")
    async def resource_providers() -> str:
        statuses = await registry.list_providers_status()
        return json.dumps(statuses, indent=2)

    @mcp.resource("distillkit://jobs")
    async def resource_jobs() -> str:
        jobs = engine.db.list_jobs()
        for j in jobs:
            j.pop("config_json", None)
        return json.dumps(jobs, indent=2)

    @mcp.resource("distillkit://jobs/{job_id}/metadata")
    async def resource_job_metadata(job_id: str) -> str:
        job = engine.db.get_job(job_id)
        if not job:
            return json.dumps({"error": f"Job {job_id!r} not found."})
        meta_path = Path(job["output_dir"]) / "metadata.json"
        if meta_path.is_file():
            return meta_path.read_text(encoding="utf-8")
        job.pop("config_json", None)
        return json.dumps(job, indent=2)

    @mcp.resource("distillkit://jobs/{job_id}/progress")
    async def resource_job_progress(job_id: str) -> str:
        job = engine.db.get_job(job_id)
        if not job:
            return json.dumps({"error": f"Job {job_id!r} not found."})
        prog_path = Path(job["output_dir"]) / "progress.json"
        if prog_path.is_file():
            return prog_path.read_text(encoding="utf-8")
        return json.dumps({"job_id": job_id, "status": job["status"]})

    @mcp.resource("distillkit://jobs/{job_id}/dataset")
    async def resource_job_dataset(job_id: str) -> str:
        total = engine.db.count_records(job_id)
        sample = list(itertools.islice(engine.db.iter_records(job_id), 100))
        return json.dumps({"job_id": job_id, "record_count": total, "records": sample}, indent=2)

    # ---------------- MCP Prompts ----------------

    @mcp.prompt()
    def configure_dataset_prompt(domain: str = "Cybersecurity") -> str:
        """Guide the user through configuring a DistillKit synthetic dataset job."""
        return (
            f"Help the user configure a DistillKit synthetic dataset for domain '{domain}'. "
            "Ask concisely for: 1) Domain, 2) Number of batches (10 sets per batch), "
            "3) Questions per set, 4) Model (discover via list_models first), "
            "5) Difficulty distribution, question types, and custom instructions. "
            "Then call preview_dataset and ask for confirmation before calling configure_dataset and start_generation."
        )

    @mcp.prompt()
    def question_generation_prompt(domain: str, count: int = 10) -> str:
        """Reusable prompt template for domain-specific question generation."""
        return (
            f"Generate {count} distinct, independently answerable questions for domain '{domain}' "
            "in structured JSON format with question_id, question, type, and difficulty."
        )

    @mcp.prompt()
    def answer_generation_prompt(domain: str, question: str) -> str:
        """Reusable prompt template for teacher-model answer generation."""
        return (
            f"As an expert in {domain}, provide a technically accurate, complete answer to:\n\n{question}"
        )

    @mcp.prompt()
    def dataset_quality_review_prompt(job_id: str) -> str:
        """Review dataset validation results and statistics for a job."""
        return (
            f"Inspect DistillKit job '{job_id}' using validate_dataset and get_dataset_statistics, "
            "summarize any failed or duplicate records, and recommend whether to run retry_failed_records."
        )

    @mcp.prompt()
    def dataset_export_prompt(job_id: str) -> str:
        """Export and summarize a completed DistillKit dataset."""
        return (
            f"Run export_dataset for job '{job_id}' and report the output directory, "
            "fine-tuning JSONL path (instruction_format.jsonl), and dataset statistics."
        )

    return mcp


def main() -> None:
    """Entry point for running the DistillKit MCP server over stdio."""
    server = create_mcp_server()
    server.run(transport="stdio")


if __name__ == "__main__":
    main()
