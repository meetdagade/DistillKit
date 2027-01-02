"""Typer CLI for standalone DistillKit operation."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

import typer
import yaml
from rich.console import Console
from rich.table import Table

from distillkit import __version__
from distillkit.core.config import (
    DEFAULT_SETS_PER_BATCH,
    AppSettings,
    DifficultyDistribution,
    GenerationConfig,
    ProviderConfig,
)
from distillkit.core.engine import BatchExecutionEngine
from distillkit.core.exceptions import DatasetStorageError
from distillkit.core.models import JobStatus, OutputFormat, QuestionType
from distillkit.core.source_grounding import iter_source_chunks
from distillkit.providers import ModelRegistry
from distillkit.storage.database import Database
from distillkit.storage.exporter import verify_export_checksums

DEFAULT_SECONDS_PER_QUESTION = 10.64
DEFAULT_BYTES_PER_RECORD = 2017

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

app = typer.Typer(
    name="distillkit",
    help="DistillKit: Synthetic Dataset Generation & Knowledge Distillation Framework.",
    no_args_is_help=True,
)
console = Console()


def _resolve_relative_source_path(raw_path: str, base_dir: Path) -> str:
    src_path = Path(raw_path).expanduser()
    if not src_path.is_absolute() and not src_path.exists():
        rel_candidate = base_dir / src_path
        if rel_candidate.exists():
            return str(rel_candidate.resolve())
    return str(src_path)


def _resolve_settings(
    *,
    data_dir: Path | None = None,
    output_dir: Path | None = None,
    batch_index: int | None = None,
) -> AppSettings:
    base = AppSettings()
    resolved_data = data_dir
    resolved_output = output_dir
    if batch_index is not None:
        if resolved_data is None:
            resolved_data = base.data_dir / f"batch_{batch_index}"
        if resolved_output is None:
            resolved_output = base.output_directory / f"batch_{batch_index}"
    return AppSettings(
        **({"data_dir": resolved_data} if resolved_data else {}),
        **({"output_directory": resolved_output} if resolved_output else {}),
    )


def _load_config_file(config_path: Path) -> GenerationConfig:
    raw_text = config_path.read_text(encoding="utf-8")
    if config_path.suffix.lower() in (".yaml", ".yml"):
        data = yaml.safe_load(raw_text)
    else:
        data = json.loads(raw_text)

    # Support Part 16.4 YAML shorthand (`difficulty`, `output`) as well as canonical keys
    if "difficulty" in data and "difficulty_distribution" not in data:
        diff = data.pop("difficulty")
        if isinstance(diff, dict):
            diff.setdefault("expert", max(0, 100 - sum(diff.values())))
            data["difficulty_distribution"] = diff
    if "output" in data and "output_formats" not in data:
        data["output_formats"] = data.pop("output")
    if isinstance(data, dict):
        if data.get("source_file"):
            data["source_file"] = _resolve_relative_source_path(
                str(data["source_file"]), config_path.parent
            )
        if data.get("source_files") and isinstance(data["source_files"], list):
            data["source_files"] = [
                _resolve_relative_source_path(str(p), config_path.parent)
                for p in data["source_files"]
                if p
            ]
        if data.get("source_dir"):
            data["source_dir"] = _resolve_relative_source_path(
                str(data["source_dir"]), config_path.parent
            )
    return GenerationConfig.model_validate(data)


@app.command()
def init(
    data_dir: Path | None = typer.Option(None, help="Directory for SQLite DB and state."),
    output_dir: Path | None = typer.Option(None, help="Directory for generated datasets."),
) -> None:
    """Initialize DistillKit directories and SQLite database."""
    settings = AppSettings(
        **({"data_dir": data_dir} if data_dir else {}),
        **({"output_directory": output_dir} if output_dir else {}),
    )
    settings.ensure_directories()
    Database(settings.resolved_db_path())
    console.print(f"[green]Initialized DistillKit v{__version__}[/green]")
    console.print(f"  Database: {settings.resolved_db_path()}")
    console.print(f"  Output directory: {settings.output_directory}")


@app.command()
def doctor() -> None:
    """Verify Python environment, SQLite DB, permissions, Ollama connectivity, and MCP."""
    settings = AppSettings()
    table = Table(title="DistillKit Environment Doctor")
    table.add_column("Check", style="cyan")
    table.add_column("Status")
    table.add_column("Details")

    py_ok = sys.version_info >= (3, 10)
    table.add_row(
        "Python >= 3.10",
        "[green]PASS[/green]" if py_ok else "[red]FAIL[/red]",
        sys.version.split()[0],
    )

    try:
        settings.ensure_directories()
        db = Database(settings.resolved_db_path())
        db.list_jobs()
        table.add_row("SQLite Database", "[green]PASS[/green]", str(settings.resolved_db_path()))
    except Exception as exc:
        table.add_row("SQLite Database", "[red]FAIL[/red]", str(exc))

    try:
        probe = settings.output_directory / ".write_test"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink()
        table.add_row("Output Permissions", "[green]PASS[/green]", str(settings.output_directory))
    except Exception as exc:
        table.add_row("Output Permissions", "[red]FAIL[/red]", str(exc))

    try:
        import mcp  # noqa: F401
        table.add_row("MCP SDK", "[green]PASS[/green]", "Installed")
    except ImportError as exc:
        table.add_row("MCP SDK", "[red]FAIL[/red]", str(exc))

    async def _check_ollama() -> tuple[bool, int]:
        reg = ModelRegistry(settings)
        prov = reg.get_provider("ollama")
        ok = await prov.check_connection()
        count = len(await prov.list_models()) if ok else 0
        return ok, count

    ollama_ok, model_count = asyncio.run(_check_ollama())
    table.add_row(
        "Ollama Connectivity",
        "[green]PASS[/green]" if ollama_ok else "[yellow]OFFLINE[/yellow]",
        f"{settings.ollama_base_url} ({model_count} models)" if ollama_ok else f"Not reachable at {settings.ollama_base_url}",
    )
    console.print(table)


@app.command()
def providers() -> None:
    """List supported inference providers and their connection status."""
    settings = AppSettings()
    reg = ModelRegistry(settings)
    statuses = asyncio.run(reg.list_providers_status())
    table = Table(title="DistillKit Providers")
    table.add_column("Provider", style="cyan")
    table.add_column("Status")
    table.add_column("Note")
    for item in statuses:
        conn = bool(item.get("connected"))
        table.add_row(
            str(item["provider"]),
            "[green]Connected[/green]" if conn else "[yellow]Unavailable[/yellow]",
            str(item.get("note", "")),
        )
    console.print(table)


@app.command()
def models(
    provider: str = typer.Option("ollama", help="Provider name (ollama, openai_compatible, gemini, huggingface)."),
    preset: str | None = typer.Option(None, help="Use lm_studio with the openai_compatible provider."),
) -> None:
    """List available models from a provider."""
    if preset is not None and (provider != "openai_compatible" or preset != "lm_studio"):
        raise typer.BadParameter("Use --provider openai_compatible --preset lm_studio.")
    settings = AppSettings()
    reg = ModelRegistry(settings)
    try:
        if preset:
            config = ProviderConfig(name=provider, preset="lm_studio")
            found = asyncio.run(reg.get_provider(provider, config).list_models())
        else:
            found = asyncio.run(reg.discover_models(provider))
    except Exception as exc:
        console.print(f"[red]Error discovering models from {provider}:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    if not found:
        console.print(f"[yellow]No models found for provider {provider}.[/yellow]")
        return

    table = Table(title=f"Available Models ({provider})")
    table.add_column("Name", style="cyan")
    table.add_column("Identifier")
    table.add_column("Family")
    table.add_column("Size (MB)")
    for m in found:
        size_mb = f"{m.size_bytes / (1024 * 1024):.1f}" if m.size_bytes else "-"
        table.add_row(m.name, m.identifier, m.family or "-", size_mb)
    console.print(table)


@app.command()
def configure(
    save_path: Path = typer.Option(Path("distillkit_config.yaml"), help="Where to save the generated YAML config."),
) -> None:
    """Interactively configure a DistillKit dataset generation job."""
    domain = typer.prompt("1. What domain do you want to generate questions for?", default="Cybersecurity")
    batches = typer.prompt("2. How many batches do you want? (10 sets per batch)", type=int, default=1)
    q_per_set = typer.prompt("3. How many questions should each set contain?", type=int, default=10)
    provider = typer.prompt("4a. Which provider?", default="ollama")
    model = typer.prompt("4b. Which model should generate and answer the questions?", default="qwen3:8b")
    custom_instructions = typer.prompt("5. Any custom instructions? (optional)", default="")

    cfg = GenerationConfig(
        domain=domain,
        number_of_batches=batches,
        questions_per_set=q_per_set,
        provider=provider,
        model=model,
        custom_instructions=custom_instructions,
    )
    console.print("\n" + cfg.preview_summary() + "\n")
    save_path.write_text(
        yaml.safe_dump(cfg.model_dump(mode="json"), sort_keys=False),
        encoding="utf-8",
    )
    console.print(f"[green]Configuration saved to {save_path}[/green]")


@app.command()
def preview(
    config: Path | None = typer.Option(None, "--config", "-c", help="Path to YAML/JSON config file."),
    domain: str = typer.Option("Cybersecurity", help="Target domain."),
    batches: int = typer.Option(1, help="Number of batches."),
    questions_per_set: int = typer.Option(10, help="Questions per set."),
    model: str = typer.Option("qwen3:8b", help="Model name."),
    provider: str = typer.Option("ollama", help="Provider name."),
    batch_index: int | None = typer.Option(None, "--batch-index", help="Preview a single 1-based batch shard."),
    seconds_per_question: float = typer.Option(
        DEFAULT_SECONDS_PER_QUESTION,
        "--seconds-per-question",
        help="Measured seconds per question for wall-clock projection.",
    ),
    bytes_per_record: int = typer.Option(
        DEFAULT_BYTES_PER_RECORD,
        "--bytes-per-record",
        help="Estimated serialized JSONL bytes per record.",
    ),
) -> None:
    """Preview batch calculations, scale estimate, and generation configuration without running."""
    cfg = (
        _load_config_file(config)
        if config
        else GenerationConfig(
            domain=domain,
            number_of_batches=batches,
            questions_per_set=questions_per_set,
            sets_per_batch=DEFAULT_SETS_PER_BATCH,
            model=model,
            provider=provider,
            provider_config=ProviderConfig(name=provider),
            difficulty_distribution=DifficultyDistribution(),
            question_types=[QuestionType.CONCEPTUAL, QuestionType.TECHNICAL, QuestionType.SCENARIO_BASED],
            output_formats=[OutputFormat.JSON, OutputFormat.JSONL],
        )
    )
    if batch_index is not None:
        cfg = cfg.for_batch_shard(batch_index)

    source_chunk_count: int | None = None
    if cfg.has_source_grounding:
        try:
            source_chunk_count = sum(
                1
                for _ in iter_source_chunks(
                    source_file=cfg.source_file,
                    source_files=cfg.source_files,
                    source_dir=cfg.source_dir,
                )
            )
        except Exception:
            source_chunk_count = None

    console.print(
        cfg.preview_summary(
            seconds_per_question=seconds_per_question,
            bytes_per_record=bytes_per_record,
            source_chunk_count=source_chunk_count,
        )
    )


@app.command()
def generate(
    config: Path | None = typer.Option(None, "--config", "-c", help="Path to YAML/JSON config file."),
    domain: str | None = typer.Option(None, help="Target domain."),
    batches: int = typer.Option(1, help="Number of batches."),
    questions_per_set: int = typer.Option(10, help="Questions per set."),
    model: str = typer.Option("qwen3:8b", help="Model name."),
    provider: str = typer.Option("ollama", help="Provider name."),
    batch_index: int | None = typer.Option(None, "--batch-index", help="Run a single 1-based batch shard independently."),
    job_id: str | None = typer.Option(None, "--job-id", help="Optional explicit job ID."),
    data_dir: Path | None = typer.Option(None, "--data-dir", help="Isolated SQLite DB/state directory."),
    output_dir: Path | None = typer.Option(None, "--output-dir", help="Isolated output dataset directory."),
    yes: bool = typer.Option(False, "--yes", "-y", help="Confirm generation without prompt."),
) -> None:
    """Configure and execute a synthetic dataset generation job."""
    if config:
        cfg = _load_config_file(config)
    else:
        if not domain:
            console.print("[red]Provide either --config or --domain.[/red]")
            raise typer.Exit(code=1)
        cfg = GenerationConfig(
            domain=domain,
            number_of_batches=batches,
            questions_per_set=questions_per_set,
            model=model,
            provider=provider,
        )

    if batch_index is not None:
        cfg = cfg.for_batch_shard(batch_index)

    settings = _resolve_settings(
        data_dir=data_dir,
        output_dir=output_dir,
        batch_index=batch_index,
    )
    if output_dir is not None or batch_index is not None:
        cfg = cfg.model_copy(update={"output_directory": str(settings.output_directory)})

    console.print(cfg.preview_summary())
    if not yes and not typer.confirm("Proceed with dataset generation?"):
        console.print("[yellow]Generation cancelled.[/yellow]")
        raise typer.Exit(code=0)

    engine = BatchExecutionEngine(settings)
    meta = engine.create_job(cfg, job_id=job_id)
    console.print(f"[cyan]Created job {meta.job_id}[/cyan] (DB: {settings.resolved_db_path()})")
    result = asyncio.run(engine.run_job(meta.job_id))
    console.print(
        f"[green]Job {result.job_id} finished: {result.status.value} "
        f"({result.completed_questions}/{result.total_questions} completed, "
        f"{result.failed_questions} failed)[/green]"
    )
    console.print(f"Output directory: {result.output_dir}")


@app.command()
def status(
    job_id: str,
    data_dir: Path | None = typer.Option(None, "--data-dir", help="SQLite DB/state directory."),
    batch_index: int | None = typer.Option(None, "--batch-index", help="Target batch shard index."),
) -> None:
    """Check job and batch progress."""
    settings = _resolve_settings(data_dir=data_dir, batch_index=batch_index)
    db = Database(settings.resolved_db_path())
    job = db.get_job(job_id)
    if not job:
        console.print(f"[red]Job {job_id!r} not found in {settings.resolved_db_path()}.[/red]")
        raise typer.Exit(code=1)

    console.print(
        f"Job [cyan]{job['job_id']}[/cyan] | Domain: {job['domain']} | "
        f"Status: [bold]{job['status']}[/bold] | "
        f"Progress: {job['completed_questions']}/{job['total_questions']} "
        f"(Failed: {job['failed_questions']})"
    )
    batches = db.get_batches(job_id)
    table = Table(title="Batches")
    table.add_column("Batch")
    table.add_column("Status")
    table.add_column("Completed")
    table.add_column("Failed")
    for b in batches:
        table.add_row(
            str(b["batch_number"]),
            b["status"],
            f"{b['completed_questions']}/{b['total_questions']}",
            str(b["failed_questions"]),
        )
    console.print(table)


@app.command()
def resume(
    job_id: str,
    data_dir: Path | None = typer.Option(None, "--data-dir", help="SQLite DB/state directory."),
    output_dir: Path | None = typer.Option(None, "--output-dir", help="Output dataset directory."),
    batch_index: int | None = typer.Option(None, "--batch-index", help="Target batch shard index."),
) -> None:
    """Resume an interrupted, paused, or stopped job."""
    settings = _resolve_settings(data_dir=data_dir, output_dir=output_dir, batch_index=batch_index)
    engine = BatchExecutionEngine(settings)
    result = asyncio.run(engine.resume_job(job_id))
    console.print(
        f"[green]Job {result.job_id} resumed and finished: {result.status.value} "
        f"({result.completed_questions}/{result.total_questions} completed)[/green]"
    )


@app.command()
def stop(
    job_id: str,
    data_dir: Path | None = typer.Option(None, "--data-dir", help="SQLite DB/state directory."),
    batch_index: int | None = typer.Option(None, "--batch-index", help="Target batch shard index."),
) -> None:
    """Mark a job as STOPPED safely in the database."""
    settings = _resolve_settings(data_dir=data_dir, batch_index=batch_index)
    db = Database(settings.resolved_db_path())
    job = db.get_job(job_id)
    if not job:
        console.print(f"[red]Job {job_id!r} not found in {settings.resolved_db_path()}.[/red]")
        raise typer.Exit(code=1)
    db.update_job_status(job_id, JobStatus.STOPPED)
    db.add_log(job_id, "INFO", "Job stopped via CLI.")
    console.print(f"[yellow]Job {job_id} marked as STOPPED.[/yellow]")


@app.command()
def validate(
    job_id: str,
    data_dir: Path | None = typer.Option(None, "--data-dir", help="SQLite DB/state directory."),
    batch_index: int | None = typer.Option(None, "--batch-index", help="Target batch shard index."),
) -> None:
    """Run rule-based validation on a job's dataset."""
    settings = _resolve_settings(data_dir=data_dir, batch_index=batch_index)
    engine = BatchExecutionEngine(settings)
    report = engine.validate_job_dataset(job_id)
    console.print(json.dumps(report.model_dump(mode="json"), indent=2))


@app.command()
def export(
    job_id: str,
    data_dir: Path | None = typer.Option(None, "--data-dir", help="SQLite DB/state directory."),
    batch_index: int | None = typer.Option(None, "--batch-index", help="Target batch shard index."),
) -> None:
    """Export consolidated JSON, JSONL, instruction_format.jsonl, and statistics.json."""
    settings = _resolve_settings(data_dir=data_dir, batch_index=batch_index)
    engine = BatchExecutionEngine(settings)
    final_dir = engine.export_job(job_id)
    console.print(f"[green]Exported dataset to {final_dir}[/green]")


@app.command()
def verify_export(final_dir: Path) -> None:
    """Verify the JSONL shards in an exported final_dataset directory."""
    try:
        count = verify_export_checksums(final_dir)
    except DatasetStorageError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(f"Verified {count} JSONL {'shard' if count == 1 else 'shards'}.")


@app.command()
def mcp() -> None:
    """Start the DistillKit MCP server over stdio."""
    from distillkit.mcp.server import main as mcp_main

    mcp_main()


if __name__ == "__main__":
    app()
