"""Integration tests for MCP server tools, resources, prompts, and CLI."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

from typer.testing import CliRunner

from distillkit.cli.main import app
from distillkit.core.config import AppSettings
from distillkit.mcp.server import create_mcp_server


def _tool_result_text(result: object) -> str:
    content = getattr(result, "content", result)
    if isinstance(content, tuple):
        content = content[0]
    if not isinstance(content, Sequence) or not content:
        raise AssertionError("MCP tool result did not contain content")
    text = getattr(content[0], "text", None)
    if not isinstance(text, str):
        raise AssertionError("MCP tool result content did not contain text")
    return text


async def test_estimate_cost_without_creating_a_job(tmp_path: Path) -> None:
    settings = AppSettings(data_dir=tmp_path / "data", output_directory=tmp_path / "output")
    server = create_mcp_server(settings)
    params = {
        "chunk_count": 11,
        "pairs_per_chunk": 2,
        "input_tokens_per_pair": 1000,
        "output_tokens_per_pair": 250,
        "input_usd_per_million": 1.25,
        "output_usd_per_million": 4,
    }
    result = await server.call_tool("distillkit_estimate_cost", params)
    assert json.loads(_tool_result_text(result)) == {
        "total_batches": 2,
        "total_pairs": 22,
        "input_tokens": 22000,
        "output_tokens": 5500,
        "total_tokens": 27500,
        "estimated_cost_usd": 0.0495,
    }
    params["chunk_count"] = 0
    empty = await server.call_tool("distillkit_estimate_cost", params)
    assert all(value == 0 for value in json.loads(_tool_result_text(empty)).values())


async def test_mcp_server_tools_resources_and_prompts(tmp_path: Path) -> None:
    settings = AppSettings(
        data_dir=tmp_path / ".distillkit",
        output_directory=tmp_path / "generated_datasets",
    )
    server = create_mcp_server(settings)

    tools = await server.list_tools()
    tool_names = {t.name for t in tools}
    expected_tools = {
        "list_models",
        "check_model",
        "pull_model",
        "list_providers",
        "configure_dataset",
        "preview_dataset",
        "start_generation",
        "pause_generation",
        "resume_generation",
        "stop_generation",
        "get_job_status",
        "get_batch_status",
        "get_generation_logs",
        "validate_dataset",
        "retry_failed_records",
        "export_dataset",
        "get_dataset_statistics",
    }
    assert expected_tools.issubset(tool_names)

    prompts = await server.list_prompts()
    prompt_names = {p.name for p in prompts}
    assert "configure_dataset_prompt" in prompt_names
    assert "dataset_export_prompt" in prompt_names

    resources = await server.list_resources()
    resource_uris = {str(r.uri) for r in resources}
    assert "distillkit://models" in resource_uris
    assert "distillkit://providers" in resource_uris
    assert "distillkit://jobs" in resource_uris

    # Test preview_dataset tool
    preview_res = await server.call_tool(
        "preview_dataset",
        {
            "domain": "Cybersecurity",
            "number_of_batches": 2,
            "questions_per_set": 3,
            "model": "qwen3:8b",
        },
    )
    preview_data = json.loads(_tool_result_text(preview_res))
    assert preview_data["total_sets"] == 20
    assert preview_data["total_questions"] == 60

    # Test configure_dataset tool
    cfg_res = await server.call_tool(
        "configure_dataset",
        {
            "domain": "Cybersecurity",
            "number_of_batches": 1,
            "questions_per_set": 2,
            "model": "qwen3:8b",
        },
    )
    cfg_data = json.loads(_tool_result_text(cfg_res))
    job_id = cfg_data["job_id"]
    assert cfg_data["status"] == "CONFIGURED"

    # Confirmation guard on start_generation and pull_model
    start_no_confirm = await server.call_tool(
        "start_generation", {"job_id": job_id, "confirm": False}
    )
    assert json.loads(_tool_result_text(start_no_confirm))["status"] == "confirmation_required"

    pull_no_confirm = await server.call_tool(
        "pull_model", {"model": "qwen3:8b", "confirm": False}
    )
    assert json.loads(_tool_result_text(pull_no_confirm))["status"] == "confirmation_required"

    # Check get_job_status
    status_res = await server.call_tool("get_job_status", {"job_id": job_id})
    assert json.loads(_tool_result_text(status_res))["job_id"] == job_id


def test_cli_preview_and_init(tmp_path: Path) -> None:
    runner = CliRunner()
    res_init = runner.invoke(
        app,
        [
            "init",
            "--data-dir",
            str(tmp_path / ".distillkit"),
            "--output-dir",
            str(tmp_path / "out"),
        ],
    )
    assert res_init.exit_code == 0
    assert "Initialized DistillKit" in res_init.stdout

    res_prev = runner.invoke(
        app,
        [
            "preview",
            "--domain",
            "Cybersecurity",
            "--batches",
            "2",
            "--questions-per-set",
            "3",
            "--model",
            "qwen3:8b",
        ],
    )
    assert res_prev.exit_code == 0
    assert "Total sets: 20" in res_prev.stdout
    assert "Total questions: 60" in res_prev.stdout
