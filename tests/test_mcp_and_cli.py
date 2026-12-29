"""Integration tests for MCP server tools, resources, prompts, and CLI."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import pytest
from mcp.server.fastmcp.exceptions import ToolError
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
        "distillkit_export_dpo_pairs",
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


async def test_export_dpo_pairs(tmp_path: Path) -> None:
    output = tmp_path / "exports"
    server = create_mcp_server(AppSettings(data_dir=tmp_path / "db", output_directory=output))
    pairs = [
        {"prompt": "Say hello", "chosen": "こんにちは", "rejected": "Goodbye"},
        {"prompt": "Two lines", "chosen": "A\nB", "rejected": 'One "line"'},
    ]

    result = await server.call_tool("distillkit_export_dpo_pairs", {"pairs": pairs})
    data = json.loads(_tool_result_text(result))
    path = Path(data["path"])
    assert path.parent == output
    assert path.suffix == ".jsonl"
    assert data["count"] == len(pairs)
    lines = path.read_text(encoding="utf-8").splitlines()
    assert [json.loads(line) for line in lines] == pairs

    # A second export must leave the first preference set intact.
    await server.call_tool("distillkit_export_dpo_pairs", {"pairs": pairs[:1]})
    assert len(list(output.glob("*.jsonl"))) == 2
    assert path.read_text(encoding="utf-8").splitlines() == lines


@pytest.mark.parametrize(
    "pairs",
    [
        [],
        [{"prompt": "P", "chosen": "A"}],
        [{"prompt": "P", "chosen": 3, "rejected": "B"}],
        [{"prompt": "  ", "chosen": "A", "rejected": "B"}],
        [
            {"prompt": "P", "chosen": "A", "rejected": "B"},
            {"prompt": "P", "chosen": "A", "rejected": "B", "extra": True},
        ],
    ],
)
async def test_invalid_dpo_pairs_do_not_publish_a_file(
    tmp_path: Path, pairs: list[dict[str, object]]
) -> None:
    output = tmp_path / "exports"
    server = create_mcp_server(AppSettings(data_dir=tmp_path / "db", output_directory=output))
    with pytest.raises(ToolError, match="validation error"):
        await server.call_tool("distillkit_export_dpo_pairs", {"pairs": pairs})
    assert not list(output.iterdir())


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
