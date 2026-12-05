# DistillKit

**DistillKit** is a modular, local-first Python framework and MCP (Model Context Protocol) server for synthetic dataset generation and knowledge distillation. It enables AI coding agents (Claude Code, Cursor, Antigravity, etc.) and standalone CLI users to generate large-scale, domain-specific question-answer datasets in reproducible batches and export them in training-ready JSON and JSONL formats.

## Features

- **Exact Batch & Set Hierarchy**: `total_questions = number_of_batches × 10 × questions_per_set` (`sets_per_batch = 10` by default).
- **Single-Model Dual-Role Inference**: Uses the selected model for both question generation and teacher answering via separate inference calls and role-specific system prompts (extensible to a separate `teacher_model`).
- **Multi-Provider Architecture**:
  - **Ollama** (local-first default at `http://localhost:11434`, with model discovery, loading/unloading, and confirmation-gated pulling)
  - **OpenAI-Compatible APIs** (custom `base_url` and env-based `OPENAI_API_KEY`)
  - **Hugging Face** (Inference API and optional local `transformers` with explicit load confirmation)
  - **Custom HTTP** (configurable request/response JSON mapping, `${ENV_VAR}` header secrets, SSRF protection)
- **Resilient Execution & Recovery**: SQLite-backed job, batch, set, and record state with immediate record persistence, safe pause/stop/resume, and failed-record retries.
- **Atomic JSON & JSONL Exports**: Independent per-batch artifacts (`questions.json`, `answers.json`, `dataset.json`, `dataset.jsonl`) and consolidated `final_dataset/` exports including clean `instruction_format.jsonl` for fine-tuning.
- **MCP Server & CLI**: Full 17-tool MCP server (`distillkit-mcp`) plus standalone Typer CLI (`distillkit`).

## Architecture Overview

```text
distillkit/
├── core/        # Configuration, Pydantic models, exceptions, BatchExecutionEngine
├── providers/   # BaseModelProvider, Ollama, OpenAI-compatible, Hugging Face, Custom HTTP, Registry
├── generators/  # QuestionGenerator, AnswerGenerator, QuestionDeduplicator, JSON extraction
├── validators/  # Rule-based & optional model-assisted DatasetValidator
├── storage/     # SQLite Database (migrations/indexes) & atomic DatasetStorage exporter
├── mcp/         # Official Python MCP SDK server (tools, resources, prompts)
├── cli/         # Standalone Typer + Rich CLI
└── utils/       # Secret-redacting logging, SSRF URL validation, safe path resolution
```

## Installation

### Linux / macOS

```bash
git clone <repository-url>
cd DistillKit
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

### Windows (PowerShell)

```powershell
git clone <repository-url>
cd DistillKit
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e .
```

Initialize and verify:

```bash
distillkit init
distillkit doctor
```

## Quick Start (CLI)

```bash
# 1. Discover available Ollama models
distillkit models --provider ollama

# 2. Preview a generation plan (2 batches x 10 sets x 3 questions = 60 records)
distillkit preview --config examples/cybersecurity_acceptance.yaml

# 3. Run generation
distillkit generate --config examples/cybersecurity_acceptance.yaml --yes

# 4. Check status, validate, and export
distillkit status <JOB_ID>
distillkit validate <JOB_ID>
distillkit export <JOB_ID>
```

## MCP Server Connection

Add DistillKit to your coding agent's MCP configuration (e.g., Claude Code or Cursor):

```json
{
  "mcpServers": {
    "distillkit": {
      "command": "/path/to/DistillKit/.venv/bin/distillkit-mcp",
      "env": {
        "OLLAMA_HOST": "http://localhost:11434"
      }
    }
  }
}
```

On Windows, point `"command"` to `C:\\path\\to\\DistillKit\\.venv\\Scripts\\distillkit-mcp.exe`.

## Dataset Output Layout

```text
generated_datasets/cybersecurity/job_<job_id>/
├── metadata.json
├── config.json
├── progress.json
├── batch_001/
│   ├── questions.json
│   ├── answers.json
│   ├── dataset.json
│   └── dataset.jsonl
└── final_dataset/
    ├── dataset.json
    ├── dataset.jsonl
    ├── instruction_format.jsonl
    └── statistics.json
```

Clean `instruction_format.jsonl` records:

```jsonl
{"instruction":"Explain SQL injection.","output":"SQL injection is a vulnerability..."}
```

## Testing

```bash
pip install -e ".[dev]"
pytest -v
```

See [docs/testing.md](docs/testing.md) for unit, integration, and optional real-model Ollama test instructions.
