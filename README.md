<div align="center">

# DistillKit

**Local-first and cloud-scalable synthetic knowledge distillation framework with a Typer CLI and 17-tool MCP server.**

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![CI](https://github.com/meetdagade/DistillKit/actions/workflows/ci.yml/badge.svg)](https://github.com/meetdagade/DistillKit/actions/workflows/ci.yml)
[![Tests: 54 passed](https://img.shields.io/badge/tests-54%20passed-brightgreen)](docs/testing.md)
[![MCP Server: 17 tools](https://img.shields.io/badge/MCP-17%20tools-7C3AED)](distillkit/mcp/server.py)
[![Showcase: 60,000 pairs](https://img.shields.io/badge/showcase-60%2C000%20pairs-0EA5E9)](Meet/samples/README.md)

[Features](#features) · [Architecture](#architecture) · [60k Showcase](#60k-showcase) · [Quick Start](#quick-start) · [Cloud & Parallel Runners](#cloud--parallel-runners) · [MCP Server](#mcp-server) · [Testing](#testing)

</div>

---

**DistillKit** enables AI coding agents (Claude Code, Cursor, Antigravity) and standalone CLI pipelines to generate large-scale, source-grounded synthetic question-answer datasets in reproducible batches and export them in training-ready JSON and JSONL formats.

## Features

- **Multi-Corpus Source Grounding** ([`distillkit/core/source_grounding.py`](distillkit/core/source_grounding.py)) — O(1)-RAM `StreamingSourceCorpus` normalizes CISA KEV CSVs, NIST NVD CVE 2.0 JSON, MITRE ATT&CK STIX JSON, OWASP CheatSheetSeries Markdown, JSONL, and plain text into grounded `SourceChunk` slices with URL/boilerplate stripping and CVE reference verification (`resolve_source_reference`).
- **6 Provider Modes Across 5 Built-in Backends** ([`distillkit/providers/`](distillkit/providers/)) — Local-first **Ollama** (`ollama`), **OpenAI-Compatible / vLLM** (`openai_compatible` for vLLM, OpenAI, Groq, NVIDIA NIM, OpenRouter, Z.ai), **Native Google Gemini** (`gemini` with AI Studio `AQ.` key support), **Hugging Face** (`huggingface` via Inference API and local `transformers`), and **Custom HTTP** (`custom_http` with JSON mapping and `${ENV_VAR}` header injection).
- **O(1) Sliding-Window + SQLite Deduplication** ([`distillkit/generators/deduplication.py`](distillkit/generators/deduplication.py)) — `QuestionDeduplicator` pairs O(1) 16-byte BLAKE2b normalized-question hashing (backed by SQLite lookup) with a bounded sliding-window similarity filter (`SequenceMatcher` + character-count prefilter, default window `500`, threshold `0.85`).
- **Pause/Resume Crash Recovery** ([`distillkit/core/engine.py`](distillkit/core/engine.py), [`distillkit/storage/database.py`](distillkit/storage/database.py)) — SQLite-backed job, batch, set, and record state with immediate record commits, safe `pause` / `stop` / `resume`, sharded `--batch-index` isolation, and targeted `retry_failed_records`.
- **Secret Redaction & SSRF Guardrails** ([`distillkit/utils/security.py`](distillkit/utils/security.py)) — `redact_secrets()` and `RedactingFilter` scrub Bearer tokens and provider keys from logs and SQLite `execution_logs`; `validate_http_url()` blocks private, loopback, and link-local SSRF targets by default; `safe_resolve_path()` prevents directory traversal.

## Architecture

```mermaid
flowchart LR
    SC["Source Corpora (CISA KEV, NVD 2.0, ATT&CK STIX, OWASP MD)"] -->|"iter_file_chunks()"| ENG["BatchExecutionEngine"]
    ENG <-->|"Question + Answer Inference"| PROV["Providers (Ollama, OpenAI/vLLM, Gemini AQ., HF, Custom HTTP)"]
    ENG -->|"Persist + Shard"| STORE["SQLite + Atomic Sharded Exporter"]
    STORE --> VAL["DatasetValidator"]
    VAL --> OUT["instruction_format.jsonl"]
```

<details>
<summary>Package Layout (<code>distillkit/</code>)</summary>

```text
distillkit/
├── core/        # Configuration, Pydantic models, StreamingSourceCorpus, BatchExecutionEngine
├── providers/   # BaseModelProvider, Ollama, OpenAI-compatible, Gemini, Hugging Face, Custom HTTP, Registry
├── generators/  # QuestionGenerator, AnswerGenerator, QuestionDeduplicator, JSON extraction
├── validators/  # Deterministic & optional model-assisted DatasetValidator
├── storage/     # SQLite Database & O(1)-RAM atomic sharded DatasetStorage exporter
├── mcp/         # Official Python MCP SDK server (17 tools, 6 resources, 5 prompts)
├── cli/         # Standalone Typer + Rich CLI
└── utils/       # Secret-redacting logging, SSRF URL validation, safe path resolution
```

</details>

## 60k Showcase

The repository includes a complete, verified **60,000-pair multi-domain cybersecurity synthetic Q&A dataset** packaged under [`Meet/samples/`](Meet/samples/README.md), combining Stage 1 CISA KEV distillation (Kaggle `2x T4` vLLM + parallel API pool) with Stage 2 Modal `L4` cloud shards (`Qwen/Qwen3-8B-AWQ`).

### Domain Breakdown

| Domain | Records | Share | Source Corpus |
| :--- | ---: | ---: | :--- |
| `cisa_known_exploited_vulnerabilities_incident_triage` | 22,380 | 37.30% | CISA KEV Catalog (`1,825` CVEs) |
| `modern_nvd_cve_vulnerability_analysis_and_triage_2025_2026` | 14,033 | 23.39% | NIST NVD 2.0 API (`8,000` CVEs, 2025–2026) |
| `mitre_att_ck_enterprise_threat_techniques_and_mitigations` | 12,935 | 21.56% | MITRE ATT&CK Enterprise STIX (`1,770` active objects) |
| `owasp_application_security_controls_and_cheat_sheets` | 10,652 | 17.75% | OWASP CheatSheetSeries (`144` docs / `8,954` chunks) |
| **Total** | **60,000** | **100.00%** | **4 Cybersecurity Domains (`20,549` SourceChunks)** |

### Quality & Audit Summary

> [!NOTE]
> Verified directly from [`Meet/samples/dataset/statistics.json`](Meet/samples/dataset/statistics.json) and [`Meet/samples/dataset/audit_report.json`](Meet/samples/dataset/audit_report.json):
> - **Schema & Integrity:** `60,000 / 60,000` valid (`0` errors, `0` warnings, `0` invalid records)
> - **Uniqueness:** `0` duplicate IDs, `0` duplicate questions
> - **Grounding & Cleanliness:** `0` `<think>` tag leaks, `0` off-KEV CVEs in the KEV slice, `451.87` avg. answer length (chars)

### Showcase Artifacts

- Overview & recombine instructions: [`Meet/samples/README.md`](Meet/samples/README.md)
- End-to-end pipeline notebook: [`Meet/samples/DistillKit_Cyber_60k_EndToEnd_Pipeline.ipynb`](Meet/samples/DistillKit_Cyber_60k_EndToEnd_Pipeline.ipynb)
- Normalized `SourceChunk` corpora: [`Meet/samples/source/`](Meet/samples/source/)
- Split `< 50 MB` JSONL dataset parts & reports: [`Meet/samples/dataset/`](Meet/samples/dataset/)

## Quick Start

### Installation

**Linux / macOS:**

```bash
git clone https://github.com/meetdagade/DistillKit.git
cd DistillKit
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

**Windows (PowerShell):**

```powershell
git clone https://github.com/meetdagade/DistillKit.git
cd DistillKit
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e .
```

### CLI Workflow

```bash
# 1. Initialize SQLite database & output directories, then verify environment
distillkit init
distillkit doctor

# 2. Discover available models for a provider
distillkit models --provider ollama

# 3. Preview batch hierarchy, source chunks, and wall-clock/size estimates
distillkit preview --config examples/cybersecurity_acceptance.yaml

# 4. Run generation (supports --batch-index, --data-dir, --output-dir, --job-id)
distillkit generate --config examples/cybersecurity_acceptance.yaml --yes

# 5. Monitor, resume after interruption, validate, and export
distillkit status <JOB_ID>
distillkit resume <JOB_ID>
distillkit validate <JOB_ID>
distillkit export <JOB_ID>
```

Each export regenerates `final_dataset/README.md` from the shard manifest. The Hugging Face dataset card lists row and shard counts. Its [dataset configurations](https://huggingface.co/docs/hub/datasets-manual-configuration) keep full records separate from instruction pairs and select the instructions by default when available. Keep any hand-written notes outside the export folder.

See [`docs/cli_reference.md`](docs/cli_reference.md) and [`docs/configuration.md`](docs/configuration.md) for full options.

## Cloud & Parallel Runners

Production orchestration scripts under [`scripts/`](scripts/) scale DistillKit across Kaggle, Colab, Modal `L4` GPUs, and multi-key API pools:

| Script | Purpose | Key Flags / Outputs |
| :--- | :--- | :--- |
| [`scripts/fetch_cyber_corpora.py`](scripts/fetch_cyber_corpora.py) | Fetches & verifies NVD 2.0 (2025–2026), MITRE ATT&CK STIX, and OWASP CheatSheetSeries | `--output-dir`, `--target-nvd`, `--force` -> `corpora_40k/` |
| [`scripts/generate_kaggle_notebooks.py`](scripts/generate_kaggle_notebooks.py) | Generates 3 fail-safe Kaggle `2x T4` `vLLM` shard notebooks (`Qwen/Qwen3-8B-AWQ`) | Writes notebooks into `kaggle_export/` |
| [`scripts/generate_colab_bundle.py`](scripts/generate_colab_bundle.py) | Packages a clean `DistillKit.zip` and 1-hour Colab shard notebook | Writes bundle into `colab_export/` |
| [`scripts/run_parallel_api_pool.py`](scripts/run_parallel_api_pool.py) | Self-healing multi-worker Groq + Gemini API pool over atomic `work_queue.json` | `--env-file`, `--smoke-test`, `--preflight-only`, `--auto-merge` |
| [`scripts/modal_40k_runner.py`](scripts/modal_40k_runner.py) | Budget-guarded Modal `L4` runner for 6 disjoint cyber shards (`<= $12.50` calibration) | `--prepare-only`, `--calibrate`, `--launch-detached`, `--download-only`, `--auto-merge` |
| [`scripts/merge_kev_shards.py`](scripts/merge_kev_shards.py) | Merges and validates Kaggle/Colab, Groq, API pool, and gap KEV shards | `--output-dir` -> `merged_20k/` |
| [`scripts/merge_60k.py`](scripts/merge_60k.py) | Purifies golden KEV slice, merges Modal 40k shards, validates, and audits | `--merged-20k`, `--modal-dir`, `--output-dir` -> `merged_60k/` |

## MCP Server

DistillKit exposes **17 MCP tools**, **6 read-only resources**, and **5 prompt templates** over `stdio` via [`distillkit/mcp/server.py`](distillkit/mcp/server.py) (`distillkit-mcp` or `distillkit mcp`).

**Linux / macOS (`claude_desktop_config.json` / Cursor MCP config):**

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

**Windows:** Set `"command"` to `C:\\path\\to\\DistillKit\\.venv\\Scripts\\distillkit-mcp.exe`. See [`examples/mcp_client_config.json`](examples/mcp_client_config.json) and [`docs/mcp_tools.md`](docs/mcp_tools.md).

## Output Layout & Sample Record

```text
generated_datasets/<domain>/job_<job_id>/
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
    ├── part_01.jsonl                  # Sharded JSONL exports (50,000 rows/shard)
    ├── instruction_format_part_01.jsonl
    └── statistics.json
```

Sample record from [`Meet/samples/dataset/instruction_format_part_01.jsonl`](Meet/samples/dataset/instruction_format_part_01.jsonl):

```json
{"id": "cyber_000001", "instruction": "Which CVE ID is associated with the Palo Alto Networks PAN-OS Management Interface OS Command Injection Vulnerability?", "input": "", "output": "The CVE ID associated with the Palo Alto Networks PAN-OS Management Interface OS Command Injection Vulnerability is CVE-2024-9474. This vulnerability allows for privilege escalation through the web-based management interface, affecting several PAN products, including firewalls and VPN concentrators. The Common Weakness Enumeration (CWE) for this vulnerability is CWE-77, and it is marked as having known ransomware campaign use.", "domain": "cisa_known_exploited_vulnerabilities_incident_triage", "source_reference": "CVE-2024-9474", "difficulty": "beginner", "question_type": "technical"}
```

## Security

- **Environment-Only Credentials:** Provider keys (`OPENAI_API_KEY`, `GEMINI_API_KEY` / `GOOGLE_API_KEY`, `HF_TOKEN`, `${ENV_VAR}` custom headers) are resolved from environment variables and excluded from `config.json` and dataset exports.
- **Secret Redaction:** `RedactingFilter` and `redact_secrets()` mask Bearer tokens, provider API keys (OpenAI, OpenRouter, NVIDIA NIM, Groq, Hugging Face, Google Gemini `AQ.` / AI Studio, and Z.ai), and configured secrets in logs and SQLite `execution_logs`.
- **SSRF & Path Traversal Protection:** `validate_http_url()` blocks private, loopback, link-local, reserved, and multicast endpoints by default; `safe_resolve_path()` confines exports inside the configured output directory.

See [`docs/security.md`](docs/security.md) for details.

## Testing

Install development dependencies and run the non-live test suite (unit, mocked integration, CLI, and MCP tests):

```powershell
pip install -e ".[dev]"
.\.venv\Scripts\python.exe -m pytest -m "not real_model" -q
```

Verified result: **`54 passed, 1 deselected`** (`real_model` is optional and requires a running Ollama server; see [`docs/testing.md`](docs/testing.md)).
