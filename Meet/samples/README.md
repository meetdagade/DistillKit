# DistillKit — Multi-Domain Cyber 60k Synthetic Dataset & End-to-End Pipeline

This directory packages the complete **60,000-pair** multi-domain cybersecurity synthetic Q&A dataset, normalized `SourceChunk` corpora across all 4 domains, validation/audit reports, and the unified end-to-end Jupyter notebook ([DistillKit_Cyber_60k_EndToEnd_Pipeline.ipynb](./DistillKit_Cyber_60k_EndToEnd_Pipeline.ipynb)).

## Dataset Summary (`60,000` Valid Records)

- **Total Validated Records:** `60,000` (`0` validation errors, `0` warnings, `0` duplicate IDs, `0` duplicate questions)
- **Average Answer Length:** `451.87` characters
- **Quality & Grounding Audit Flags:**
  - `<think>` tag leaks: `0`
  - Off-KEV CVE rows in KEV slice: `0`
  - Short answers (`< 100` chars): `6`
  - Invented numeric CVSS scores (flagged by regex): `4`

### Domain Breakdown

| Domain | Records | Share | Source Corpus |
| :--- | ---: | ---: | :--- |
| `cisa_known_exploited_vulnerabilities_incident_triage` | 22,380 | 37.30% | CISA KEV Catalog (`1,825` CVEs) |
| `modern_nvd_cve_vulnerability_analysis_and_triage_2025_2026` | 14,033 | 23.39% | NIST NVD 2.0 API (`8,000` CVEs, 2025–2026) |
| `mitre_att_ck_enterprise_threat_techniques_and_mitigations` | 12,935 | 21.56% | MITRE ATT&CK Enterprise STIX (`1,770` active objects) |
| `owasp_application_security_controls_and_cheat_sheets` | 10,652 | 17.75% | OWASP CheatSheetSeries (`144` docs / `8,954` chunks) |
| **Total** | **60,000** | **100.00%** | **4 Cybersecurity Domains (`20,549` SourceChunks)** |

## Pipeline Overview

1. **Setup & Source Grounding (`distillkit.core.source_grounding` + `scripts/fetch_cyber_corpora.py`)**
   - Streams and normalizes all 4 corpora via `iter_file_chunks()` / `resolve_source_paths()` into structured `SourceChunk` JSONL files (`source_reference`, cleaned `content`, `metadata`):
     - CISA KEV (`1,825` chunks)
     - NIST NVD 2025–2026 (`8,000` chunks)
     - MITRE ATT&CK Enterprise (`1,770` chunks)
     - OWASP CheatSheetSeries (`8,954` chunks from `144` markdown cheat sheets)
2. **Stage 1 — 20k+ KEV Generation (`22,380` Golden KEV Records)**
   - **Kaggle `2x T4` Distributed `vLLM` Runner:** Parallel GPU 0 (`:8000`) and GPU 1 (`:8001`) `vLLM` servers running `Qwen/Qwen3-8B-AWQ` (with automatic fallback to `Qwen/Qwen3-4B` and `Ollama qwen3:8b`) across disjoint shard offsets.
   - **Local Multi-Provider Parallel API Pool (`scripts/run_parallel_api_pool.py`):** Work-stealing `work_queue.json` across Groq, native Google Gemini (`gemini`), NVIDIA NIM, OpenRouter, and Z.ai loaded strictly from `.env.keys` / environment variables.
   - **Purification (`purify_kev_20k`):** Filtered `23,460` raw KEV rows (dropped `288` `allam-2-7b`, `3` `<100`-char answers, `32` off-KEV CVE references) down to `23,137` clean rows and selected `22,380` golden KEV pairs.
3. **Stage 2 — 40k Multi-Domain Upgrade via Modal Cloud `L4` (`37,620` Kept Records)**
   - `scripts/modal_40k_runner.py` executed 6 disjoint shard configs (`examples/modal_40k/{nvd_1,nvd_2,attack_1,attack_2,owasp_1,owasp_2}.yaml`) on detached Modal `L4` GPUs (`Qwen/Qwen3-8B-AWQ`) with persistent Hugging Face volume caching (`distillkit-model-cache`), 50-set calibration budget guard (`$12.50` cap), 60-second SQLite WAL checkpoints + volume commits (`distillkit-40k-outputs`), and `--download-only`.
   - Ingested `37,728` raw Modal records (`attack_1`: `6,471`, `attack_2`: `6,464`, `nvd_1`: `7,000`, `nvd_2`: `7,033`, `owasp_1`: `5,413`, `owasp_2`: `5,239`), removing `19` duplicates and `89` invalid rows to yield `37,620` kept records.
4. **Purification, `60,000`-Pair Merge, Validation & Audit (`scripts/merge_60k.py`)**
   - Merged Stage 1 (`22,380`) + Stage 2 (`37,620`) into `60,000` deduplicated, `DatasetValidator`-verified records (`0` errors, `0` warnings) and split the JSONL artifacts into `< 50 MB` parts for clean GitHub storage.

## File Inventory

| Path | Description |
| :--- | :--- |
| [DistillKit_Cyber_60k_EndToEnd_Pipeline.ipynb](./DistillKit_Cyber_60k_EndToEnd_Pipeline.ipynb) | Unified 4-section Jupyter notebook covering source grounding, Stage 1 KEV (Kaggle `2x T4` vLLM + API pool), Stage 2 Modal `L4` 40k runner, and 60k merge/validation/audit. |
| [source/known_exploited_vulnerabilities.csv](./source/known_exploited_vulnerabilities.csv) | Raw CISA KEV catalog CSV (`1,825` vulnerability records). |
| [source/kev_normalized_chunks.jsonl](./source/kev_normalized_chunks.jsonl) | Normalized CISA KEV `SourceChunk` JSONL (`1,825` chunks). |
| [source/nvd_2025_2026_normalized_chunks.jsonl](./source/nvd_2025_2026_normalized_chunks.jsonl) | Normalized NIST NVD 2025–2026 `SourceChunk` JSONL (`8,000` chunks). |
| [source/mitre_attack_normalized_chunks.jsonl](./source/mitre_attack_normalized_chunks.jsonl) | Normalized MITRE ATT&CK Enterprise STIX `SourceChunk` JSONL (`1,770` chunks). |
| [source/owasp_cheatsheets_normalized_chunks.jsonl](./source/owasp_cheatsheets_normalized_chunks.jsonl) | Normalized OWASP CheatSheetSeries `SourceChunk` JSONL (`8,954` chunks across `144` markdown files). |
| [dataset/dataset_part_01.jsonl](./dataset/dataset_part_01.jsonl) | Final 60k dataset part 1 (`30,000` `DatasetRecord` rows, `28.29 MiB`). |
| [dataset/dataset_part_02.jsonl](./dataset/dataset_part_02.jsonl) | Final 60k dataset part 2 (`30,000` `DatasetRecord` rows, `28.37 MiB`). |
| [dataset/instruction_format_part_01.jsonl](./dataset/instruction_format_part_01.jsonl) | Instruction-tuning JSONL export part 1 (`30,000` rows, `24.62 MiB`). |
| [dataset/instruction_format_part_02.jsonl](./dataset/instruction_format_part_02.jsonl) | Instruction-tuning JSONL export part 2 (`30,000` rows, `24.72 MiB`). |
| [dataset/statistics.json](./dataset/statistics.json) | Domain breakdown, KEV purification stats, Modal shard counts, teacher model counts, and validation summary. |
| [dataset/audit_report.json](./dataset/audit_report.json) | Schema validation results (`0` errors, `0` warnings) and factual grounding audit flags. |

## Recombining Split JSONL Parts

Each JSONL release artifact is split evenly into two valid JSONL files (`30,000` rows each, all `< 30 MiB`) so every file stays well below GitHub's `50 MB` threshold. Recombine them into single `60,000`-line files with a 1-liner:

- **Linux / macOS (`bash` / `zsh`):**
  ```bash
  cat Meet/samples/dataset/dataset_part_01.jsonl Meet/samples/dataset/dataset_part_02.jsonl > dataset.jsonl && cat Meet/samples/dataset/instruction_format_part_01.jsonl Meet/samples/dataset/instruction_format_part_02.jsonl > instruction_format.jsonl
  ```

- **Windows (`cmd`):**
  ```cmd
  type Meet\samples\dataset\dataset_part_01.jsonl Meet\samples\dataset\dataset_part_02.jsonl > dataset.jsonl && type Meet\samples\dataset\instruction_format_part_01.jsonl Meet\samples\dataset\instruction_format_part_02.jsonl > instruction_format.jsonl
  ```
