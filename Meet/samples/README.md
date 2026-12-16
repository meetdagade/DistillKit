# DistillKit — CISA KEV 20k+ Synthetic Dataset & End-to-End Pipeline

This directory packages the complete CISA Known Exploited Vulnerabilities (KEV) synthetic Q&A dataset, normalized source chunks, validation/audit reports, and a unified end-to-end Jupyter notebook (`DistillKit_KEV_20k_EndToEnd_Pipeline.ipynb`).

## Pipeline Overview

1. **Source Grounding & Normalization (`distillkit.core.source_grounding`)**
   - Raw CISA KEV catalog (`known_exploited_vulnerabilities.csv`, **1,825** CVE records) is streamed and normalized into structured `SourceChunk` records (`source_reference`, cleaned `content`, `metadata`) with URL/boilerplate stripping.
2. **Multi-Teacher Generation**
   - **Kaggle 2x T4 Distributed `vLLM` Runner:** Parallel GPU 0 (`:8000`) and GPU 1 (`:8001`) `vLLM` servers running `Qwen/Qwen3-8B-AWQ` (with automatic fallback to `Qwen/Qwen3-4B` and `Ollama qwen3:8b`) across disjoint shard offsets (`16,919` kept pairs across 3 Kaggle 2x T4 notebooks).
   - **Local Multi-Provider Parallel API Pool:** Work-stealing queue (`work_queue.json`) across Groq, native Google Gemini (`gemini`), NVIDIA NIM, OpenRouter, and Z.ai with transient backoff and daily-quota model rotation (`6,541` kept pairs across pool, gap-API, and Groq shard_1).
3. **Merge, Deduplication, Schema Validation & Factual Grounding Audit**
   - `scripts/merge_kev_shards.py` + `DatasetValidator` merged **25,100** raw records from **95** JSONL files, removed **1,600** duplicate questions and **40** incomplete/failed records, and produced **23,460** valid Q&A pairs (`0` malformed JSON, `0` validation errors, `6` minor difficulty-label warnings, avg answer length `519.07` chars).

## File Inventory

| Path | Description |
| :--- | :--- |
| [DistillKit_KEV_20k_EndToEnd_Pipeline.ipynb](./DistillKit_KEV_20k_EndToEnd_Pipeline.ipynb) | Unified 4-section Jupyter notebook covering KEV normalization, Kaggle 2x T4 vLLM runner, local multi-provider API pool, and merge/validation/audit. |
| [source/known_exploited_vulnerabilities.csv](./source/known_exploited_vulnerabilities.csv) | Raw CISA KEV catalog CSV (1,825 vulnerability records). |
| [source/kev_normalized_chunks.jsonl](./source/kev_normalized_chunks.jsonl) | Normalized `SourceChunk` JSONL (`source_reference`, `content`, `metadata`) produced by `distillkit.core.source_grounding`. |
| [dataset/dataset.jsonl](./dataset/dataset.jsonl) | Final merged & validated DistillKit dataset (`23,460` records). |
| [dataset/instruction_format.jsonl](./dataset/instruction_format.jsonl) | Instruction-tuning JSONL export (`23,460` records). |
| [dataset/statistics.json](./dataset/statistics.json) | Source breakdown, teacher model counts, difficulty/question-type distributions, and validation summary. |
| [dataset/audit_report.json](./dataset/audit_report.json) | Schema validation issues and KEV factual grounding audit flags (`think_leak: 0`, `invalid_records: 0`). |
