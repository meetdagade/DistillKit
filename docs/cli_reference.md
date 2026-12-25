# CLI Reference

- `distillkit init` — Initialize `.distillkit/` SQLite database and `generated_datasets/`.
- `distillkit doctor` — Check Python, SQLite, permissions, MCP SDK, and Ollama connectivity.
- `distillkit providers` — List providers and connection status.
- `distillkit models [--provider ollama]` — List available models.
- `distillkit configure [--save-path distillkit_config.yaml]` — Interactive configuration wizard.
- `distillkit preview [--config FILE | --domain ...]` — Preview batch/set/question counts.
- `distillkit generate [--config FILE | --domain ...] [--yes]` — Run a generation job.
- `distillkit status JOB_ID` — Show job and batch progress.
- `distillkit resume JOB_ID` — Resume an interrupted, paused, or stopped job.
- `distillkit stop JOB_ID` — Mark a job as stopped safely.
- `distillkit validate JOB_ID` — Run deterministic rule-based validation.
- `distillkit export JOB_ID` — Export `final_dataset/` JSON, JSONL, and `instruction_format.jsonl`.
- `distillkit verify-export FINAL_DIR` — Check the [JSONL shard checksums](dataset_formats.md#verifying-an-export) in a local export. Exits 1 on a missing or invalid file or checksum.
- `distillkit mcp` — Run the MCP stdio server.
