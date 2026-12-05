# Recovery and Resume

SQLite (`.distillkit/distillkit.db`) is the source of truth for job recovery.

- **Interrupted or Stopped Jobs**: Run `distillkit resume <JOB_ID>` or call MCP `resume_generation`. Completed batches and sets are skipped automatically, and existing questions are loaded into `QuestionDeduplicator` so no duplicates are created.
- **Failed Records**: Failed answers are never replaced with fabricated placeholders. They are marked `failed` with `error_message` and can be retried via MCP `retry_failed_records` without regenerating completed records.
- **Atomic Writes**: All JSON/JSONL writes use temporary files + `os.replace` so partially written files never corrupt completed batches.
