# MCP Tools, Resources, and Prompts

## Tools

- **Models**: `list_models`, `check_model`, `pull_model` (requires `confirm=True`), `list_providers`
- **Configuration**: `preview_dataset`, `configure_dataset`
- **Generation**: `start_generation` (requires `confirm=True`), `pause_generation`, `resume_generation`, `stop_generation`
- **Monitoring**: `get_job_status`, `get_batch_status`, `get_generation_logs`
- **Dataset Operations**: `validate_dataset`, `retry_failed_records`, `export_dataset`, `get_dataset_statistics`

## Read-Only Resources

- `distillkit://models`
- `distillkit://providers`
- `distillkit://jobs`
- `distillkit://jobs/{job_id}/metadata`
- `distillkit://jobs/{job_id}/progress`
- `distillkit://jobs/{job_id}/dataset`

## Prompts

`configure_dataset_prompt`, `question_generation_prompt`, `answer_generation_prompt`, `dataset_quality_review_prompt`, `dataset_export_prompt`.
