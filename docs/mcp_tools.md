# MCP Tools, Resources, and Prompts

## Tools

- **Models**: `list_models`, `check_model`, `pull_model` (requires `confirm=True`), `list_providers`
- **Configuration**: `preview_dataset`, `configure_dataset`
- **Generation**: `start_generation` (requires `confirm=True`), `pause_generation`, `resume_generation`, `stop_generation`
- **Monitoring**: `get_job_status`, `get_batch_status`, `get_generation_logs`
- **Dataset Operations**: `validate_dataset`, `retry_failed_records`, `export_dataset`, `distillkit_export_dpo_pairs`, `get_dataset_statistics`

### Export preference pairs

Call `distillkit_export_dpo_pairs` with a nonempty `pairs` array. Supply the preferred response as `chosen` and the alternative as `rejected`. This tool needs no generation job or model.

```json
{
  "pairs": [
    {"prompt": "What is 3 + 4?", "chosen": "7", "rejected": "8"},
    {"prompt": "Say hello in Japanese.", "chosen": "こんにちは", "rejected": "Goodbye"}
  ]
}
```

Each object must contain exactly these three fields, all nonblank strings. The server validates the entire array before writing. It preserves whitespace and order, writes one JSON object per line to a new UTF-8 `dpo_pairs_<id>.jsonl` in the configured output directory (default `generated_datasets/`), and returns the file `path` and pair `count`. An invalid pair fails the call without writing a partial dataset.

## Read-Only Resources

- `distillkit://models`
- `distillkit://providers`
- `distillkit://jobs`
- `distillkit://jobs/{job_id}/metadata`
- `distillkit://jobs/{job_id}/progress`
- `distillkit://jobs/{job_id}/dataset`

## Prompts

`configure_dataset_prompt`, `question_generation_prompt`, `answer_generation_prompt`, `dataset_quality_review_prompt`, `dataset_export_prompt`.
