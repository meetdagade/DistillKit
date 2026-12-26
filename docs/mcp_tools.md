# MCP Tools, Resources, and Prompts

## Tools

- **Models**: `list_models`, `check_model`, `pull_model` (requires `confirm=True`), `list_providers`
- **Configuration**: `distillkit_estimate_cost`, `preview_dataset`, `configure_dataset`
- **Generation**: `start_generation` (requires `confirm=True`), `pause_generation`, `resume_generation`, `stop_generation`
- **Monitoring**: `get_job_status`, `get_batch_status`, `get_generation_logs`
- **Dataset Operations**: `validate_dataset`, `retry_failed_records`, `export_dataset`, `get_dataset_statistics`

### Estimate generation cost

`distillkit_estimate_cost` uses your token estimates and provider rates. It treats each chunk as one set and counts a partial final batch. Include prompt overhead in the average input tokens per pair. The estimate excludes retries and makes no model calls.

```json
{
  "chunk_count": 11, "pairs_per_chunk": 2, "chunks_per_batch": 10,
  "input_tokens_per_pair": 1000, "output_tokens_per_pair": 250,
  "input_usd_per_million": 1.25, "output_usd_per_million": 4
}
```

This example yields 22 pairs in 2 batches, 27,500 tokens and an estimated cost of $0.0495.

## Read-Only Resources

- `distillkit://models`
- `distillkit://providers`
- `distillkit://jobs`
- `distillkit://jobs/{job_id}/metadata`
- `distillkit://jobs/{job_id}/progress`
- `distillkit://jobs/{job_id}/dataset`

## Prompts

`configure_dataset_prompt`, `question_generation_prompt`, `answer_generation_prompt`, `dataset_quality_review_prompt`, `dataset_export_prompt`.
