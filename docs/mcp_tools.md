# MCP Tools, Resources, and Prompts

## Tools

- **Models**: `list_models`, `check_model`, `pull_model` (requires `confirm=True`), `list_providers`
- **Configuration**: `distillkit_estimate_cost`, `preview_dataset`, `configure_dataset`
- **Generation**: `start_generation` (requires `confirm=True`), `pause_generation`, `resume_generation`, `stop_generation`
- **Monitoring**: `get_job_status`, `get_batch_status`, `get_generation_logs`
- **Dataset Operations**: `validate_dataset`, `retry_failed_records`, `export_dataset`, `get_dataset_statistics`, `distillkit_diff_jobs`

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

## Compare two generation runs

Call the read-only MCP tool with two job IDs from the same SQLite database:

```python
from distillkit.mcp.server import create_mcp_server

async def compare(before: str, after: str):
    return await create_mcp_server().call_tool(
        "distillkit_diff_jobs", {"baseline_job_id": before, "candidate_job_id": after}
    )
```

- `baseline` and `candidate` report target, stored, completed and failed counts. Completion is completed / target.
- Duplicate rejection rate is rejected / (stored + rejected). Rejections accumulate when each generation attempt exits, including pauses. For jobs created before migration 3 the historical count and rate are unknown (null). Compare finished runs for final rates.
- `delta` subtracts baseline from candidate. Rates use fractions, so a change of 0.10 means ten percentage points. Undefined rates and differences are null.
- `overlap` counts distinct normalized questions shared by both jobs and exclusive to each. Jaccard is shared / union, or null for an empty union. No questions or answers are returned.

Use distinct record ID ranges (for example, a different batch number offset for a second run of the same domain). The tool compares the records currently stored for each job and cannot reconstruct overwritten rows.
