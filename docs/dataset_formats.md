# Dataset Formats

## Per-Batch Artifacts (`batch_001/`, `batch_002/`, ...)

- `questions.json`: Generated questions with `question_id`, `set`, `question`, `type`, `difficulty`.
- `answers.json`: Teacher answers with `question_id`, `answer`, `teacher_model`, `status`.
- `dataset.json`: Combined batch records.
- `dataset.jsonl`: Line-delimited JSON records with full metadata.

## Token usage in `final_dataset/statistics.json`

In `statistics.json`, `token_usage.responses` counts question and answer responses
returned by the provider, including responses rejected by validation. Each retry
that returns another response counts separately. The counters survive restarts
and re-exports. They exclude attempts that raised an error before returning a
response and cannot recover usage from before tracking was enabled.

`prompt_tokens` and `completion_tokens` sum the values reported by the provider.
Each is `null` if never reported. Compare `prompt_responses` and
`completion_responses` with `responses` to check coverage. For example, if two
of three responses report 10 and 0 prompt tokens, the known sum is 10 and
`prompt_responses` is 2. The third response's usage remains unknown.

OpenAI-compatible providers report these counters in `usage`. For Gemini they
correspond to `usageMetadata.promptTokenCount` and `candidatesTokenCount`.
They do not include a separate Gemini thinking-token count or estimate cost.

## Final Consolidated Exports (`final_dataset/`)

- `dataset.json`: All records across batches.
- `dataset.jsonl`: Metadata-rich JSONL across all batches.
- `instruction_format.jsonl`: Clean fine-tuning export containing only completed records in `{"instruction": "...", "output": "..."}` format.
- `statistics.json`: Counts, averages, duration, and validation summary.
