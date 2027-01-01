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
- `part_00001.jsonl`, … — Metadata-rich records across all batches when JSONL is enabled. Small exports also include `dataset.jsonl`.
- `instruction_format_part_00001.jsonl`, … — Completed records with non-empty answers in `{"instruction": "...", "output": "..."}` format. Small exports also include `instruction_format.jsonl`.
- `statistics.json`: Counts, averages, duration, and validation summary.

## Verifying an export

Each export writes `checksums.sha256` next to `export_manifest.json`. It covers the numbered JSONL shards listed in that export, first the dataset shards and then the instruction shards. Single-file aliases, metadata and leftover files from previous exports are excluded.

After copying the directory, run `distillkit verify-export path/to/final_dataset`. This checks the shard list and the SHA-256 digest of each file without a job database or model. It exits with code 1 if verification fails. You can also run `sha256sum -c checksums.sha256` inside the directory to check the listed files.

Keep a trusted copy of the manifests when transferring the data. Anyone who can replace both the shards and their checksums can make new checksums match.
