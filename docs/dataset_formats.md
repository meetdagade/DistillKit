# Dataset Formats

## Per-Batch Artifacts (`batch_001/`, `batch_002/`, ...)

- `questions.json`: Generated questions with `question_id`, `set`, `question`, `type`, `difficulty`.
- `answers.json`: Teacher answers with `question_id`, `answer`, `teacher_model`, `status`.
- `dataset.json`: Combined batch records.
- `dataset.jsonl`: Line-delimited JSON records with full metadata.

## Final Consolidated Exports (`final_dataset/`)

- `dataset.json`: All records across batches.
- `dataset.jsonl`: Metadata-rich JSONL across all batches.
- `instruction_format.jsonl`: Clean fine-tuning export containing only completed records in `{"instruction": "...", "output": "..."}` format.
- `statistics.json`: Counts, averages, duration, and validation summary.
