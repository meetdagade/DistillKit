# Configuration Reference

DistillKit jobs are configured via `GenerationConfig` (YAML, JSON, CLI flags, or MCP `configure_dataset`).

## Key Fields

- `domain`: Target subject domain (any string).
- `number_of_batches`: Integer >= 1.
- `sets_per_batch`: Fixed default `10` (`DEFAULT_SETS_PER_BATCH`).
- `questions_per_set`: Integer >= 1. Total questions = `number_of_batches × sets_per_batch × questions_per_set`.
- `model`: Model identifier used for both question generation and teacher answering.
- `provider`: `ollama`, `openai_compatible`, `gemini`, `huggingface`, or `custom_http`.
- `source_file` / `source_files` / `source_dir`: Optional local corpora (CSV, JSON, JSONL, Markdown, text) streamed via `StreamingSourceCorpus`.
- `difficulty_distribution`: Percentages for `beginner`, `intermediate`, `advanced`, `expert` (must sum to `100`).
- `question_types`: One or more of `conceptual`, `technical`, `practical`, `scenario_based`, `problem_solving`, `analytical`, `application_based`, `research_oriented`, `multiple_choice`, `coding`, `mathematical`.
- `custom_instructions`: Free-form natural-language instructions.
- `topics_to_include` / `topics_to_exclude`: Optional topic lists.
- `output_formats`: `["json", "jsonl"]`.
- `execution`: Concurrency (`max_concurrent_requests`), retries (`max_retries`), `similarity_threshold`, `enable_similarity_dedup`.
