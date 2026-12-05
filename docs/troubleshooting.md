# Troubleshooting

- **Ollama offline in `distillkit doctor`**: Ensure `ollama serve` is running and `OLLAMA_HOST` matches (default `http://localhost:11434`).
- **Model not found**: Run `distillkit models` to see installed models, or `ollama pull <model>` (or MCP `pull_model` with `confirm=True`).
- **Malformed JSON or incomplete sets**: Lower `temperature` (e.g. `0.4`) or increase `execution.max_question_regeneration_attempts`.
- **High memory / slow local inference**: Keep `execution.max_concurrent_requests: 1` for local Ollama on CPU or memory-constrained GPUs.
