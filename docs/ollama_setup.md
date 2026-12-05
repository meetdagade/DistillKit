# Ollama Setup

1. Install Ollama from [ollama.com](https://ollama.com) and start the server (`ollama serve`).
2. Pull a model (e.g., `ollama pull qwen3:8b`).
3. Verify in DistillKit:
   ```bash
   distillkit doctor
   distillkit models --provider ollama
   ```
4. Set `OLLAMA_HOST` if your Ollama server runs on a non-default URL (default: `http://localhost:11434`).
5. DistillKit never pulls models automatically without explicit confirmation (`pull_model(..., confirm=True)`).
