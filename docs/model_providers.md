# Model Providers

All providers implement `BaseModelProvider` (`list_models`, `check_connection`, `load_model`, `generate`, `unload_model`).

| Provider | Name | Primary Use |
|---|---|---|
| Ollama | `ollama` | Local-first inference at `http://localhost:11434` |
| OpenAI-Compatible | `openai_compatible` | OpenAI, vLLM, LM Studio, Together, Groq, OpenRouter, NVIDIA NIM, Z.ai |
| Google Gemini | `gemini` | Native Google Gemini REST API (`GEMINI_API_KEY` / `GOOGLE_API_KEY`, AI Studio `AQ.` keys) |
| Hugging Face | `huggingface` | HF Inference API or local `transformers` |
| Custom HTTP | `custom_http` | Arbitrary REST endpoints with JSON mapping |
