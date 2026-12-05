# Model Providers

All providers implement `BaseModelProvider` (`list_models`, `check_connection`, `load_model`, `generate`, `unload_model`).

| Provider | Name | Primary Use |
|---|---|---|
| Ollama | `ollama` | Local-first inference at `http://localhost:11434` |
| OpenAI-Compatible | `openai_compatible` | OpenAI, vLLM, LM Studio, Together, Groq, etc. |
| Hugging Face | `huggingface` | HF Inference API or local `transformers` |
| Custom HTTP | `custom_http` | Arbitrary REST endpoints with JSON mapping |
