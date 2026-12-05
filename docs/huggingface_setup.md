# Hugging Face Setup

## Inference API

Set `HF_TOKEN` in your environment and specify `provider: huggingface` with a Hugging Face model ID (e.g. `Qwen/Qwen2.5-7B-Instruct`).

## Local Transformers

1. Install optional dependencies:
   ```bash
   pip install -e ".[huggingface]"
   ```
2. Configure `provider_config` with `local_only: true`, `device: "auto"`, and `torch_dtype: "auto"`.
3. Local model loading requires explicit confirmation (`load_model(model_name, confirm=True)`).
