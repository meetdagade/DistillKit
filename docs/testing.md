# Testing Guide

DistillKit includes unit tests, deterministic mock integration tests, and optional real-model Ollama tests.

## Run Standard Test Suite (Unit + Mocked Integration + MCP + CLI)

```bash
python -m pytest -m "not real_model" -v
```

## Run Optional Real-Model Ollama Test

Ensure Ollama is running and a model is installed (default `qwen3:8b`, override with `DISTILLKIT_TEST_MODEL`):

```bash
pytest -m real_model -v
```

If Ollama or the target model is unavailable, the real-model test is explicitly skipped rather than disguised as a pass.
