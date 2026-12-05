# Installation Guide

## Prerequisites

- Python 3.10 or higher
- Git
- (Optional) [Ollama](https://ollama.com) for local model inference

## Setup

### Linux / macOS

```bash
git clone <repository-url>
cd DistillKit
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

### Windows (PowerShell)

```powershell
git clone <repository-url>
cd DistillKit
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e .
```

### Optional Extras

- Local Hugging Face `transformers`: `pip install -e ".[huggingface]"`
- Development & test tools (`pytest`, `pytest-asyncio`, `ruff`): `pip install -e ".[dev]"`

## Initialize and Verify

```bash
distillkit init
distillkit doctor
```
