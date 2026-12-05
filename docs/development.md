# Development Guide

1. Create a virtual environment and install dev dependencies:
   ```bash
   python -m venv .venv
   pip install -e ".[dev]"
   ```
2. Run linter:
   ```bash
   ruff check distillkit tests
   ```
3. Run tests:
   ```bash
   pytest -v
   ```
