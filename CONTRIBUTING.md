# Contributing to DistillKit

## Start in GitHub Codespaces

Open a ready-to-use cloud development environment with [GitHub Codespaces](https://github.com/codespaces/new?repo=meetdagade/DistillKit). In the Codespace terminal, install the project and development dependencies:

```bash
pip install -e ".[dev]"
```

## Checks before opening a pull request

Run the non-live test suite and lint checks:

```bash
pytest -m "not real_model" -q
ruff check distillkit tests
```

Tests marked `real_model` require access to a live model service and are not part of the standard local check.

## Pull request quality

Pull requests should solve a substantive bug, implement a useful feature, or improve documentation in a meaningful way. Include focused tests for behavior changes, keep changes scoped, and describe what changed and how it was verified.

Pull requests limited to typo fixes or whitespace-only changes will be closed without merging.
