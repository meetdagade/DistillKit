"""Logging configuration with automatic secret redaction."""

from __future__ import annotations

import logging
from collections.abc import Iterable

from distillkit.utils.security import redact_secrets


class RedactingFilter(logging.Filter):
    """Logging filter that redacts known secrets and credential patterns."""

    def __init__(self, extra_secrets: Iterable[str] | None = None) -> None:
        super().__init__()
        self.extra_secrets = list(extra_secrets or [])

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.msg, str):
            record.msg = redact_secrets(record.msg, self.extra_secrets)
        if record.args:
            if isinstance(record.args, tuple):
                record.args = tuple(
                    redact_secrets(str(a), self.extra_secrets) if isinstance(a, str) else a
                    for a in record.args
                )
            elif isinstance(record.args, dict):
                record.args = {
                    k: redact_secrets(str(v), self.extra_secrets) if isinstance(v, str) else v
                    for k, v in record.args.items()
                }
        return True


def configure_logging(level: str = "INFO", extra_secrets: Iterable[str] | None = None) -> logging.Logger:
    """Configure and return the root distillkit logger."""
    logger = logging.getLogger("distillkit")
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            "%(asctime)s [%(levelname)s] %(name)s: %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        handler.addFilter(RedactingFilter(extra_secrets))
        logger.addHandler(handler)
    return logger
