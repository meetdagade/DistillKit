"""Redaction of Anthropic, AWS and GitHub credentials."""

import logging

import pytest

from distillkit.utils.logging import RedactingFilter
from distillkit.utils.security import redact_secrets

# Built from parts so secret scanners do not flag the test file.
KEYS = [
    "sk-ant-" + "api03-" + "a1" * 20,
    "AKIA" + "IOSFODNN7EXAMPLE",
    "ASIA" + "IOSFODNN7EXAMPLE",
    *[prefix + "a1" * 18 for prefix in ("ghp_", "gho_", "ghu_", "ghs_", "ghr_")],
    "github_pat_" + "11ABCDEFG0abcdefghij_klmnopqrstuv",
]


@pytest.mark.parametrize("key", KEYS)
@pytest.mark.parametrize(
    "template", ["{}", "Authorization: Bearer {}", '{{"value": "{}"}}', "url?k={}&x=1"]
)
def test_key_is_removed(key: str, template: str) -> None:
    assert key not in redact_secrets(template.format(key))


@pytest.mark.parametrize("key", KEYS)
def test_logging_filter_removes_key(key: str) -> None:
    record = logging.LogRecord("t", logging.ERROR, __file__, 1, "failed: %s", (key,), None)
    RedactingFilter().filter(record)
    assert key not in record.getMessage()


@pytest.mark.parametrize("text", ["ASIAN MARKETS", "ghp_short", "the AKIA prefix"])
def test_ordinary_text_is_kept(text: str) -> None:
    assert redact_secrets(text) == text
