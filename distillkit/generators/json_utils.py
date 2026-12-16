"""Safe JSON extraction utilities for LLM outputs."""

from __future__ import annotations

import json
import re
from typing import Any

_FENCE_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)\s*```", re.IGNORECASE)
_THINK_RE = re.compile(r"<think>[\s\S]*?</think>", re.IGNORECASE)


def strip_thinking_tags(raw_text: str) -> str:
    """Remove <think>...</think> reasoning blocks emitted by thinking models."""
    return _THINK_RE.sub("", raw_text).strip()


def extract_json_object(raw_text: str) -> dict[str, Any]:
    """Parse a JSON object from raw model output, stripping thinking tags and markdown fences."""
    text = strip_thinking_tags(raw_text)
    if not text:
        raise ValueError("Empty response text.")

    # Direct parse first
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    # Try fenced block
    fence_match = _FENCE_RE.search(text)
    if fence_match:
        candidate = fence_match.group(1).strip()
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass

    # Fallback: locate outermost {...}
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        candidate = text[start : end + 1]
        parsed = json.loads(candidate)
        if isinstance(parsed, dict):
            return parsed

    raise ValueError("No valid JSON object found in model response.")
