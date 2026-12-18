"""Foolproof self-healing parallel API pool runner for remaining CISA KEV DistillKit shards.

Runs up to ~14 workers concurrently (1 worker thread per working Groq + Gemini API key)
over an atomic, crash-recoverable work queue (`generated_datasets_pool/work_queue.json`)
with isolated per-chunk SQLite databases (`.distillkit_pool/<chunk_id>/distillkit.db`),
strict timeouts, exponential backoff on transient errors, per-key model fallback on daily
quota exhaustion, Windows wake lock, and automatic final merge (`merged_20k/`).
"""

from __future__ import annotations

import argparse
import asyncio
import ctypes
import json
import logging
import os
import random
import re
import sqlite3
import sys
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
import yaml

# Ensure UTF-8 stdout/stderr on Windows PowerShell 5.1 (cp1252) before any printing
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from distillkit.core.config import AppSettings, GenerationConfig  # noqa: E402
from distillkit.core.engine import BatchExecutionEngine  # noqa: E402
from distillkit.core.exceptions import (  # noqa: E402
    ModelUnavailableError,
    ProviderConnectionError,
)
from distillkit.core.models import JobStatus  # noqa: E402
from distillkit.generators.json_utils import extract_json_object  # noqa: E402
from distillkit.providers import ModelRegistry  # noqa: E402
from distillkit.storage.database import Database  # noqa: E402
from distillkit.storage.exporter import atomic_write_json  # noqa: E402
from distillkit.utils.security import redact_secrets  # noqa: E402

GROQ_BASE_URL = "https://api.groq.com/openai/v1"
GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
NVIDIA_BASE_URL = "https://integrate.api.nvidia.com/v1"
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
ZAI_BASE_URLS = (
    "https://api.z.ai/api/paas/v4",
    "https://open.bigmodel.cn/api/paas/v4",
)

DEFAULT_GROQ_MODELS = [
    "qwen/qwen3.8-27b",
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
    "allam-2-7b",
]
DEFAULT_GEMINI_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite-preview",
    "gemini-flash-lite-latest",
    "gemini-3-flash-preview",
]
DEFAULT_NVIDIA_MODELS = [
    "meta/llama-3.3-70b-instruct",
    "nvidia/llama-3.1-nemotron-70b-instruct",
    "qwen/qwen4-35b-a3b",
    "qwen/qwen2.5-72b-instruct",
    "nvidia/nemotron-3-ultra-550b-a55b",
    "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning",
    "nvidia/nemotron-3.5-super-vl-120b-a12b",
    "meta/llama-3.1-70b-instruct",
]
DEFAULT_OPENROUTER_MODELS = [
    "google/gemma-4-31b-it:free",
    "google/gemma-4-26b-a4b-it:free",
    "nvidia/nemotron-3-ultra-550b-a55b:free",
    "z-ai/glm-5.3:free",
    "meta-llama/llama-3.3-70b-instruct:free",
    "qwen/qwen3-next-80b-a3b-instruct:free",
    "nvidia/nemotron-3.5-super-vl:free",
]
DEFAULT_ZAI_MODELS = [
    "glm-4.5-flash",
    "glm-4.7-flash",
    "glm-4-flash",
    "glm-4-flash-250414",
]

PROVIDER_MIN_REQUEST_INTERVALS: dict[str, float] = {
    "groq": 0.0,
    "gemini": 0.0,
    "nvidia": 1.6,      # ~37.5 RPM polite pacing under 40 RPM limit
    "openrouter": 3.1,  # ~19 RPM polite pacing under 20 RPM free limit
    "zai": 1.0,
}

DEFAULT_SHARD_SPECS: list[dict[str, Any]] = [
    {"shard": "shard_1", "yaml": "shard_1.yaml", "db_dir": ".distillkit_groq/shard_1"},
    {"shard": "shard_2", "yaml": "shard_2.yaml", "db_dir": None},
    {"shard": "shard_5", "yaml": "shard_5.yaml", "db_dir": None},
    {"shard": "shard_6", "yaml": "shard_6.yaml", "db_dir": None},
]

_DAILY_QUOTA_RE = re.compile(
    r"(DAILY_QUOTA_EXHAUSTED|daily_quota_exhausted|insufficient_balance|PerDay|RequestsPerDay|TokensPerDay|"
    r"\bTPD\b|\bRPD\b|tokens per day|requests per day|free-models-per-day|per[- ]day|"
    r"daily limit|daily quota|insufficient_quota|insufficient balance|no resource package|HTTP 402)",
    re.IGNORECASE,
)
_AUTH_RE = re.compile(
    r"(Authentication failed|HTTP 401|HTTP 403|invalid_api_key|API_KEY_INVALID|"
    r"PERMISSION_DENIED|UNAUTHENTICATED|api key not valid|unauthorized)",
    re.IGNORECASE,
)
_MODEL_UNAVAILABLE_RE = re.compile(
    r"(ModelUnavailableError|not found at|no longer available to new users|HTTP 404|NOT_FOUND)",
    re.IGNORECASE,
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _format_eta(remaining: int, rate: float) -> str:
    if rate <= 0 or remaining <= 0:
        return "n/a"
    secs = int(remaining / rate)
    mins, s = divmod(secs, 60)
    hrs, m = divmod(mins, 60)
    if hrs > 0:
        return f"{hrs}h{m:02d}m"
    if mins > 0:
        return f"{mins}m{s:02d}s"
    return f"{s}s"


def parse_env_keys_file(env_path: Path, *, sanitize_in_place: bool = False) -> dict[str, str]:
    """Parse `.env.keys` stripping whitespace/tabs/quotes around keys and values.

    Never prints or logs secret values. Optionally rewrites `.env.keys` cleanly in place.
    """
    if not env_path.exists():
        raise FileNotFoundError(f"Key file not found: {env_path}")

    raw_text = env_path.read_text(encoding="utf-8")
    cleaned_lines: list[str] = []
    parsed: dict[str, str] = {}

    for line in raw_text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            cleaned_lines.append(stripped)
            continue
        key, sep, val = stripped.partition("=")
        if not sep:
            cleaned_lines.append(stripped)
            continue
        ck = key.strip()
        cv = val.strip()
        if (cv.startswith('"') and cv.endswith('"')) or (
            cv.startswith("'") and cv.endswith("'")
        ):
            cv = cv[1:-1].strip()
        if ck and cv:
            parsed[ck] = cv
        cleaned_lines.append(f"{ck}={cv}")

    if sanitize_in_place:
        new_text = "\n".join(cleaned_lines) + "\n"
        if new_text != raw_text:
            env_path.write_text(new_text, encoding="utf-8")
    return parsed


def load_groq_fallback_models(models_file: Path) -> list[str]:
    if models_file.exists():
        try:
            data = json.loads(models_file.read_text(encoding="utf-8"))
            models = [str(m).strip() for m in data.get("fallback_models", []) if str(m).strip()]
            if models:
                return models
        except Exception:
            pass
    return list(DEFAULT_GROQ_MODELS)


def detect_completed_contiguous_sets(db_path: Path) -> int:
    """Return count of leading contiguous COMPLETED sets (1..N) in an existing DistillKit DB."""
    if not db_path.exists():
        return 0
    try:
        with sqlite3.connect(db_path, timeout=5.0) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                "SELECT set_number, status FROM sets ORDER BY set_number ASC"
            ).fetchall()
    except sqlite3.Error:
        return 0

    completed_contiguous = 0
    expected = 1
    for row in rows:
        if int(row["set_number"]) != expected:
            break
        if row["status"] != "COMPLETED":
            break
        completed_contiguous += 1
        expected += 1
    return completed_contiguous


def build_work_queue_chunks(
    *,
    config_dir: Path,
    repo_root: Path = REPO_ROOT,
    chunk_size: int = 20,
    shard_specs: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Partition all remaining KEV sets into atomic non-overlapping ~20-set chunks."""
    if chunk_size < 1:
        raise ValueError("chunk_size must be >= 1")
    if shard_specs is not None:
        specs = shard_specs
    else:
        legacy_ok = all((config_dir / str(s["yaml"])).exists() for s in DEFAULT_SHARD_SPECS)
        if legacy_ok:
            specs = DEFAULT_SHARD_SPECS
        else:
            yaml_files = sorted(config_dir.glob("*.yaml"))
            if not yaml_files:
                raise FileNotFoundError(f"No *.yaml shard configs found in {config_dir}")
            specs = [{"shard": p.stem, "yaml": p.name, "db_dir": None} for p in yaml_files]
    chunks: list[dict[str, Any]] = []
    shard_summaries: dict[str, Any] = {}
    total_target_pairs = 0

    for spec in specs:
        shard_name = str(spec["shard"])
        yaml_path = config_dir / str(spec["yaml"])
        raw = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
        total_sets = int(raw["sets_per_batch"])
        q_per_set = int(raw["questions_per_set"])
        rec_per_set = int(raw["source_records_per_set"])
        base_offset = int(raw["source_offset"])

        completed_sets = 0
        if spec.get("db_dir"):
            db_path = (repo_root / str(spec["db_dir"]) / "distillkit.db").resolve()
            completed_sets = detect_completed_contiguous_sets(db_path)

        remaining_sets = max(0, total_sets - completed_sets)
        start_offset = base_offset + completed_sets * rec_per_set
        shard_start_set = completed_sets + 1  # 1-based set index in original shard

        shard_chunks = 0
        local_done = 0
        while local_done < remaining_sets:
            n_sets = min(chunk_size, remaining_sets - local_done)
            s_from = shard_start_set + local_done
            s_to = s_from + n_sets - 1
            chunk_offset = start_offset + local_done * rec_per_set
            chunk_id = f"{shard_name}_s{s_from:04d}_s{s_to:04d}"
            target_pairs = n_sets * q_per_set
            chunks.append(
                {
                    "chunk_id": chunk_id,
                    "shard": shard_name,
                    "set_start": s_from,
                    "set_end": s_to,
                    "sets_per_batch": n_sets,
                    "questions_per_set": q_per_set,
                    "source_records_per_set": rec_per_set,
                    "source_offset": chunk_offset,
                    "target_pairs": target_pairs,
                    "status": "pending",
                    "assigned_key": None,
                    "completed_pairs": 0,
                    "failed_pairs": 0,
                    "job_id": None,
                    "models_used": [],
                    "updated_at": _utc_now_iso(),
                }
            )
            local_done += n_sets
            shard_chunks += 1
            total_target_pairs += target_pairs

        shard_summaries[shard_name] = {
            "original_sets": total_sets,
            "preserved_completed_sets": completed_sets,
            "remaining_sets": remaining_sets,
            "start_source_offset": start_offset,
            "end_source_offset_exclusive": start_offset + remaining_sets * rec_per_set,
            "chunks": shard_chunks,
            "remaining_pairs": remaining_sets * q_per_set,
        }

    return {
        "version": 1,
        "created_at": _utc_now_iso(),
        "updated_at": _utc_now_iso(),
        "chunk_size_sets": chunk_size,
        "total_chunks": len(chunks),
        "total_sets": sum(c["sets_per_batch"] for c in chunks),
        "total_target_pairs": total_target_pairs,
        "shards": shard_summaries,
        "chunks": chunks,
    }


def recover_orphaned_chunks(queue_data: dict[str, Any]) -> int:
    """Reset any `in_progress` chunks back to `pending` so interrupted runs recover cleanly."""
    recovered = 0
    for chunk in queue_data.get("chunks", []):
        if chunk.get("status") == "in_progress":
            chunk["status"] = "pending"
            chunk["assigned_key"] = None
            chunk["updated_at"] = _utc_now_iso()
            recovered += 1
    if recovered:
        queue_data["updated_at"] = _utc_now_iso()
    return recovered


def _iter_exc_chain(exc: BaseException) -> list[BaseException]:
    chain: list[BaseException] = []
    seen: set[int] = set()
    cur: BaseException | None = exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        chain.append(cur)
        cur = cur.__cause__ or cur.__context__
    return chain


def is_daily_quota_exc(exc: BaseException) -> bool:
    for cur in _iter_exc_chain(exc):
        details = getattr(cur, "details", None)
        if isinstance(details, dict) and details.get("error_code") in (
            "daily_quota_exhausted",
            "insufficient_balance",
        ):
            return True
        if _DAILY_QUOTA_RE.search(str(cur)):
            return True
    return False


def is_rate_limit_exhausted_exc(exc: BaseException) -> bool:
    for cur in _iter_exc_chain(exc):
        details = getattr(cur, "details", None)
        if isinstance(details, dict) and details.get("error_code") == "rate_limit_exhausted":
            return True
    return False


def is_auth_exc(exc: BaseException) -> bool:
    for cur in _iter_exc_chain(exc):
        if isinstance(cur, ProviderConnectionError) and _AUTH_RE.search(str(cur)):
            return True
        if _AUTH_RE.search(str(cur)):
            return True
    return False


def is_model_unavailable_exc(exc: BaseException) -> bool:
    for cur in _iter_exc_chain(exc):
        if isinstance(cur, ModelUnavailableError):
            return True
        if _MODEL_UNAVAILABLE_RE.search(str(cur)):
            return True
    return False


def comment_out_keys_in_env_file(env_path: Path, key_names: set[str]) -> list[str]:
    """Comment out failed-auth keys in `.env.keys` without logging or printing secrets."""
    if not key_names or not env_path.exists():
        return []
    lines = env_path.read_text(encoding="utf-8").splitlines()
    new_lines: list[str] = []
    disabled: list[str] = []
    for line in lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            new_lines.append(line)
            continue
        k = stripped.split("=", 1)[0].strip()
        if k in key_names:
            new_lines.append(f"# [AUTH_FAILED] {stripped}")
            disabled.append(k)
        else:
            new_lines.append(line)
    if disabled:
        env_path.write_text("\n".join(new_lines) + "\n", encoding="utf-8")
    return sorted(disabled)


@dataclass
class KeyWorkerConfig:
    key_name: str
    provider_type: str  # "groq" | "gemini" | "nvidia" | "openrouter" | "zai"
    provider_name: str  # "openai_compatible" | "gemini"
    base_url: str
    fallback_models: list[str]
    min_request_interval_seconds: float = 0.0
    exhausted_models: set[str] = field(default_factory=set)
    retired: bool = False
    retire_reason: str | None = None

    def next_model(self) -> str | None:
        for m in self.fallback_models:
            if m not in self.exhausted_models:
                return m
        return None


def _is_auth_status_and_body(status_code: int, body_text: str) -> bool:
    if status_code in (401, 403):
        return True
    if status_code == 400:
        return bool(_AUTH_RE.search(body_text or ""))
    return False


def _probe_openai_json_model(
    client: httpx.Client,
    *,
    base_url: str,
    secret: str,
    model: str,
    disable_thinking: bool = False,
) -> tuple[str, str]:
    """Run a single lightweight JSON completion test on an OpenAI-compatible model."""
    payload: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": "Respond only with a JSON object."},
            {"role": "user", "content": 'Return ONLY valid JSON: {"ok": true}'},
        ],
        "temperature": 0.0,
        "max_tokens": 1024,
        "response_format": {"type": "json_object"},
    }
    if disable_thinking:
        payload["thinking"] = {"type": "disabled"}
    try:
        resp = client.post(
            f"{base_url.rstrip('/')}/chat/completions",
            headers={
                "Authorization": f"Bearer {secret}",
                "Content-Type": "application/json",
            },
            json=payload,
        )
        if resp.status_code == 400 and disable_thinking and "thinking" in (resp.text or "").lower():
            payload.pop("thinking", None)
            resp = client.post(
                f"{base_url.rstrip('/')}/chat/completions",
                headers={
                    "Authorization": f"Bearer {secret}",
                    "Content-Type": "application/json",
                },
                json=payload,
            )
    except Exception as exc:
        return "ERROR", redact_secrets(str(exc) or type(exc).__name__, [secret])

    body = redact_secrets(resp.text or "", [secret])
    if _is_auth_status_and_body(resp.status_code, body):
        return f"AUTH_{resp.status_code}", body[:140]
    if resp.status_code == 402 or (resp.status_code == 429 and _DAILY_QUOTA_RE.search(body)):
        return f"QUOTA_{resp.status_code}", body[:140]
    if resp.status_code != 200:
        return f"HTTP_{resp.status_code}", body[:140]

    try:
        data = resp.json()
        content = (data.get("choices") or [{}])[0].get("message", {}).get("content") or ""
        parsed = extract_json_object(str(content))
        if isinstance(parsed, dict):
            return "OK", ""
        return "BAD_JSON", "Parsed output is not a JSON object"
    except Exception as exc:
        return "BAD_JSON", redact_secrets(str(exc), [secret])[:120]


def _probe_gemini_json_model(
    client: httpx.Client,
    *,
    base_url: str,
    secret: str,
    model: str,
) -> tuple[str, str]:
    """Run a single lightweight JSON generation test on a Gemini model."""
    mid = model.removeprefix("models/")
    gen_cfg: dict[str, Any] = {
        "temperature": 0.0,
        "maxOutputTokens": 256,
        "responseMimeType": "application/json",
    }
    if mid.startswith("gemini-2.5-"):
        gen_cfg["thinkingConfig"] = {"thinkingBudget": 0}
    payload = {
        "contents": [{"role": "user", "parts": [{"text": 'Return ONLY valid JSON: {"ok": true}'}]}],
        "generationConfig": gen_cfg,
    }
    try:
        resp = client.post(
            f"{base_url.rstrip('/')}/models/{mid}:generateContent",
            headers={"x-goog-api-key": secret, "Content-Type": "application/json"},
            json=payload,
        )
    except Exception as exc:
        return "ERROR", redact_secrets(str(exc) or type(exc).__name__, [secret])

    body = redact_secrets(resp.text or "", [secret])
    if _is_auth_status_and_body(resp.status_code, body):
        return f"AUTH_{resp.status_code}", body[:140]
    if resp.status_code == 429 and _DAILY_QUOTA_RE.search(body):
        return f"QUOTA_{resp.status_code}", body[:140]
    if resp.status_code != 200:
        return f"HTTP_{resp.status_code}", body[:140]

    try:
        data = resp.json()
        parts = ((data.get("candidates") or [{}])[0].get("content") or {}).get("parts") or []
        text = "".join(
            str(p.get("text", ""))
            for p in parts
            if isinstance(p, dict) and not p.get("thought") and p.get("text")
        )
        parsed = extract_json_object(text)
        if isinstance(parsed, dict):
            return "OK", ""
        return "BAD_JSON", "Parsed output is not a JSON object"
    except Exception as exc:
        return "BAD_JSON", redact_secrets(str(exc), [secret])[:120]


def _select_nvidia_candidates(live_ids: list[str]) -> list[str]:
    live_set = set(live_ids)
    excluded = (
        "embed", "rerank", "reward", "guard", "shield", "content-safety", "safety",
        "parse", "ocr", "tts", "asr", "vila", "kosmos", "paligemma", "neva", "clip",
        "deplot", "vision",
    )
    ordered: list[str] = [m for m in DEFAULT_NVIDIA_MODELS if m in live_set]
    for mid in live_ids:
        low = mid.lower()
        if mid in ordered or any(tok in low for tok in excluded):
            continue
        if any(tok in low for tok in ("instruct", "qwen", "llama-3.3", "llama-3.1-70b", "nemotron")):
            ordered.append(mid)
    return ordered[:6] if ordered else list(DEFAULT_NVIDIA_MODELS)


def _select_openrouter_candidates(models_data: list[dict[str, Any]]) -> list[str]:
    free_items = [m for m in models_data if str(m.get("id", "")).endswith(":free")]
    free_ids = {str(m.get("id", "")) for m in free_items}
    supported_json_ids = {
        str(m.get("id", ""))
        for m in free_items
        if "response_format" in (m.get("supported_parameters") or [])
        or "structured_outputs" in (m.get("supported_parameters") or [])
    }
    excluded = ("vision", "embed", "guard", "audio", "whisper", "tts", "toolcall", "1.7b", "content-safety")
    ordered: list[str] = [
        m for m in DEFAULT_OPENROUTER_MODELS
        if m in free_ids and (not supported_json_ids or m in supported_json_ids)
    ]
    for m in free_items:
        mid = str(m.get("id", ""))
        low = mid.lower()
        if not mid or mid.startswith("~") or mid in ordered or any(tok in low for tok in excluded):
            continue
        if mid in supported_json_ids or "instruct" in low or "-it:" in low:
            ordered.append(mid)
    # Cap preflight probes to protect OpenRouter's 50 RPD free quota
    return ordered[:4] if ordered else list(DEFAULT_OPENROUTER_MODELS[:4])


def preflight_all_keys(
    env_keys: dict[str, str],
    *,
    groq_models: list[str],
    gemini_models: list[str],
    nvidia_models: list[str] | None = None,
    openrouter_models: list[str] | None = None,
    zai_models: list[str] | None = None,
    timeout_seconds: float = 30.0,
) -> tuple[list[KeyWorkerConfig], list[dict[str, Any]]]:
    """Live preflight check for Groq, Gemini, NVIDIA NIM, OpenRouter, and Z.ai keys.

    Performs `/models` discovery (where available) plus 1 lightweight JSON test per
    candidate model, disabling broken models/keys cleanly without printing secrets.
    """
    groq_names = sorted(k for k in env_keys if k.startswith("GROQ_API_KEY"))
    gemini_names = sorted(k for k in env_keys if k.startswith("GEMINI_API_KEY"))
    nvidia_names = sorted(k for k in env_keys if k.startswith("NVIDIA_API_KEY"))
    openrouter_names = sorted(k for k in env_keys if k.startswith("OPENROUTER_API_KEY"))
    zai_names = sorted(k for k in env_keys if k.startswith("ZAI_API_KEY"))

    report: list[dict[str, Any]] = []
    healthy: list[KeyWorkerConfig] = []

    with httpx.Client(timeout=timeout_seconds) as client:
        # 1. Groq
        for name in groq_names:
            secret = env_keys[name]
            ok = False
            auth_failed = False
            status_str = "ERROR"
            detail = ""
            try:
                resp = client.get(
                    f"{GROQ_BASE_URL}/models",
                    headers={"Authorization": f"Bearer {secret}"},
                )
                body = redact_secrets(resp.text or "", [secret])
                if resp.status_code in (400, 401, 403):
                    auth_failed = True
                    status_str = f"HTTP_{resp.status_code}"
                    detail = body[:120]
                elif resp.status_code == 200:
                    m_ids = {m.get("id", "") for m in resp.json().get("data", []) if m.get("id")}
                    candidates = [m for m in groq_models if m in m_ids] or list(groq_models)
                    verified: list[str] = []
                    disabled: list[str] = []
                    for m in candidates:
                        probe_st, probe_det = _probe_openai_json_model(
                            client, base_url=GROQ_BASE_URL, secret=secret, model=m
                        )
                        if probe_st == "OK":
                            verified.append(m)
                        elif probe_st.startswith("AUTH_"):
                            auth_failed = True
                            status_str = probe_st
                            detail = probe_det
                            break
                        else:
                            disabled.append(f"{m}:{probe_st}")
                    if not auth_failed and verified:
                        healthy.append(
                            KeyWorkerConfig(
                                key_name=name,
                                provider_type="groq",
                                provider_name="openai_compatible",
                                base_url=GROQ_BASE_URL,
                                fallback_models=verified,
                                min_request_interval_seconds=PROVIDER_MIN_REQUEST_INTERVALS["groq"],
                            )
                        )
                        ok = True
                        status_str = "OK"
                        detail = f"verified={verified}" + (f" disabled={disabled}" if disabled else "")
                    elif not auth_failed:
                        status_str = "NO_JSON_MODEL"
                        detail = f"disabled={disabled}"
                else:
                    status_str = f"HTTP_{resp.status_code}"
                    detail = body[:120]
            except Exception as exc:
                status_str = type(exc).__name__
                detail = redact_secrets(str(exc), [secret])
            report.append(
                {
                    "key": name,
                    "provider": "groq",
                    "ok": ok,
                    "auth_failed": auth_failed,
                    "status": status_str,
                    "detail": detail,
                }
            )

        # 2. Gemini
        for name in gemini_names:
            secret = env_keys[name]
            ok = False
            auth_failed = False
            status_str = "ERROR"
            detail = ""
            try:
                resp = client.get(
                    f"{GEMINI_BASE_URL}/models",
                    headers={"x-goog-api-key": secret},
                )
                body = redact_secrets(resp.text or "", [secret])
                if resp.status_code in (400, 401, 403):
                    auth_failed = True
                    status_str = f"HTTP_{resp.status_code}"
                    detail = body[:120]
                elif resp.status_code == 200:
                    m_ids = {
                        str(m.get("name", "")).replace("models/", "")
                        for m in resp.json().get("models", [])
                        if m.get("name")
                    }
                    candidates = [m for m in gemini_models if m in m_ids] or list(gemini_models)
                    verified = []
                    disabled = []
                    for m in candidates:
                        probe_st, probe_det = _probe_gemini_json_model(
                            client, base_url=GEMINI_BASE_URL, secret=secret, model=m
                        )
                        if probe_st == "OK":
                            verified.append(m)
                        elif probe_st.startswith("AUTH_"):
                            auth_failed = True
                            status_str = probe_st
                            detail = probe_det
                            break
                        else:
                            disabled.append(f"{m}:{probe_st}")
                    if not auth_failed and verified:
                        healthy.append(
                            KeyWorkerConfig(
                                key_name=name,
                                provider_type="gemini",
                                provider_name="gemini",
                                base_url=GEMINI_BASE_URL,
                                fallback_models=verified,
                                min_request_interval_seconds=PROVIDER_MIN_REQUEST_INTERVALS["gemini"],
                            )
                        )
                        ok = True
                        status_str = "OK"
                        detail = f"verified={verified}" + (f" disabled={disabled}" if disabled else "")
                    elif not auth_failed:
                        status_str = "NO_JSON_MODEL"
                        detail = f"disabled={disabled}"
                else:
                    status_str = f"HTTP_{resp.status_code}"
                    detail = body[:120]
            except Exception as exc:
                status_str = type(exc).__name__
                detail = redact_secrets(str(exc), [secret])
            report.append(
                {
                    "key": name,
                    "provider": "gemini",
                    "ok": ok,
                    "auth_failed": auth_failed,
                    "status": status_str,
                    "detail": detail,
                }
            )

        # 3. NVIDIA NIM (40 RPM polite pacing)
        for name in nvidia_names:
            secret = env_keys[name]
            ok = False
            auth_failed = False
            status_str = "ERROR"
            detail = ""
            try:
                resp = client.get(
                    f"{NVIDIA_BASE_URL}/models",
                    headers={"Authorization": f"Bearer {secret}"},
                )
                body = redact_secrets(resp.text or "", [secret])
                if resp.status_code in (400, 401, 403):
                    auth_failed = True
                    status_str = f"HTTP_{resp.status_code}"
                    detail = body[:120]
                elif resp.status_code == 200:
                    live_ids = [m.get("id", "") for m in resp.json().get("data", []) if m.get("id")]
                    candidates = (
                        [m for m in nvidia_models if m in set(live_ids)] or list(nvidia_models)
                        if nvidia_models
                        else _select_nvidia_candidates(live_ids)
                    )
                    verified = []
                    disabled = []
                    for m in candidates:
                        probe_st, probe_det = _probe_openai_json_model(
                            client, base_url=NVIDIA_BASE_URL, secret=secret, model=m
                        )
                        if probe_st == "OK":
                            verified.append(m)
                        elif probe_st.startswith("AUTH_"):
                            auth_failed = True
                            status_str = probe_st
                            detail = probe_det
                            break
                        else:
                            disabled.append(f"{m}:{probe_st}")
                    if not auth_failed and verified:
                        healthy.append(
                            KeyWorkerConfig(
                                key_name=name,
                                provider_type="nvidia",
                                provider_name="openai_compatible",
                                base_url=NVIDIA_BASE_URL,
                                fallback_models=verified,
                                min_request_interval_seconds=PROVIDER_MIN_REQUEST_INTERVALS["nvidia"],
                            )
                        )
                        ok = True
                        status_str = "OK"
                        detail = f"verified={verified}" + (f" disabled={disabled}" if disabled else "")
                    elif not auth_failed:
                        status_str = "NO_JSON_MODEL"
                        detail = f"disabled={disabled}"
                else:
                    status_str = f"HTTP_{resp.status_code}"
                    detail = body[:120]
            except Exception as exc:
                status_str = type(exc).__name__
                detail = redact_secrets(str(exc), [secret])
            report.append(
                {
                    "key": name,
                    "provider": "nvidia",
                    "ok": ok,
                    "auth_failed": auth_failed,
                    "status": status_str,
                    "detail": detail,
                }
            )

        # 4. OpenRouter (:free JSON-capable instruct models, 50 RPD graceful retirement)
        for name in openrouter_names:
            secret = env_keys[name]
            ok = False
            auth_failed = False
            status_str = "ERROR"
            detail = ""
            try:
                resp = client.get(
                    f"{OPENROUTER_BASE_URL}/models",
                    headers={"Authorization": f"Bearer {secret}"},
                )
                body = redact_secrets(resp.text or "", [secret])
                if resp.status_code in (400, 401, 403):
                    auth_failed = True
                    status_str = f"HTTP_{resp.status_code}"
                    detail = body[:120]
                elif resp.status_code == 200:
                    models_data = resp.json().get("data", [])
                    candidates = (
                        list(openrouter_models)
                        if openrouter_models
                        else _select_openrouter_candidates(models_data)
                    )
                    verified = []
                    disabled = []
                    for m in candidates:
                        probe_st, probe_det = _probe_openai_json_model(
                            client, base_url=OPENROUTER_BASE_URL, secret=secret, model=m
                        )
                        if probe_st == "OK":
                            verified.append(m)
                        elif probe_st.startswith("AUTH_"):
                            auth_failed = True
                            status_str = probe_st
                            detail = probe_det
                            break
                        else:
                            disabled.append(f"{m}:{probe_st}")
                    if not auth_failed and verified:
                        healthy.append(
                            KeyWorkerConfig(
                                key_name=name,
                                provider_type="openrouter",
                                provider_name="openai_compatible",
                                base_url=OPENROUTER_BASE_URL,
                                fallback_models=verified,
                                min_request_interval_seconds=PROVIDER_MIN_REQUEST_INTERVALS["openrouter"],
                            )
                        )
                        ok = True
                        status_str = "OK"
                        detail = f"verified={verified}" + (f" disabled={disabled}" if disabled else "")
                    elif not auth_failed:
                        status_str = "NO_JSON_MODEL"
                        detail = f"disabled={disabled}"
                else:
                    status_str = f"HTTP_{resp.status_code}"
                    detail = body[:120]
            except Exception as exc:
                status_str = type(exc).__name__
                detail = redact_secrets(str(exc), [secret])
            report.append(
                {
                    "key": name,
                    "provider": "openrouter",
                    "ok": ok,
                    "auth_failed": auth_failed,
                    "status": status_str,
                    "detail": detail,
                }
            )

        # 5. Z.ai / BigModel (probe both endpoints for live GLM Flash models)
        zai_candidates_default = list(zai_models or DEFAULT_ZAI_MODELS)
        for name in zai_names:
            secret = env_keys[name]
            ok = False
            auth_failed = False
            status_str = "ERROR"
            detail = ""
            endpoint_auth_failures = 0
            endpoint_errors: list[str] = []

            for base_url in ZAI_BASE_URLS:
                verified = []
                disabled = []
                # Always keep known free Flash models first; `/models` may omit free aliases like glm-4.5-flash
                candidates = list(zai_candidates_default)
                try:
                    m_resp = client.get(
                        f"{base_url}/models",
                        headers={"Authorization": f"Bearer {secret}"},
                    )
                    if m_resp.status_code == 200:
                        live_ids = [
                            m.get("id", "")
                            for m in m_resp.json().get("data", [])
                            if m.get("id")
                        ]
                        for mid in live_ids:
                            if "flash" in mid.lower() and mid not in candidates:
                                candidates.append(mid)
                except Exception:
                    pass

                ep_auth_failed = False
                for m in candidates[:4]:
                    probe_st, probe_det = _probe_openai_json_model(
                        client,
                        base_url=base_url,
                        secret=secret,
                        model=m,
                        disable_thinking=True,
                    )
                    if probe_st == "OK":
                        verified.append(m)
                    elif probe_st.startswith("AUTH_"):
                        ep_auth_failed = True
                        endpoint_auth_failures += 1
                        endpoint_errors.append(f"{base_url}:{probe_st}")
                        break
                    else:
                        disabled.append(f"{m}:{probe_st}")

                if verified:
                    healthy.append(
                        KeyWorkerConfig(
                            key_name=name,
                            provider_type="zai",
                            provider_name="openai_compatible",
                            base_url=base_url,
                            fallback_models=verified,
                            min_request_interval_seconds=PROVIDER_MIN_REQUEST_INTERVALS["zai"],
                        )
                    )
                    ok = True
                    status_str = "OK"
                    detail = f"base_url={base_url} verified={verified}" + (
                        f" disabled={disabled}" if disabled else ""
                    )
                    break
                if not ep_auth_failed:
                    endpoint_errors.append(f"{base_url}:disabled={disabled}")

            if not ok:
                if endpoint_auth_failures == len(ZAI_BASE_URLS):
                    auth_failed = True
                    status_str = "AUTH_FAILED"
                else:
                    status_str = "NO_JSON_MODEL"
                detail = "; ".join(endpoint_errors)[:200]

            report.append(
                {
                    "key": name,
                    "provider": "zai",
                    "ok": ok,
                    "auth_failed": auth_failed,
                    "status": status_str,
                    "detail": detail,
                }
            )

    return healthy, report


class WindowsSleepInhibitor:
    """Keep Windows awake while long-running pool jobs execute."""

    ES_CONTINUOUS = 0x80000000
    ES_SYSTEM_REQUIRED = 0x00000001

    def __init__(self) -> None:
        self._active = False

    def __enter__(self) -> WindowsSleepInhibitor:
        if os.name == "nt":
            try:
                ctypes.windll.kernel32.SetThreadExecutionState(
                    self.ES_CONTINUOUS | self.ES_SYSTEM_REQUIRED
                )
                self._active = True
            except Exception:
                self._active = False
        return self

    def __exit__(self, *_args: Any) -> None:
        if self._active and os.name == "nt":
            try:
                ctypes.windll.kernel32.SetThreadExecutionState(self.ES_CONTINUOUS)
            except Exception:
                pass
            self._active = False


class WorkQueueManager:
    """Thread-safe atomic manager for `work_queue.json`."""

    def __init__(self, queue_path: Path, queue_data: dict[str, Any]) -> None:
        self.queue_path = queue_path
        self.data = queue_data
        self._lock = threading.Lock()
        self.save()

    def save(self) -> None:
        self.data["updated_at"] = _utc_now_iso()
        atomic_write_json(self.queue_path, self.data)

    def claim_next_chunk(self, key_name: str) -> dict[str, Any] | None:
        with self._lock:
            for chunk in self.data.get("chunks", []):
                if chunk.get("status") == "pending":
                    chunk["status"] = "in_progress"
                    chunk["assigned_key"] = key_name
                    chunk["updated_at"] = _utc_now_iso()
                    self.save()
                    return dict(chunk)
            return None

    def release_chunk(
        self,
        chunk_id: str,
        *,
        completed_pairs: int,
        failed_pairs: int,
        job_id: str | None,
        models_used: list[str],
    ) -> None:
        with self._lock:
            for chunk in self.data.get("chunks", []):
                if chunk["chunk_id"] == chunk_id:
                    chunk["status"] = "pending"
                    chunk["assigned_key"] = None
                    chunk["completed_pairs"] = completed_pairs
                    chunk["failed_pairs"] = failed_pairs
                    chunk["job_id"] = job_id
                    chunk["models_used"] = list(dict.fromkeys(models_used))
                    chunk["updated_at"] = _utc_now_iso()
                    break
            self.save()

    def complete_chunk(
        self,
        chunk_id: str,
        *,
        status: str,
        completed_pairs: int,
        failed_pairs: int,
        job_id: str | None,
        models_used: list[str],
        valid_records: int | None,
    ) -> None:
        with self._lock:
            for chunk in self.data.get("chunks", []):
                if chunk["chunk_id"] == chunk_id:
                    chunk["status"] = status
                    chunk["assigned_key"] = None
                    chunk["completed_pairs"] = completed_pairs
                    chunk["failed_pairs"] = failed_pairs
                    chunk["job_id"] = job_id
                    chunk["models_used"] = list(dict.fromkeys(models_used))
                    chunk["valid_records"] = valid_records
                    chunk["updated_at"] = _utc_now_iso()
                    break
            self.save()

    def update_chunk_progress(self, chunk_id: str, completed_pairs: int, job_id: str | None) -> None:
        with self._lock:
            for chunk in self.data.get("chunks", []):
                if chunk["chunk_id"] == chunk_id:
                    chunk["completed_pairs"] = max(int(chunk.get("completed_pairs", 0)), completed_pairs)
                    if job_id:
                        chunk["job_id"] = job_id
                    break

    def snapshot_counts(self) -> tuple[int, int, int, int]:
        """Return (completed_pairs, total_target_pairs, completed_chunks, pending_chunks)."""
        with self._lock:
            chunks = self.data.get("chunks", [])
            completed_pairs = sum(int(c.get("completed_pairs", 0)) for c in chunks)
            total_target = int(self.data.get("total_target_pairs", 0))
            done_chunks = sum(1 for c in chunks if c.get("status") == "completed")
            pending_chunks = sum(1 for c in chunks if c.get("status") in ("pending", "in_progress"))
            return completed_pairs, total_target, done_chunks, pending_chunks


def build_chunk_generation_config(
    *,
    template_raw: dict[str, Any],
    chunk: dict[str, Any],
    worker: KeyWorkerConfig,
    model: str,
    output_dir: Path,
    request_timeout_seconds: float = 90.0,
) -> GenerationConfig:
    """Build a GenerationConfig with strict quality parity to `examples/groq_pending/shard_1.yaml`."""
    raw = json.loads(json.dumps(template_raw))
    raw["number_of_batches"] = 1
    raw["sets_per_batch"] = int(chunk["sets_per_batch"])
    raw["questions_per_set"] = int(chunk["questions_per_set"])
    raw["source_records_per_set"] = int(chunk["source_records_per_set"])
    raw["source_offset"] = int(chunk["source_offset"])
    raw["batch_label"] = str(chunk["chunk_id"])
    raw["output_directory"] = str(output_dir)
    raw["provider"] = worker.provider_name
    raw["model"] = model
    raw["teacher_model"] = model

    # Strict parity with shard_1.yaml + provider-specific resilient defaults
    p_cfg = dict(raw.get("provider_config") or {})
    p_cfg["name"] = worker.provider_name
    p_cfg["base_url"] = worker.base_url
    p_cfg["api_key_env"] = worker.key_name
    p_cfg["timeout_seconds"] = request_timeout_seconds
    p_cfg["max_retries"] = 6
    p_cfg["min_request_interval_seconds"] = worker.min_request_interval_seconds
    if worker.provider_type == "gemini":
        # Give Gemini extra output headroom while preserving concise answer instruction
        p_cfg["max_tokens"] = max(int(p_cfg.get("max_tokens", 1024)), 2048)
    elif worker.provider_type in ("nvidia", "openrouter", "zai"):
        p_cfg["max_tokens"] = max(int(p_cfg.get("max_tokens", 1024)), 1536)
    if worker.provider_type == "zai":
        p_cfg["think"] = False
    raw["provider_config"] = p_cfg

    exec_cfg = dict(raw.get("execution") or {})
    exec_cfg["max_concurrent_requests"] = 1
    exec_cfg["request_timeout_seconds"] = request_timeout_seconds
    exec_cfg["max_retries"] = 6
    exec_cfg["enable_similarity_dedup"] = False
    raw["execution"] = exec_cfg

    return GenerationConfig.model_validate(raw)


def _sync_job_provider_and_model(
    db_path: Path,
    job_id: str,
    *,
    worker: KeyWorkerConfig,
    model: str,
    request_timeout_seconds: float,
) -> None:
    """Update jobs row and config_json when resuming a chunk on a different key/model/provider."""
    with sqlite3.connect(db_path, timeout=15.0) as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute("SELECT config_json FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
        if not row:
            return
        cfg = json.loads(row["config_json"])
        cfg["provider"] = worker.provider_name
        cfg["model"] = model
        cfg["teacher_model"] = model
        p_cfg = dict(cfg.get("provider_config") or {})
        p_cfg["name"] = worker.provider_name
        p_cfg["base_url"] = worker.base_url
        p_cfg["api_key_env"] = worker.key_name
        p_cfg["timeout_seconds"] = request_timeout_seconds
        p_cfg["max_retries"] = 6
        p_cfg["min_request_interval_seconds"] = worker.min_request_interval_seconds
        if worker.provider_type == "gemini":
            p_cfg["max_tokens"] = max(int(p_cfg.get("max_tokens", 1024)), 2048)
        elif worker.provider_type in ("nvidia", "openrouter", "zai"):
            p_cfg["max_tokens"] = max(int(p_cfg.get("max_tokens", 1024)), 1536)
        else:
            p_cfg["max_tokens"] = 1024
        if worker.provider_type == "zai":
            p_cfg["think"] = False
        p_cfg.pop("api_key", None)
        cfg["provider_config"] = p_cfg

        # Reset any COMPLETED_WITH_ERRORS batch back to GENERATING_ANSWERS if sets remain unfinished
        conn.execute(
            "UPDATE batches SET status = 'GENERATING_ANSWERS' WHERE job_id = ? AND status = 'COMPLETED_WITH_ERRORS'",
            (job_id,),
        )
        conn.execute(
            "UPDATE jobs SET provider = ?, model = ?, config_json = ?, updated_at = ? WHERE job_id = ?",
            (worker.provider_name, model, json.dumps(cfg), _utc_now_iso(), job_id),
        )
        conn.commit()


def _query_db_completed_count(db_path: Path, job_id: str | None) -> int:
    if not db_path.exists() or not job_id:
        return 0
    try:
        with sqlite3.connect(db_path, timeout=3.0) as conn:
            row = conn.execute(
                "SELECT COUNT(*) FROM records WHERE job_id = ? AND status = 'completed'",
                (job_id,),
            ).fetchone()
            return int(row[0]) if row else 0
    except sqlite3.Error:
        return 0


def _compute_transient_backoff(attempt: int, max_backoff: float = 60.0) -> float:
    base = min(max_backoff, 2.0 * (2 ** min(attempt - 1, 5)))
    return min(max_backoff, base) + random.uniform(0.25, 2.0)


def _execute_chunk_for_worker(
    *,
    chunk: dict[str, Any],
    worker: KeyWorkerConfig,
    template_raw: dict[str, Any],
    data_root: Path,
    output_root: Path,
    queue_mgr: WorkQueueManager,
    logger: logging.Logger,
    stop_event: threading.Event,
    chunk_watchdog_seconds: float,
    max_transient_backoff: float,
    request_timeout_seconds: float,
) -> str:
    """Execute one chunk on `worker`. Returns `'completed'` or `'released'`."""
    chunk_id = str(chunk["chunk_id"])
    chunk_data_dir = data_root / chunk_id
    chunk_output_dir = output_root / chunk_id
    chunk_data_dir.mkdir(parents=True, exist_ok=True)
    chunk_output_dir.mkdir(parents=True, exist_ok=True)

    settings = AppSettings(data_dir=chunk_data_dir, output_directory=chunk_output_dir)
    settings.ensure_directories()
    db_path = settings.resolved_db_path()
    engine = BatchExecutionEngine(settings)
    db_obj = Database(db_path)

    active_model = worker.next_model()
    if active_model is None:
        worker.retired = True
        worker.retire_reason = "all_models_exhausted"
        queue_mgr.release_chunk(
            chunk_id,
            completed_pairs=int(chunk.get("completed_pairs", 0)),
            failed_pairs=int(chunk.get("failed_pairs", 0)),
            job_id=chunk.get("job_id"),
            models_used=list(chunk.get("models_used", [])),
        )
        return "released"

    jobs = db_obj.list_jobs()
    existing = jobs[0] if jobs else None
    models_used: list[str] = list(chunk.get("models_used", []))
    is_resume = False

    if existing is None:
        cfg = build_chunk_generation_config(
            template_raw=template_raw,
            chunk=chunk,
            worker=worker,
            model=active_model,
            output_dir=chunk_output_dir,
            request_timeout_seconds=request_timeout_seconds,
        )
        meta = engine.create_job(cfg, job_id=chunk_id)
        job_id = meta.job_id
    else:
        job_id = existing["job_id"]
        if existing["status"] == JobStatus.COMPLETED.value and int(existing["failed_questions"]) == 0:
            engine.export_job(job_id)
            val = engine.validate_job_dataset(job_id)
            queue_mgr.complete_chunk(
                chunk_id,
                status="completed",
                completed_pairs=int(existing["completed_questions"]),
                failed_pairs=int(existing["failed_questions"]),
                job_id=job_id,
                models_used=models_used or [existing["model"]],
                valid_records=val.valid_records,
            )
            return "completed"
        is_resume = True
        _sync_job_provider_and_model(
            db_path,
            job_id,
            worker=worker,
            model=active_model,
            request_timeout_seconds=request_timeout_seconds,
        )

    transient_attempts = 0
    while not stop_event.is_set():
        if active_model not in models_used:
            models_used.append(active_model)

        cfg_for_provider = build_chunk_generation_config(
            template_raw=template_raw,
            chunk=chunk,
            worker=worker,
            model=active_model,
            output_dir=chunk_output_dir,
            request_timeout_seconds=request_timeout_seconds,
        )
        provider = ModelRegistry(settings).get_provider(
            worker.provider_name,
            cfg_for_provider.provider_config,
        )

        # Lightweight live progress updater while chunk runs
        chunk_stop = threading.Event()

        def _poll_chunk_progress(
            stop_evt: threading.Event,
            target_db: Path,
            target_job: str,
            target_chunk: str,
        ) -> None:
            while not stop_evt.wait(5.0):
                done_now = _query_db_completed_count(target_db, target_job)
                queue_mgr.update_chunk_progress(target_chunk, done_now, target_job)

        poller = threading.Thread(
            target=_poll_chunk_progress,
            args=(chunk_stop, db_path, job_id, chunk_id),
            daemon=True,
        )
        poller.start()

        async def _run_with_watchdog(resuming: bool = is_resume, prov: Any = provider) -> Any:
            coro = (
                engine.resume_job(job_id, provider=prov)
                if resuming
                else engine.run_job(job_id, provider=prov)
            )
            return await asyncio.wait_for(coro, timeout=chunk_watchdog_seconds)

        try:
            result = asyncio.run(_run_with_watchdog())
            chunk_stop.set()
            poller.join(timeout=1.0)
            is_resume = True

            # Recover any failed records if transient glitches occurred mid-chunk
            if result.failed_questions > 0:
                logger.info(
                    "[REPAIR] %s (%s) retrying %d failed record(s)...",
                    chunk_id,
                    worker.key_name,
                    result.failed_questions,
                )
                asyncio.run(
                    asyncio.wait_for(
                        engine.retry_failed_records(job_id, provider=provider),
                        timeout=chunk_watchdog_seconds,
                    )
                )
                result = engine._build_metadata(job_id)

            # If any sets failed completely (question generation failed), try resuming once more
            if result.completed_questions + result.failed_questions < result.total_questions:
                _sync_job_provider_and_model(
                    db_path,
                    job_id,
                    worker=worker,
                    model=active_model,
                    request_timeout_seconds=request_timeout_seconds,
                )
                result = asyncio.run(
                    asyncio.wait_for(
                        engine.resume_job(job_id, provider=provider),
                        timeout=chunk_watchdog_seconds,
                    )
                )

            engine.export_job(job_id)
            val = engine.validate_job_dataset(job_id)
            queue_mgr.complete_chunk(
                chunk_id,
                status="completed",
                completed_pairs=result.completed_questions,
                failed_pairs=result.failed_questions,
                job_id=job_id,
                models_used=models_used,
                valid_records=val.valid_records,
            )
            logger.info(
                "[CHUNK DONE] %s | key=%s | model=%s | %d/%d | valid=%d | failed=%d",
                chunk_id,
                worker.key_name,
                active_model,
                result.completed_questions,
                result.total_questions,
                val.valid_records,
                result.failed_questions,
            )
            return "completed"

        except Exception as exc:
            chunk_stop.set()
            poller.join(timeout=1.0)
            is_resume = True
            secret = os.environ.get(worker.key_name, "")
            safe_msg = redact_secrets(str(exc) or type(exc).__name__, [secret] if secret else [])
            completed_now, failed_now = db_obj.refresh_job_counts(job_id)
            queue_mgr.update_chunk_progress(chunk_id, completed_now, job_id)

            if is_auth_exc(exc):
                logger.error(
                    "[RETIRE AUTH] key=%s retired on %s: %s",
                    worker.key_name,
                    chunk_id,
                    safe_msg[:240],
                )
                worker.retired = True
                worker.retire_reason = "auth_failed"
                db_obj.update_job_status(job_id, JobStatus.PAUSED)
                queue_mgr.release_chunk(
                    chunk_id,
                    completed_pairs=completed_now,
                    failed_pairs=failed_now,
                    job_id=job_id,
                    models_used=models_used,
                )
                return "released"

            if is_daily_quota_exc(exc) or is_model_unavailable_exc(exc) or (
                worker.provider_type == "openrouter" and is_rate_limit_exhausted_exc(exc)
            ):
                if is_daily_quota_exc(exc):
                    reason = "daily quota"
                elif is_rate_limit_exhausted_exc(exc):
                    reason = "rate limit / RPD exhausted"
                else:
                    reason = "model unavailable"
                worker.exhausted_models.add(active_model)
                next_model = worker.next_model()
                logger.warning(
                    "[FALLBACK] key=%s | %s on model=%s | next=%s",
                    worker.key_name,
                    reason,
                    active_model,
                    next_model or "NONE",
                )
                if next_model is None:
                    try:
                        if completed_now > 0:
                            engine.export_job(job_id)
                    except Exception:
                        pass
                    db_obj.update_job_status(job_id, JobStatus.PAUSED)
                    worker.retired = True
                    worker.retire_reason = "all_models_exhausted"
                    queue_mgr.release_chunk(
                        chunk_id,
                        completed_pairs=completed_now,
                        failed_pairs=failed_now,
                        job_id=job_id,
                        models_used=models_used,
                    )
                    return "released"
                active_model = next_model
                _sync_job_provider_and_model(
                    db_path,
                    job_id,
                    worker=worker,
                    model=active_model,
                    request_timeout_seconds=request_timeout_seconds,
                )
                continue

            # Transient error (429 RPM/TPM, 5xx, timeout, SSL/Wi-Fi drop, watchdog timeout)
            transient_attempts += 1
            backoff = _compute_transient_backoff(transient_attempts, max_backoff=max_transient_backoff)
            logger.warning(
                "[RETRY] %s | key=%s | model=%s | transient #%d | sleep %.1fs | %s",
                chunk_id,
                worker.key_name,
                active_model,
                transient_attempts,
                backoff,
                safe_msg[:200],
            )
            _sync_job_provider_and_model(
                db_path,
                job_id,
                worker=worker,
                model=active_model,
                request_timeout_seconds=request_timeout_seconds,
            )
            if stop_event.wait(backoff):
                break

    completed_now, failed_now = db_obj.refresh_job_counts(job_id)
    db_obj.update_job_status(job_id, JobStatus.PAUSED)
    queue_mgr.release_chunk(
        chunk_id,
        completed_pairs=completed_now,
        failed_pairs=failed_now,
        job_id=job_id,
        models_used=models_used,
    )
    return "released"


def _setup_logger(log_path: Path) -> logging.Logger:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("distillkit.pool_runner")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
    fh = logging.FileHandler(log_path, encoding="utf-8")
    fh.setFormatter(fmt)
    logger.addHandler(fh)
    return logger


def run_pool(
    *,
    env_file: Path,
    config_dir: Path,
    data_root: Path,
    output_root: Path,
    chunk_size: int = 20,
    status_interval: float = 20.0,
    chunk_watchdog_seconds: float = 900.0,
    max_transient_backoff: float = 60.0,
    request_timeout_seconds: float = 90.0,
    auto_merge: bool = True,
    merged_output_dir: Path = REPO_ROOT / "merged_20k",
    reset_queue: bool = False,
    smoke_test: bool = False,
    preflight_only: bool = False,
) -> dict[str, Any]:
    """Execute the parallel API pool (or smoke test) end-to-end."""
    # Sanitize and load .env.keys into os.environ (never printing secrets)
    env_keys = parse_env_keys_file(env_file, sanitize_in_place=True)
    for k, v in env_keys.items():
        os.environ[k] = v

    models_cfg_path = (
        config_dir / "models.json"
        if (config_dir / "models.json").exists()
        else REPO_ROOT / "examples" / "groq_pending" / "models.json"
    )
    groq_models = load_groq_fallback_models(models_cfg_path)
    gemini_models = list(DEFAULT_GEMINI_MODELS)

    healthy_workers, preflight_report = preflight_all_keys(
        env_keys,
        groq_models=groq_models,
        gemini_models=gemini_models,
    )
    auth_failed_keys = {
        item["key"] for item in preflight_report if item.get("auth_failed")
    }
    if auth_failed_keys:
        disabled_keys = comment_out_keys_in_env_file(env_file, auth_failed_keys)
        if disabled_keys:
            print(
                f"[AUTH CLEANUP] Commented out auth-failed key(s) in {env_file.name}: {disabled_keys}",
                flush=True,
            )

    print("=== PREFLIGHT SUMMARY (key names only) ===", flush=True)
    for item in preflight_report:
        mark = "PASS" if item["ok"] else "FAIL"
        print(
            f"  [{mark}] {item['key']} ({item['provider']}) -> {item['status']} {item['detail']}",
            flush=True,
        )

    if preflight_only:
        return {
            "mode": "preflight_only",
            "healthy_keys": len(healthy_workers),
            "preflight": preflight_report,
        }

    if not healthy_workers:
        raise RuntimeError("No healthy API keys available after preflight.")

    shard_templates: dict[str, dict[str, Any]] = {}
    for yp in sorted(config_dir.glob("*.yaml")):
        shard_templates[yp.stem] = yaml.safe_load(yp.read_text(encoding="utf-8"))
    if not shard_templates:
        raise FileNotFoundError(f"No *.yaml configs found in {config_dir}")
    default_template = shard_templates.get("shard_1") or next(iter(shard_templates.values()))

    if smoke_test:
        # Isolated smoke workspace: 2 Groq sets + 2 Gemini sets = 16 pairs concurrently
        groq_w = [w for w in healthy_workers if w.provider_type == "groq"]
        gemini_w = [w for w in healthy_workers if w.provider_type == "gemini"]
        if not groq_w or not gemini_w:
            raise RuntimeError("Smoke test requires at least 1 healthy Groq key and 1 healthy Gemini key.")
        workers = [groq_w[0], gemini_w[0]]
        queue_data = {
            "version": 1,
            "created_at": _utc_now_iso(),
            "updated_at": _utc_now_iso(),
            "chunk_size_sets": 2,
            "total_chunks": 2,
            "total_sets": 4,
            "total_target_pairs": 16,
            "chunks": [
                {
                    "chunk_id": "smoke_groq_2sets",
                    "shard": "smoke_groq",
                    "set_start": 1,
                    "set_end": 2,
                    "sets_per_batch": 2,
                    "questions_per_set": 4,
                    "source_records_per_set": 2,
                    "source_offset": 10,
                    "target_pairs": 8,
                    "status": "pending",
                    "assigned_key": None,
                    "completed_pairs": 0,
                    "failed_pairs": 0,
                    "job_id": None,
                    "models_used": [],
                    "updated_at": _utc_now_iso(),
                },
                {
                    "chunk_id": "smoke_gemini_2sets",
                    "shard": "smoke_gemini",
                    "set_start": 3,
                    "set_end": 4,
                    "sets_per_batch": 2,
                    "questions_per_set": 4,
                    "source_records_per_set": 2,
                    "source_offset": 14,
                    "target_pairs": 8,
                    "status": "pending",
                    "assigned_key": None,
                    "completed_pairs": 0,
                    "failed_pairs": 0,
                    "job_id": None,
                    "models_used": [],
                    "updated_at": _utc_now_iso(),
                },
            ],
        }
        auto_merge = False
    else:
        workers = healthy_workers
        queue_path = output_root / "work_queue.json"
        output_root.mkdir(parents=True, exist_ok=True)
        if queue_path.exists() and not reset_queue:
            queue_data = json.loads(queue_path.read_text(encoding="utf-8"))
            recovered = recover_orphaned_chunks(queue_data)
            if recovered:
                print(f"[RECOVERY] Reset {recovered} orphaned in_progress chunk(s) to pending.", flush=True)
        else:
            queue_data = build_work_queue_chunks(
                config_dir=config_dir,
                repo_root=REPO_ROOT,
                chunk_size=chunk_size,
            )

    queue_path = output_root / "work_queue.json"
    data_root.mkdir(parents=True, exist_ok=True)
    output_root.mkdir(parents=True, exist_ok=True)
    logger = _setup_logger(output_root / "pool_runner.log")
    queue_mgr = WorkQueueManager(queue_path, queue_data)

    initial_completed, total_target, _done_chunks, pending_chunks = queue_mgr.snapshot_counts()
    print(
        f"[POOL START] workers={len(workers)} | target={total_target} pairs | "
        f"already_done={initial_completed} | chunks_remaining={pending_chunks}",
        flush=True,
    )
    logger.info(
        "Pool started: workers=%d, target=%d, already_done=%d, chunks_remaining=%d",
        len(workers),
        total_target,
        initial_completed,
        pending_chunks,
    )

    stop_event = threading.Event()
    pool_start = time.monotonic()

    def _worker_loop(worker: KeyWorkerConfig) -> None:
        # In smoke test, pin each worker to its matching chunk preference first
        while not stop_event.is_set() and not worker.retired:
            if smoke_test:
                with queue_mgr._lock:
                    claimed = None
                    for c in queue_mgr.data.get("chunks", []):
                        if c.get("status") == "pending" and worker.provider_type in c["chunk_id"]:
                            c["status"] = "in_progress"
                            c["assigned_key"] = worker.key_name
                            c["updated_at"] = _utc_now_iso()
                            queue_mgr.save()
                            claimed = dict(c)
                            break
            else:
                claimed = queue_mgr.claim_next_chunk(worker.key_name)

            if claimed is None:
                break

            logger.info(
                "[CLAIM] key=%s (%s) claimed %s (offset=%s, sets=%s)",
                worker.key_name,
                worker.provider_type,
                claimed["chunk_id"],
                claimed["source_offset"],
                claimed["sets_per_batch"],
            )
            _execute_chunk_for_worker(
                chunk=claimed,
                worker=worker,
                template_raw=shard_templates.get(str(claimed["shard"]), default_template),
                data_root=data_root,
                output_root=output_root,
                queue_mgr=queue_mgr,
                logger=logger,
                stop_event=stop_event,
                chunk_watchdog_seconds=chunk_watchdog_seconds,
                max_transient_backoff=max_transient_backoff,
                request_timeout_seconds=request_timeout_seconds,
            )

    def _status_loop() -> None:
        while not stop_event.wait(status_interval):
            comp, tot, done_c, pend_c = queue_mgr.snapshot_counts()
            counts_by_prov: dict[str, int] = {}
            for w in workers:
                if not w.retired:
                    counts_by_prov[w.provider_type] = counts_by_prov.get(w.provider_type, 0) + 1
            active_summary = "/".join(
                f"{cnt}{ptype}" for ptype, cnt in sorted(counts_by_prov.items())
            ) or "0"
            elapsed = max(0.001, time.monotonic() - pool_start)
            delta = max(0, comp - initial_completed)
            rate = delta / elapsed
            eta = _format_eta(tot - comp, rate)
            line = (
                f"[STATUS] active_workers={active_summary} | "
                f"completed={comp}/{tot} (chunks_done={done_c}, rem={pend_c}) | "
                f"{rate:.2f} pairs/s | ETA={eta}"
            )
            print(line, flush=True)
            logger.info(line)

    with WindowsSleepInhibitor():
        status_thread = threading.Thread(target=_status_loop, daemon=True)
        status_thread.start()
        threads = [
            threading.Thread(target=_worker_loop, args=(w,), name=f"worker-{w.key_name}", daemon=True)
            for w in workers
        ]
        for t in threads:
            t.start()
        try:
            for t in threads:
                t.join()
        except KeyboardInterrupt:
            stop_event.set()
            for t in threads:
                t.join(timeout=10.0)
        finally:
            stop_event.set()
            status_thread.join(timeout=2.0)

    elapsed_total = max(0.001, time.monotonic() - pool_start)
    final_comp, final_tot, done_c, pend_c = queue_mgr.snapshot_counts()
    delta_total = max(0, final_comp - initial_completed)
    final_rate = delta_total / elapsed_total

    merge_stats: dict[str, Any] | None = None
    if auto_merge and pend_c == 0 and final_comp > 0:
        from scripts.merge_kev_shards import merge_all_sources

        print(f"[MERGE] Running automatic merge into {merged_output_dir}...", flush=True)
        logger.info("Running automatic merge into %s", merged_output_dir)
        merge_stats = merge_all_sources(
            kaggle_dir=REPO_ROOT / "kaggle_outputs",
            groq_db_dir=REPO_ROOT / ".distillkit_groq" / "shard_1",
            groq_output_dir=REPO_ROOT / "generated_datasets_groq" / "shard_1",
            pool_dir=REPO_ROOT / "generated_datasets_pool",
            gap_pool_dir=(
                output_root
                if output_root != (REPO_ROOT / "generated_datasets_pool")
                else (REPO_ROOT / "generated_datasets_gap_api")
            ),
            output_dir=merged_output_dir,
        )
        print(
            f"[MERGE DONE] total_merged_records={merge_stats['total_merged_records']} | "
            f"passed={merge_stats['validation']['passed']}",
            flush=True,
        )

    summary = {
        "completed_at": _utc_now_iso(),
        "mode": "smoke_test" if smoke_test else "full_pool",
        "elapsed_seconds": round(elapsed_total, 2),
        "completed_pairs": final_comp,
        "target_pairs": final_tot,
        "completed_chunks": done_c,
        "remaining_chunks": pend_c,
        "measured_pairs_per_second": round(final_rate, 4),
        "preflight": preflight_report,
        "workers": [
            {
                "key_name": w.key_name,
                "provider_type": w.provider_type,
                "retired": w.retired,
                "retire_reason": w.retire_reason,
                "exhausted_models": sorted(w.exhausted_models),
            }
            for w in workers
        ],
        "merge": merge_stats,
    }
    atomic_write_json(output_root / "run_summary.json", summary)
    print(
        f"[POOL FINISHED] {final_comp}/{final_tot} pairs | "
        f"elapsed={elapsed_total:.1f}s | {final_rate:.2f} pairs/s | remaining_chunks={pend_c}",
        flush=True,
    )
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Parallel self-healing Groq + Gemini API pool runner for DistillKit KEV."
    )
    parser.add_argument("--env-file", type=Path, default=REPO_ROOT / ".env.keys")
    parser.add_argument("--config-dir", type=Path, default=REPO_ROOT / "examples" / "groq_pending")
    parser.add_argument("--data-root", type=Path, default=REPO_ROOT / ".distillkit_pool")
    parser.add_argument("--output-root", type=Path, default=REPO_ROOT / "generated_datasets_pool")
    parser.add_argument("--chunk-size", type=int, default=20)
    parser.add_argument("--status-interval", type=float, default=20.0)
    parser.add_argument("--chunk-watchdog-seconds", type=float, default=900.0)
    parser.add_argument("--max-transient-backoff", type=float, default=60.0)
    parser.add_argument("--request-timeout-seconds", type=float, default=90.0)
    parser.add_argument(
        "--auto-merge",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Automatically run merge_kev_shards.py when all chunks finish (default: enabled).",
    )
    parser.add_argument("--merged-output-dir", type=Path, default=REPO_ROOT / "merged_20k")
    parser.add_argument("--reset", action="store_true", help="Rebuild work_queue.json from scratch.")
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run an isolated 16-pair live smoke test (2 Groq + 2 Gemini sets).",
    )
    parser.add_argument("--preflight-only", action="store_true", help="Only preflight all keys.")
    args = parser.parse_args(argv)

    data_root = (
        REPO_ROOT / ".distillkit_pool_smoke" if args.smoke_test else args.data_root
    )
    output_root = (
        REPO_ROOT / "generated_datasets_pool_smoke" if args.smoke_test else args.output_root
    )

    summary = run_pool(
        env_file=args.env_file,
        config_dir=args.config_dir,
        data_root=data_root,
        output_root=output_root,
        chunk_size=args.chunk_size,
        status_interval=args.status_interval,
        chunk_watchdog_seconds=args.chunk_watchdog_seconds,
        max_transient_backoff=args.max_transient_backoff,
        request_timeout_seconds=args.request_timeout_seconds,
        auto_merge=args.auto_merge,
        merged_output_dir=args.merged_output_dir,
        reset_queue=args.reset,
        smoke_test=args.smoke_test,
        preflight_only=args.preflight_only,
    )
    if args.preflight_only:
        return 0 if summary["healthy_keys"] > 0 else 1
    return 0 if summary["remaining_chunks"] == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
