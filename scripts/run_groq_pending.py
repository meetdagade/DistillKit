"""Self-healing, zero-GPU Groq API watchdog runner for pending CISA KEV shards."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sqlite3
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

# Ensure repo root is importable when invoked as `python scripts/run_groq_pending.py`
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from distillkit.core.config import AppSettings, GenerationConfig
from distillkit.core.engine import BatchExecutionEngine
from distillkit.core.models import JobStatus
from distillkit.storage.database import Database

DEFAULT_SHARDS = ["shard_1", "shard_2", "shard_5", "shard_6"]
DEFAULT_CONFIG_DIR = REPO_ROOT / "examples" / "groq_pending"
DEFAULT_DATA_ROOT = REPO_ROOT / ".distillkit_groq"
DEFAULT_OUTPUT_ROOT = REPO_ROOT / "generated_datasets_groq"

_DAILY_QUOTA_RE = re.compile(
    r"(DAILY_QUOTA_EXHAUSTED|daily_quota_exhausted|\bTPD\b|\bRPD\b|tokens per day|requests per day|daily limit|daily quota)",
    re.IGNORECASE,
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _load_fallback_models(config_dir: Path) -> list[str]:
    models_file = config_dir / "models.json"
    if models_file.exists():
        data = json.loads(models_file.read_text(encoding="utf-8"))
        models = [str(m).strip() for m in data.get("fallback_models", []) if str(m).strip()]
        if models:
            return models
    return [
        "qwen/qwen3.8-27b",
        "openai/gpt-oss-120b",
        "openai/gpt-oss-20b",
    ]


def _load_shard_config(
    config_path: Path,
    *,
    model_override: str | None = None,
    max_sets: int | None = None,
    output_dir: Path | None = None,
) -> GenerationConfig:
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if model_override:
        raw["model"] = model_override
    if max_sets is not None:
        raw["sets_per_batch"] = max_sets
    if output_dir is not None:
        raw["output_directory"] = str(output_dir)
    return GenerationConfig.model_validate(raw)


def _is_daily_quota_exc(exc: BaseException) -> bool:
    cur: BaseException | None = exc
    seen: set[int] = set()
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        details = getattr(cur, "details", None)
        if isinstance(details, dict) and details.get("error_code") == "daily_quota_exhausted":
            return True
        if _DAILY_QUOTA_RE.search(str(cur)):
            return True
        cur = cur.__cause__ or cur.__context__
    return False


def _is_auth_exc(exc: BaseException) -> bool:
    text = str(exc)
    return "Authentication failed" in text or "HTTP 401" in text or "HTTP 403" in text


def _get_latest_job(db_path: Path) -> dict[str, Any] | None:
    if not db_path.exists():
        return None
    db = Database(db_path)
    jobs = db.list_jobs()
    return jobs[0] if jobs else None


def _update_job_model(db_path: Path, job_id: str, new_model: str) -> None:
    """Safely update jobs.model and jobs.config_json['model'] for subsequent resume calls."""
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute("SELECT config_json FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
        if not row:
            return
        cfg = json.loads(row["config_json"])
        cfg["model"] = new_model
        conn.execute(
            "UPDATE jobs SET model = ?, config_json = ?, updated_at = ? WHERE job_id = ?",
            (new_model, json.dumps(cfg), _utc_now_iso(), job_id),
        )
        conn.commit()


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


def _progress_monitor(
    stop_event: threading.Event,
    db_path: Path,
    shard: str,
    job_id: str,
    model_ref: list[str],
    total: int,
    start_completed: int,
    start_time: float,
    interval_seconds: float,
) -> None:
    while not stop_event.wait(interval_seconds):
        try:
            with sqlite3.connect(db_path, timeout=5.0) as conn:
                row = conn.execute(
                    "SELECT COUNT(*) FROM records WHERE job_id = ? AND status = 'completed'",
                    (job_id,),
                ).fetchone()
                completed = int(row[0]) if row else 0
            elapsed = max(0.001, time.monotonic() - start_time)
            delta = max(0, completed - start_completed)
            rate = delta / elapsed
            eta = _format_eta(total - completed, rate)
            print(
                f"[PROGRESS] {shard} | {completed}/{total} | model={model_ref[0]} | "
                f"{rate:.2f} pairs/s | ETA={eta}",
                flush=True,
            )
        except Exception:
            pass


def _next_available_model(models: list[str], exhausted: set[str]) -> str | None:
    for m in models:
        if m not in exhausted:
            return m
    return None


def _run_shard(
    *,
    shard: str,
    config_path: Path,
    data_dir: Path,
    output_dir: Path,
    fallback_models: list[str],
    exhausted_models: set[str],
    max_transient_retries: int,
    progress_interval: float,
    max_sets: int | None = None,
) -> dict[str, Any]:
    data_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    settings = AppSettings(data_dir=data_dir, output_directory=output_dir)
    settings.ensure_directories()
    db_path = settings.resolved_db_path()
    engine = BatchExecutionEngine(settings)

    existing = _get_latest_job(db_path)
    active_model = _next_available_model(fallback_models, exhausted_models)
    if active_model is None:
        return {
            "shard": shard,
            "job_id": existing["job_id"] if existing else None,
            "status": "PAUSED_QUOTA_EXHAUSTED",
            "completed": existing["completed_questions"] if existing else 0,
            "failed": existing["failed_questions"] if existing else 0,
            "total": existing["total_questions"] if existing else 0,
            "valid": None,
            "models_used": [],
        }

    is_resume = False
    if existing is None:
        cfg = _load_shard_config(
            config_path,
            model_override=active_model,
            max_sets=max_sets,
            output_dir=output_dir,
        )
        meta = engine.create_job(cfg)
        job_id = meta.job_id
        total_q = meta.total_questions
        print(
            f"[START] {shard} | job={job_id} | total={total_q} | model={active_model}",
            flush=True,
        )
    else:
        job_id = existing["job_id"]
        total_q = int(existing["total_questions"])
        if existing["status"] == JobStatus.COMPLETED.value:
            val = engine.validate_job_dataset(job_id)
            print(
                f"[SKIP] {shard} | job={job_id} already COMPLETED "
                f"({existing['completed_questions']}/{total_q}, valid={val.valid_records})",
                flush=True,
            )
            return {
                "shard": shard,
                "job_id": job_id,
                "status": "COMPLETED",
                "completed": int(existing["completed_questions"]),
                "failed": int(existing["failed_questions"]),
                "total": total_q,
                "valid": val.valid_records,
                "validation": val.model_dump(mode="json"),
                "models_used": [existing["model"]],
            }
        is_resume = True
        if existing["model"] in exhausted_models:
            _update_job_model(db_path, job_id, active_model)
        else:
            active_model = existing["model"]
        print(
            f"[RESUME] {shard} | job={job_id} | {existing['completed_questions']}/{total_q} | "
            f"model={active_model}",
            flush=True,
        )

    models_used: list[str] = []
    transient_attempts = 0
    shard_start = time.monotonic()
    db_obj = Database(db_path)
    start_completed, _ = db_obj.refresh_job_counts(job_id)
    model_ref = [active_model]

    while True:
        if active_model not in models_used:
            models_used.append(active_model)
        model_ref[0] = active_model
        stop_evt = threading.Event()
        mon = threading.Thread(
            target=_progress_monitor,
            args=(
                stop_evt,
                db_path,
                shard,
                job_id,
                model_ref,
                total_q,
                start_completed,
                shard_start,
                progress_interval,
            ),
            daemon=True,
        )
        mon.start()
        try:
            if is_resume:
                result = asyncio.run(engine.resume_job(job_id))
            else:
                is_resume = True
                result = asyncio.run(engine.run_job(job_id))
            stop_evt.set()
            mon.join(timeout=2.0)

            elapsed = max(0.001, time.monotonic() - shard_start)
            delta = max(0, result.completed_questions - start_completed)
            rate = delta / elapsed
            validation = engine.validate_job_dataset(job_id)
            print(
                f"[DONE] {shard} | {result.completed_questions}/{result.total_questions} | "
                f"valid={validation.valid_records} | failed={result.failed_questions} | "
                f"model={active_model} | {rate:.2f} pairs/s | status={result.status.value}",
                flush=True,
            )
            return {
                "shard": shard,
                "job_id": job_id,
                "status": result.status.value,
                "completed": result.completed_questions,
                "failed": result.failed_questions,
                "total": result.total_questions,
                "valid": validation.valid_records,
                "pairs_per_second": round(rate, 4),
                "duration_seconds": round(elapsed, 2),
                "models_used": models_used,
                "validation": validation.model_dump(mode="json"),
            }
        except Exception as exc:
            stop_evt.set()
            mon.join(timeout=2.0)

            if _is_auth_exc(exc):
                print(f"[ERROR] {shard} | Authentication failed: {exc}", flush=True)
                completed_now, failed_now = db_obj.refresh_job_counts(job_id)
                return {
                    "shard": shard,
                    "job_id": job_id,
                    "status": "FAILED_AUTH",
                    "completed": completed_now,
                    "failed": failed_now,
                    "total": total_q,
                    "valid": None,
                    "models_used": models_used,
                    "error": str(exc)[:400],
                }

            if _is_daily_quota_exc(exc):
                exhausted_models.add(active_model)
                next_model = _next_available_model(fallback_models, exhausted_models)
                print(
                    f"[QUOTA] {shard} | model={active_model} hit daily quota. "
                    f"Next={next_model or 'NONE'}",
                    flush=True,
                )
                if next_model is None:
                    try:
                        engine.export_job(job_id)
                    except Exception as export_exc:
                        print(f"[WARN] {shard} | partial export failed: {export_exc}", flush=True)
                    completed_now, failed_now = db_obj.refresh_job_counts(job_id)
                    db_obj.update_job_status(job_id, JobStatus.PAUSED)
                    return {
                        "shard": shard,
                        "job_id": job_id,
                        "status": "PAUSED_QUOTA_EXHAUSTED",
                        "completed": completed_now,
                        "failed": failed_now,
                        "total": total_q,
                        "valid": None,
                        "models_used": models_used,
                    }
                active_model = next_model
                _update_job_model(db_path, job_id, active_model)
                continue

            transient_attempts += 1
            if transient_attempts > max_transient_retries:
                completed_now, failed_now = db_obj.refresh_job_counts(job_id)
                print(
                    f"[ERROR] {shard} | transient retry budget exhausted "
                    f"({max_transient_retries}): {exc}",
                    flush=True,
                )
                try:
                    engine.export_job(job_id)
                except Exception:
                    pass
                return {
                    "shard": shard,
                    "job_id": job_id,
                    "status": "FAILED_TRANSIENT",
                    "completed": completed_now,
                    "failed": failed_now,
                    "total": total_q,
                    "valid": None,
                    "models_used": models_used,
                    "error": str(exc)[:400],
                }

            backoff = min(120, 10 * (2 ** min(transient_attempts - 1, 4)))
            print(
                f"[RETRY] {shard} | transient error #{transient_attempts}/{max_transient_retries} "
                f"| sleeping {backoff}s | {str(exc)[:180]}",
                flush=True,
            )
            time.sleep(backoff)


def main() -> int:
    parser = argparse.ArgumentParser(description="Self-healing Groq API runner for DistillKit.")
    parser.add_argument(
        "--shards",
        nargs="+",
        default=DEFAULT_SHARDS,
        help="Shards to run sequentially (default: shard_1 shard_2 shard_5 shard_6).",
    )
    parser.add_argument("--config-dir", type=Path, default=DEFAULT_CONFIG_DIR)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--max-sets", type=int, default=None, help="Override sets_per_batch (smoke tests).")
    parser.add_argument("--max-transient-retries", type=int, default=12)
    parser.add_argument("--progress-interval", type=float, default=15.0)
    args = parser.parse_args()

    if not os.environ.get("GROQ_API_KEY", "").strip():
        print("[ERROR] GROQ_API_KEY environment variable is not set.", file=sys.stderr)
        return 1

    fallback_models = _load_fallback_models(args.config_dir)
    print(f"[INIT] GROQ_API_KEY_SET=True | models={fallback_models}", flush=True)

    exhausted_models: set[str] = set()
    shard_results: list[dict[str, Any]] = []
    all_quota_exhausted = False

    for shard in args.shards:
        cfg_path = args.config_dir / f"{shard}.yaml"
        if not cfg_path.exists():
            print(f"[ERROR] Missing config file: {cfg_path}", file=sys.stderr)
            return 1

        res = _run_shard(
            shard=shard,
            config_path=cfg_path,
            data_dir=args.data_root / shard,
            output_dir=args.output_root / shard,
            fallback_models=fallback_models,
            exhausted_models=exhausted_models,
            max_transient_retries=args.max_transient_retries,
            progress_interval=args.progress_interval,
            max_sets=args.max_sets,
        )
        shard_results.append(res)
        if res["status"] == "PAUSED_QUOTA_EXHAUSTED":
            all_quota_exhausted = True
            break
        if res["status"] == "FAILED_AUTH":
            break

    args.output_root.mkdir(parents=True, exist_ok=True)
    summary = {
        "updated_at": _utc_now_iso(),
        "fallback_models": fallback_models,
        "exhausted_models": sorted(exhausted_models),
        "all_quota_exhausted": all_quota_exhausted,
        "resume_command": ".venv\\Scripts\\python.exe scripts\\run_groq_pending.py",
        "shards": shard_results,
    }
    summary_path = args.output_root / "run_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[SUMMARY] Wrote {summary_path}", flush=True)

    if all_quota_exhausted:
        print(
            "[PAUSED] All Groq models exhausted daily quota. Partial shards exported.\n"
            f"         Resume tomorrow with: {summary['resume_command']}",
            flush=True,
        )
        return 0

    any_failed = any(r["status"].startswith("FAILED") for r in shard_results)
    return 1 if any_failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
