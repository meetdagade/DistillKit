"""Fail-safe, budget-guarded Modal L4 pipeline for generating 40,000 cyber Q&A pairs.

Usage examples (from repo root):
  python scripts/modal_40k_runner.py --prepare-only
  python scripts/modal_40k_runner.py --calibrate
  python scripts/modal_40k_runner.py --auto-merge
  python scripts/modal_40k_runner.py --download-only
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import modal
import yaml

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

APP_NAME = "distillkit-cyber-40k"
MODEL_CACHE_VOLUME_NAME = "distillkit-model-cache"
OUTPUTS_VOLUME_NAME = "distillkit-40k-outputs"

L4_HOURLY_RATE_USD = 0.74
MAX_PROJECTED_40K_COST_USD = 12.50
FULL_RUN_TARGET_PAIRS = 40_000
CALIBRATION_SETS = 50
VLLM_STARTUP_TIMEOUT_S = 300
CONTAINER_TIMEOUT_S = 14400  # 4h hard Modal container cap
STALL_TIMEOUT_S = 1200  # 20m zero-progress watchdog
VOLUME_COMMIT_INTERVAL_S = 60.0

MODEL_CANDIDATES: tuple[str, ...] = (
    "Qwen/Qwen3-14B-AWQ",
    "Qwen/Qwen3-14B-FP8",
    "Qwen/Qwen3-8B-AWQ",
)
DEFAULT_DETACHED_MODEL = "Qwen/Qwen3-8B-AWQ"

SHARD_CONFIG_NAMES: tuple[str, ...] = (
    "nvd_1",
    "nvd_2",
    "attack_1",
    "attack_2",
    "owasp_1",
    "owasp_2",
)

REMOTE_REPO_ROOT = "/workspace/DistillKit"
REMOTE_CACHE_ROOT = "/cache/huggingface"
REMOTE_OUTPUTS_ROOT = "/outputs"

app = modal.App(APP_NAME)
model_cache_vol = modal.Volume.from_name(MODEL_CACHE_VOLUME_NAME, create_if_missing=True)
outputs_vol = modal.Volume.from_name(OUTPUTS_VOLUME_NAME, create_if_missing=True)


def build_modal_image() -> modal.Image:
    """Build Debian/Python 3.11 + vLLM + DistillKit image with corpora & shard configs."""
    image = (
        modal.Image.debian_slim(python_version="3.11")
        .apt_install("procps", "curl")
        .pip_install(
            "vllm>=0.8.5",
            "huggingface-hub>=0.25.0",
            "hf-transfer>=0.1.8",
            "pydantic>=2.7.0",
            "httpx>=0.27.0",
            "typer>=0.12.0",
            "rich>=13.7.0",
            "mcp>=1.0.0",
            "pyyaml>=6.0.1",
        )
        .env(
            {
                "HF_HOME": REMOTE_CACHE_ROOT,
                "HF_HUB_CACHE": f"{REMOTE_CACHE_ROOT}/hub",
                "HF_HUB_ENABLE_HF_TRANSFER": "1",
                "PYTHONUTF8": "1",
                "PYTHONUNBUFFERED": "1",
                "PYTHONPATH": REMOTE_REPO_ROOT,
            }
        )
        .add_local_dir(
            str(REPO_ROOT / "distillkit"),
            remote_path=f"{REMOTE_REPO_ROOT}/distillkit",
            copy=True,
        )
        .add_local_file(
            str(REPO_ROOT / "pyproject.toml"),
            remote_path=f"{REMOTE_REPO_ROOT}/pyproject.toml",
            copy=True,
        )
        .run_commands(f"pip install --no-cache-dir --no-deps {REMOTE_REPO_ROOT}")
    )
    corpora_dir = REPO_ROOT / "corpora_40k"
    if corpora_dir.exists():
        image = image.add_local_dir(
            str(corpora_dir),
            remote_path=f"{REMOTE_REPO_ROOT}/corpora_40k",
            copy=False,
        )
    configs_dir = REPO_ROOT / "examples" / "modal_40k"
    if configs_dir.exists():
        image = image.add_local_dir(
            str(configs_dir),
            remote_path=f"{REMOTE_REPO_ROOT}/examples/modal_40k",
            copy=False,
        )
    return image


modal_image = build_modal_image()


def compute_calibration_projection(
    *,
    generated_pairs: int,
    gen_elapsed_seconds: float,
    total_elapsed_seconds: float,
    startup_seconds: float,
    hourly_rate_usd: float = L4_HOURLY_RATE_USD,
    target_pairs: int = FULL_RUN_TARGET_PAIRS,
    num_shards: int = len(SHARD_CONFIG_NAMES),
) -> dict[str, float]:
    """Compute exact measured L4 calibration metrics and projected 40k cost."""
    if generated_pairs <= 0 or gen_elapsed_seconds <= 0 or total_elapsed_seconds <= 0:
        raise ValueError(
            f"Invalid calibration metrics: pairs={generated_pairs}, "
            f"gen_s={gen_elapsed_seconds}, total_s={total_elapsed_seconds}"
        )
    gen_pairs_per_sec = generated_pairs / gen_elapsed_seconds
    total_pairs_per_sec = generated_pairs / total_elapsed_seconds
    measured_cost_usd = (total_elapsed_seconds / 3600.0) * hourly_rate_usd
    projected_gpu_hours = (target_pairs / gen_pairs_per_sec + num_shards * startup_seconds) / 3600.0
    projected_40k_cost_usd = projected_gpu_hours * hourly_rate_usd
    return {
        "generated_pairs": float(generated_pairs),
        "gen_elapsed_seconds": round(gen_elapsed_seconds, 2),
        "total_elapsed_seconds": round(total_elapsed_seconds, 2),
        "startup_seconds": round(startup_seconds, 2),
        "gen_pairs_per_sec": round(gen_pairs_per_sec, 4),
        "total_pairs_per_sec": round(total_pairs_per_sec, 4),
        "measured_cal_cost_usd": round(measured_cost_usd, 4),
        "projected_40k_gpu_hours": round(projected_gpu_hours, 2),
        "projected_40k_cost_usd": round(projected_40k_cost_usd, 2),
    }


def enforce_budget_guard(
    projected_cost_usd: float,
    max_allowed_usd: float = MAX_PROJECTED_40K_COST_USD,
) -> None:
    """Abort loudly if projected full-40k Modal cost exceeds the safe budget ceiling."""
    if projected_cost_usd > max_allowed_usd:
        raise RuntimeError(
            f"BUDGET GUARD ABORT: Projected 40k L4 cost ${projected_cost_usd:.2f} exceeds "
            f"safety ceiling ${max_allowed_usd:.2f}. Reduce model size or tune concurrency."
        )


def check_hf_model_compatible(
    repo_id: str,
    *,
    api: Any | None = None,
    hf_hub_download_fn: Any | None = None,
) -> tuple[bool, str]:
    """Verify Hugging Face repo is public, non-gated, and has a vLLM-compatible config."""
    try:
        if api is None:
            from huggingface_hub import HfApi

            api = HfApi()
        info = api.model_info(repo_id)
        if getattr(info, "gated", False):
            return False, f"{repo_id} is gated"
        if getattr(info, "private", False):
            return False, f"{repo_id} is private"

        if hf_hub_download_fn is None:
            from huggingface_hub import hf_hub_download

            hf_hub_download_fn = hf_hub_download

        cfg_path = hf_hub_download_fn(repo_id=repo_id, filename="config.json")
        cfg = json.loads(Path(cfg_path).read_text(encoding="utf-8"))
        archs = cfg.get("architectures") or []
        if not any("Qwen" in str(a) for a in archs):
            return False, f"Unexpected architectures in {repo_id}: {archs}"
        qcfg = cfg.get("quantization_config") or {}
        qmethod = str(qcfg.get("quant_method") or "").lower()
        if qmethod and qmethod not in {"awq", "fp8", "compressed-tensors", "gptq"}:
            return False, f"Unsupported quantization method {qmethod!r} for L4 vLLM"
        return True, f"compatible (arch={archs}, quant={qmethod or 'dense'})"
    except Exception as exc:
        return False, f"HF probe failed for {repo_id}: {exc}"


def _build_vllm_command(model_id: str) -> list[str]:
    dtype = "float16" if "awq" in model_id.lower() else "auto"
    return [
        "vllm",
        "serve",
        model_id,
        "--host",
        "127.0.0.1",
        "--port",
        "8000",
        "--dtype",
        dtype,
        "--max-model-len",
        "4096",
        "--gpu-memory-utilization",
        "0.90",
        "--enforce-eager",
        "--enable-chunked-prefill",
        "--default-chat-template-kwargs",
        json.dumps({"enable_thinking": False}),
    ]


def _http_ok(url: str, timeout: float = 5.0) -> bool:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            return resp.status == 200
    except (urllib.error.URLError, OSError, TimeoutError):
        return False


def _start_vllm_server(
    model_id: str,
    *,
    log_path: Path,
    wait_seconds: int = VLLM_STARTUP_TIMEOUT_S,
) -> subprocess.Popen[str]:
    """Start vLLM OpenAI server on 127.0.0.1:8000 and wait until healthy."""
    cmd = _build_vllm_command(model_id)
    print(f"[vLLM] Launching: {' '.join(cmd)}", flush=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_fh = log_path.open("a", encoding="utf-8")
    proc = subprocess.Popen(cmd, stdout=log_fh, stderr=subprocess.STDOUT, text=True)

    deadline = time.monotonic() + wait_seconds
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            log_fh.close()
            tail = log_path.read_text(encoding="utf-8", errors="replace")[-3000:]
            raise RuntimeError(
                f"vLLM exited early (code={proc.returncode}) for {model_id}. Tail:\n{tail}"
            )
        if _http_ok("http://127.0.0.1:8000/v1/models", timeout=5.0):
            print(f"[vLLM] Healthy for {model_id} on http://127.0.0.1:8000/v1", flush=True)
            return proc
        time.sleep(3.0)

    proc.terminate()
    try:
        proc.wait(timeout=15)
    except subprocess.TimeoutExpired:
        proc.kill()
    log_fh.close()
    raise TimeoutError(f"vLLM failed to become ready within {wait_seconds}s for {model_id}.")


def _stop_process(proc: subprocess.Popen[Any] | None) -> None:
    if proc is None or proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=15)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=5)


def _checkpoint_sqlite(db_path: Path, *, truncate: bool = False) -> None:
    if not db_path.exists():
        return
    mode = "TRUNCATE" if truncate else "PASSIVE"
    try:
        with sqlite3.connect(str(db_path), timeout=5.0) as conn:
            conn.execute(f"PRAGMA wal_checkpoint({mode});")
    except sqlite3.Error as exc:
        print(f"[WARN] SQLite checkpoint ({mode}) skipped for {db_path}: {exc}", flush=True)


class _VolumeCommitter:
    """Background periodic volume committer so preemptions never lose >60s of progress."""

    def __init__(self, volume: modal.Volume, db_path: Path, interval: float = VOLUME_COMMIT_INTERVAL_S) -> None:
        self.volume = volume
        self.db_path = db_path
        self.interval = interval
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        while not self._stop_event.wait(self.interval):
            self.commit_now(truncate=False)

    def commit_now(self, *, truncate: bool = False) -> None:
        try:
            _checkpoint_sqlite(self.db_path, truncate=truncate)
            self.volume.commit()
            print(f"[Volume] Committed {OUTPUTS_VOLUME_NAME} (truncate={truncate}).", flush=True)
        except Exception as exc:
            print(f"[WARN] Volume commit failed: {exc}", flush=True)

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=15.0)
        self.commit_now(truncate=True)


def _inspect_job_in_db(db_path: Path, job_id: str) -> dict[str, Any] | None:
    if not db_path.exists():
        return None
    try:
        with sqlite3.connect(str(db_path), timeout=10.0) as conn:
            conn.row_factory = sqlite3.Row
            row = conn.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
            return dict(row) if row else None
    except sqlite3.Error:
        return None


def _prepare_runtime_config(
    src_cfg_path: Path,
    dst_cfg_path: Path,
    *,
    model_id: str,
    output_dir: Path,
    calibrate_sets: int | None = None,
) -> Path:
    data = yaml.safe_load(src_cfg_path.read_text(encoding="utf-8"))
    data["model"] = model_id
    data["output_directory"] = str(output_dir)
    if data.get("source_file"):
        name = Path(str(data["source_file"])).name
        data["source_file"] = f"{REMOTE_REPO_ROOT}/corpora_40k/{name}"
    if data.get("source_dir"):
        name = Path(str(data["source_dir"])).name
        data["source_dir"] = f"{REMOTE_REPO_ROOT}/corpora_40k/{name}"
    if calibrate_sets is not None:
        data["number_of_batches"] = 1
        data["sets_per_batch"] = int(calibrate_sets)
    dst_cfg_path.parent.mkdir(parents=True, exist_ok=True)
    dst_cfg_path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return dst_cfg_path


@app.function(
    image=modal_image,
    volumes={REMOTE_CACHE_ROOT: model_cache_vol},
    timeout=1800,
    cpu=4,
    memory=8192,
)
def prepare_model_cache(force: bool = False, model_override: str | None = None) -> dict[str, Any]:
    """Pre-download verified Qwen3 weights into persistent Volume on cheap CPU."""
    from huggingface_hub import HfApi, hf_hub_download, snapshot_download

    candidates = (
        [model_override] + [m for m in MODEL_CANDIDATES if m != model_override]
        if model_override
        else list(MODEL_CANDIDATES)
    )
    active_file = Path(REMOTE_CACHE_ROOT) / "active_model.txt"
    if not force and active_file.exists():
        cached_model = active_file.read_text(encoding="utf-8").strip()
        if (model_override and cached_model == model_override) or (
            not model_override and cached_model in MODEL_CANDIDATES
        ):
            try:
                snapshot_download(repo_id=cached_model, local_files_only=True)
                print(
                    f"[Cache] Reusing cached model {cached_model} in {REMOTE_CACHE_ROOT}.",
                    flush=True,
                )
                return {"model_id": cached_model, "cached": True}
            except Exception:
                pass

    api = HfApi()
    errors: list[str] = []
    for candidate in candidates:
        ok, reason = check_hf_model_compatible(
            candidate,
            api=api,
            hf_hub_download_fn=hf_hub_download,
        )
        print(f"[Cache] Probe {candidate}: ok={ok} ({reason})", flush=True)
        if not ok:
            errors.append(f"{candidate}: {reason}")
            continue
        try:
            print(f"[Cache] Downloading {candidate} into {REMOTE_CACHE_ROOT}...", flush=True)
            t0 = time.monotonic()
            local_path = snapshot_download(repo_id=candidate)
            elapsed = time.monotonic() - t0
            active_file.write_text(candidate, encoding="utf-8")
            model_cache_vol.commit()
            print(
                f"[Cache] Downloaded {candidate} to {local_path} in {elapsed:.1f}s and committed Volume.",
                flush=True,
            )
            return {"model_id": candidate, "cached": False, "download_seconds": round(elapsed, 2)}
        except Exception as exc:
            errors.append(f"{candidate}: download failed: {exc}")

    raise RuntimeError(f"All model candidates failed pre-download: {errors}")


@app.function(
    image=modal_image,
    gpu="L4",
    volumes={
        REMOTE_CACHE_ROOT: model_cache_vol,
        REMOTE_OUTPUTS_ROOT: outputs_vol,
    },
    timeout=CONTAINER_TIMEOUT_S,
    retries=modal.Retries(max_retries=2, initial_delay=5.0, backoff_coefficient=2.0),
)
def run_shard_worker(
    shard_name: str,
    calibrate_sets: int | None = None,
    stall_timeout_seconds: int = STALL_TIMEOUT_S,
    model_override: str | None = None,
) -> dict[str, Any]:
    """Run one shard (or calibration slice) on a Modal L4 GPU with auto-resume & watchdog."""
    os.chdir(REMOTE_REPO_ROOT)
    outputs_vol.reload()
    model_cache_vol.reload()

    container_t0 = time.monotonic()
    is_cal = calibrate_sets is not None
    shard_root = (
        Path(REMOTE_OUTPUTS_ROOT) / "_calibration" / f"{shard_name}_cal"
        if is_cal
        else Path(REMOTE_OUTPUTS_ROOT) / shard_name
    )
    data_dir = shard_root / "data"
    output_dir = shard_root / "dataset"
    if is_cal and shard_root.exists():
        shutil.rmtree(shard_root, ignore_errors=True)
    data_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    db_path = data_dir / "distillkit.db"
    job_id = f"modal_cal_{shard_name}" if is_cal else f"modal_{shard_name}"

    existing_job = None if is_cal else _inspect_job_in_db(db_path, job_id)
    if (
        not is_cal
        and existing_job is not None
        and existing_job.get("status") == "COMPLETED"
        and int(existing_job.get("completed_questions") or 0) >= int(existing_job.get("total_questions") or 1)
        and any(output_dir.rglob("final_dataset"))
    ):
        print(
            f"[{shard_name}] Job {job_id} already COMPLETED "
            f"({existing_job['completed_questions']}/{existing_job['total_questions']}).",
            flush=True,
        )
        return {
            "shard": shard_name,
            "job_id": job_id,
            "status": "COMPLETED",
            "completed_questions": int(existing_job["completed_questions"]),
            "failed_questions": int(existing_job["failed_questions"]),
            "total_questions": int(existing_job["total_questions"]),
            "startup_seconds": 0.0,
            "gen_elapsed_seconds": 0.0,
            "total_elapsed_seconds": round(time.monotonic() - container_t0, 2),
            "model_id": str(existing_job.get("model") or MODEL_CANDIDATES[0]),
            "resumed": True,
        }

    # Pick model: match existing job's model on resume, else override or cached active_model.txt
    active_file = Path(REMOTE_CACHE_ROOT) / "active_model.txt"
    preferred_model = (
        str(existing_job.get("model"))
        if existing_job and existing_job.get("model")
        else (
            model_override
            or (active_file.read_text(encoding="utf-8").strip() if active_file.exists() else MODEL_CANDIDATES[0])
        )
    )
    ordered_candidates = [preferred_model] + [m for m in MODEL_CANDIDATES if m != preferred_model]

    vllm_log = Path(f"/tmp/vllm_{shard_name}.log")
    vllm_proc: subprocess.Popen[str] | None = None
    active_model = preferred_model
    committer = _VolumeCommitter(outputs_vol, db_path, interval=VOLUME_COMMIT_INTERVAL_S)
    committer.start()

    try:
        # 1. Start vLLM with fallback across MODEL_CANDIDATES
        vllm_boot_t0 = time.monotonic()
        last_vllm_err: Exception | None = None
        for idx, candidate in enumerate(ordered_candidates):
            if idx > 0:
                print(f"[{shard_name}] Falling back to {candidate}...", flush=True)
                if existing_job is not None:
                    raise RuntimeError(
                        f"Cannot change model to {candidate} while resuming existing job {job_id}."
                    )
            try:
                vllm_proc = _start_vllm_server(candidate, log_path=vllm_log)
                active_model = candidate
                break
            except Exception as exc:
                last_vllm_err = exc
                print(f"[WARN] vLLM failed for {candidate}: {exc}", flush=True)
        if vllm_proc is None:
            raise RuntimeError(f"Unable to start vLLM for any candidate: {last_vllm_err}")
        startup_seconds = time.monotonic() - vllm_boot_t0

        # 2. Prepare runtime config & launch distillkit generate or resume
        src_cfg = Path(REMOTE_REPO_ROOT) / "examples" / "modal_40k" / f"{shard_name}.yaml"
        runtime_cfg = _prepare_runtime_config(
            src_cfg,
            Path(f"/tmp/runtime_{shard_name}.yaml"),
            model_id=active_model,
            output_dir=output_dir,
            calibrate_sets=calibrate_sets,
        )

        if existing_job is not None:
            print(
                f"[{shard_name}] Resuming existing job {job_id} "
                f"(status={existing_job['status']}, completed={existing_job['completed_questions']}).",
                flush=True,
            )
            dk_cmd = [
                sys.executable,
                "-m",
                "distillkit.cli.main",
                "resume",
                job_id,
                "--data-dir",
                str(data_dir),
                "--output-dir",
                str(output_dir),
            ]
        else:
            print(f"[{shard_name}] Starting new job {job_id} with {active_model}...", flush=True)
            dk_cmd = [
                sys.executable,
                "-m",
                "distillkit.cli.main",
                "generate",
                "--config",
                str(runtime_cfg),
                "--job-id",
                job_id,
                "--data-dir",
                str(data_dir),
                "--output-dir",
                str(output_dir),
                "--yes",
            ]

        gen_t0 = time.monotonic()
        dk_proc = subprocess.Popen(dk_cmd)
        last_progress_count = -1
        last_progress_time = time.monotonic()
        hard_deadline = container_t0 + max(300, CONTAINER_TIMEOUT_S - 180)

        while dk_proc.poll() is None:
            now = time.monotonic()
            if now >= hard_deadline:
                _stop_process(dk_proc)
                raise TimeoutError(
                    f"[{shard_name}] Approaching Modal container timeout; stopping cleanly to commit Volume."
                )

            # Restart vLLM automatically if it exited unexpectedly
            if vllm_proc.poll() is not None:
                print(
                    f"[{shard_name}] vLLM exited (code={vllm_proc.returncode}); restarting...",
                    flush=True,
                )
                vllm_proc = _start_vllm_server(active_model, log_path=vllm_log)

            # Watchdog on DB progress
            job_snap = _inspect_job_in_db(db_path, job_id)
            cur_count = (
                int(job_snap.get("completed_questions") or 0) + int(job_snap.get("failed_questions") or 0)
                if job_snap
                else 0
            )
            if cur_count != last_progress_count:
                last_progress_count = cur_count
                last_progress_time = now
            elif (now - last_progress_time) > stall_timeout_seconds:
                _stop_process(dk_proc)
                raise TimeoutError(
                    f"[{shard_name}] Watchdog abort: zero progress for {stall_timeout_seconds}s."
                )
            time.sleep(5.0)

        gen_elapsed = time.monotonic() - gen_t0
        if dk_proc.returncode != 0:
            raise RuntimeError(f"[{shard_name}] DistillKit exited with code {dk_proc.returncode}.")

        # Retry any transient failed records & ensure final export exists
        final_snap = _inspect_job_in_db(db_path, job_id)
        if final_snap and int(final_snap.get("failed_questions") or 0) > 0:
            print(f"[{shard_name}] Retrying {final_snap['failed_questions']} failed records...", flush=True)
            retry_py = (
                "import asyncio; from pathlib import Path; "
                "from distillkit.core.config import AppSettings; "
                "from distillkit.core.engine import BatchExecutionEngine; "
                f"s = AppSettings(data_dir=Path({str(data_dir)!r}), output_directory=Path({str(output_dir)!r})); "
                f"e = BatchExecutionEngine(s); "
                f"print(asyncio.run(e.retry_failed_records({job_id!r}))); "
                f"e.export_job({job_id!r})"
            )
            subprocess.run([sys.executable, "-c", retry_py], check=False)
            final_snap = _inspect_job_in_db(db_path, job_id)

        total_elapsed = time.monotonic() - container_t0
        return {
            "shard": shard_name,
            "job_id": job_id,
            "status": str(final_snap.get("status") if final_snap else "UNKNOWN"),
            "completed_questions": int(final_snap.get("completed_questions") or 0) if final_snap else 0,
            "failed_questions": int(final_snap.get("failed_questions") or 0) if final_snap else 0,
            "total_questions": int(final_snap.get("total_questions") or 0) if final_snap else 0,
            "startup_seconds": round(startup_seconds, 2),
            "gen_elapsed_seconds": round(gen_elapsed, 2),
            "total_elapsed_seconds": round(total_elapsed, 2),
            "model_id": active_model,
            "resumed": existing_job is not None,
        }
    finally:
        _stop_process(vllm_proc)
        committer.stop()


def download_volume_outputs(
    dest_dir: Path,
    *,
    volume: modal.Volume | None = None,
    include_calibration: bool = False,
) -> dict[str, int]:
    """Download all shard artifacts from distillkit-40k-outputs into `dest_dir`."""
    vol = volume or outputs_vol
    dest_dir.mkdir(parents=True, exist_ok=True)
    entries = vol.listdir("/", recursive=True)
    downloaded_files = 0
    downloaded_bytes = 0

    for entry in entries:
        # Skip directories (Modal IntEnum FileEntryType.DIRECTORY == 2 or string in tests)
        entry_type = getattr(entry, "type", None)
        is_dir = (
            entry_type == modal.volume.FileEntryType.DIRECTORY
            or str(entry_type).endswith("DIRECTORY")
        )
        if entry_type is not None and is_dir:
            continue
        rel = str(getattr(entry, "path", "")).lstrip("/")
        if not rel:
            continue
        if not include_calibration and (rel.startswith("_calibration/") or rel == "_calibration"):
            continue

        local_path = (dest_dir / rel).resolve()
        if not str(local_path).startswith(str(dest_dir.resolve())):
            continue
        local_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = local_path.with_suffix(local_path.suffix + ".part")
        with tmp_path.open("wb") as fh:
            written = vol.read_file_into_fileobj(f"/{rel}", fh)
        os.replace(tmp_path, local_path)
        downloaded_files += 1
        downloaded_bytes += int(written or 0)

    summary = {"files": downloaded_files, "bytes": downloaded_bytes, "dest_dir": str(dest_dir)}
    print(f"[Download] Pulled {downloaded_files} files ({downloaded_bytes:,} bytes) -> {dest_dir}")
    return summary


def run_calibration(
    shards: list[str] | None = None,
    model_override: str | None = None,
) -> dict[str, Any]:
    """Run 50-set (200-pair) calibration on 1 L4 and enforce <= $12.50 budget guard."""
    target_shard = (shards or ["nvd_1"])[0]
    with modal.enable_output(), app.run():
        cache_info = prepare_model_cache.remote(model_override=model_override)
        print(f"[Calibrate] Model cache ready: {cache_info}", flush=True)
        res = run_shard_worker.remote(
            target_shard,
            calibrate_sets=CALIBRATION_SETS,
            model_override=model_override,
        )

    proj = compute_calibration_projection(
        generated_pairs=int(res["completed_questions"]),
        gen_elapsed_seconds=float(res["gen_elapsed_seconds"]),
        total_elapsed_seconds=float(res["total_elapsed_seconds"]),
        startup_seconds=float(res["startup_seconds"]),
    )
    report = {"calibration_result": res, "projection": proj}
    print("\n=== LIVE MODAL L4 CALIBRATION REPORT ===")
    print(json.dumps(report, indent=2))
    enforce_budget_guard(proj["projected_40k_cost_usd"], MAX_PROJECTED_40K_COST_USD)
    print(
        f"[Calibrate] PASS: Projected 40k cost ${proj['projected_40k_cost_usd']:.2f} "
        f"<= ${MAX_PROJECTED_40K_COST_USD:.2f} ceiling "
        f"({proj['gen_pairs_per_sec']:.3f} pairs/s, measured ${proj['measured_cal_cost_usd']:.4f} for {int(proj['generated_pairs'])} pairs)."
    )
    return report


def run_full_generation(
    *,
    shards: list[str] | None = None,
    max_workers: int = 6,
    output_dir: Path = REPO_ROOT / "generated_datasets_40k_modal",
    auto_merge: bool = False,
    model_override: str | None = None,
) -> dict[str, Any]:
    """Run all 6 disjoint shards concurrently on L4 GPUs with resume & auto-download."""
    selected_shards = shards or list(SHARD_CONFIG_NAMES)
    t0 = time.monotonic()
    shard_results: list[dict[str, Any]] = []

    with modal.enable_output(), app.run():
        cache_info = prepare_model_cache.remote(model_override=model_override)
        print(f"[FullRun] Model cache ready: {cache_info}", flush=True)

        with concurrent.futures.ThreadPoolExecutor(
            max_workers=min(max_workers, len(selected_shards))
        ) as pool:
            future_map = {
                pool.submit(run_shard_worker.remote, shard, model_override=model_override): shard
                for shard in selected_shards
            }
            for fut in concurrent.futures.as_completed(future_map):
                shard_name = future_map[fut]
                res = fut.result()
                shard_results.append(res)
                print(
                    f"[FullRun] Shard {shard_name} finished: {res['status']} "
                    f"({res['completed_questions']}/{res['total_questions']} completed, "
                    f"elapsed={res['total_elapsed_seconds']}s)",
                    flush=True,
                )

    dl_summary = download_volume_outputs(output_dir)
    wall_s = round(time.monotonic() - t0, 2)
    gpu_hours = sum(float(r["total_elapsed_seconds"]) for r in shard_results) / 3600.0
    summary: dict[str, Any] = {
        "wall_seconds": wall_s,
        "total_gpu_hours": round(gpu_hours, 3),
        "estimated_cost_usd": round(gpu_hours * L4_HOURLY_RATE_USD, 2),
        "shards": sorted(shard_results, key=lambda r: r["shard"]),
        "download": dl_summary,
    }

    if auto_merge:
        from scripts.merge_60k import build_merged_60k

        merge_stats = build_merged_60k(modal_dir=output_dir)
        summary["merged_60k"] = {
            "total_records": merge_stats["total_records"],
            "golden_kev_records": merge_stats["golden_kev_records"],
            "modal_40k_records": merge_stats["modal_40k_records"],
            "validation_passed": merge_stats["validation"]["passed"],
        }

    print(json.dumps(summary, indent=2))
    return summary


def launch_detached(
    *,
    shards: list[str] | None = None,
    model_override: str | None = None,
) -> dict[str, Any]:
    """Verify cached model and spawn all 6 L4 shard workers detached in Modal cloud."""
    selected_shards = shards or list(SHARD_CONFIG_NAMES)
    effective_model = model_override or DEFAULT_DETACHED_MODEL
    spawned_calls: dict[str, str] = {}

    with modal.enable_output(), app.run(detach=True):
        cache_info = prepare_model_cache.remote(model_override=effective_model)
        if not cache_info or not cache_info.get("model_id"):
            raise RuntimeError(f"Model cache verification failed: {cache_info}")
        print(f"[Detached] Model cache verified: {cache_info}", flush=True)
        dashboard_url = str(app.get_dashboard_url())
        for shard in selected_shards:
            call = run_shard_worker.spawn(shard, model_override=effective_model)
            spawned_calls[shard] = str(call.object_id)

    summary: dict[str, Any] = {
        "mode": "detached",
        "model_id": effective_model,
        "cached": bool(cache_info.get("cached", False)),
        "dashboard_url": dashboard_url,
        "spawned_calls": spawned_calls,
    }
    print("\n=== MODAL DETACHED LAUNCHED ===", flush=True)
    print(f"Dashboard URL : {dashboard_url}", flush=True)
    print(f"Model         : {effective_model}", flush=True)
    for shard, call_id in spawned_calls.items():
        print(f"  - {shard:10s}: {call_id}", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Modal L4 runner for DistillKit 40k multi-domain cyber Q&A generation."
    )
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--prepare-only",
        action="store_true",
        help="Build Modal image and pre-download HF model into distillkit-model-cache on CPU.",
    )
    mode_group.add_argument(
        "--calibrate",
        action="store_true",
        help="Run 50-set (200-pair) calibration on 1 L4 and verify projected 40k cost <= $12.50.",
    )
    mode_group.add_argument(
        "--download-only",
        action="store_true",
        help="Download existing shard outputs from distillkit-40k-outputs to local disk.",
    )
    mode_group.add_argument(
        "--launch-detached",
        action="store_true",
        help="Verify cached model, spawn all 6 L4 shards detached on Modal, print IDs & exit 0.",
    )
    parser.add_argument(
        "--shards",
        type=str,
        default="",
        help="Optional comma-separated shard names (default: all 6).",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=6,
        help="Max concurrent Modal L4 workers (default: 6).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "generated_datasets_40k_modal",
    )
    parser.add_argument(
        "--auto-merge",
        action="store_true",
        help="Run scripts/merge_60k.py automatically after downloading all 40k shards.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="",
        help="Optional Hugging Face model override (e.g. Qwen/Qwen3-8B-AWQ).",
    )
    args = parser.parse_args(argv)

    shards = [s.strip() for s in args.shards.split(",") if s.strip()] or None
    if shards:
        unknown = [s for s in shards if s not in SHARD_CONFIG_NAMES]
        if unknown:
            raise ValueError(f"Unknown shard(s): {unknown}. Valid: {SHARD_CONFIG_NAMES}")
    model_override = args.model.strip() or None

    if args.prepare_only:
        with modal.enable_output(), app.run():
            info = prepare_model_cache.remote(model_override=model_override)
        print(json.dumps({"prepare_only": info}, indent=2))
        return 0

    if args.download_only:
        dl = download_volume_outputs(args.output_dir)
        if args.auto_merge:
            from scripts.merge_60k import build_merged_60k

            merge_stats = build_merged_60k(modal_dir=args.output_dir)
            dl["merged_60k_total"] = merge_stats["total_records"]
        print(json.dumps(dl, indent=2))
        return 0

    if args.calibrate:
        run_calibration(shards=shards, model_override=model_override)
        return 0

    if args.launch_detached:
        launch_detached(shards=shards, model_override=model_override)
        return 0

    run_full_generation(
        shards=shards,
        max_workers=args.max_workers,
        output_dir=args.output_dir,
        auto_merge=args.auto_merge,
        model_override=model_override,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
