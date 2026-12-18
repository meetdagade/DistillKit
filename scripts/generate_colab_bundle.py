"""Generate fail-safe 1-hour Google Colab notebook and clean DistillKit.zip under colab_export/."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "colab_export"
KEV_CSV_SOURCE = ROOT / "Meet" / "samples" / "source" / "known_exploited_vulnerabilities.csv"

INCLUDE_DIRS = ("distillkit", "scripts", "examples")
INCLUDE_FILES = ("pyproject.toml", "README.md")

EXCLUDE_PREFIXES = (
    ".env",
    ".distillkit",
    "generated_datasets",
    "kaggle_outputs",
    "merged_20k",
    "lightning_export",
    "colab_export",
    "kaggle_export",
    ".git",
    ".venv",
    "__pycache__",
    ".pytest_cache",
    "distillkit.egg-info",
)


def _should_exclude(rel: Path) -> bool:
    for part in rel.parts:
        if any(part == p or part.startswith(p) for p in EXCLUDE_PREFIXES):
            return True
    if rel.name.endswith((".pyc", ".pyo", ".db", ".sqlite", ".sqlite3")):
        return True
    if rel.name == "DistillKit.zip":
        return True
    return False


def build_clean_colab_zip(
    *,
    repo_root: Path = ROOT,
    out_zip: Path = OUT_DIR / "DistillKit.zip",
    csv_source: Path = KEV_CSV_SOURCE,
) -> int:
    """Bundle clean repo code + KEV CSV into colab_export/DistillKit.zip and verify exclusions."""
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    if not csv_source.exists():
        raise FileNotFoundError(f"Required KEV CSV not found at {csv_source}")

    files_added = 0
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for dir_name in INCLUDE_DIRS:
            base_dir = repo_root / dir_name
            if not base_dir.is_dir():
                continue
            for p in sorted(base_dir.rglob("*")):
                if not p.is_file():
                    continue
                rel = p.relative_to(repo_root)
                if _should_exclude(rel):
                    continue
                zf.write(p, arcname=rel.as_posix())
                files_added += 1

        for fname in INCLUDE_FILES:
            fpath = repo_root / fname
            if fpath.is_file():
                zf.write(fpath, arcname=fname)
                files_added += 1

        zf.write(csv_source, arcname="known_exploited_vulnerabilities.csv")
        files_added += 1

    # Strict verification: .env.keys and excluded artifacts must NEVER be present
    with zipfile.ZipFile(out_zip, "r") as zf:
        names = zf.namelist()
        forbidden = [
            n
            for n in names
            if any(
                part.startswith(".env")
                or part.startswith(".distillkit")
                or part.startswith("generated_datasets")
                or part in ("kaggle_outputs", "merged_20k", "lightning_export")
                for part in Path(n).parts
            )
        ]
        if forbidden:
            raise AssertionError(f"Forbidden file(s) found inside {out_zip}: {forbidden[:5]}")
        assert ".env.keys" not in names, ".env.keys must NEVER be inside DistillKit.zip"
        assert "pyproject.toml" in names, "pyproject.toml missing from DistillKit.zip"
        assert "known_exploited_vulnerabilities.csv" in names, "KEV CSV missing from DistillKit.zip"

    return files_added


CELL1_SOURCE = '''import csv
import shutil
import subprocess
import zipfile
from pathlib import Path

WORK_ROOT = Path("/content/work")
REPO_DIR = Path("/content/DistillKit")
ZIP_PATH = Path("/content/DistillKit.zip")
CSV_LOCAL = WORK_ROOT / "known_exploited_vulnerabilities.csv"
RUNTIME_CFG_DIR = WORK_ROOT / "configs"
LOGS_DIR = WORK_ROOT / "logs"

for d in (WORK_ROOT, RUNTIME_CFG_DIR, LOGS_DIR):
    d.mkdir(parents=True, exist_ok=True)

print("=== GPU Verification ===")
gpu_res = subprocess.run(
    ["nvidia-smi", "--query-gpu=index,name,memory.total,memory.free", "--format=csv,noheader"],
    capture_output=True, text=True,
)
if gpu_res.returncode != 0 or not gpu_res.stdout.strip():
    raise RuntimeError(
        "No GPU detected! In Google Colab, go to Runtime -> Change runtime type -> T4 GPU, then rerun.\\n"
        f"{gpu_res.stderr}"
    )
for ln in gpu_res.stdout.strip().splitlines():
    print(" ", ln)

if not ZIP_PATH.exists():
    print("\\n/content/DistillKit.zip not found — please upload DistillKit.zip when prompted...")
    from google.colab import files
    uploaded = files.upload()
    if not uploaded:
        raise FileNotFoundError("No file uploaded. Upload DistillKit.zip to continue.")
    if not ZIP_PATH.exists():
        first_name = next(iter(uploaded.keys()))
        cand = Path(first_name)
        if cand.exists():
            shutil.move(str(cand), str(ZIP_PATH))
        else:
            ZIP_PATH.write_bytes(uploaded[first_name])

print(f"Unzipping {ZIP_PATH} ({ZIP_PATH.stat().st_size:,} bytes) -> {REPO_DIR}")
if REPO_DIR.exists():
    shutil.rmtree(REPO_DIR)
REPO_DIR.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile(ZIP_PATH, "r") as zf:
    zf.extractall(REPO_DIR)

print("Installing DistillKit editable package...")
subprocess.run(["pip", "install", "-q", "--no-input", "-e", str(REPO_DIR)], check=True)

bundled_csv = REPO_DIR / "known_exploited_vulnerabilities.csv"
if bundled_csv.exists() and bundled_csv.stat().st_size > 1000:
    shutil.copy2(bundled_csv, CSV_LOCAL)
    print(f"Copied KEV CSV from bundle -> {CSV_LOCAL} ({CSV_LOCAL.stat().st_size:,} bytes)")
else:
    print("KEV CSV not in bundle; downloading directly from CISA...")
    subprocess.run(
        [
            "curl", "-fsSL",
            "https://www.cisa.gov/sites/default/files/feeds/known_exploited_vulnerabilities.csv",
            "-o", str(CSV_LOCAL),
        ],
        check=True,
    )

with CSV_LOCAL.open("r", encoding="utf-8", errors="ignore") as f:
    row_count = max(0, sum(1 for _ in csv.reader(f)) - 1)
print(f"KEV CSV record count: {row_count:,}")'''

CELL2_SOURCE = '''import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request


def install_vllm() -> bool:
    for attempt in (1, 2):
        print(f"Installing vllm (attempt {attempt}/2)...")
        res = subprocess.run(
            [sys.executable, "-m", "pip", "install", "-q", "--no-input", "vllm"],
            capture_output=True, text=True,
        )
        if res.returncode == 0:
            print("vLLM installed successfully.")
            return True
        print(f"[WARN] vLLM install attempt {attempt} failed: {res.stderr[-400:]}")
        time.sleep(5)
    return False


VLLM_AVAILABLE = install_vllm()


def wait_for_http(url: str, timeout_s: int = 300, proc=None) -> bool:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if proc is not None and proc.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(url, timeout=5) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(3)
    return False


def ensure_ollama_installed() -> bool:
    if shutil.which("ollama"):
        return True
    print("Installing Ollama fallback...")
    res = subprocess.run(
        "curl -fsSL https://ollama.com/install.sh | sh",
        shell=True, capture_output=True, text=True,
    )
    return res.returncode == 0 and shutil.which("ollama") is not None


def stop_process(proc) -> None:
    if proc is None:
        return
    if proc.poll() is None:
        try:
            proc.terminate()
            proc.wait(timeout=15)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass


def start_server(gpu: int = 0, port: int = 8000, preferred_tier: int = 0):
    """
    Start an isolated inference server on `gpu` / `port`.
    tier 0: vLLM Qwen/Qwen3-8B-AWQ
    tier 1: vLLM Qwen/Qwen3-4B
    tier 2: Ollama qwen3:8b
    """
    log_path = LOGS_DIR / f"server_gpu{gpu}_port{port}.log"
    base_env = os.environ.copy()
    base_env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    base_env["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"

    tiers = []
    if VLLM_AVAILABLE:
        tiers.append((0, "openai_compatible", "Qwen/Qwen3-8B-AWQ"))
        tiers.append((1, "openai_compatible", "Qwen/Qwen3-4B"))
    tiers.append((2, "ollama", "qwen3:8b"))

    for tier, provider, model in tiers:
        if tier < preferred_tier:
            continue
        log_fh = open(log_path, "a", encoding="utf-8")
        log_fh.write(f"\\n=== Starting tier {tier}: {provider} / {model} on GPU {gpu}:{port} ===\\n")
        log_fh.flush()
        print(f"[GPU {gpu}:{port}] Starting tier {tier}: {provider} / {model}")
        if provider == "openai_compatible":
            cmd = [
                sys.executable, "-m", "vllm.entrypoints.openai.api_server",
                "--model", model,
                "--host", "127.0.0.1",
                "--port", str(port),
                "--dtype", "float16",
                "--max-model-len", "4096",
                "--gpu-memory-utilization", "0.85",
                "--enforce-eager",
                "--default-chat-template-kwargs", json.dumps({"enable_thinking": False}),
            ]
            proc = subprocess.Popen(cmd, env=base_env, stdout=log_fh, stderr=subprocess.STDOUT)
            if wait_for_http(f"http://127.0.0.1:{port}/v1/models", timeout_s=300, proc=proc):
                print(f"[GPU {gpu}:{port}] READY: vLLM {model}")
                return proc, provider, model, tier
            print(f"[WARN] [GPU {gpu}:{port}] vLLM {model} failed/OOMed; falling back...")
            stop_process(proc)
        else:
            if not ensure_ollama_installed():
                raise RuntimeError(f"[GPU {gpu}:{port}] Ollama fallback could not be installed.")
            ollama_env = base_env.copy()
            ollama_env["OLLAMA_HOST"] = f"127.0.0.1:{port}"
            proc = subprocess.Popen(["ollama", "serve"], env=ollama_env, stdout=log_fh, stderr=subprocess.STDOUT)
            if wait_for_http(f"http://127.0.0.1:{port}/api/tags", timeout_s=60, proc=proc):
                pull_res = subprocess.run(
                    ["ollama", "pull", model],
                    env=ollama_env, stdout=log_fh, stderr=subprocess.STDOUT,
                )
                if pull_res.returncode == 0:
                    print(f"[GPU {gpu}:{port}] READY: Ollama {model}")
                    return proc, provider, model, tier
            stop_process(proc)
    raise RuntimeError(f"[GPU {gpu}:{port}] All inference server tiers failed.")'''

CELL3_SOURCE = '''import sqlite3
import yaml

SHARD_NAME = "colab_gap_761"
OUTPUT_ZIP = Path("/content/colab_output.zip")
DB_DIR = WORK_ROOT / f"db_{SHARD_NAME}"
OUT_DIR = WORK_ROOT / f"out_{SHARD_NAME}"
DB_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)
DB_PATH = DB_DIR / "distillkit.db"
JOB_LOG = LOGS_DIR / f"distillkit_{SHARD_NAME}.log"

CUSTOM_INSTRUCTIONS = (
    "Ground every question and answer strictly in SOURCE CONTEXT (cveID, vendorProject, "
    "product, cwes, dueDate, knownRansomwareCampaignUse, forensicTriage, requiredAction). "
    "Use CWE identifiers exactly as written and NEVER invent or guess CWE titles/definitions, "
    "CVEs, patch versions, or CVSS scores not present in SOURCE CONTEXT. If details such as "
    "specific patch versions, CWE titles, or exploit signatures are absent from SOURCE CONTEXT, "
    "explicitly state that they are not provided in the KEV record and defer to vendor instructions."
)


def write_runtime_config(port: int, provider: str, model: str) -> Path:
    cfg = {
        "domain": "CISA Known Exploited Vulnerabilities & Incident Triage",
        "number_of_batches": 1,
        "sets_per_batch": 75,
        "questions_per_set": 4,
        "source_records_per_set": 2,
        "source_offset": 761,
        "jsonl_shard_size": 5000,
        "output_formats": ["jsonl"],
        "source_file": str(CSV_LOCAL),
        "provider": provider,
        "model": model,
        "provider_config": (
            {
                "name": "ollama",
                "base_url": f"http://127.0.0.1:{port}",
                "context_length": 4096,
                "max_tokens": 1024,
                "temperature": 0.5,
                "timeout_seconds": 180.0,
                "max_retries": 5,
            }
            if provider == "ollama"
            else {
                "name": "openai_compatible",
                "base_url": f"http://127.0.0.1:{port}/v1",
                "context_length": 4096,
                "max_tokens": 1024,
                "temperature": 0.5,
                "timeout_seconds": 180.0,
                "max_retries": 5,
            }
        ),
        "expected_answer_length": "concise (3-5 clear, technically accurate sentences)",
        "question_types": ["technical", "scenario_based", "analytical", "problem_solving"],
        "difficulty_distribution": {"beginner": 20, "intermediate": 40, "advanced": 30, "expert": 10},
        "execution": {
            "max_concurrent_requests": 2,
            "request_timeout_seconds": 180.0,
            "max_retries": 5,
            "enable_similarity_dedup": False,
            "max_question_regeneration_attempts": 5,
        },
        "custom_instructions": CUSTOM_INSTRUCTIONS,
    }
    out_cfg = RUNTIME_CFG_DIR / f"{SHARD_NAME}.yaml"
    out_cfg.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return out_cfg


def get_latest_job_id(db_path: Path):
    if not db_path.exists():
        return None
    try:
        conn = sqlite3.connect(str(db_path))
        row = conn.execute("SELECT job_id FROM jobs ORDER BY created_at DESC LIMIT 1").fetchone()
        conn.close()
        return row[0] if row else None
    except Exception:
        return None


def print_error_logs(db_path: Path, limit: int = 15) -> None:
    if not db_path.exists():
        return
    try:
        conn = sqlite3.connect(str(db_path))
        rows = conn.execute(
            "SELECT timestamp, message FROM execution_logs WHERE level = 'ERROR' ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
        conn.close()
        if rows:
            print(f"[{SHARD_NAME}] Recent ERROR rows ({len(rows)}):")
            for ts, msg in reversed(rows):
                print(f"  - [{ts}] {msg[:240]}")
    except Exception as exc:
        print(f"[{SHARD_NAME}] Could not read execution_logs: {exc}")


def print_summary() -> None:
    print("\\n=== Summary Counts ===")
    stats_files = sorted(OUT_DIR.rglob("statistics.json"))
    if stats_files:
        try:
            st = json.loads(stats_files[-1].read_text(encoding="utf-8"))
            print(f"  [{SHARD_NAME}] statistics.json: {json.dumps(st)[:500]}")
        except Exception as exc:
            print(f"  [{SHARD_NAME}] Could not read statistics.json: {exc}")
    else:
        jsonl_count = 0
        for jp in OUT_DIR.rglob("part_*.jsonl"):
            if "instruction_format" not in jp.name:
                with jp.open("r", encoding="utf-8") as fh:
                    jsonl_count += sum(1 for ln in fh if ln.strip())
        print(f"  [{SHARD_NAME}] JSONL lines found: {jsonl_count:,}")


def package_and_download_output() -> None:
    print(f"\\n=== Packaging outputs into {OUTPUT_ZIP} ===")
    files_added = 0
    with zipfile.ZipFile(OUTPUT_ZIP, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(OUT_DIR.rglob("*")):
            if p.is_file() and ("final_dataset" in p.parts or p.name == "statistics.json"):
                zf.write(p, arcname=str(p.relative_to(WORK_ROOT)))
                files_added += 1
        if DB_PATH.exists():
            zf.write(DB_PATH, arcname=f"db_{SHARD_NAME}/distillkit.db")
            files_added += 1
        for lp in sorted(LOGS_DIR.glob("*.log")):
            zf.write(lp, arcname=f"logs/{lp.name}")
            files_added += 1
    size_mb = OUTPUT_ZIP.stat().st_size / (1024 * 1024) if OUTPUT_ZIP.exists() else 0.0
    print(f"Saved {OUTPUT_ZIP} ({files_added} files, {size_mb:.2f} MB)")
    try:
        from google.colab import files
        files.download(str(OUTPUT_ZIP))
    except Exception as exc:
        print(f"[INFO] Browser auto-download skipped/failed ({exc}); download {OUTPUT_ZIP} manually from Colab Files pane.")


proc = None
try:
    proc, provider, model, tier = start_server(gpu=0, port=8000, preferred_tier=0)
    cfg_path = write_runtime_config(8000, provider, model)
    max_retries = 8
    for attempt in range(1, max_retries + 1):
        if proc.poll() is not None:
            print(f"[{SHARD_NAME}] Server exited (code={proc.returncode}); restarting...")
            stop_process(proc)
            tier = min(tier + 1, 2) if attempt >= 3 else tier
            proc, provider, model, tier = start_server(gpu=0, port=8000, preferred_tier=tier)
            cfg_path = write_runtime_config(8000, provider, model)

        job_id = get_latest_job_id(DB_PATH)
        if job_id is None:
            cmd = [
                "distillkit", "generate",
                "--config", str(cfg_path),
                "--data-dir", str(DB_DIR),
                "--output-dir", str(OUT_DIR),
                "--yes",
            ]
            mode = "generate"
        else:
            cmd = [
                "distillkit", "resume",
                job_id,
                "--data-dir", str(DB_DIR),
                "--output-dir", str(OUT_DIR),
            ]
            mode = f"resume {job_id}"

        print(f"[{SHARD_NAME}] Attempt {attempt}/{max_retries}: distillkit {mode} ({provider}/{model})")
        with open(JOB_LOG, "a", encoding="utf-8") as lf:
            lf.write(f"\\n=== Attempt {attempt}: {' '.join(cmd)} ===\\n")
            lf.flush()
            run_res = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT)

        print_error_logs(DB_PATH)
        if run_res.returncode == 0:
            print(f"[{SHARD_NAME}] Finished cleanly on attempt {attempt}.")
            break
        print(f"[WARN] [{SHARD_NAME}] exited with code {run_res.returncode}; retrying after 10s...")
        time.sleep(10)

    job_id = get_latest_job_id(DB_PATH)
    if job_id:
        val_res = subprocess.run(
            ["distillkit", "validate", job_id, "--data-dir", str(DB_DIR)],
            capture_output=True, text=True,
        )
        print(f"[{SHARD_NAME}] Validate (rc={val_res.returncode}):\\n{val_res.stdout[:1200]}")
finally:
    stop_process(proc)
    print_summary()
    package_and_download_output()'''


def _to_lines(text: str) -> list[str]:
    lines = text.strip("\n").splitlines()
    return [ln + "\n" for ln in lines[:-1]] + [lines[-1]]


def _md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": _to_lines(text)}


def _code(text: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": _to_lines(text),
    }


def build_colab_notebook(out_path: Path = OUT_DIR / "colab_shard_gap.ipynb") -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    intro = """# DistillKit — Fail-Safe 1-Hour Google Colab Gap Shard (`offset=761`)

- **Target:** 75 sets × 4 questions = **300 CISA KEV Q&A pairs** (`source_offset=761`, `source_records_per_set=2`)
- **Zero Drive OAuth required:** prompts `google.colab.files.upload()` if `/content/DistillKit.zip` is not already present
- **Primary engine:** `vLLM` serving `Qwen/Qwen3-8B-AWQ` (`--dtype float16 --max-model-len 4096 --gpu-memory-utilization 0.85 --enforce-eager --default-chat-template-kwargs '{"enable_thinking": false}'`)
- **Automatic fallbacks:** `vLLM Qwen/Qwen3-4B` -> `Ollama qwen3:8b`
- **Auto-resume & fail-safe packaging:** resumes SQLite DB if interrupted, validates dataset, packages `/content/colab_output.zip` in `try/finally`, and triggers download."""

    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "accelerator": "GPU",
            "colab": {
                "name": "colab_shard_gap.ipynb",
                "provenance": [],
                "gpuType": "T4",
            },
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.10"},
        },
        "cells": [
            _md(intro),
            _md("## Cell 1 — Verify GPU, Upload/Unpack `DistillKit.zip` & Install DistillKit"),
            _code(CELL1_SOURCE),
            _md("## Cell 2 — Install vLLM & Define 3-Tier Fail-Safe Inference Launcher (8B-AWQ -> 4B -> Ollama)"),
            _code(CELL2_SOURCE),
            _md("## Cell 3 — Run Gap Shard (`75` sets @ `offset=761`), Validate & Download `/content/colab_output.zip`"),
            _code(CELL3_SOURCE),
        ],
    }
    out_path.write_text(json.dumps(nb, indent=2), encoding="utf-8")
    parsed = json.loads(out_path.read_text(encoding="utf-8"))
    assert parsed["nbformat"] == 4 and len(parsed["cells"]) == 7
    return out_path


def main() -> None:
    zip_path = OUT_DIR / "DistillKit.zip"
    file_count = build_clean_colab_zip(out_zip=zip_path)
    nb_path = build_colab_notebook(OUT_DIR / "colab_shard_gap.ipynb")
    print(f"Built {zip_path} ({file_count} files, {zip_path.stat().st_size / 1024:.1f} KB)")
    print(f"Built {nb_path} ({nb_path.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
