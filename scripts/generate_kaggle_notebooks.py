"""Generate the 3 fail-safe Kaggle 2x T4 notebooks under kaggle_export/."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "kaggle_export"
OUT_DIR.mkdir(parents=True, exist_ok=True)

NOTEBOOKS = [
    {
        "filename": "kaggle_1_meetdagade_6672.ipynb",
        "account": "meetdagade",
        "total_pairs": 6672,
        "shards": [
            {"name": "shard_1", "gpu": 0, "port": 8000, "sets": 834, "pairs": 3336, "offset": 0},
            {"name": "shard_2", "gpu": 1, "port": 8001, "sets": 834, "pairs": 3336, "offset": 304},
        ],
    },
    {
        "filename": "kaggle_2_meetdagadetech2025_6664.ipynb",
        "account": "meetdagadetech2025",
        "total_pairs": 6664,
        "shards": [
            {"name": "shard_3", "gpu": 0, "port": 8000, "sets": 833, "pairs": 3332, "offset": 608},
            {"name": "shard_4", "gpu": 1, "port": 8001, "sets": 833, "pairs": 3332, "offset": 912},
        ],
    },
    {
        "filename": "kaggle_3_meetpp0001_6664.ipynb",
        "account": "meetpp0001",
        "total_pairs": 6664,
        "shards": [
            {"name": "shard_5", "gpu": 0, "port": 8000, "sets": 833, "pairs": 3332, "offset": 1216},
            {"name": "shard_6", "gpu": 1, "port": 8001, "sets": 833, "pairs": 3332, "offset": 1520},
        ],
    },
]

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


def wait_for_http(url: str, timeout_s: int = 240, proc=None) -> bool:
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


def start_server_for_gpu(gpu: int, port: int, preferred_tier: int = 0):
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
                "--gpu-memory-utilization", "0.88",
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

CELL3_SOURCE = '''import concurrent.futures
import sqlite3
import threading
import yaml

SERVER_PROCS = {}
SERVER_LOCK = threading.Lock()


def write_runtime_config(shard_name: str, port: int, provider: str, model: str) -> Path:
    src_cfg = REPO_DIR / "examples" / "kaggle_6gpu" / f"{shard_name}.yaml"
    cfg = yaml.safe_load(src_cfg.read_text(encoding="utf-8"))
    cfg["provider"] = provider
    cfg["model"] = model
    cfg["source_file"] = str(CSV_LOCAL)
    if provider == "ollama":
        cfg["provider_config"] = {
            "name": "ollama",
            "base_url": f"http://127.0.0.1:{port}",
            "context_length": 4096,
            "max_tokens": 1024,
            "temperature": 0.5,
            "timeout_seconds": 180.0,
            "max_retries": 5,
        }
    else:
        cfg["provider_config"]["name"] = "openai_compatible"
        cfg["provider_config"]["base_url"] = f"http://127.0.0.1:{port}/v1"
    out_cfg = RUNTIME_CFG_DIR / f"{shard_name}.yaml"
    out_cfg.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return out_cfg


def print_error_logs(db_path: Path, shard_name: str, limit: int = 15) -> None:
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
            print(f"[{shard_name}] Recent ERROR rows ({len(rows)}):")
            for ts, msg in reversed(rows):
                print(f"  - [{ts}] {msg[:240]}")
    except Exception as exc:
        print(f"[{shard_name}] Could not read execution_logs: {exc}")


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


def run_shard_with_watchdog(shard: dict, max_retries: int = 8) -> dict:
    name, gpu, port = shard["name"], shard["gpu"], shard["port"]
    db_dir = WORK_ROOT / f"db_{name}"
    out_dir = WORK_ROOT / f"out_{name}"
    db_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    db_path = db_dir / "distillkit.db"
    job_log = LOGS_DIR / f"distillkit_{name}.log"

    proc, provider, model, tier = start_server_for_gpu(gpu, port, preferred_tier=0)
    with SERVER_LOCK:
        SERVER_PROCS[name] = (proc, provider, model, tier)

    cfg_path = write_runtime_config(name, port, provider, model)
    result = {"shard": name, "status": "UNKNOWN", "retries": 0, "provider": provider, "model": model}

    try:
        for attempt in range(1, max_retries + 1):
            result["retries"] = attempt - 1
            if proc.poll() is not None:
                print(f"[{name}] Server exited (code={proc.returncode}); restarting...")
                stop_process(proc)
                tier = min(tier + 1, 2) if attempt >= 3 else tier
                proc, provider, model, tier = start_server_for_gpu(gpu, port, preferred_tier=tier)
                with SERVER_LOCK:
                    SERVER_PROCS[name] = (proc, provider, model, tier)
                cfg_path = write_runtime_config(name, port, provider, model)
                result["provider"] = provider
                result["model"] = model

            job_id = get_latest_job_id(db_path)
            if job_id is None:
                cmd = [
                    "distillkit", "generate",
                    "--config", str(cfg_path),
                    "--data-dir", str(db_dir),
                    "--output-dir", str(out_dir),
                    "--yes",
                ]
                mode = "generate"
            else:
                cmd = [
                    "distillkit", "resume",
                    job_id,
                    "--data-dir", str(db_dir),
                    "--output-dir", str(out_dir),
                ]
                mode = f"resume {job_id}"

            print(f"[{name}] Attempt {attempt}/{max_retries}: distillkit {mode} ({provider}/{model})")
            with open(job_log, "a", encoding="utf-8") as lf:
                lf.write(f"\\n=== Attempt {attempt}: {' '.join(cmd)} ===\\n")
                lf.flush()
                run_res = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT)

            print_error_logs(db_path, name)
            if run_res.returncode == 0:
                print(f"[{name}] Finished cleanly on attempt {attempt}.")
                result["status"] = "OK"
                break
            print(f"[WARN] [{name}] exited with code {run_res.returncode}; retrying after 10s...")
            result["status"] = f"EXIT_{run_res.returncode}"
            time.sleep(10)

        job_id = get_latest_job_id(db_path)
        if job_id:
            val_res = subprocess.run(
                ["distillkit", "validate", job_id, "--data-dir", str(db_dir)],
                capture_output=True, text=True,
            )
            print(f"[{name}] Validate (rc={val_res.returncode}):\\n{val_res.stdout[:1200]}")
    finally:
        stop_process(proc)
    return result


def package_output_zip() -> None:
    print(f"\\n=== Packaging outputs into {OUTPUT_ZIP} ===")
    files_added = 0
    with zipfile.ZipFile(OUTPUT_ZIP, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for shard in SHARDS:
            name = shard["name"]
            out_dir = WORK_ROOT / f"out_{name}"
            db_path = WORK_ROOT / f"db_{name}" / "distillkit.db"
            if out_dir.exists():
                for p in sorted(out_dir.rglob("*")):
                    if p.is_file() and ("final_dataset" in p.parts or p.name == "statistics.json"):
                        zf.write(p, arcname=str(p.relative_to(WORK_ROOT)))
                        files_added += 1
            if db_path.exists():
                zf.write(db_path, arcname=f"db_{name}/distillkit.db")
                files_added += 1
        if LOGS_DIR.exists():
            for lp in sorted(LOGS_DIR.glob("*.log")):
                zf.write(lp, arcname=f"logs/{lp.name}")
                files_added += 1
    size_mb = OUTPUT_ZIP.stat().st_size / (1024 * 1024) if OUTPUT_ZIP.exists() else 0.0
    print(f"Saved {OUTPUT_ZIP} ({files_added} files, {size_mb:.2f} MB)")


def print_summary() -> None:
    print("\\n=== Summary Counts ===")
    for shard in SHARDS:
        name = shard["name"]
        out_dir = WORK_ROOT / f"out_{name}"
        stats_files = sorted(out_dir.rglob("statistics.json")) if out_dir.exists() else []
        if stats_files:
            try:
                st = json.loads(stats_files[-1].read_text(encoding="utf-8"))
                print(f"  [{name}] statistics.json: {json.dumps(st)[:400]}")
            except Exception as exc:
                print(f"  [{name}] Could not read statistics.json: {exc}")
        else:
            jsonl_count = 0
            for jp in out_dir.rglob("part_*.jsonl") if out_dir.exists() else []:
                if "instruction_format" not in jp.name:
                    with jp.open("r", encoding="utf-8") as fh:
                        jsonl_count += sum(1 for ln in fh if ln.strip())
            print(f"  [{name}] No statistics.json yet; JSONL lines found: {jsonl_count:,}")


try:
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(SHARDS)) as pool:
        futs = [pool.submit(run_shard_with_watchdog, s) for s in SHARDS]
        for fut in concurrent.futures.as_completed(futs):
            print("Shard result:", fut.result())
finally:
    for name, (proc, *_rest) in list(SERVER_PROCS.items()):
        stop_process(proc)
    print_summary()
    package_output_zip()'''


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


def main() -> None:
    for spec in NOTEBOOKS:
        s0, s1 = spec["shards"]
        acct = spec["account"]
        intro = f"""# DistillKit — Kaggle 2x T4 Fail-Safe Runner (`{acct}`)

- **Target:** {spec['total_pairs']:,} disjoint CISA KEV Q&A pairs
- **GPU 0 (`:8000`):** `{s0['name']}` ({s0['sets']} sets × 4 = {s0['pairs']:,} pairs, `source_offset={s0['offset']}`)
- **GPU 1 (`:8001`):** `{s1['name']}` ({s1['sets']} sets × 4 = {s1['pairs']:,} pairs, `source_offset={s1['offset']}`)
- **Primary engine:** `vLLM` serving `Qwen/Qwen3-8B-AWQ` (`--dtype float16 --max-model-len 4096 --gpu-memory-utilization 0.88 --enforce-eager --default-chat-template-kwargs '{{"enable_thinking": false}}'`)
- **Per-GPU automatic fallbacks:** `vLLM Qwen/Qwen3-4B` -> `Ollama qwen3:8b`
- **Unattended execution:** Designed for Kaggle **Save & Run All (Commit)**. Outputs are always packaged into `/kaggle/working/{acct}_output.zip` in a `try/finally` block."""

        cell1 = f'''import csv
import os
import shutil
import subprocess
import zipfile
from pathlib import Path

ACCOUNT = "{acct}"
SHARDS = {json.dumps(spec['shards'], indent=4)}

WORK_ROOT = Path("/kaggle/working")
REPO_DIR = WORK_ROOT / "DistillKit"
CSV_LOCAL = WORK_ROOT / "known_exploited_vulnerabilities.csv"
RUNTIME_CFG_DIR = WORK_ROOT / "configs"
LOGS_DIR = WORK_ROOT / "logs"
OUTPUT_ZIP = WORK_ROOT / f"{{ACCOUNT}}_output.zip"
for d in (RUNTIME_CFG_DIR, LOGS_DIR):
    d.mkdir(parents=True, exist_ok=True)

print("=== GPU Verification (expect 2x T4) ===")
gpu_res = subprocess.run(
    ["nvidia-smi", "--query-gpu=index,name,memory.total,memory.free", "--format=csv,noheader"],
    capture_output=True, text=True,
)
if gpu_res.returncode != 0:
    raise RuntimeError(f"nvidia-smi failed: {{gpu_res.stderr}}")
gpu_lines = [ln.strip() for ln in gpu_res.stdout.splitlines() if ln.strip()]
for ln in gpu_lines:
    print(" ", ln)
if len(gpu_lines) < 2:
    print(f"[WARN] Detected {{len(gpu_lines)}} GPU(s). Expected 2x T4 on Kaggle!")

print("\\n=== Auto-discovering DistillKit.zip & KEV CSV under /kaggle/input/** ===")
input_root = Path("/kaggle/input")
zip_matches = sorted(input_root.rglob("DistillKit.zip"))
if not zip_matches:
    bundle_matches = sorted(input_root.rglob("distillkit-bundle.zip"))
    if bundle_matches:
        bundle_dir = WORK_ROOT / "_bundle_unpack"
        bundle_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(bundle_matches[0], "r") as bz:
            bz.extractall(bundle_dir)
        zip_matches = sorted(bundle_dir.rglob("DistillKit.zip"))
        csv_from_bundle = sorted(bundle_dir.rglob("known_exploited_vulnerabilities.csv"))
        if csv_from_bundle and not CSV_LOCAL.exists():
            shutil.copy2(csv_from_bundle[0], CSV_LOCAL)

if not zip_matches:
    raise FileNotFoundError("Could not find DistillKit.zip anywhere under /kaggle/input/**")

zip_path = zip_matches[0]
print(f"Found DistillKit.zip: {{zip_path}} ({{zip_path.stat().st_size:,}} bytes)")
if REPO_DIR.exists():
    shutil.rmtree(REPO_DIR)
REPO_DIR.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile(zip_path, "r") as zf:
    zf.extractall(REPO_DIR)

print("Installing DistillKit editable package...")
subprocess.run(["pip", "install", "-q", "--no-input", "-e", str(REPO_DIR)], check=True)

csv_matches = sorted(input_root.rglob("known_exploited_vulnerabilities.csv"))
if csv_matches and csv_matches[0].stat().st_size > 1000:
    shutil.copy2(csv_matches[0], CSV_LOCAL)
    print(f"Copied KEV CSV from {{csv_matches[0]}} ({{CSV_LOCAL.stat().st_size:,}} bytes)")
elif CSV_LOCAL.exists() and CSV_LOCAL.stat().st_size > 1000:
    print(f"Using extracted KEV CSV at {{CSV_LOCAL}} ({{CSV_LOCAL.stat().st_size:,}} bytes)")
else:
    print("KEV CSV not found in /kaggle/input; downloading directly from CISA...")
    subprocess.run(
        [
            "curl", "-fsSL",
            "https://www.cisa.gov/sites/default/files/feeds/known_exploited_vulnerabilities.csv",
            "-o", str(CSV_LOCAL),
        ],
        check=True,
    )
    print(f"Downloaded KEV CSV ({{CSV_LOCAL.stat().st_size:,}} bytes)")

with CSV_LOCAL.open("r", encoding="utf-8", errors="ignore") as f:
    row_count = max(0, sum(1 for _ in csv.reader(f)) - 1)
print(f"KEV CSV record count: {{row_count:,}}")'''

        nb = {
            "nbformat": 4,
            "nbformat_minor": 5,
            "metadata": {
                "accelerator": "GPU",
                "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                "language_info": {"name": "python", "version": "3.10"},
            },
            "cells": [
                _md(intro),
                _md("## Cell 1 — Verify 2x T4 GPUs, Auto-Discover Bundle & Install DistillKit"),
                _code(cell1),
                _md("## Cell 2 — Install vLLM & Define Per-GPU Fail-Safe Server Launcher (8B-AWQ -> 4B -> Ollama)"),
                _code(CELL2_SOURCE),
                _md("## Cell 3 — Run Both Disjoint Shards Concurrently with Watchdog, Validate & Package Output Zip"),
                _code(CELL3_SOURCE),
            ],
        }
        out_path = OUT_DIR / spec["filename"]
        out_path.write_text(json.dumps(nb, indent=2), encoding="utf-8")
        parsed = json.loads(out_path.read_text(encoding="utf-8"))
        assert parsed["nbformat"] == 4 and len(parsed["cells"]) == 7
        print(f"OK: {out_path} ({out_path.stat().st_size:,} bytes, {len(parsed['cells'])} cells)")


if __name__ == "__main__":
    main()
