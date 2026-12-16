"""Fetch and verify modern multi-domain cybersecurity corpora for DistillKit 40k generation.

Corpora produced under ``corpora_40k/``:
1. ``nvd_2025_2026.json``: NIST NVD 2.0 API CVEs from 2025-2026 (``{"vulnerabilities": [...]}``)
2. ``enterprise-attack.json``: MITRE ATT&CK Enterprise STIX objects (``{"objects": [...]}``)
3. ``owasp_cheatsheets/``: OWASP CheatSheetSeries markdown files (``*.md``)
"""

from __future__ import annotations

import argparse
import io
import json
import os
import sys
import tempfile
import time
import zipfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import httpx

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from distillkit.core.source_grounding import iter_file_chunks, resolve_source_paths

NVD_API_URL = "https://services.nvd.nist.gov/rest/json/cves/2.0"
MITRE_ATTACK_URL = (
    "https://raw.githubusercontent.com/mitre-attack/attack-stix-data/master/"
    "enterprise-attack/enterprise-attack.json"
)
OWASP_ZIP_URL = "https://github.com/OWASP/CheatSheetSeries/archive/refs/heads/master.zip"

ALLOWED_ATTACK_TYPES = frozenset(
    {"attack-pattern", "course-of-action", "intrusion-set", "malware", "tool"}
)
RETRYABLE_STATUS_CODES = frozenset({429, 500, 502, 503, 504})


def _atomic_write_json(target_path: Path, payload: Any) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(target_path.parent), prefix=f".{target_path.name}.", suffix=".tmp"
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, ensure_ascii=False)
        os.replace(tmp_path, target_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def _request_with_retry(
    client: httpx.Client,
    url: str,
    *,
    params: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
    max_retries: int = 6,
    base_backoff: float = 6.0,
) -> httpx.Response:
    last_exc: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            resp = client.get(url, params=params, headers=headers)
            if resp.status_code in RETRYABLE_STATUS_CODES:
                retry_after = resp.headers.get("Retry-After")
                delay = (
                    max(float(retry_after), base_backoff)
                    if retry_after and retry_after.replace(".", "", 1).isdigit()
                    else min(60.0, base_backoff * (1.5**attempt))
                )
                print(
                    f"[WARN] HTTP {resp.status_code} from {url}; retrying in {delay:.1f}s "
                    f"(attempt {attempt + 1}/{max_retries + 1})...",
                    file=sys.stderr,
                )
                time.sleep(delay)
                continue
            resp.raise_for_status()
            return resp
        except (httpx.HTTPError, OSError) as exc:
            last_exc = exc
            if isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code in (400, 404):
                raise
            if attempt >= max_retries:
                break
            delay = min(60.0, base_backoff * (1.5**attempt))
            print(
                f"[WARN] Request error ({exc}); retrying in {delay:.1f}s "
                f"(attempt {attempt + 1}/{max_retries + 1})...",
                file=sys.stderr,
            )
            time.sleep(delay)
    raise RuntimeError(f"Failed request to {url} after {max_retries + 1} attempts: {last_exc}")


def _is_usable_nvd_item(item: Any) -> tuple[bool, str]:
    if not isinstance(item, dict):
        return False, ""
    cve = item.get("cve")
    if not isinstance(cve, dict):
        return False, ""
    cve_id = str(cve.get("id") or "").strip().upper()
    if not cve_id.startswith("CVE-"):
        return False, ""
    status = str(cve.get("vulnStatus") or "").strip()
    if status.lower() == "rejected":
        return False, ""
    descs = cve.get("descriptions") or []
    en_desc = next(
        (
            str(d.get("value") or "").strip()
            for d in descs
            if isinstance(d, dict) and d.get("lang") == "en"
        ),
        "",
    )
    if not en_desc or en_desc.lower().startswith("rejected reason:"):
        return False, ""
    return True, cve_id


def _build_date_windows(
    start_year: int = 2025,
    end_dt: datetime | None = None,
    window_days: int = 110,
) -> list[tuple[str, str]]:
    """Build reverse-chronological <=120-day UTC windows covering 2025-2026."""
    floor_dt = datetime(start_year, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
    cap_dt = end_dt or datetime.now(timezone.utc)
    if cap_dt < floor_dt:
        cap_dt = datetime(2026, 12, 31, 23, 59, 59, tzinfo=timezone.utc)

    windows: list[tuple[str, str]] = []
    cur_end = cap_dt
    while cur_end > floor_dt:
        cur_start = max(floor_dt, cur_end - timedelta(days=window_days))
        windows.append(
            (
                cur_start.strftime("%Y-%m-%dT%H:%M:%S.000Z"),
                cur_end.strftime("%Y-%m-%dT%H:%M:%S.000Z"),
            )
        )
        cur_end = cur_start - timedelta(seconds=1)
    return windows


def fetch_nvd_cves(
    output_path: Path,
    *,
    target_count: int = 8000,
    min_required: int = 6000,
    sleep_seconds: float = 6.2,
    force: bool = False,
) -> int:
    """Download recent 2025-2026 CVEs from NIST NVD 2.0 API with polite rate-limiting."""
    if not force and output_path.exists():
        try:
            existing = json.loads(output_path.read_text(encoding="utf-8"))
            vulns = existing.get("vulnerabilities") if isinstance(existing, dict) else None
            if isinstance(vulns, list) and len(vulns) >= min_required:
                print(f"[NVD] Reusing existing {output_path} ({len(vulns):,} CVEs).")
                return len(vulns)
        except Exception:
            pass

    api_key = os.environ.get("NVD_API_KEY", "").strip()
    headers = {"User-Agent": "DistillKit-Corpora-Fetcher/1.0"}
    if api_key:
        headers["apiKey"] = api_key
        effective_sleep = min(sleep_seconds, 1.0)
    else:
        effective_sleep = sleep_seconds

    seen_ids: set[str] = set()
    collected: list[dict[str, Any]] = []

    with httpx.Client(timeout=httpx.Timeout(45.0, connect=15.0), follow_redirects=True) as client:
        # Probe server UTC clock first so future-date windows never return HTTP 404
        probe_resp = _request_with_retry(
            client,
            NVD_API_URL,
            params={"resultsPerPage": 1, "startIndex": 0},
            headers=headers,
        )
        server_now = datetime.now(timezone.utc)
        date_hdr = probe_resp.headers.get("Date")
        if date_hdr:
            try:
                from email.utils import parsedate_to_datetime

                parsed = parsedate_to_datetime(date_hdr)
                if parsed.tzinfo is None:
                    parsed = parsed.replace(tzinfo=timezone.utc)
                server_now = parsed.astimezone(timezone.utc)
            except Exception:
                pass

        windows = _build_date_windows(start_year=2025, end_dt=server_now)
        print(
            f"[NVD] Fetching 2025-2026 CVEs across {len(windows)} date windows "
            f"(target={target_count:,}, sleep={effective_sleep:.1f}s)..."
        )

        for w_idx, (pub_start, pub_end) in enumerate(windows, start=1):
            if len(collected) >= target_count:
                break
            start_index = 0
            while len(collected) < target_count:
                time.sleep(effective_sleep)
                try:
                    resp = _request_with_retry(
                        client,
                        NVD_API_URL,
                        params={
                            "pubStartDate": pub_start,
                            "pubEndDate": pub_end,
                            "resultsPerPage": 2000,
                            "startIndex": start_index,
                        },
                        headers=headers,
                    )
                except httpx.HTTPStatusError as exc:
                    if exc.response.status_code in (400, 404):
                        print(
                            f"[NVD] Window {w_idx} ({pub_start}..{pub_end}) unavailable "
                            f"(HTTP {exc.response.status_code}); advancing.",
                            file=sys.stderr,
                        )
                        break
                    raise

                data = resp.json()
                batch = data.get("vulnerabilities") or []
                total_results = int(data.get("totalResults") or 0)
                added_here = 0
                for item in batch:
                    ok, cve_id = _is_usable_nvd_item(item)
                    if ok and cve_id not in seen_ids:
                        seen_ids.add(cve_id)
                        collected.append(item)
                        added_here += 1
                        if len(collected) >= target_count:
                            break

                print(
                    f"[NVD] Window {w_idx}/{len(windows)} ({pub_start[:10]}..{pub_end[:10]}) "
                    f"startIndex={start_index} totalResults={total_results} "
                    f"+{added_here} -> {len(collected):,} unique CVEs"
                )
                start_index += len(batch)
                if not batch or start_index >= total_results:
                    break

    if len(collected) < min_required:
        raise RuntimeError(
            f"Only collected {len(collected)} NVD CVEs, below required {min_required}."
        )

    _atomic_write_json(
        output_path,
        {
            "format": "NVD_CVE",
            "version": "2.0",
            "fetched_at": datetime.now(timezone.utc).isoformat(),
            "total_vulnerabilities": len(collected),
            "vulnerabilities": collected,
        },
    )
    print(f"[NVD] Saved {len(collected):,} CVEs to {output_path}")
    return len(collected)


def fetch_mitre_attack(output_path: Path, *, force: bool = False) -> int:
    """Download official MITRE ATT&CK Enterprise STIX JSON and keep active objects."""
    if not force and output_path.exists():
        try:
            existing = json.loads(output_path.read_text(encoding="utf-8"))
            objs = existing.get("objects") if isinstance(existing, dict) else None
            if isinstance(objs, list) and len(objs) >= 500:
                print(f"[ATT&CK] Reusing existing {output_path} ({len(objs):,} objects).")
                return len(objs)
        except Exception:
            pass

    print(f"[ATT&CK] Downloading {MITRE_ATTACK_URL}...")
    with httpx.Client(timeout=httpx.Timeout(120.0, connect=15.0), follow_redirects=True) as client:
        resp = _request_with_retry(
            client,
            MITRE_ATTACK_URL,
            headers={"User-Agent": "DistillKit-Corpora-Fetcher/1.0"},
            base_backoff=3.0,
        )
        payload = resp.json()

    raw_objects = payload.get("objects") or []
    filtered = [
        obj
        for obj in raw_objects
        if isinstance(obj, dict)
        and obj.get("type") in ALLOWED_ATTACK_TYPES
        and not bool(obj.get("revoked", False))
        and not bool(obj.get("x_mitre_deprecated", False))
    ]
    if not filtered:
        raise RuntimeError("MITRE ATT&CK download produced zero filtered objects.")

    _atomic_write_json(
        output_path,
        {
            "type": "bundle",
            "id": payload.get("id", "bundle--enterprise-attack-filtered"),
            "fetched_at": datetime.now(timezone.utc).isoformat(),
            "objects": filtered,
        },
    )
    print(
        f"[ATT&CK] Saved {len(filtered):,} active objects "
        f"(from {len(raw_objects):,} raw STIX objects) to {output_path}"
    )
    return len(filtered)


def fetch_owasp_cheatsheets(output_dir: Path, *, force: bool = False) -> int:
    """Download OWASP CheatSheetSeries zip and extract cheatsheets/*.md cleanly."""
    if not force and output_dir.exists():
        existing_mds = sorted(output_dir.glob("*.md"))
        if len(existing_mds) >= 50:
            print(
                f"[OWASP] Reusing existing {output_dir} ({len(existing_mds):,} markdown files)."
            )
            return len(existing_mds)

    print(f"[OWASP] Downloading {OWASP_ZIP_URL}...")
    with httpx.Client(timeout=httpx.Timeout(120.0, connect=15.0), follow_redirects=True) as client:
        resp = _request_with_retry(
            client,
            OWASP_ZIP_URL,
            headers={"User-Agent": "DistillKit-Corpora-Fetcher/1.0"},
            base_backoff=3.0,
        )
        zip_bytes = resp.content

    output_dir.mkdir(parents=True, exist_ok=True)
    if force:
        for old_file in output_dir.glob("*.md"):
            old_file.unlink()

    extracted = 0
    with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            normalized = info.filename.replace("\\", "/")
            parts = [p for p in normalized.split("/") if p]
            if len(parts) < 3 or parts[-2] != "cheatsheets":
                continue
            fname = parts[-1]
            if not fname.lower().endswith(".md") or fname.startswith("."):
                continue
            safe_name = Path(fname).name
            target = (output_dir / safe_name).resolve()
            if target.parent != output_dir.resolve():
                continue
            content = zf.read(info)
            target.write_bytes(content)
            extracted += 1

    if extracted == 0:
        raise RuntimeError("No cheatsheets/*.md files found in OWASP CheatSheetSeries zip.")

    print(f"[OWASP] Extracted {extracted:,} markdown cheat sheets to {output_dir}")
    return extracted


def verify_corpora(corpora_dir: Path, *, min_total_chunks: int = 8000) -> dict[str, int]:
    """Verify all 3 corpora parse cleanly with DistillKit's native source_grounding."""
    nvd_path = corpora_dir / "nvd_2025_2026.json"
    attack_path = corpora_dir / "enterprise-attack.json"
    owasp_dir = corpora_dir / "owasp_cheatsheets"

    nvd_chunks = sum(1 for _ in iter_file_chunks(nvd_path))
    attack_chunks = sum(1 for _ in iter_file_chunks(attack_path))
    owasp_paths = resolve_source_paths(source_dir=owasp_dir)
    owasp_chunks = sum(sum(1 for _ in iter_file_chunks(p)) for p in owasp_paths)

    total_chunks = nvd_chunks + attack_chunks + owasp_chunks
    summary = {
        "nvd_chunks": nvd_chunks,
        "attack_chunks": attack_chunks,
        "owasp_files": len(owasp_paths),
        "owasp_chunks": owasp_chunks,
        "total_chunks": total_chunks,
    }
    if total_chunks < min_total_chunks:
        raise RuntimeError(
            f"Total parsed SourceChunks ({total_chunks}) is below minimum "
            f"{min_total_chunks}: {summary}"
        )
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Fetch and verify NVD 2025-2026, MITRE ATT&CK, and OWASP CheatSheetSeries."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "corpora_40k",
        help="Destination directory for corpora_40k/.",
    )
    parser.add_argument("--target-nvd", type=int, default=8000)
    parser.add_argument("--min-nvd", type=int, default=6000)
    parser.add_argument("--nvd-sleep", type=float, default=6.2)
    parser.add_argument("--min-total-chunks", type=int, default=8000)
    parser.add_argument("--force", action="store_true", help="Re-download existing files.")
    args = parser.parse_args(argv)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    fetch_nvd_cves(
        args.output_dir / "nvd_2025_2026.json",
        target_count=args.target_nvd,
        min_required=args.min_nvd,
        sleep_seconds=args.nvd_sleep,
        force=args.force,
    )
    fetch_mitre_attack(args.output_dir / "enterprise-attack.json", force=args.force)
    fetch_owasp_cheatsheets(args.output_dir / "owasp_cheatsheets", force=args.force)

    summary = verify_corpora(args.output_dir, min_total_chunks=args.min_total_chunks)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
