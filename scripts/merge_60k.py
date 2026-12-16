"""Purify merged_20k golden KEV slice, merge with Modal 40k cyber shards, and audit merged_60k."""

from __future__ import annotations

import argparse
import csv
import json
import re
import sqlite3
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from distillkit.core.models import DatasetRecord, RecordStatus
from distillkit.generators.deduplication import normalize_question_text
from distillkit.validators.dataset_validator import DatasetValidator

VALID_DIFFICULTIES = frozenset({"beginner", "intermediate", "advanced", "expert"})
CVE_RE = re.compile(r"CVE-\d{4}-\d{4,}", re.IGNORECASE)
THINK_TAG_RE = re.compile(r"</?think\b", re.IGNORECASE)
INVENTED_CVSS_RE = re.compile(
    r"(?:\bCVSS\s*(?:v?\d+(?:\.\d+)?\s*)?(?:base\s*)?(?:score\s*(?:of|is|:)?\s*|[:=]\s*)"
    r"\d{1,2}(?:\.\d+)?(?:\s*/\s*10)?|\b\d{1,2}\.\d\s*/\s*10\b)",
    re.IGNORECASE,
)


def _iter_jsonl_dicts(path: Path) -> tuple[list[dict[str, Any]], int]:
    rows: list[dict[str, Any]] = []
    malformed = 0
    with path.open("r", encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, start=1):
            text = raw.strip()
            if not text:
                continue
            try:
                obj = json.loads(text)
            except json.JSONDecodeError as exc:
                malformed += 1
                print(f"[WARN] Skipping malformed JSON in {path}:{line_no}: {exc}", file=sys.stderr)
                continue
            if isinstance(obj, dict):
                rows.append(obj)
            else:
                malformed += 1
    return rows, malformed


def _to_dataset_record(
    row: dict[str, Any], new_id: str, default_domain: str = "cybersecurity"
) -> DatasetRecord | None:
    q_text = str(row.get("question", "")).strip()
    a_text = str(row.get("answer", "")).strip()
    if not q_text or not a_text:
        return None
    status_raw = str(row.get("status", RecordStatus.COMPLETED.value)).strip().lower()
    if status_raw != RecordStatus.COMPLETED.value:
        return None

    created_raw = row.get("created_at")
    if isinstance(created_raw, str):
        try:
            created_at = datetime.fromisoformat(created_raw.replace("Z", "+00:00"))
        except ValueError:
            created_at = datetime.now(timezone.utc)
    else:
        created_at = datetime.now(timezone.utc)

    try:
        batch_num = max(1, int(row.get("batch", 1) or 1))
        set_num = max(1, int(row.get("set", 1) or 1))
        retry_cnt = max(0, int(row.get("retry_count", 0) or 0))
    except (TypeError, ValueError):
        return None

    return DatasetRecord(
        id=new_id,
        domain=str(row.get("domain") or default_domain).strip() or default_domain,
        batch=batch_num,
        set=set_num,
        question=q_text,
        answer=a_text,
        difficulty=str(row.get("difficulty", "intermediate")).strip().lower() or "intermediate",
        question_type=str(row.get("question_type", row.get("type", "technical"))).strip().lower()
        or "technical",
        teacher_model=str(row.get("teacher_model", "unknown")).strip() or "unknown",
        status=RecordStatus.COMPLETED,
        retry_count=retry_cnt,
        error_message=None,
        source_reference=row.get("source_reference"),
        created_at=created_at,
    )


def load_kev_cves(kev_csv_path: Path) -> set[str]:
    """Load canonical uppercase CVE IDs from CISA KEV CSV."""
    if not kev_csv_path.exists():
        raise FileNotFoundError(f"KEV CSV not found: {kev_csv_path}")
    with kev_csv_path.open("r", encoding="utf-8-sig", newline="") as fh:
        return {
            row["cveID"].strip().upper()
            for row in csv.DictReader(fh)
            if row.get("cveID") and row["cveID"].strip()
        }


def purify_kev_20k(
    merged_20k_jsonl: Path,
    kev_csv_path: Path,
    *,
    target_count: int = 20_000,
    min_answer_chars: int = 100,
) -> tuple[list[DatasetRecord], dict[str, int]]:
    """Purify merged_20k/dataset.jsonl and select the cleanest `target_count` KEV rows."""
    if not merged_20k_jsonl.exists():
        raise FileNotFoundError(f"merged_20k dataset not found: {merged_20k_jsonl}")

    kev_cves = load_kev_cves(kev_csv_path)
    raw_rows, malformed = _iter_jsonl_dicts(merged_20k_jsonl)
    stats = {
        "raw_rows": len(raw_rows),
        "malformed_skipped": malformed,
        "dropped_allam_2_7b": 0,
        "dropped_invalid_difficulty": 0,
        "dropped_short_answer": 0,
        "dropped_off_kev_cve": 0,
        "dropped_think_leak": 0,
        "dropped_duplicate_or_invalid": 0,
        "clean_available": 0,
        "selected": 0,
    }

    seen_norm: set[str] = set()
    clean_records: list[DatasetRecord] = []

    for row in raw_rows:
        teacher = str(row.get("teacher_model", "")).strip()
        if teacher.lower() == "allam-2-7b":
            stats["dropped_allam_2_7b"] += 1
            continue

        difficulty = str(row.get("difficulty", "")).strip().lower()
        if difficulty not in VALID_DIFFICULTIES:
            stats["dropped_invalid_difficulty"] += 1
            continue

        question = str(row.get("question", "")).strip()
        answer = str(row.get("answer", "")).strip()
        if len(answer) < min_answer_chars:
            stats["dropped_short_answer"] += 1
            continue

        if THINK_TAG_RE.search(question) or THINK_TAG_RE.search(answer):
            stats["dropped_think_leak"] += 1
            continue

        cves_in_rec = {m.upper() for m in CVE_RE.findall(f"{question} {answer}")}
        if cves_in_rec and not cves_in_rec.issubset(kev_cves):
            stats["dropped_off_kev_cve"] += 1
            continue

        norm = normalize_question_text(question)
        if not norm or norm in seen_norm:
            stats["dropped_duplicate_or_invalid"] += 1
            continue

        rec = _to_dataset_record(
            row,
            f"kev_golden_{len(clean_records) + 1:06d}",
            default_domain="cisa_known_exploited_vulnerabilities_incident_triage",
        )
        if rec is None:
            stats["dropped_duplicate_or_invalid"] += 1
            continue

        seen_norm.add(norm)
        clean_records.append(rec)

    stats["clean_available"] = len(clean_records)
    if len(clean_records) < target_count:
        raise RuntimeError(
            f"Only {len(clean_records)} clean KEV rows remain after purification, "
            f"fewer than requested target_count={target_count}."
        )

    selected = clean_records[:target_count]
    stats["selected"] = len(selected)
    return selected, stats


def _read_completed_from_db(db_path: Path) -> list[dict[str, Any]]:
    if not db_path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with sqlite3.connect(db_path, timeout=15.0) as conn:
        conn.row_factory = sqlite3.Row
        job_domains = {
            r["job_id"]: str(r["domain"]).lower().replace(" ", "_")
            for r in conn.execute("SELECT job_id, domain FROM jobs").fetchall()
        }
        cur = conn.execute(
            """
            SELECT * FROM records
            WHERE LOWER(status) = 'completed'
            ORDER BY batch_number ASC, set_number ASC, record_id ASC
            """
        )
        for r in cur.fetchall():
            rows.append(
                {
                    "id": r["record_id"],
                    "domain": job_domains.get(r["job_id"], "cybersecurity"),
                    "batch": r["batch_number"],
                    "set": r["set_number"],
                    "question": r["question"],
                    "answer": r["answer"],
                    "difficulty": r["difficulty"],
                    "question_type": r["question_type"],
                    "teacher_model": r["teacher_model"],
                    "status": "completed",
                    "retry_count": r["retry_count"],
                    "error_message": r["error_message"],
                    "source_reference": r["source_reference"],
                    "created_at": r["created_at"],
                }
            )
    return rows


def _discover_shard_jsonl_files(shard_dir: Path) -> list[Path]:
    """Find best JSONL files for one shard, preferring final_dataset/ over batch_*."""
    final_dirs = sorted(p for p in shard_dir.rglob("final_dataset") if p.is_dir())
    search_roots = final_dirs if final_dirs else [shard_dir]
    discovered: list[Path] = []
    for root in search_roots:
        parts = sorted(
            p for p in root.rglob("part_*.jsonl") if "instruction_format" not in p.name
        )
        if parts:
            discovered.extend(parts)
            continue
        datasets = sorted(
            p for p in root.rglob("dataset.jsonl") if "instruction_format" not in p.name
        )
        discovered.extend(datasets)
    return discovered


def load_modal_40k(
    modal_dir: Path,
    *,
    existing_norm_questions: set[str] | None = None,
) -> tuple[list[DatasetRecord], dict[str, Any]]:
    """Load and deduplicate all Modal-generated 40k records (JSONL with SQLite DB fallback)."""
    if not modal_dir.exists():
        raise FileNotFoundError(f"Modal output directory not found: {modal_dir}")

    seen_norm: set[str] = set(existing_norm_questions or ())
    records: list[DatasetRecord] = []
    raw_seen = 0
    malformed_skipped = 0
    duplicates_removed = 0
    invalid_removed = 0
    think_dropped = 0
    per_shard: dict[str, dict[str, int]] = {}

    shard_dirs = sorted(
        p for p in modal_dir.iterdir() if p.is_dir() and not p.name.startswith("_")
    )
    if not shard_dirs:
        shard_dirs = [modal_dir]

    for shard_dir in shard_dirs:
        shard_name = shard_dir.name
        bucket = per_shard.setdefault(
            shard_name, {"raw": 0, "kept": 0, "duplicates": 0, "rejected": 0}
        )
        jsonl_files = _discover_shard_jsonl_files(shard_dir)
        shard_rows: list[dict[str, Any]] = []
        if jsonl_files:
            for jf in jsonl_files:
                rows, malformed = _iter_jsonl_dicts(jf)
                malformed_skipped += malformed
                shard_rows.extend(rows)

        # Fallback or supplement from SQLite DBs if JSONL missing/partial
        db_files = sorted(shard_dir.rglob("distillkit.db"))
        for db_p in db_files:
            db_rows = _read_completed_from_db(db_p)
            if not jsonl_files or len(db_rows) > len(shard_rows):
                shard_rows.extend(db_rows)

        for row in shard_rows:
            raw_seen += 1
            bucket["raw"] += 1
            q_text = str(row.get("question", "")).strip()
            a_text = str(row.get("answer", "")).strip()
            if THINK_TAG_RE.search(q_text) or THINK_TAG_RE.search(a_text):
                think_dropped += 1
                bucket["rejected"] += 1
                continue

            norm = normalize_question_text(q_text)
            if not norm:
                invalid_removed += 1
                bucket["rejected"] += 1
                continue
            if norm in seen_norm:
                duplicates_removed += 1
                bucket["duplicates"] += 1
                continue

            rec = _to_dataset_record(
                row,
                f"modal_{len(records) + 1:06d}",
                default_domain=f"cyber_{shard_name}",
            )
            if rec is None:
                invalid_removed += 1
                bucket["rejected"] += 1
                continue

            seen_norm.add(norm)
            records.append(rec)
            bucket["kept"] += 1

    meta = {
        "raw_records_seen": raw_seen,
        "malformed_json_skipped": malformed_skipped,
        "duplicates_removed": duplicates_removed,
        "invalid_removed": invalid_removed,
        "think_tag_dropped": think_dropped,
        "kept_records": len(records),
        "per_shard": per_shard,
    }
    return records, meta


def audit_records(
    records: list[DatasetRecord],
    *,
    kev_csv_path: Path | None = None,
    kev_slice_count: int = 0,
) -> dict[str, Any]:
    """Run DatasetValidator plus grounding, think-tag, invented-CVSS, and short-answer audits."""
    validator = DatasetValidator()
    report = validator.validate_records(records)

    kev_cves = load_kev_cves(kev_csv_path) if kev_csv_path and kev_csv_path.exists() else set()
    think_leak = 0
    short_answers = 0
    invented_cvss_total = 0
    invented_cvss_by_teacher: Counter[str] = Counter()
    off_kev_in_kev_slice = 0
    domain_counts: Counter[str] = Counter()
    teacher_counts: Counter[str] = Counter()

    for idx, rec in enumerate(records):
        domain_counts[rec.domain] += 1
        teacher_counts[rec.teacher_model] += 1
        combined = f"{rec.question}\n{rec.answer}"
        if THINK_TAG_RE.search(combined):
            think_leak += 1
        if len(rec.answer.strip()) < 100:
            short_answers += 1
        if INVENTED_CVSS_RE.search(rec.answer):
            invented_cvss_total += 1
            invented_cvss_by_teacher[rec.teacher_model] += 1
        if kev_cves and idx < kev_slice_count:
            cves_in_rec = {m.upper() for m in CVE_RE.findall(f"{rec.question} {rec.answer}")}
            if cves_in_rec and not cves_in_rec.issubset(kev_cves):
                off_kev_in_kev_slice += 1

    error_count = sum(1 for i in report.issues if i.severity == "error")
    warning_count = sum(1 for i in report.issues if i.severity == "warning")

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "validation": {
            "passed": (
                report.invalid_records == 0
                and report.duplicate_ids == 0
                and report.duplicate_questions == 0
                and error_count == 0
            ),
            "total_records": report.total_records,
            "valid_records": report.valid_records,
            "invalid_records": report.invalid_records,
            "duplicate_ids": report.duplicate_ids,
            "duplicate_questions": report.duplicate_questions,
            "error_count": error_count,
            "warning_count": warning_count,
            "issues_sample": [i.model_dump(mode="json") for i in report.issues[:50]],
        },
        "audit_flags": {
            "think_leak": think_leak,
            "short_answers_under_100_chars": short_answers,
            "invented_numeric_cvss_total": invented_cvss_total,
            "invented_numeric_cvss_by_teacher": dict(sorted(invented_cvss_by_teacher.items())),
            "off_kev_cve_rows_in_kev_slice": off_kev_in_kev_slice,
        },
        "per_domain_breakdown": dict(sorted(domain_counts.items())),
        "per_teacher_breakdown": dict(sorted(teacher_counts.items())),
    }


def build_merged_60k(
    *,
    merged_20k_jsonl: Path = REPO_ROOT / "merged_20k" / "dataset.jsonl",
    kev_csv_path: Path = (
        REPO_ROOT / "Meet" / "samples" / "source" / "known_exploited_vulnerabilities.csv"
    ),
    modal_dir: Path = REPO_ROOT / "generated_datasets_40k_modal",
    output_dir: Path = REPO_ROOT / "merged_60k",
    target_kev_count: int = 20_000,
) -> dict[str, Any]:
    """Purify 20k KEV slice, merge with Modal 40k shards, and write audited merged_60k/."""
    kev_records, kev_stats = purify_kev_20k(
        merged_20k_jsonl,
        kev_csv_path,
        target_count=target_kev_count,
    )
    kev_norms = {normalize_question_text(r.question) for r in kev_records}
    modal_records, modal_stats = load_modal_40k(modal_dir, existing_norm_questions=kev_norms)

    combined_raw = kev_records + modal_records
    all_records: list[DatasetRecord] = []
    for idx, rec in enumerate(combined_raw, start=1):
        all_records.append(rec.model_copy(update={"id": f"cyber_{idx:06d}"}))

    output_dir.mkdir(parents=True, exist_ok=True)
    dataset_path = output_dir / "dataset.jsonl"
    instr_path = output_dir / "instruction_format.jsonl"
    stats_path = output_dir / "statistics.json"
    audit_path = output_dir / "audit_report.json"

    with dataset_path.open("w", encoding="utf-8") as dfh:
        for rec in all_records:
            dfh.write(rec.model_dump_json() + "\n")

    with instr_path.open("w", encoding="utf-8") as ifh:
        for rec in all_records:
            row = {
                "id": rec.id,
                "instruction": rec.question,
                "input": "",
                "output": rec.answer,
                "domain": rec.domain,
                "source_reference": rec.source_reference,
                "difficulty": rec.difficulty,
                "question_type": rec.question_type,
            }
            ifh.write(json.dumps(row, ensure_ascii=False) + "\n")

    audit = audit_records(
        all_records,
        kev_csv_path=kev_csv_path,
        kev_slice_count=len(kev_records),
    )

    diff_counts = Counter(r.difficulty for r in all_records)
    type_counts = Counter(r.question_type for r in all_records)
    domain_counts = Counter(r.domain for r in all_records)
    teacher_counts = Counter(r.teacher_model for r in all_records)
    avg_answer_len = (
        round(sum(len(r.answer) for r in all_records) / len(all_records), 2)
        if all_records
        else 0.0
    )

    statistics: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "output_dir": str(output_dir),
        "total_records": len(all_records),
        "golden_kev_records": len(kev_records),
        "modal_40k_records": len(modal_records),
        "average_answer_length_chars": avg_answer_len,
        "kev_purification": kev_stats,
        "modal_40k_ingestion": modal_stats,
        "domain_distribution": dict(sorted(domain_counts.items())),
        "difficulty_distribution": dict(sorted(diff_counts.items())),
        "question_type_distribution": dict(sorted(type_counts.items())),
        "teacher_models": dict(sorted(teacher_counts.items())),
        "validation": audit["validation"],
        "artifacts": {
            "dataset_jsonl": str(dataset_path),
            "instruction_format_jsonl": str(instr_path),
            "statistics_json": str(stats_path),
            "audit_report_json": str(audit_path),
        },
    }

    stats_path.write_text(json.dumps(statistics, indent=2, ensure_ascii=False), encoding="utf-8")
    audit_path.write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")
    return statistics


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Purify 20k golden KEV slice, merge with Modal 40k shards, and audit merged_60k."
        )
    )
    parser.add_argument(
        "--merged-20k",
        type=Path,
        default=REPO_ROOT / "merged_20k" / "dataset.jsonl",
    )
    parser.add_argument(
        "--kev-csv",
        type=Path,
        default=REPO_ROOT / "Meet" / "samples" / "source" / "known_exploited_vulnerabilities.csv",
    )
    parser.add_argument(
        "--modal-dir",
        type=Path,
        default=REPO_ROOT / "generated_datasets_40k_modal",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "merged_60k",
    )
    parser.add_argument("--target-kev-count", type=int, default=20_000)
    args = parser.parse_args(argv)

    stats = build_merged_60k(
        merged_20k_jsonl=args.merged_20k,
        kev_csv_path=args.kev_csv,
        modal_dir=args.modal_dir,
        output_dir=args.output_dir,
        target_kev_count=args.target_kev_count,
    )
    print(json.dumps(stats, indent=2))
    return 0 if stats["validation"]["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
