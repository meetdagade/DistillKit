"""Merge and validate Kaggle/Colab zips, Groq shard_1, pool chunks, and gap API chunks into merged_20k."""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
import tempfile
import zipfile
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

from distillkit.core.models import DatasetRecord, RecordStatus  # noqa: E402
from distillkit.generators.deduplication import normalize_question_text  # noqa: E402
from distillkit.validators.dataset_validator import DatasetValidator  # noqa: E402


def _discover_jsonl_files(root: Path, *, instruction: bool) -> list[Path]:
    """Find shard JSONL files under extracted directories, preferring part_*.jsonl."""
    if instruction:
        parts = sorted(root.rglob("instruction_format_part_*.jsonl"))
        if parts:
            return parts
        return sorted(root.rglob("instruction_format.jsonl"))

    parts = sorted(p for p in root.rglob("part_*.jsonl") if "instruction_format" not in p.name)
    if parts:
        return parts
    return sorted(root.rglob("dataset.jsonl"))


def _iter_jsonl_with_stats(path: Path) -> tuple[list[dict[str, Any]], int]:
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
                print(
                    f"[WARN] Skipping malformed JSON in {path}:{line_no}: {exc}",
                    file=sys.stderr,
                )
                continue
            if isinstance(obj, dict):
                rows.append(obj)
            else:
                malformed += 1
    return rows, malformed


def _iter_jsonl(path: Path) -> list[dict[str, Any]]:
    rows, _ = _iter_jsonl_with_stats(path)
    return rows


def _collect_source_roots(input_dir: Path, temp_dir: Path) -> list[Path]:
    """Extract any *.zip files inside input_dir into temp_dir and include existing directories."""
    roots: list[Path] = []
    zips = sorted(input_dir.glob("*.zip"))
    for z_idx, zpath in enumerate(zips):
        extract_to = temp_dir / f"zip_{z_idx}_{zpath.stem}"
        extract_to.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zpath, "r") as zf:
            zf.extractall(extract_to)
        roots.append(extract_to)

    for child in sorted(input_dir.iterdir()):
        if child.is_dir() and child.name != "merged_20k":
            if any(child.rglob("*.jsonl")):
                roots.append(child)

    if not roots and any(input_dir.rglob("*.jsonl")):
        roots.append(input_dir)
    return roots


def _select_preferred_data_dirs(root: Path) -> list[Path]:
    """Prefer `final_dataset/` directories per job over intermediate `batch_*` directories."""
    all_dirs = sorted(
        {p.parent for p in root.rglob("*.jsonl") if "instruction_format" not in p.name}
    )
    final_dirs = [d for d in all_dirs if d.name == "final_dataset"]
    if not final_dirs:
        return all_dirs
    final_job_roots = {d.parent for d in final_dirs}
    selected = list(final_dirs)
    for d in all_dirs:
        if d.name != "final_dataset" and d.parent not in final_job_roots:
            selected.append(d)
    return sorted(selected)


def _read_completed_records_from_db(db_path: Path) -> list[dict[str, Any]]:
    """Load completed records directly from a DistillKit SQLite DB when JSONL isn't exported yet."""
    if not db_path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with sqlite3.connect(db_path, timeout=10.0) as conn:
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
                    "domain": job_domains.get(
                        r["job_id"], "cisa_known_exploited_vulnerabilities_incident_triage"
                    ),
                    "batch": r["batch_number"],
                    "set": r["set_number"],
                    "question": r["question"],
                    "answer": r["answer"],
                    "difficulty": r["difficulty"],
                    "question_type": r["question_type"],
                    "teacher_model": r["teacher_model"],
                    "status": "COMPLETED",
                    "retry_count": r["retry_count"],
                    "error_message": r["error_message"],
                    "source_reference": r["source_reference"],
                    "created_at": r["created_at"],
                }
            )
    return rows


def _to_dataset_record(row: dict[str, Any], new_id: str) -> DatasetRecord | None:
    """Validate and normalize a raw row dict into a DatasetRecord; return None if corrupt/incomplete."""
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
        domain=str(row.get("domain", "cisa_known_exploited_vulnerabilities_incident_triage")),
        batch=batch_num,
        set=set_num,
        question=q_text,
        answer=a_text,
        difficulty=str(row.get("difficulty", "intermediate")).strip().lower() or "intermediate",
        question_type=str(row.get("question_type", row.get("type", "technical"))).strip().lower()
        or "technical",
        teacher_model=str(row.get("teacher_model", "Qwen/Qwen3-8B-AWQ")),
        status=RecordStatus.COMPLETED,
        retry_count=retry_cnt,
        error_message=None,
        source_reference=row.get("source_reference"),
        created_at=created_at,
    )


def _merge_from_roots(
    *,
    named_roots: list[tuple[str, Path]],
    db_sources: list[tuple[str, Path]],
    output_dir: Path,
    input_label: str,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    seen_norm: set[str] = set()
    kept_records: list[DatasetRecord] = []
    kept_raw_by_norm: dict[str, str] = {}
    raw_total = 0
    dup_removed = 0
    empty_removed = 0
    incomplete_removed = 0
    malformed_skipped = 0
    source_files_count = 0
    source_breakdown: dict[str, dict[str, int]] = {}

    def _consume_row(source_name: str, row: dict[str, Any]) -> None:
        nonlocal raw_total, dup_removed, empty_removed, incomplete_removed
        bucket = source_breakdown.setdefault(
            source_name, {"raw": 0, "kept": 0, "duplicates": 0, "rejected": 0}
        )
        raw_total += 1
        bucket["raw"] += 1

        q_text = str(row.get("question", "")).strip()
        norm = normalize_question_text(q_text)
        if not norm:
            empty_removed += 1
            bucket["rejected"] += 1
            return

        candidate_id = f"kev_{len(kept_records) + 1:06d}"
        rec = _to_dataset_record(row, candidate_id)
        if rec is None:
            incomplete_removed += 1
            bucket["rejected"] += 1
            return

        if norm in seen_norm:
            dup_removed += 1
            bucket["duplicates"] += 1
            return

        seen_norm.add(norm)
        kept_raw_by_norm[norm] = candidate_id
        kept_records.append(rec)
        bucket["kept"] += 1

    # Pass 1a: JSONL files from zips / directories
    for source_name, root in named_roots:
        for sdir in _select_preferred_data_dirs(root):
            for df in _discover_jsonl_files(sdir, instruction=False):
                source_files_count += 1
                rows, malformed = _iter_jsonl_with_stats(df)
                malformed_skipped += malformed
                for row in rows:
                    _consume_row(source_name, row)

    # Pass 1b: SQLite DB fallback sources (e.g. .distillkit_groq/shard_1/distillkit.db)
    for source_name, db_path in db_sources:
        for row in _read_completed_records_from_db(db_path):
            _consume_row(source_name, row)

    # Pass 2: Collect instruction_format*.jsonl and align to kept sequential IDs
    instr_by_id: dict[str, dict[str, Any]] = {}
    for _source_name, root in named_roots:
        sub_instr_dirs = sorted(
            {p.parent for p in root.rglob("instruction_format*.jsonl")}
        )
        for sdir in sub_instr_dirs:
            for inf in _discover_jsonl_files(sdir, instruction=True):
                for row in _iter_jsonl(inf):
                    q_text = str(row.get("instruction") or row.get("question") or "").strip()
                    norm = normalize_question_text(q_text)
                    if norm in kept_raw_by_norm:
                        seq_id = kept_raw_by_norm[norm]
                        if seq_id not in instr_by_id:
                            row_copy = dict(row)
                            row_copy["id"] = seq_id
                            instr_by_id[seq_id] = row_copy

    dataset_path = output_dir / "dataset.jsonl"
    instr_path = output_dir / "instruction_format.jsonl"
    stats_path = output_dir / "statistics.json"

    with dataset_path.open("w", encoding="utf-8") as dfh:
        for rec in kept_records:
            dfh.write(rec.model_dump_json() + "\n")

    with instr_path.open("w", encoding="utf-8") as ifh:
        for rec in kept_records:
            if rec.id in instr_by_id:
                row = instr_by_id[rec.id]
            else:
                row = {
                    "id": rec.id,
                    "instruction": rec.question,
                    "input": "",
                    "output": rec.answer,
                    "source_reference": rec.source_reference,
                    "difficulty": rec.difficulty,
                    "question_type": rec.question_type,
                }
            ifh.write(json.dumps(row, ensure_ascii=False) + "\n")

    validator = DatasetValidator()
    report = validator.validate_records(kept_records)

    diff_counts = Counter(r.difficulty for r in kept_records)
    type_counts = Counter(r.question_type for r in kept_records)
    model_counts = Counter(r.teacher_model for r in kept_records)
    avg_answer_len = (
        round(sum(len(r.answer) for r in kept_records) / len(kept_records), 2)
        if kept_records
        else 0.0
    )

    stats: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "input_dir": input_label,
        "output_dir": str(output_dir),
        "source_jsonl_files_merged": source_files_count,
        "raw_records_seen": raw_total,
        "malformed_json_skipped": malformed_skipped,
        "duplicate_questions_removed": dup_removed,
        "empty_questions_removed": empty_removed,
        "incomplete_or_failed_skipped": incomplete_removed,
        "total_merged_records": len(kept_records),
        "average_answer_length_chars": avg_answer_len,
        "source_breakdown": source_breakdown,
        "difficulty_distribution": dict(sorted(diff_counts.items())),
        "question_type_distribution": dict(sorted(type_counts.items())),
        "teacher_models": dict(sorted(model_counts.items())),
        "validation": {
            "passed": report.invalid_records == 0 and report.duplicate_questions == 0,
            "total_records": report.total_records,
            "valid_records": report.valid_records,
            "invalid_records": report.invalid_records,
            "duplicate_ids": report.duplicate_ids,
            "duplicate_questions": report.duplicate_questions,
            "error_count": sum(1 for i in report.issues if i.severity == "error"),
            "warning_count": sum(1 for i in report.issues if i.severity == "warning"),
        },
        "artifacts": {
            "dataset_jsonl": str(dataset_path),
            "instruction_format_jsonl": str(instr_path),
            "statistics_json": str(stats_path),
        },
    }
    stats_path.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    return stats


def merge_shards(input_dir: Path, output_dir: Path) -> dict[str, Any]:
    """Merge shard zips/dirs in input_dir into output_dir with dedup and validation."""
    if not input_dir.exists():
        raise FileNotFoundError(f"Input directory does not exist: {input_dir}")

    with tempfile.TemporaryDirectory(prefix="distillkit_merge_") as td:
        temp_root = Path(td)
        roots = _collect_source_roots(input_dir, temp_root)
        if not roots:
            raise RuntimeError(f"No shard zips or JSONL directories found in {input_dir}")
        named_roots = [(f"source_{i}", r) for i, r in enumerate(roots)]
        return _merge_from_roots(
            named_roots=named_roots,
            db_sources=[],
            output_dir=output_dir,
            input_label=str(input_dir),
        )


def merge_all_sources(
    *,
    kaggle_dir: Path = REPO_ROOT / "kaggle_outputs",
    groq_db_dir: Path = REPO_ROOT / ".distillkit_groq" / "shard_1",
    groq_output_dir: Path = REPO_ROOT / "generated_datasets_groq" / "shard_1",
    pool_dir: Path = REPO_ROOT / "generated_datasets_pool",
    gap_pool_dir: Path = REPO_ROOT / "generated_datasets_gap_api",
    output_dir: Path = REPO_ROOT / "merged_20k",
) -> dict[str, Any]:
    """Merge Kaggle/Colab zips, Groq shard_1, pool chunks, and gap API chunks into merged_20k."""
    named_roots: list[tuple[str, Path]] = []
    db_sources: list[tuple[str, Path]] = []

    with tempfile.TemporaryDirectory(prefix="distillkit_merge_all_") as td:
        temp_root = Path(td)
        if kaggle_dir.exists():
            for idx, r in enumerate(_collect_source_roots(kaggle_dir, temp_root)):
                if any(r.rglob("*.jsonl")):
                    named_roots.append((f"kaggle_{idx}", r))
                else:
                    for db_p in sorted(r.rglob("distillkit.db")):
                        db_sources.append((f"kaggle_{idx}_db", db_p))

        if groq_output_dir.exists() and any(groq_output_dir.rglob("*.jsonl")):
            named_roots.append(("groq_shard_1", groq_output_dir))

        groq_db = groq_db_dir / "distillkit.db"
        if groq_db.exists():
            db_sources.append(("groq_shard_1", groq_db))

        if pool_dir.exists() and any(pool_dir.rglob("*.jsonl")):
            named_roots.append(("pool_chunks", pool_dir))

        if (
            gap_pool_dir.exists()
            and gap_pool_dir.resolve() != pool_dir.resolve()
            and any(gap_pool_dir.rglob("*.jsonl"))
        ):
            named_roots.append(("gap_api_chunks", gap_pool_dir))

        if not named_roots and not db_sources:
            raise RuntimeError(
                "No Kaggle/Colab zips, Groq shard_1 DB, pool JSONL chunks, or gap API chunks found to merge."
            )

        return _merge_from_roots(
            named_roots=named_roots,
            db_sources=db_sources,
            output_dir=output_dir,
            input_label=(
                f"kaggle={kaggle_dir}, groq={groq_db_dir}, pool={pool_dir}, gap_pool={gap_pool_dir}"
            ),
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Merge Kaggle/Colab zips, Groq shard_1, pool outputs, and gap API outputs into merged_20k."
    )
    parser.add_argument(
        "input_dir",
        nargs="?",
        type=Path,
        default=None,
        help="Optional single input directory (omit to merge all 4 default sources).",
    )
    parser.add_argument(
        "--kaggle-dir",
        type=Path,
        default=REPO_ROOT / "kaggle_outputs",
    )
    parser.add_argument(
        "--groq-db-dir",
        type=Path,
        default=REPO_ROOT / ".distillkit_groq" / "shard_1",
    )
    parser.add_argument(
        "--groq-output-dir",
        type=Path,
        default=REPO_ROOT / "generated_datasets_groq" / "shard_1",
    )
    parser.add_argument(
        "--pool-dir",
        type=Path,
        default=REPO_ROOT / "generated_datasets_pool",
    )
    parser.add_argument(
        "--gap-pool-dir",
        type=Path,
        default=REPO_ROOT / "generated_datasets_gap_api",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "merged_20k",
        help="Output directory for merged dataset.jsonl, instruction_format.jsonl, and statistics.json.",
    )
    args = parser.parse_args(argv)
    if args.input_dir is not None:
        stats = merge_shards(args.input_dir, args.output_dir)
    else:
        stats = merge_all_sources(
            kaggle_dir=args.kaggle_dir,
            groq_db_dir=args.groq_db_dir,
            groq_output_dir=args.groq_output_dir,
            pool_dir=args.pool_dir,
            gap_pool_dir=args.gap_pool_dir,
            output_dir=args.output_dir,
        )
    print(json.dumps(stats, indent=2))
    return 0 if stats["validation"]["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
