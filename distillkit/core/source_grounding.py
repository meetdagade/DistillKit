"""Local source file loading, CISA KEV CSV normalization, and context slicing."""

from __future__ import annotations

import csv
import itertools
import json
import re
from collections import deque
from collections.abc import Iterator, Sequence
from pathlib import Path

from pydantic import BaseModel, Field

from distillkit.core.exceptions import ConfigurationError

_SEE_URL_IN_NOTES_RE = re.compile(r"\(\s*see\s+url\s+in\s+notes\s*\)", re.IGNORECASE)
_URL_RE = re.compile(r"https?://\S+", re.IGNORECASE)
_CVE_RE = re.compile(r"CVE-\d{4}-\d{4,}", re.IGNORECASE)
_WHITESPACE_RE = re.compile(r"\s+")

_KEV_REQUIRED_COLUMNS = {"cveID", "vulnerabilityName", "shortDescription"}
_SUPPORTED_CORPUS_SUFFIXES = {".csv", ".jsonl", ".json", ".md", ".markdown", ".txt"}


class SourceChunk(BaseModel):
    """A normalized source record ready to inject into generation prompts."""

    source_reference: str = Field(min_length=1)
    content: str = Field(min_length=1)
    metadata: dict[str, str] = Field(default_factory=dict)


def clean_kev_text(value: str | None) -> str:
    """Strip redundant URL boilerplate while preserving substantive policy text."""
    if not value:
        return ""
    cleaned = _SEE_URL_IN_NOTES_RE.sub("", value)
    cleaned = _URL_RE.sub("", cleaned)
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()
    cleaned = re.sub(r"\s+([.,;:])", r"\1", cleaned)
    return cleaned


def is_kev_csv_columns(fieldnames: Sequence[str] | None) -> bool:
    """Return True when CSV headers match the CISA KEV schema."""
    if not fieldnames:
        return False
    return _KEV_REQUIRED_COLUMNS.issubset(set(fieldnames))


def format_kev_row(row: dict[str, str]) -> SourceChunk:
    """Extract and normalize a CISA KEV CSV row into a concise prompt context chunk."""
    cve_id = (row.get("cveID") or "").strip() or "UNKNOWN-CVE"
    vendor = clean_kev_text(row.get("vendorProject")) or "Unknown"
    product = clean_kev_text(row.get("product")) or "Unknown"
    vuln_name = clean_kev_text(row.get("vulnerabilityName")) or "Unknown"
    short_desc = clean_kev_text(row.get("shortDescription")) or "Not provided"
    required_action = clean_kev_text(row.get("requiredAction")) or "Not provided"
    due_date = (row.get("dueDate") or "").strip() or "Not specified"
    ransomware = (row.get("knownRansomwareCampaignUse") or "").strip() or "Unknown"
    forensic_triage = (row.get("forensicTriage") or "").strip() or "Not specified"
    cwes = clean_kev_text(row.get("cwes")) or "Not specified"

    lines = [
        f"CVE ID: {cve_id}",
        f"Vendor/Project: {vendor}",
        f"Product: {product}",
        f"Vulnerability Name: {vuln_name}",
        f"CWEs: {cwes}",
        f"Due Date: {due_date}",
        f"Known Ransomware Campaign Use: {ransomware}",
        f"Forensic Triage Required: {forensic_triage}",
        f"Short Description: {short_desc}",
        f"Required Action: {required_action}",
    ]
    return SourceChunk(
        source_reference=cve_id,
        content="\n".join(lines),
        metadata={
            "cveID": cve_id,
            "vendorProject": vendor,
            "product": product,
            "dueDate": due_date,
            "knownRansomwareCampaignUse": ransomware,
            "forensicTriage": forensic_triage,
            "cwes": cwes,
        },
    )


def _format_generic_mapping(row: dict[str, object], index: int) -> SourceChunk:
    ref = ""
    for key in ("source_reference", "cveID", "cve_id", "id", "title", "name"):
        val = row.get(key)
        if val is not None and str(val).strip():
            ref = str(val).strip()
            break
    if not ref:
        ref = f"record_{index:04d}"

    lines = [
        f"{k}: {clean_kev_text(str(v))}"
        for k, v in row.items()
        if v is not None and str(v).strip()
    ]
    content = "\n".join(lines) or ref
    return SourceChunk(source_reference=ref, content=content)


def _detect_encoding(path: Path) -> str:
    """Detect a working text encoding for a file without loading the full file into memory."""
    sample = path.read_bytes()[:65536]
    for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            sample.decode(encoding)
            return encoding
        except UnicodeDecodeError:
            continue
    raise ConfigurationError(f"Unable to decode source file {path} as text.")


def _format_json_item(item: object, index: int, path: Path) -> SourceChunk:
    if not isinstance(item, dict):
        return SourceChunk(source_reference=f"{path.name}#item_{index:04d}", content=str(item))

    # NVD CVE 2.0 vulnerability wrapper: {"cve": {"id": "CVE-...", "descriptions": [...], ...}}
    if isinstance(item.get("cve"), dict):
        cve_obj = item["cve"]
        cve_id = str(cve_obj.get("id") or f"nvd_{index:04d}").strip()
        descs = cve_obj.get("descriptions") or []
        en_desc = next(
            (d.get("value", "") for d in descs if isinstance(d, dict) and d.get("lang") == "en"),
            "",
        )
        weaknesses = []
        for w in cve_obj.get("weaknesses") or []:
            if isinstance(w, dict):
                for wd in w.get("description") or []:
                    if isinstance(wd, dict) and wd.get("value"):
                        weaknesses.append(str(wd["value"]))
        lines = [f"CVE ID: {cve_id}"]
        if weaknesses:
            lines.append(f"CWEs: {', '.join(dict.fromkeys(weaknesses))}")
        if en_desc:
            lines.append(f"Description: {clean_kev_text(str(en_desc))}")
        return SourceChunk(source_reference=cve_id, content="\n".join(lines), metadata={"cveID": cve_id})

    # MITRE ATT&CK STIX object
    if item.get("type") in {"attack-pattern", "course-of-action", "intrusion-set", "malware", "tool"}:
        ext_id = ""
        for ext in item.get("external_references") or []:
            if isinstance(ext, dict) and ext.get("external_id"):
                ext_id = str(ext["external_id"]).strip()
                break
        ref = ext_id or str(item.get("name") or item.get("id") or f"{path.name}#{index:04d}")
        lines = [f"ATT&CK ID: {ref}"]
        if item.get("name"):
            lines.append(f"Name: {item['name']}")
        if item.get("type"):
            lines.append(f"Type: {item['type']}")
        if item.get("description"):
            lines.append(f"Description: {clean_kev_text(str(item['description']))[:2000]}")
        return SourceChunk(source_reference=ref, content="\n".join(lines))

    if is_kev_csv_columns(list(item.keys())):
        return format_kev_row({k: str(v or "") for k, v in item.items()})
    return _format_generic_mapping(item, index)


def resolve_source_paths(
    *,
    source_file: str | Path | None = None,
    source_files: Sequence[str | Path] | None = None,
    source_dir: str | Path | None = None,
) -> list[Path]:
    """Resolve and deduplicate local source file paths from single file, list, and/or directory."""
    candidates: list[Path] = []
    if source_file:
        p = Path(source_file).expanduser()
        if not p.exists() or not p.is_file():
            raise ConfigurationError(f"Source file not found: {p}")
        candidates.append(p)
    if source_files:
        for item in source_files:
            p = Path(item).expanduser()
            if not p.exists() or not p.is_file():
                raise ConfigurationError(f"Source file not found: {p}")
            candidates.append(p)
    if source_dir:
        d = Path(source_dir).expanduser()
        if not d.exists() or not d.is_dir():
            raise ConfigurationError(f"Source directory not found: {d}")
        dir_files = sorted(
            p
            for p in d.rglob("*")
            if p.is_file() and p.suffix.lower() in _SUPPORTED_CORPUS_SUFFIXES
        )
        if not dir_files:
            raise ConfigurationError(
                f"No supported source files ({', '.join(sorted(_SUPPORTED_CORPUS_SUFFIXES))}) found in {d}."
            )
        candidates.extend(dir_files)

    seen: set[Path] = set()
    resolved: list[Path] = []
    for p in candidates:
        rp = p.resolve()
        if rp not in seen:
            seen.add(rp)
            resolved.append(rp)
    if not resolved:
        raise ConfigurationError("No source files configured.")
    return resolved


def iter_file_chunks(path: Path) -> Iterator[SourceChunk]:
    """Stream normalized SourceChunk records from a single CSV, JSONL, JSON, MD, or text file."""
    suffix = path.suffix.lower()
    encoding = _detect_encoding(path)

    if suffix == ".csv":
        with path.open("r", encoding=encoding, newline="") as handle:
            reader = csv.DictReader(handle)
            kev_mode = is_kev_csv_columns(reader.fieldnames)
            for idx, row in enumerate(reader, start=1):
                clean_row = {k: (v or "") for k, v in row.items() if k is not None}
                if not any(v.strip() for v in clean_row.values()):
                    continue
                yield (
                    format_kev_row(clean_row)
                    if kev_mode
                    else _format_generic_mapping(clean_row, idx)
                )
        return

    if suffix == ".jsonl":
        with path.open("r", encoding=encoding) as handle:
            for idx, line in enumerate(handle, start=1):
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    obj = json.loads(stripped)
                except json.JSONDecodeError as exc:
                    raise ConfigurationError(
                        f"Invalid JSONL at line {idx} in {path}: {exc}"
                    ) from exc
                yield _format_json_item(obj, idx, path)
        return

    if suffix == ".json":
        try:
            with path.open("r", encoding=encoding) as handle:
                payload = json.load(handle)
        except json.JSONDecodeError as exc:
            raise ConfigurationError(f"Invalid JSON in source file {path}: {exc}") from exc
        items: list[object]
        if isinstance(payload, list):
            items = payload
        elif isinstance(payload, dict) and isinstance(payload.get("records"), list):
            items = payload["records"]
        elif isinstance(payload, dict) and isinstance(payload.get("vulnerabilities"), list):
            items = payload["vulnerabilities"]
        elif isinstance(payload, dict) and isinstance(payload.get("objects"), list):
            items = payload["objects"]
        elif isinstance(payload, dict):
            items = [payload]
        else:
            raise ConfigurationError(f"Unsupported JSON structure in {path}.")
        for idx, item in enumerate(items, start=1):
            yield _format_json_item(item, idx, path)
        return

    # Markdown / plain text: stream section/paragraph chunks without reading entire huge files at once
    buf: list[str] = []
    buf_has_body = False
    buf_len = 0
    chunk_idx = 0
    current_heading = ""
    with path.open("r", encoding=encoding) as handle:
        for raw_line in handle:
            line = raw_line.rstrip("\r\n")
            stripped = line.strip()
            is_heading = stripped.startswith("#")
            should_flush = (
                (not stripped and buf and buf_has_body)
                or (is_heading and buf and buf_has_body)
                or (buf_len >= 1800 and buf)
            )
            if should_flush:
                chunk_idx += 1
                text_block = "\n".join(buf).strip()
                if text_block:
                    ref_tag = current_heading or f"chunk_{chunk_idx:04d}"
                    yield SourceChunk(
                        source_reference=f"{path.name}#{ref_tag}",
                        content=text_block,
                    )
                buf = []
                buf_has_body = False
                buf_len = 0
            if is_heading:
                slug = re.sub(
                    r"[^a-zA-Z0-9_-]+", "-", stripped.lstrip("#").strip()
                ).strip("-").lower()
                current_heading = slug[:48] if slug else f"chunk_{chunk_idx + 1:04d}"
            if stripped:
                buf.append(line)
                if not is_heading:
                    buf_has_body = True
                buf_len += len(line) + 1
        if buf:
            chunk_idx += 1
            text_block = "\n".join(buf).strip()
            if text_block:
                ref_tag = current_heading or f"chunk_{chunk_idx:04d}"
                yield SourceChunk(
                    source_reference=f"{path.name}#{ref_tag}",
                    content=text_block,
                )


def iter_source_chunks(
    *,
    source_file: str | Path | None = None,
    source_files: Sequence[str | Path] | None = None,
    source_dir: str | Path | None = None,
) -> Iterator[SourceChunk]:
    """Stream normalized SourceChunk records across one or more files/directories."""
    paths = resolve_source_paths(
        source_file=source_file,
        source_files=source_files,
        source_dir=source_dir,
    )
    for path in paths:
        yield from iter_file_chunks(path)


class StreamingSourceCorpus:
    """O(1)-RAM streaming multi-corpus source context provider with cyclic wrap-around."""

    def __init__(
        self,
        *,
        source_file: str | Path | None = None,
        source_files: Sequence[str | Path] | None = None,
        source_dir: str | Path | None = None,
    ) -> None:
        self.paths = resolve_source_paths(
            source_file=source_file,
            source_files=source_files,
            source_dir=source_dir,
        )
        self.total_chunks = sum(1 for _ in self._iter_all())
        if self.total_chunks == 0:
            raise ConfigurationError("No source records found in configured source corpus.")
        self._cursor: Iterator[SourceChunk] | None = None
        self._cursor_pos: int = 0

    def _iter_all(self) -> Iterator[SourceChunk]:
        for path in self.paths:
            yield from iter_file_chunks(path)

    def _reset_cursor(self, target_pos: int) -> None:
        cycle_iter = itertools.cycle(self._iter_all())
        if target_pos > 0:
            deque(itertools.islice(cycle_iter, target_pos), maxlen=0)
        self._cursor = cycle_iter
        self._cursor_pos = target_pos

    def slice_for_set(
        self,
        *,
        batch_number: int,
        set_number: int,
        sets_per_batch: int,
        records_per_set: int,
        source_offset: int = 0,
    ) -> tuple[str, list[str]]:
        """Stream-select `records_per_set` chunks for a given batch/set in O(1) RAM."""
        set_index = max(0, (batch_number - 1) * sets_per_batch + (set_number - 1))
        target_pos = (source_offset + set_index * records_per_set) % self.total_chunks
        if self._cursor is None or target_pos != self._cursor_pos:
            self._reset_cursor(target_pos)
        assert self._cursor is not None
        selected = list(itertools.islice(self._cursor, records_per_set))
        self._cursor_pos = (target_pos + records_per_set) % self.total_chunks
        return _format_selected_chunks(selected)


def _format_selected_chunks(selected: Sequence[SourceChunk]) -> tuple[str, list[str]]:
    if len(selected) == 1:
        context_text = selected[0].content
    else:
        context_text = "\n\n---\n\n".join(
            f"[Record {i}]\n{chunk.content}" for i, chunk in enumerate(selected, start=1)
        )
    refs = [chunk.source_reference for chunk in selected]
    return context_text, refs


def load_source_chunks(source_file: str | Path, *, offset: int = 0) -> list[SourceChunk]:
    """Load and normalize source records from a local CSV, JSONL, JSON, MD, or text file."""
    chunks = list(iter_source_chunks(source_file=source_file))
    if not chunks:
        raise ConfigurationError(f"No source records found in {source_file}.")
    if offset > 0:
        shift = offset % len(chunks)
        if shift:
            chunks = chunks[shift:] + chunks[:shift]
    return chunks


def slice_source_context(
    chunks: Sequence[SourceChunk],
    *,
    batch_number: int,
    set_number: int,
    sets_per_batch: int,
    records_per_set: int,
    source_offset: int = 0,
) -> tuple[str, list[str]]:
    """Select the source chunks for a specific batch/set and format them for prompt injection."""
    if not chunks:
        raise ConfigurationError("Cannot slice source context from an empty chunk list.")
    set_index = max(0, (batch_number - 1) * sets_per_batch + (set_number - 1))
    start = source_offset + set_index * records_per_set
    selected = [chunks[(start + offset) % len(chunks)] for offset in range(records_per_set)]
    return _format_selected_chunks(selected)


def resolve_source_reference(model_ref: str | None, slice_refs: Sequence[str]) -> str | None:
    """Validate/normalize a model-emitted source_reference against the active slice references."""
    if not slice_refs:
        return model_ref.strip() if model_ref and model_ref.strip() else None

    deduped_slice_refs = list(dict.fromkeys(slice_refs))
    fallback = ", ".join(deduped_slice_refs)
    if not model_ref or not model_ref.strip():
        return fallback

    cleaned = model_ref.strip()
    slice_lookup = {ref.upper(): ref for ref in deduped_slice_refs}

    # Check if the model returned one or more exact CVEs/IDs from the slice
    cve_matches = _CVE_RE.findall(cleaned)
    if cve_matches:
        matched = [
            slice_lookup[m.upper()]
            for m in cve_matches
            if m.upper() in slice_lookup
        ]
        if matched:
            return ", ".join(dict.fromkeys(matched))
        return fallback

    # Generic substring/exact match against slice references
    matched_generic = [
        ref for ref in deduped_slice_refs if ref.lower() in cleaned.lower()
    ]
    if matched_generic:
        return ", ".join(matched_generic)
    return fallback
