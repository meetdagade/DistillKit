"""MITRE ATT&CK technique ID format and grounding checks for generated answers.

Generated cybersecurity answers frequently cite ATT&CK techniques. Two
failure modes are cheap to catch deterministically, without a model call:

* malformed IDs -- tokens that look like technique IDs but are not
  ``Txxxx`` or ``Txxxx.xxx`` (for example ``T105``, ``T10599``,
  ``T1059.01`` or lowercase ``t1059``);
* ungrounded IDs -- well-formed IDs that do not appear in the source
  material the answer was supposed to be grounded in (for example a
  hallucinated ``T9999``, or a real technique that was not in the
  retrieved STIX chunks for that record).

Grounding is checked against the IDs carried by the source chunks
themselves -- ``SourceChunk.source_reference``, the ``ATT&CK ID:`` line
that :mod:`distillkit.core.source_grounding` writes for STIX objects, or
``external_references[].external_id`` on raw STIX objects -- not against
every ID merely mentioned inside a chunk description. Revoked or
deprecated STIX objects do not ground an ID.

This module is deterministic and offline: it never downloads the ATT&CK
matrix, so "grounded" always means "present in the provided sources",
never "exists somewhere in ATT&CK". With no sources provided, only the
format check runs.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from pydantic import BaseModel, Field, computed_field

# Canonical technique / sub-technique ID: T1059 or T1059.001.
ATTACK_TECHNIQUE_ID_RE = re.compile(r"^T\d{4}(?:\.\d{3})?$")

# Candidate tokens in free text: anything T-prefixed and numeric enough to
# be an attempted technique ID. Tactic IDs (TA0011), mitigations (M1036),
# software (S0154) and groups (G0016) intentionally do not match: the
# letter after T in TA0011 keeps it out, and the other prefixes differ.
_CANDIDATE_RE = re.compile(r"(?<![A-Za-z0-9])[Tt]\d+(?:\.\d+)*(?![A-Za-z0-9])")

# attack.mitre.org technique URLs encode sub-techniques with a slash:
# https://attack.mitre.org/techniques/T1059/001
_TECHNIQUE_URL_RE = re.compile(
    r"attack\.mitre\.org/techniques/([Tt]\d+(?:/\d+)?)(?![A-Za-z0-9])"
)

# The identity line source_grounding writes for STIX chunks.
_CHUNK_ID_LINE_RE = re.compile(r"^ATT&CK ID:\s*(\S+)\s*$", re.MULTILINE)


class AttackIdIssue(BaseModel):
    """A single ATT&CK ID finding, shaped like ``ValidationIssue``."""

    rule: str  # "attack_id_format" or "attack_id_grounding"
    severity: str = "error"
    technique_id: str
    message: str


class AttackIdCheckResult(BaseModel):
    """Outcome of checking one generated answer."""

    mentioned_ids: list[str] = Field(default_factory=list)
    grounded_ids: list[str] = Field(default_factory=list)
    malformed_ids: list[str] = Field(default_factory=list)
    ungrounded_ids: list[str] = Field(default_factory=list)
    grounding_checked: bool = False
    issues: list[AttackIdIssue] = Field(default_factory=list)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def is_valid(self) -> bool:
        """True when nothing malformed was found and every ID is grounded."""
        return not self.issues


def is_valid_attack_technique_id(value: str) -> bool:
    """Return True for canonical ``Txxxx`` / ``Txxxx.xxx`` IDs only."""
    return bool(ATTACK_TECHNIQUE_ID_RE.match(value.strip()))


def extract_attack_technique_candidates(text: str) -> list[str]:
    """Return attempted technique IDs in order, deduplicated.

    Includes malformed attempts (``T105``, ``t1059.01``) so callers can
    report them; use :func:`extract_attack_technique_ids` for only the
    well-formed ones. ``attack.mitre.org/techniques/T1059/001`` URLs are
    normalized to ``T1059.001``.
    """
    found: list[tuple[int, str]] = []
    url_spans: list[tuple[int, int]] = []
    for match in _TECHNIQUE_URL_RE.finditer(text or ""):
        url_spans.append(match.span())
        found.append((match.start(), match.group(1).replace("/", ".")))
    for match in _CANDIDATE_RE.finditer(text or ""):
        if any(start <= match.start() < end for start, end in url_spans):
            continue  # already captured, normalized, from the URL
        found.append((match.start(), match.group(0)))
    ordered = [token for _, token in sorted(found)]
    return list(dict.fromkeys(ordered))


def extract_attack_technique_ids(text: str) -> list[str]:
    """Return the well-formed technique IDs mentioned in ``text``."""
    return [
        token
        for token in extract_attack_technique_candidates(text)
        if is_valid_attack_technique_id(token)
    ]


def _ids_from_stix_object(obj: Mapping[str, Any]) -> set[str]:
    if obj.get("revoked") or obj.get("x_mitre_deprecated"):
        return set()
    ids: set[str] = set()
    for ext in obj.get("external_references") or []:
        if isinstance(ext, Mapping):
            external_id = str(ext.get("external_id") or "").strip()
            if is_valid_attack_technique_id(external_id):
                ids.add(external_id)
    return ids


def _ids_from_chunk(chunk: Any) -> set[str]:
    """IDs a single source chunk grounds, from its identity fields."""
    if isinstance(chunk, str):
        return {chunk.strip()} if is_valid_attack_technique_id(chunk) else set()
    if isinstance(chunk, Mapping):
        if chunk.get("type") == "attack-pattern" or "external_references" in chunk:
            return _ids_from_stix_object(chunk)
        reference = str(chunk.get("source_reference") or "").strip()
        content = str(chunk.get("content") or "")
    else:  # SourceChunk or any object with the same two attributes
        reference = str(getattr(chunk, "source_reference", "") or "").strip()
        content = str(getattr(chunk, "content", "") or "")
    ids: set[str] = set()
    if is_valid_attack_technique_id(reference):
        ids.add(reference)
    for line_id in _CHUNK_ID_LINE_RE.findall(content):
        if is_valid_attack_technique_id(line_id):
            ids.add(line_id)
    return ids


def attack_ids_from_source_chunks(chunks: Iterable[Any]) -> set[str]:
    """Collect the technique IDs grounded by STIX chunks / STIX objects.

    Accepts ``SourceChunk`` objects, chunk mappings with
    ``source_reference``/``content``, raw STIX ``attack-pattern``
    mappings, and plain ID strings, mixed freely.
    """
    known: set[str] = set()
    for chunk in chunks:
        known.update(_ids_from_chunk(chunk))
    return known


def check_attack_technique_ids(
    text: str,
    *,
    known_ids: Iterable[str] | None = None,
    source_chunks: Iterable[Any] | None = None,
    allow_parent_of_grounded_subtechnique: bool = False,
) -> AttackIdCheckResult:
    """Check technique IDs in a generated answer for format and grounding.

    ``known_ids`` and ``source_chunks`` are unioned when both are given.
    When neither is given, only format is checked and
    ``grounding_checked`` is False. An explicitly empty source set is
    different: grounding runs and every mentioned ID is ungrounded.

    Grounding is exact by default: a chunk for ``T1059`` does not ground
    ``T1059.001``, and vice versa. With
    ``allow_parent_of_grounded_subtechnique=True``, citing the parent
    ``T1059`` is grounded when a sub-technique of it was in the sources
    (the parent necessarily exists); the reverse is never allowed.
    """
    candidates = extract_attack_technique_candidates(text)
    mentioned = [t for t in candidates if is_valid_attack_technique_id(t)]
    malformed = [t for t in candidates if not is_valid_attack_technique_id(t)]

    issues = [
        AttackIdIssue(
            rule="attack_id_format",
            technique_id=token,
            message=(
                f"Malformed ATT&CK technique ID {token!r}; "
                "expected Txxxx or Txxxx.xxx."
            ),
        )
        for token in malformed
    ]

    grounding_checked = known_ids is not None or source_chunks is not None
    grounded: list[str] = []
    ungrounded: list[str] = []
    if grounding_checked:
        known = {str(i).strip() for i in (known_ids or [])}
        known = {i for i in known if is_valid_attack_technique_id(i)}
        if source_chunks is not None:
            known.update(attack_ids_from_source_chunks(source_chunks))
        for technique_id in mentioned:
            parent = technique_id.split(".")[0]
            if technique_id in known or (
                allow_parent_of_grounded_subtechnique
                and "." not in technique_id
                and any(k.startswith(f"{parent}.") for k in known)
            ):
                grounded.append(technique_id)
            else:
                ungrounded.append(technique_id)
                issues.append(
                    AttackIdIssue(
                        rule="attack_id_grounding",
                        technique_id=technique_id,
                        message=(
                            f"ATT&CK technique ID {technique_id!r} is not "
                            "present in the provided source chunks."
                        ),
                    )
                )

    return AttackIdCheckResult(
        mentioned_ids=mentioned,
        grounded_ids=grounded,
        malformed_ids=malformed,
        ungrounded_ids=ungrounded,
        grounding_checked=grounding_checked,
        issues=issues,
    )


def attack_id_validation_issues(
    record_id: str,
    answer: str,
    *,
    known_ids: Iterable[str] | None = None,
    source_chunks: Sequence[Any] | None = None,
    allow_parent_of_grounded_subtechnique: bool = False,
) -> list[Any]:
    """Return findings as ``ValidationIssue`` objects for a dataset record.

    Lets ``DatasetValidator`` (or any caller building a
    ``ValidationReport``) merge these findings with its own issues
    without this module importing the dataset validator at load time.
    """
    from distillkit.validators.dataset_validator import ValidationIssue

    result = check_attack_technique_ids(
        answer,
        known_ids=known_ids,
        source_chunks=source_chunks,
        allow_parent_of_grounded_subtechnique=(
            allow_parent_of_grounded_subtechnique
        ),
    )
    return [
        ValidationIssue(
            record_id=record_id,
            rule=issue.rule,
            severity=issue.severity,
            message=issue.message,
        )
        for issue in result.issues
    ]
