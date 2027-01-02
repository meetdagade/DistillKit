"""Tests for the ATT&CK technique ID format & grounding check (issue #22)."""

from distillkit.core.source_grounding import SourceChunk
from distillkit.validators.attack_id import (
    attack_id_validation_issues,
    attack_ids_from_source_chunks,
    check_attack_technique_ids,
    extract_attack_technique_ids,
    is_valid_attack_technique_id,
)

# STIX chunks exactly as source_grounding formats attack-pattern objects:
# source_reference is the external_id, content starts with "ATT&CK ID: ...".
POWERSHELL_CHUNK = SourceChunk(
    source_reference="T1059.001",
    content=(
        "ATT&CK ID: T1059.001\n"
        "Name: PowerShell\n"
        "Type: attack-pattern\n"
        "Description: Adversaries may abuse PowerShell commands and scripts."
    ),
)
VALID_ACCOUNTS_CHUNK = SourceChunk(
    source_reference="T1078",
    content=(
        "ATT&CK ID: T1078\n"
        "Name: Valid Accounts\n"
        "Type: attack-pattern\n"
        "Description: Adversaries may obtain and abuse credentials. "
        "Often combined with T1059 in the wild."
    ),
)
# Raw STIX object, before source_grounding normalization.
RAW_STIX_PHISHING = {
    "type": "attack-pattern",
    "id": "attack-pattern--example",
    "name": "Phishing",
    "external_references": [
        {"source_name": "mitre-attack", "external_id": "T1566"},
    ],
}
REVOKED_STIX = {
    "type": "attack-pattern",
    "name": "Old Technique",
    "revoked": True,
    "external_references": [
        {"source_name": "mitre-attack", "external_id": "T1064"},
    ],
}

SOURCE_CHUNKS = [POWERSHELL_CHUNK, VALID_ACCOUNTS_CHUNK, RAW_STIX_PHISHING]


def test_valid_id_shapes():
    assert is_valid_attack_technique_id("T1059")
    assert is_valid_attack_technique_id("T1059.001")
    for bad in ["T105", "T10599", "T1059.01", "T1059.0011", "t1059", "TA0011", ""]:
        assert not is_valid_attack_technique_id(bad), bad


def test_grounded_answer_passes():
    result = check_attack_technique_ids(
        "The actor used PowerShell (T1059.001), valid accounts (T1078) "
        "and phishing (T1566).",
        source_chunks=SOURCE_CHUNKS,
    )
    assert result.is_valid
    assert result.grounding_checked
    assert result.mentioned_ids == ["T1059.001", "T1078", "T1566"]
    assert result.grounded_ids == result.mentioned_ids
    assert result.ungrounded_ids == []
    assert result.issues == []


def test_hallucinated_id_is_ungrounded():
    result = check_attack_technique_ids(
        "This maps to T9999 and also to T1059.001.",
        source_chunks=SOURCE_CHUNKS,
    )
    assert not result.is_valid
    assert result.ungrounded_ids == ["T9999"]
    assert result.grounded_ids == ["T1059.001"]
    assert [i.rule for i in result.issues] == ["attack_id_grounding"]


def test_real_but_not_in_sources_is_ungrounded():
    # T1003 is a real technique, but it was not in this record's sources.
    result = check_attack_technique_ids(
        "Credential dumping (T1003) followed.",
        source_chunks=SOURCE_CHUNKS,
    )
    assert result.ungrounded_ids == ["T1003"]


def test_id_only_mentioned_in_chunk_description_does_not_ground():
    # T1059 appears inside the T1078 chunk description, but no chunk's
    # own identity is T1059, so citing it is not grounded.
    result = check_attack_technique_ids(
        "Command interpreter abuse (T1059).",
        source_chunks=[VALID_ACCOUNTS_CHUNK],
    )
    assert result.ungrounded_ids == ["T1059"]


def test_malformed_ids_are_format_errors():
    result = check_attack_technique_ids(
        "See T105, T10599, T1059.01 and t1078 for details.",
        source_chunks=SOURCE_CHUNKS,
    )
    assert result.malformed_ids == ["T105", "T10599", "T1059.01", "t1078"]
    assert result.mentioned_ids == []
    assert {i.rule for i in result.issues} == {"attack_id_format"}
    assert not result.is_valid


def test_non_technique_ids_are_ignored():
    result = check_attack_technique_ids(
        "Tactic TA0011, mitigation M1036, software S0154, group G0016, "
        "and CVE-2024-12345 are not technique citations.",
        source_chunks=SOURCE_CHUNKS,
    )
    assert result.is_valid
    assert result.mentioned_ids == []
    assert result.malformed_ids == []


def test_format_only_without_sources():
    result = check_attack_technique_ids("Anything about T9999 or T105?")
    assert not result.grounding_checked
    assert result.mentioned_ids == ["T9999"]
    assert result.ungrounded_ids == []
    assert result.malformed_ids == ["T105"]


def test_empty_source_set_grounds_nothing():
    result = check_attack_technique_ids("T1059.001", source_chunks=[])
    assert result.grounding_checked
    assert result.ungrounded_ids == ["T1059.001"]


def test_parent_grounding_is_opt_in_and_one_way():
    strict = check_attack_technique_ids("T1059", source_chunks=SOURCE_CHUNKS)
    assert strict.ungrounded_ids == ["T1059"]

    lenient = check_attack_technique_ids(
        "T1059",
        source_chunks=SOURCE_CHUNKS,
        allow_parent_of_grounded_subtechnique=True,
    )
    assert lenient.grounded_ids == ["T1059"]

    # The reverse never holds: a parent chunk does not ground a sub-technique.
    reverse = check_attack_technique_ids(
        "T1078.001",
        source_chunks=SOURCE_CHUNKS,
        allow_parent_of_grounded_subtechnique=True,
    )
    assert reverse.ungrounded_ids == ["T1078.001"]


def test_mitre_url_form_is_normalized():
    text = "See https://attack.mitre.org/techniques/T1059/001/ for PowerShell."
    assert extract_attack_technique_ids(text) == ["T1059.001"]
    result = check_attack_technique_ids(text, source_chunks=SOURCE_CHUNKS)
    assert result.is_valid


def test_duplicates_reported_once():
    result = check_attack_technique_ids(
        "T9999, again T9999, and T105 T105.",
        source_chunks=SOURCE_CHUNKS,
    )
    assert result.ungrounded_ids == ["T9999"]
    assert result.malformed_ids == ["T105"]
    assert len(result.issues) == 2


def test_known_ids_and_chunks_are_unioned():
    result = check_attack_technique_ids(
        "T1059.001 plus T1003",
        known_ids={"T1003", "not-an-id"},
        source_chunks=[POWERSHELL_CHUNK],
    )
    assert result.is_valid


def test_revoked_stix_object_does_not_ground():
    assert attack_ids_from_source_chunks([REVOKED_STIX]) == set()
    result = check_attack_technique_ids("T1064", source_chunks=[REVOKED_STIX])
    assert result.ungrounded_ids == ["T1064"]


def test_chunk_id_collection_mixed_inputs():
    known = attack_ids_from_source_chunks(
        [POWERSHELL_CHUNK, RAW_STIX_PHISHING, "T1078", {"source_reference": "x"}]
    )
    assert known == {"T1059.001", "T1566", "T1078"}


def test_validation_issues_bridge():
    issues = attack_id_validation_issues(
        "rec-1",
        "Hallucinated T9999 and malformed T105.",
        source_chunks=SOURCE_CHUNKS,
    )
    assert [(i.record_id, i.rule, i.severity) for i in issues] == [
        ("rec-1", "attack_id_format", "error"),
        ("rec-1", "attack_id_grounding", "error"),
    ]
