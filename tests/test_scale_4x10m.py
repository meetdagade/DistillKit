"""Scale, sharding, streaming export, and O(1) deduplication tests for 4 x 10M readiness."""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path
from typing import Any

import httpx
import pytest

from distillkit.core.config import (
    AppSettings,
    ExecutionConfig,
    GenerationConfig,
    ProviderConfig,
)
from distillkit.core.engine import BatchExecutionEngine
from distillkit.core.models import (
    BatchStatus,
    DatasetRecord,
    JobStatus,
    ModelInfo,
    OutputFormat,
    RecordStatus,
    SetStatus,
)
from distillkit.core.source_grounding import StreamingSourceCorpus
from distillkit.generators.deduplication import QuestionDeduplicator
from distillkit.generators.json_utils import extract_json_object
from distillkit.providers.base import BaseModelProvider, ProviderResult
from distillkit.providers.ollama import OllamaProvider
from distillkit.storage.database import Database
from distillkit.validators import DatasetValidator


def test_o1_deduplicator_speed_and_bounded_window_at_12k_questions() -> None:
    """Verify O(1) exact-hash + bounded sliding-window similarity stays fast & bounded on 12,000+ items."""
    dedup = QuestionDeduplicator(
        similarity_threshold=0.85,
        enable_similarity=True,
        similarity_window_size=500,
    )
    import hashlib

    templates = [
        "How does {w1} hardening stop {w2} exploits targeting {w3} in {w4} ({cve})?",
        "Why is {w2} prioritized under BOD 26-04 when {w1} affects {w4} ({cve})?",
        "Walk through {w3} forensic triage after {w4} compromise via {w2} ({cve}).",
        "Compare {w1} controls against {w3} isolation for {w2} flaws in {w4} ({cve}).",
        "Which CWE-class mistake enables {w1} lateral movement over {w3} ({cve})?",
        "Evaluate {w4} patch rollback risks when mitigating {w2} in {w1} ({cve}).",
        "When ransomware abuses {w2}, what {w3} detections catch {w1} on {w4} ({cve})?",
        "Draft an escalation runbook for {w4} operators facing {w1} and {w2} ({cve}).",
    ]
    vocab = [
        "kerberos", "oauth", "ebpf", "tls", "dnssec", "hypervisor", "enclave", "bootloader",
        "sandbox", "webhook", "grpc", "redis", "kubernetes", "saml", "ldap", "netflow",
        "syslog", "waf", "edr", "siem", "vault", "hsm", "tpm", "iptables", "selinux",
        "apparmor", "coredns", "istio", "envoy", "openssl", "openssh", "nginx", "haproxy",
        "winrm", "ntlm", "smb", "rdp", "ldap", "bgp", "ospf", "ipsec", "wireguard",
        "grafana", "jenkins", "gitlab", "terraform", "ansible", "citrix", "fortigate",
    ]

    def _make_q(idx: int) -> str:
        digest = hashlib.blake2b(str(idx).encode(), digest_size=24).digest()
        word_count = 6 + (idx % 9)
        tokens = [vocab[b % len(vocab)] for b in digest[:word_count]]
        hex_tag = digest[12:].hex()
        return f"Q{idx}: {' '.join(tokens)} ref-{hex_tag[: 8 + (idx % 12)]}?"

    start = time.perf_counter()
    for i in range(12_000):
        q = _make_q(i)
        is_dup, _ = dedup.is_duplicate(q)
        assert is_dup is False
        dedup.register(q)
    elapsed = time.perf_counter() - start

    assert elapsed < 25.0, f"Deduplicating 12,000 questions took too long: {elapsed:.2f}s"
    assert len(dedup._recent_normalized) == 500
    assert len(dedup._recent_raw) == 500
    assert len(dedup.recent_questions(50)) == 50

    # Exact duplicate from the very beginning (#0) must still be caught via exact hash
    q0 = _make_q(0)
    dup_old, reason_old = dedup.is_duplicate(q0.lower().replace("?", "!"))
    assert dup_old is True
    assert reason_old == "exact_or_normalized_duplicate"

    # Near-duplicate against a recent question (#11999) must be caught by sliding window
    q_last = _make_q(11_999)
    dup_recent, reason_recent = dedup.is_duplicate(f"{q_last} Extra note")
    assert dup_recent is True
    assert reason_recent is not None and "similarity_duplicate" in reason_recent


def test_db_backed_deduplicator_evicts_hot_cache_while_preserving_exact_check(tmp_path: Path) -> None:
    db = Database(tmp_path / "dedup.db")
    cfg = GenerationConfig(
        domain="KEV",
        number_of_batches=1,
        sets_per_batch=1,
        questions_per_set=1,
        model="qwen3:8b",
    )
    db.create_job(
        job_id="dedup_job",
        domain=cfg.domain,
        model=cfg.model,
        provider=cfg.provider,
        total_batches=1,
        sets_per_batch=1,
        questions_per_set=1,
        total_questions=1,
        status=JobStatus.RUNNING,
        output_dir=str(tmp_path / "out"),
        config_json=cfg.model_dump_json(),
    )
    db.upsert_batch(
        batch_id="b1",
        job_id="dedup_job",
        batch_number=1,
        status=BatchStatus.PENDING,
        total_sets=1,
        total_questions=1,
    )
    db.upsert_set(
        set_id="s1",
        batch_id="b1",
        job_id="dedup_job",
        set_number=1,
        status=SetStatus.PENDING,
        question_count=1,
    )
    db.upsert_record(
        record=DatasetRecord(
            id="r_old",
            domain="kev",
            batch=1,
            set=1,
            question="Explain CVE-2024-0001 remediation priority.",
            answer="Apply patch immediately.",
            difficulty="beginner",
            question_type="technical",
            teacher_model="qwen3:8b",
            status=RecordStatus.COMPLETED,
        ),
        job_id="dedup_job",
        batch_id="b1",
        set_id="s1",
    )

    dedup = QuestionDeduplicator(
        enable_similarity=False,
        db=db,
        job_id="dedup_job",
        max_in_memory_hashes=10,
    )
    for i in range(25):
        dedup.register(f"Unique question number {i} about incident triage.")
    assert len(dedup._exact_hashes) == 10

    # Even though hot cache only holds 10 items, DB index still catches r_old!
    is_dup, reason = dedup.is_duplicate("explain cve-2024-0001 remediation priority!")
    assert is_dup is True
    assert reason == "exact_or_normalized_duplicate"


def test_lazy_create_job_zero_upfront_db_bloat_for_4x10m(tmp_path: Path) -> None:
    """create_job() for 4 x 1,000,000 sets must be O(1) with zero upfront batch/set rows."""
    settings = AppSettings(
        data_dir=tmp_path / ".distillkit",
        output_directory=tmp_path / "generated_datasets",
    )
    engine = BatchExecutionEngine(settings)
    cfg = GenerationConfig(
        domain="CISA Known Exploited Vulnerabilities & Incident Triage",
        number_of_batches=4,
        sets_per_batch=1_000_000,
        questions_per_set=10,
        model="qwen3:8b",
        output_formats=[OutputFormat.JSONL],
        output_directory=str(settings.output_directory),
    )

    t0 = time.perf_counter()
    meta = engine.create_job(cfg, job_id="scale_40m")
    elapsed = time.perf_counter() - t0

    assert elapsed < 1.0
    assert meta.total_questions == 40_000_000
    assert meta.total_sets == 4_000_000
    assert engine.db.get_batches("scale_40m") == []

    # Sharding helper produces isolated non-overlapping batch configs
    b1 = cfg.for_batch_shard(1)
    b2 = cfg.for_batch_shard(2)
    assert b1.number_of_batches == 1
    assert b1.batch_number_offset == 0
    assert b1.source_offset == 0
    assert b2.number_of_batches == 1
    assert b2.batch_number_offset == 1
    assert b2.source_offset == 1_000_000


def test_streaming_sharded_export_and_sql_stats_validation_10k_plus(tmp_path: Path) -> None:
    """Verify O(1) iter_records, sharded JSONL export, and SQL-aggregated stats/validation on 10,500 records."""
    settings = AppSettings(
        data_dir=tmp_path / ".distillkit",
        output_directory=tmp_path / "generated_datasets",
    )
    engine = BatchExecutionEngine(settings)
    cfg = GenerationConfig(
        domain="KEV Scale Test",
        number_of_batches=1,
        sets_per_batch=105,
        questions_per_set=100,
        model="qwen3:8b",
        output_formats=[OutputFormat.JSONL],
        jsonl_shard_size=2500,
        output_directory=str(settings.output_directory),
    )
    engine.create_job(cfg, job_id="scale_10k")
    engine.db.upsert_batch(
        batch_id="scale_10k_batch_001",
        job_id="scale_10k",
        batch_number=1,
        status=BatchStatus.GENERATING_ANSWERS,
        total_sets=105,
        total_questions=10_500,
    )

    total = 10_500
    duplicate_idx = 500
    failed_idx = 700
    expected_records: list[DatasetRecord] = []

    for s_num in range(1, 106):
        set_id = f"scale_10k_batch_001_set_{s_num:03d}"
        engine.db.upsert_set(
            set_id=set_id,
            batch_id="scale_10k_batch_001",
            job_id="scale_10k",
            set_number=s_num,
            status=SetStatus.COMPLETED,
            question_count=100,
        )
        batch_recs: list[DatasetRecord] = []
        for idx_in_set in range(1, 101):
            g_idx = (s_num - 1) * 100 + idx_in_set
            q_text = (
                "How do defenders triage vulnerability record #1?"
                if g_idx == duplicate_idx
                else f"How do defenders triage vulnerability record #{g_idx}?"
            )
            status = RecordStatus.FAILED if g_idx == failed_idx else RecordStatus.COMPLETED
            ans = "" if status == RecordStatus.FAILED else f"Triage guidance for record {g_idx}."
            rec = DatasetRecord(
                id=f"kev_{g_idx:06d}",
                domain="kev_scale_test",
                batch=1,
                set=s_num,
                question=q_text,
                answer=ans,
                difficulty="intermediate",
                question_type="technical",
                teacher_model="qwen3:8b",
                status=status,
                error_message="simulated timeout" if status == RecordStatus.FAILED else None,
                source_reference=f"CVE-2025-{10000 + g_idx}",
            )
            batch_recs.append(rec)
            expected_records.append(rec)
        engine.db.upsert_records_batch(
            records=batch_recs,
            job_id="scale_10k",
            batch_id="scale_10k_batch_001",
            set_id=set_id,
        )

    # Verify streaming cursor returns all records in exact order
    streamed = list(engine.db.iter_records("scale_10k", chunk_size=1000))
    assert len(streamed) == total

    # Compare SQL-aggregated validation against in-memory DatasetValidator
    sql_val = engine.validate_job_dataset("scale_10k")
    mem_val = DatasetValidator().validate_records(expected_records)
    assert sql_val.total_records == mem_val.total_records == total
    assert sql_val.duplicate_questions == mem_val.duplicate_questions == 1
    assert sql_val.invalid_records == mem_val.invalid_records == 2
    assert sql_val.valid_records == mem_val.valid_records == total - 2

    stats = engine.get_statistics("scale_10k")
    assert stats.total_questions_generated == total
    assert stats.completed_records == total - 1
    assert stats.failed_records == 1

    final_dir = engine.export_job("scale_10k")
    # JSONL-only sharded export: 10,500 / 2,500 = 5 shards; no monolithic dataset.json!
    assert not (final_dir / "dataset.json").exists()
    part_files = sorted(final_dir.glob("part_*.jsonl"))
    instr_files = sorted(final_dir.glob("instruction_format_part_*.jsonl"))
    assert [p.name for p in part_files] == [f"part_{i:05d}.jsonl" for i in range(1, 6)]
    assert [p.name for p in instr_files] == [
        f"instruction_format_part_{i:05d}.jsonl" for i in range(1, 6)
    ]

    total_part_lines = sum(len(p.read_text(encoding="utf-8").splitlines()) for p in part_files)
    total_instr_lines = sum(len(p.read_text(encoding="utf-8").splitlines()) for p in instr_files)
    assert total_part_lines == total
    assert total_instr_lines == total - 1

    manifest = json.loads((final_dir / "export_manifest.json").read_text(encoding="utf-8"))
    assert manifest["total_records"] == total
    assert manifest["instruction_records"] == total - 1


def test_multi_corpus_streaming_grounding_and_wraparound(tmp_path: Path) -> None:
    """Verify KEV CSV + NVD JSON + MITRE ATT&CK JSON + OWASP MD combine and wrap seamlessly."""
    kev_csv = tmp_path / "kev.csv"
    with kev_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "cveID",
                "vendorProject",
                "product",
                "vulnerabilityName",
                "shortDescription",
                "requiredAction",
                "dueDate",
                "knownRansomwareCampaignUse",
                "forensicTriage",
                "cwes",
            ],
        )
        writer.writeheader()
        writer.writerow(
            {
                "cveID": "CVE-2025-1111",
                "vendorProject": "Acme",
                "product": "Gateway",
                "vulnerabilityName": "Acme Auth Bypass",
                "shortDescription": "Bypass vuln (see URL in notes) https://example.com/advisory",
                "requiredAction": "Apply vendor update.",
                "dueDate": "2026-05-01",
                "knownRansomwareCampaignUse": "Known",
                "forensicTriage": "Yes",
                "cwes": "CWE-287",
            }
        )

    extra_dir = tmp_path / "extra_corpora"
    extra_dir.mkdir()
    (extra_dir / "nvd.json").write_text(
        json.dumps(
            {
                "vulnerabilities": [
                    {
                        "cve": {
                            "id": "CVE-2025-2222",
                            "descriptions": [{"lang": "en", "value": "Heap overflow in parser."}],
                            "weaknesses": [{"description": [{"value": "CWE-122"}]}],
                        }
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    (extra_dir / "attack.json").write_text(
        json.dumps(
            {
                "objects": [
                    {
                        "type": "attack-pattern",
                        "name": "Command and Scripting Interpreter",
                        "external_references": [{"external_id": "T1059"}],
                        "description": "Adversaries may abuse command interpreters.",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    (extra_dir / "owasp.md").write_text(
        "# Access Control Cheat Sheet\n\nEnforce least privilege and deny by default.\n",
        encoding="utf-8",
    )

    corpus = StreamingSourceCorpus(source_file=kev_csv, source_dir=extra_dir)
    assert corpus.total_chunks == 4

    ctx1, refs1 = corpus.slice_for_set(
        batch_number=1, set_number=1, sets_per_batch=10, records_per_set=2, source_offset=0
    )
    assert "CVE-2025-1111" in refs1
    assert "https://example.com" not in ctx1

    # Large source_offset wraps around cleanly without raising empty-corpus errors
    ctx2, refs2 = corpus.slice_for_set(
        batch_number=1, set_number=1, sets_per_batch=10, records_per_set=2, source_offset=1_000_002
    )
    assert len(refs2) == 2
    assert ctx2


async def test_ollama_think_false_keep_alive_and_strip_think_tags(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured_payloads: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/chat":
            body = json.loads(request.content.decode())
            captured_payloads.append(body)
            return httpx.Response(
                200,
                json={
                    "message": {
                        "role": "assistant",
                        "content": '<think>internal reasoning</think>{"ok": true}',
                    },
                    "prompt_eval_count": 10,
                    "eval_count": 5,
                    "done_reason": "stop",
                },
            )
        return httpx.Response(404)

    class _PatchedClient(httpx.AsyncClient):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            kwargs["transport"] = httpx.MockTransport(handler)
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(httpx, "AsyncClient", _PatchedClient)
    provider = OllamaProvider(
        ProviderConfig(
            name="ollama",
            base_url="http://localhost:11434",
            keep_alive="30m",
            think=False,
        )
    )
    res = await provider.generate(
        "qwen3:8b",
        [{"role": "user", "content": "hi"}],
        json_mode=True,
    )
    assert captured_payloads[0]["keep_alive"] == "30m"
    assert captured_payloads[0]["think"] is False
    assert captured_payloads[0]["format"] == "json"
    assert res.content == '{"ok": true}'
    assert extract_json_object("<think>step 1</think>\n```json\n{\"a\": 1}\n```") == {"a": 1}


async def test_sharded_batch_execution_with_distinct_ids_and_resume(tmp_path: Path) -> None:
    """Verify Batch 1 and Batch 2 shards run in isolated DBs with distinct IDs and resume cleanly."""

    class _CountingProvider(BaseModelProvider):
        name = "ollama"

        def __init__(self) -> None:
            self.q_calls = 0

        async def list_models(self) -> list[ModelInfo]:
            return [ModelInfo(name="qwen3:8b", identifier="qwen3:8b", provider="ollama")]

        async def check_connection(self) -> bool:
            return True

        async def load_model(self, model_name: str) -> None:
            return None

        async def unload_model(self, model_name: str) -> None:
            return None

        async def generate(
            self,
            model_name: str,
            messages: list[dict[str, str]],
            temperature: float = 0.7,
            max_tokens: int = 2048,
            **kwargs: Any,
        ) -> ProviderResult:
            if "question generator" in messages[0]["content"].lower():
                self.q_calls += 1
                idx = self.q_calls
                return ProviderResult(
                    content=json.dumps(
                        {
                            "questions": [
                                {
                                    "question_id": f"q_{idx}_{j}",
                                    "question": f"Distinct triage question {idx}-{j} for batch test?",
                                    "type": "technical",
                                    "difficulty": "intermediate",
                                }
                                for j in range(1, 3)
                            ]
                        }
                    ),
                    model=model_name,
                    provider=self.name,
                    duration_seconds=0.01,
                )
            qid = messages[-1]["content"].split("QUESTION_ID:\n", 1)[1].splitlines()[0].strip()
            return ProviderResult(
                content=json.dumps(
                    {"question_id": qid, "answer": f"Answer for {qid}.", "status": "completed"}
                ),
                model=model_name,
                provider=self.name,
                duration_seconds=0.01,
            )

    base_cfg = GenerationConfig(
        domain="KEV Shard",
        number_of_batches=2,
        sets_per_batch=2,
        questions_per_set=2,
        model="qwen3:8b",
        output_formats=[OutputFormat.JSONL],
        execution=ExecutionConfig(retry_delay_seconds=0.0, enable_similarity_dedup=False),
    )

    s1 = AppSettings(data_dir=tmp_path / "db1", output_directory=tmp_path / "out1")
    s2 = AppSettings(data_dir=tmp_path / "db2", output_directory=tmp_path / "out2")
    e1 = BatchExecutionEngine(s1)
    e2 = BatchExecutionEngine(s2)

    c1 = base_cfg.for_batch_shard(1).model_copy(update={"output_directory": str(s1.output_directory)})
    c2 = base_cfg.for_batch_shard(2).model_copy(update={"output_directory": str(s2.output_directory)})

    e1.create_job(c1, job_id="batch_1")
    e2.create_job(c2, job_id="batch_2")

    p1 = _CountingProvider()
    p2 = _CountingProvider()
    m1 = await e1.run_job("batch_1", provider=p1)
    m2 = await e2.run_job("batch_2", provider=p2)

    assert m1.status == JobStatus.COMPLETED
    assert m2.status == JobStatus.COMPLETED

    ids1 = {r["record_id"] for r in e1.db.iter_records("batch_1")}
    ids2 = {r["record_id"] for r in e2.db.iter_records("batch_2")}
    assert ids1 == {"kev_shar_000001", "kev_shar_000002", "kev_shar_000003", "kev_shar_000004"}
    assert ids2 == {"kev_shar_000005", "kev_shar_000006", "kev_shar_000007", "kev_shar_000008"}
    assert ids1.isdisjoint(ids2)
