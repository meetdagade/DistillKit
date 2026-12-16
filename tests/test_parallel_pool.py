"""Unit tests for scripts/run_parallel_api_pool.py."""

from __future__ import annotations

import json
import logging
import threading
from pathlib import Path
from typing import Any

import pytest
import yaml

from distillkit.core.config import GenerationConfig
from distillkit.core.exceptions import ModelGenerationError
from distillkit.core.models import (
    BatchStatus,
    JobStatus,
    ModelInfo,
    SetStatus,
)
from distillkit.providers.base import BaseModelProvider, ProviderResult
from distillkit.storage.database import Database
from scripts.run_parallel_api_pool import (
    KeyWorkerConfig,
    WorkQueueManager,
    _execute_chunk_for_worker,
    build_work_queue_chunks,
    parse_env_keys_file,
    recover_orphaned_chunks,
)


def test_parse_env_keys_file_normalizes_whitespace_and_tabs(tmp_path: Path) -> None:
    env_file = tmp_path / ".env.keys"
    env_file.write_text(
        "# comment\n"
        "  GROQ_API_KEY_1 =  gsk_abc123\t\n"
        "GEMINI_API_KEY_1\t=\t\"AQ.Ab8xyz\"\t \n"
        "GROQ_API_KEY_2 = 'gsk_def456' \n",
        encoding="utf-8",
    )
    parsed = parse_env_keys_file(env_file, sanitize_in_place=True)
    assert parsed == {
        "GROQ_API_KEY_1": "gsk_abc123",
        "GEMINI_API_KEY_1": "AQ.Ab8xyz",
        "GROQ_API_KEY_2": "gsk_def456",
    }
    clean_lines = env_file.read_text(encoding="utf-8").splitlines()
    assert clean_lines == [
        "# comment",
        "GROQ_API_KEY_1=gsk_abc123",
        "GEMINI_API_KEY_1=AQ.Ab8xyz",
        "GROQ_API_KEY_2=gsk_def456",
    ]


def test_work_queue_chunking_offset_disjointness_and_shard_1_preservation(tmp_path: Path) -> None:
    cfg_dir = tmp_path / "examples" / "groq_pending"
    cfg_dir.mkdir(parents=True)
    base_cfg = {
        "domain": "CISA KEV",
        "number_of_batches": 1,
        "questions_per_set": 4,
        "source_records_per_set": 2,
        "output_formats": ["jsonl"],
        "source_file": "dummy.csv",
        "provider": "openai_compatible",
        "model": "qwen/qwen3.8-27b",
    }
    for name, sets_cnt, offset in [
        ("shard_1", 834, 0),
        ("shard_2", 834, 304),
        ("shard_5", 833, 1216),
        ("shard_6", 833, 1520),
    ]:
        data = {**base_cfg, "sets_per_batch": sets_cnt, "source_offset": offset}
        (cfg_dir / f"{name}.yaml").write_text(yaml.safe_dump(data), encoding="utf-8")

    # Create mock .distillkit_groq/shard_1 DB with 5 completed contiguous sets
    db_dir = tmp_path / ".distillkit_groq" / "shard_1"
    db = Database(db_dir / "distillkit.db")
    gcfg = GenerationConfig(
        domain="CISA KEV",
        number_of_batches=1,
        sets_per_batch=834,
        questions_per_set=4,
        model="qwen/qwen3.8-27b",
    )
    db.create_job(
        job_id="5dbcf4ec0f8f",
        domain=gcfg.domain,
        model=gcfg.model,
        provider="openai_compatible",
        total_batches=1,
        sets_per_batch=834,
        questions_per_set=4,
        total_questions=3336,
        status=JobStatus.RUNNING,
        output_dir=str(tmp_path / "out_s1"),
        config_json=gcfg.model_dump_json(),
    )
    db.upsert_batch(
        batch_id="b1",
        job_id="5dbcf4ec0f8f",
        batch_number=1,
        status=BatchStatus.GENERATING_ANSWERS,
        total_sets=834,
        total_questions=3336,
    )
    for s in range(1, 6):
        db.upsert_set(
            set_id=f"s_{s}",
            batch_id="b1",
            job_id="5dbcf4ec0f8f",
            set_number=s,
            status=SetStatus.COMPLETED,
            question_count=4,
        )
    db.upsert_set(
        set_id="s_6",
        batch_id="b1",
        job_id="5dbcf4ec0f8f",
        set_number=6,
        status=SetStatus.GENERATING_ANSWERS,
        question_count=4,
    )

    queue = build_work_queue_chunks(config_dir=cfg_dir, repo_root=tmp_path, chunk_size=20)
    assert queue["total_sets"] == 3329
    assert queue["total_target_pairs"] == 13316
    assert queue["shards"]["shard_1"]["preserved_completed_sets"] == 5
    assert queue["shards"]["shard_1"]["start_source_offset"] == 10
    assert queue["shards"]["shard_1"]["remaining_sets"] == 829

    # Verify per-shard chunk offsets are strictly contiguous and non-overlapping
    by_shard: dict[str, list[dict[str, Any]]] = {}
    for ch in queue["chunks"]:
        by_shard.setdefault(ch["shard"], []).append(ch)

    for shard_name, items in by_shard.items():
        expected_offset = queue["shards"][shard_name]["start_source_offset"]
        expected_set = queue["shards"][shard_name]["preserved_completed_sets"] + 1
        for ch in items:
            assert ch["source_offset"] == expected_offset
            assert ch["set_start"] == expected_set
            assert ch["set_end"] == expected_set + ch["sets_per_batch"] - 1
            expected_offset += ch["sets_per_batch"] * ch["source_records_per_set"]
            expected_set += ch["sets_per_batch"]
        assert expected_offset == queue["shards"][shard_name]["end_source_offset_exclusive"]


def test_recover_orphaned_chunks() -> None:
    q = {
        "chunks": [
            {"chunk_id": "c1", "status": "completed", "assigned_key": None},
            {"chunk_id": "c2", "status": "in_progress", "assigned_key": "GROQ_API_KEY_1"},
            {"chunk_id": "c3", "status": "pending", "assigned_key": None},
        ]
    }
    recovered = recover_orphaned_chunks(q)
    assert recovered == 1
    assert q["chunks"][1]["status"] == "pending"
    assert q["chunks"][1]["assigned_key"] is None
    assert q["chunks"][0]["status"] == "completed"


def test_quota_fallback_releases_unfinished_chunk_for_other_worker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    csv_path = tmp_path / "kev.csv"
    csv_path.write_text(
        "cveID,vendorProject,product,vulnerabilityName,dateAdded,shortDescription,requiredAction,dueDate,knownRansomwareCampaignUse,cwes,forensicTriage\n"
        "CVE-2024-0001,Acme,Prod,Bug1,2024-01-01,Desc1,Patch1,2024-02-01,No,CWE-79,No\n"
        "CVE-2024-0002,Acme,Prod,Bug2,2024-01-01,Desc2,Patch2,2024-02-01,No,CWE-89,No\n"
        "CVE-2024-0003,Acme,Prod,Bug3,2024-01-01,Desc3,Patch3,2024-02-01,No,CWE-20,No\n"
        "CVE-2024-0004,Acme,Prod,Bug4,2024-01-01,Desc4,Patch4,2024-02-01,No,CWE-22,No\n",
        encoding="utf-8",
    )
    template_raw = {
        "domain": "CISA KEV",
        "number_of_batches": 1,
        "sets_per_batch": 2,
        "questions_per_set": 2,
        "source_records_per_set": 2,
        "source_offset": 0,
        "output_formats": ["jsonl"],
        "source_file": str(csv_path),
        "provider": "openai_compatible",
        "model": "m1",
        "execution": {
            "max_concurrent_requests": 1,
            "enable_similarity_dedup": False,
            "retry_delay_seconds": 0.0,
            "max_retries": 1,
            "max_question_regeneration_attempts": 2,
        },
    }

    # Worker 1 (Groq) completes set 1, then hits daily quota on m1 and m2 during set 2
    class QuotaExhaustingProvider(BaseModelProvider):
        name = "openai_compatible"

        def __init__(self) -> None:
            self.set1_done = False

        async def list_models(self) -> list[ModelInfo]:
            return []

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
            user_msg = messages[-1]["content"]
            if "SET:\n1\n" in user_msg:
                return ProviderResult(
                    content=json.dumps(
                        {
                            "questions": [
                                {
                                    "question_id": "q1",
                                    "question": "How to patch CVE-2024-0001?",
                                    "type": "technical",
                                    "difficulty": "beginner",
                                    "source_reference": "CVE-2024-0001",
                                },
                                {
                                    "question_id": "q2",
                                    "question": "How to patch CVE-2024-0002?",
                                    "type": "analytical",
                                    "difficulty": "intermediate",
                                    "source_reference": "CVE-2024-0002",
                                },
                            ]
                        }
                    ),
                    model=model_name,
                    provider=self.name,
                )
            if "QUESTION_ID:" in user_msg and ("cisa_kev_000001" in user_msg or "cisa_kev_000002" in user_msg):
                qid = "cisa_kev_000001" if "cisa_kev_000001" in user_msg else "cisa_kev_000002"
                return ProviderResult(
                    content=json.dumps(
                        {"question_id": qid, "answer": f"Grounded answer for {qid}.", "status": "completed"}
                    ),
                    model=model_name,
                    provider=self.name,
                )
            raise ModelGenerationError(
                f"[DAILY_QUOTA_EXHAUSTED] {model_name} hit TPD",
                details={"error_code": "daily_quota_exhausted", "retryable": False},
            )

    # Worker 2 (Gemini) picks up the released chunk and completes set 2
    class HealthyGeminiProvider(BaseModelProvider):
        name = "gemini"

        async def list_models(self) -> list[ModelInfo]:
            return []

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
            user_msg = messages[-1]["content"]
            if "TASK:\n\nGenerate exactly" in user_msg:
                return ProviderResult(
                    content=json.dumps(
                        {
                            "questions": [
                                {
                                    "question_id": "q3",
                                    "question": "How to triage CVE-2024-0003?",
                                    "type": "technical",
                                    "difficulty": "advanced",
                                    "source_reference": "CVE-2024-0003",
                                },
                                {
                                    "question_id": "q4",
                                    "question": "How to triage CVE-2024-0004?",
                                    "type": "problem_solving",
                                    "difficulty": "expert",
                                    "source_reference": "CVE-2024-0004",
                                },
                            ]
                        }
                    ),
                    model=model_name,
                    provider=self.name,
                )
            for qid in ("cisa_kev_000003", "cisa_kev_000004"):
                if qid in user_msg:
                    return ProviderResult(
                        content=json.dumps(
                            {"question_id": qid, "answer": f"Gemini answer for {qid}.", "status": "completed"}
                        ),
                        model=model_name,
                        provider=self.name,
                    )
            raise RuntimeError(f"Unexpected prompt: {user_msg[:100]}")

    monkeypatch.setenv("GROQ_API_KEY_1", "gsk-dummy")
    monkeypatch.setenv("GEMINI_API_KEY_1", "AQ.dummy")

    class FakeRegistry:
        def __init__(self, _settings: Any) -> None:
            pass

        def get_provider(self, name: str, _cfg: Any = None) -> BaseModelProvider:
            return QuotaExhaustingProvider() if name == "openai_compatible" else HealthyGeminiProvider()

    monkeypatch.setattr("scripts.run_parallel_api_pool.ModelRegistry", FakeRegistry)

    chunk = {
        "chunk_id": "shard_1_s0006_s0007",
        "shard": "shard_1",
        "set_start": 6,
        "set_end": 7,
        "sets_per_batch": 2,
        "questions_per_set": 2,
        "source_records_per_set": 2,
        "source_offset": 0,
        "target_pairs": 4,
        "status": "pending",
        "assigned_key": None,
        "completed_pairs": 0,
        "failed_pairs": 0,
        "job_id": None,
        "models_used": [],
    }
    queue_mgr = WorkQueueManager(
        tmp_path / "work_queue.json",
        {"total_target_pairs": 4, "chunks": [chunk]},
    )
    logger = logging.getLogger("test_pool_fallback")

    w1 = KeyWorkerConfig(
        key_name="GROQ_API_KEY_1",
        provider_type="groq",
        provider_name="openai_compatible",
        base_url="https://api.groq.com/openai/v1",
        fallback_models=["m1", "m2"],
    )
    claimed1 = queue_mgr.claim_next_chunk(w1.key_name)
    assert claimed1 is not None
    outcome1 = _execute_chunk_for_worker(
        chunk=claimed1,
        worker=w1,
        template_raw=template_raw,
        data_root=tmp_path / "db",
        output_root=tmp_path / "out",
        queue_mgr=queue_mgr,
        logger=logger,
        stop_event=threading.Event(),
        chunk_watchdog_seconds=30.0,
        max_transient_backoff=1.0,
        request_timeout_seconds=10.0,
    )
    assert outcome1 == "released"
    assert w1.retired is True
    assert w1.exhausted_models == {"m1", "m2"}
    assert queue_mgr.data["chunks"][0]["status"] == "pending"
    assert queue_mgr.data["chunks"][0]["completed_pairs"] == 2

    # Healthy Gemini worker claims released chunk and finishes sets 2 without redoing set 1
    w2 = KeyWorkerConfig(
        key_name="GEMINI_API_KEY_1",
        provider_type="gemini",
        provider_name="gemini",
        base_url="https://generativelanguage.googleapis.com/v1beta",
        fallback_models=["gemini-3.5-flash-lite"],
    )
    claimed2 = queue_mgr.claim_next_chunk(w2.key_name)
    assert claimed2 is not None
    outcome2 = _execute_chunk_for_worker(
        chunk=claimed2,
        worker=w2,
        template_raw=template_raw,
        data_root=tmp_path / "db",
        output_root=tmp_path / "out",
        queue_mgr=queue_mgr,
        logger=logger,
        stop_event=threading.Event(),
        chunk_watchdog_seconds=30.0,
        max_transient_backoff=1.0,
        request_timeout_seconds=10.0,
    )
    assert outcome2 == "completed"
    assert w2.retired is False
    assert queue_mgr.data["chunks"][0]["status"] == "completed"
    assert queue_mgr.data["chunks"][0]["completed_pairs"] == 4
    assert queue_mgr.data["chunks"][0]["valid_records"] == 4


def test_build_work_queue_autodiscovers_gap_api_yamls(tmp_path: Path) -> None:
    cfg_dir = tmp_path / "examples" / "gap_api"
    cfg_dir.mkdir(parents=True)
    base_cfg = {
        "domain": "CISA KEV",
        "number_of_batches": 1,
        "questions_per_set": 4,
        "source_records_per_set": 2,
        "output_formats": ["jsonl"],
        "source_file": "dummy.csv",
        "provider": "openai_compatible",
        "model": "qwen/qwen3.8-27b",
    }
    for name, sets_cnt, offset in [("gap_1", 75, 153), ("gap_2", 650, 1369)]:
        (cfg_dir / f"{name}.yaml").write_text(
            yaml.safe_dump({**base_cfg, "sets_per_batch": sets_cnt, "source_offset": offset}),
            encoding="utf-8",
        )

    queue = build_work_queue_chunks(config_dir=cfg_dir, repo_root=tmp_path, chunk_size=20)
    assert queue["total_sets"] == 725
    assert queue["total_target_pairs"] == 2900
    assert sorted(queue["shards"].keys()) == ["gap_1", "gap_2"]
    assert queue["chunks"][0]["source_offset"] == 153


def test_comment_out_keys_in_env_file_and_multi_provider_preflight(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import httpx

    from scripts.run_parallel_api_pool import comment_out_keys_in_env_file, preflight_all_keys

    env_path = tmp_path / ".env.keys"
    env_path.write_text(
        "NVIDIA_API_KEY_1=nvapi-test1234567890abcdef\n"
        "OPENROUTER_API_KEY_1=sk-or-v1-badtoken1234567890\n"
        "ZAI_API_KEY_1=0123456789abcdef0123456789abcdef.AbCdEf1234567890\n",
        encoding="utf-8",
    )

    class MockResponse:
        def __init__(self, status_code: int, payload: dict[str, Any]) -> None:
            self.status_code = status_code
            self._payload = payload
            self.text = json.dumps(payload)

        def json(self) -> dict[str, Any]:
            return self._payload

    class MockClient:
        def __init__(self, **_kwargs: Any) -> None:
            pass

        def __enter__(self) -> MockClient:
            return self

        def __exit__(self, *_args: Any) -> None:
            return None

        def get(self, url: str, **_kwargs: Any) -> MockResponse:
            if "nvidia" in url:
                return MockResponse(200, {"data": [{"id": "meta/llama-3.3-70b-instruct"}]})
            if "openrouter" in url:
                return MockResponse(401, {"error": "invalid_api_key"})
            if "api.z.ai" in url:
                return MockResponse(404, {"error": "no models endpoint"})
            return MockResponse(200, {"data": [{"id": "glm-4.5-flash"}]})

        def post(self, url: str, json: dict[str, Any] | None = None, **_kwargs: Any) -> MockResponse:
            if "api.z.ai" in url:
                return MockResponse(401, {"error": "Unauthorized"})
            return MockResponse(
                200,
                {"choices": [{"message": {"content": '{"ok": true}'}}]},
            )

    monkeypatch.setattr(httpx, "Client", MockClient)
    env_keys = parse_env_keys_file(env_path)
    healthy, report = preflight_all_keys(
        env_keys,
        groq_models=["m1"],
        gemini_models=["g1"],
    )
    by_key = {item["key"]: item for item in report}
    assert by_key["NVIDIA_API_KEY_1"]["ok"] is True
    assert by_key["OPENROUTER_API_KEY_1"]["auth_failed"] is True
    assert by_key["ZAI_API_KEY_1"]["ok"] is True
    assert any(w.provider_type == "nvidia" and w.min_request_interval_seconds == 1.6 for w in healthy)
    assert any(w.provider_type == "zai" and "bigmodel.cn" in w.base_url for w in healthy)

    disabled = comment_out_keys_in_env_file(
        env_path,
        {r["key"] for r in report if r["auth_failed"]},
    )
    assert disabled == ["OPENROUTER_API_KEY_1"]
    updated_text = env_path.read_text(encoding="utf-8")
    assert "# [AUTH_FAILED] OPENROUTER_API_KEY_1=" in updated_text
    assert "\nNVIDIA_API_KEY_1=" in "\n" + updated_text
