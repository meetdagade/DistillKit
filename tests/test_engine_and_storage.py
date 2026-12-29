"""Tests for Episode 5 & 6: BatchExecutionEngine, atomic storage, resume, and export."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from distillkit.core.config import (
    AppSettings,
    DifficultyDistribution,
    ExecutionConfig,
    GenerationConfig,
)
from distillkit.core.engine import BatchExecutionEngine
from distillkit.core.models import JobStatus, ModelInfo, QuestionType
from distillkit.providers.base import BaseModelProvider, ProviderResult


class DeterministicMockProvider(BaseModelProvider):
    """Deterministic provider that returns valid question sets and answers."""

    name = "ollama"

    def __init__(self, *, fail_question_ids: set[str] | None = None) -> None:
        self.fail_question_ids = fail_question_ids or set()
        self.question_calls = 0
        self.answer_calls = 0
        self._q_counter = 0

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
        sys_prompt = messages[0]["content"]
        user_prompt = messages[-1]["content"]

        if "question generator" in sys_prompt.lower():
            self.question_calls += 1
            m = re.search(r"QUESTION COUNT:\s*(\d+)", user_prompt)
            count = int(m.group(1)) if m else 3
            questions = []
            templates = [
                "Explain how {adj} {noun} architectures {verb} lateral movement in {domain_word} environments (case {idx})?",
                "Compare {adj} {noun} mechanisms against legacy controls when auditing {domain_word} systems ({idx}).",
                "Design a strategy to {verb} {domain_word} workloads using {adj} {noun} telemetry ({idx}).",
                "What failure modes arise if a {adj} {noun} fails to {verb} {domain_word} traffic ({idx})?",
                "Walk through an incident response scenario involving {adj} {noun} compromise in {domain_word} ({idx}).",
            ]
            adjectives = ["adaptive", "distributed", "kernel", "cryptographic", "stateless", "ephemeral", "hardware", "federated", "quantum", "deterministic", "zero-knowledge"]
            nouns = ["firewall", "enclave", "attestation", "sandbox", "token", "certificate", "hypervisor", "proxy", "ledger", "honeypot", "fuzzer", "scanner", "vault"]
            verbs = ["mitigate", "verify", "audit", "isolate", "harden", "encrypt", "authenticate"]
            domains = ["kubernetes", "serverless", "blockchain", "microservices", "mainframe", "embedded", "cloud-native"]
            for _ in range(count):
                self._q_counter += 1
                idx = self._q_counter
                tmpl = templates[idx % len(templates)]
                q_text = tmpl.format(
                    adj=adjectives[idx % len(adjectives)],
                    noun=nouns[(idx // len(adjectives)) % len(nouns)],
                    verb=verbs[(idx * 3) % len(verbs)],
                    domain_word=domains[(idx * 5) % len(domains)],
                    idx=idx,
                )
                questions.append(
                    {
                        "question_id": f"q_{idx}",
                        "question": q_text,
                        "type": ["conceptual", "technical", "scenario_based"][idx % 3],
                        "difficulty": ["beginner", "intermediate", "advanced"][idx % 3],
                    }
                )
            return ProviderResult(
                content=json.dumps({"questions": questions}),
                model=model_name,
                provider=self.name,
                duration_seconds=0.01,
            )

        self.answer_calls += 1
        m_id = re.search(r"QUESTION_ID:\s*(\S+)", user_prompt)
        qid = m_id.group(1) if m_id else "unknown"
        if qid in self.fail_question_ids:
            return ProviderResult(content="NOT_JSON", model=model_name, provider=self.name)

        return ProviderResult(
            content=json.dumps(
                {
                    "question_id": qid,
                    "answer": f"Detailed technical answer for {qid}.",
                    "status": "completed",
                }
            ),
            model=model_name,
            provider=self.name,
            duration_seconds=0.01,
        )


async def test_acceptance_config_two_batches_sixty_questions(tmp_path: Path) -> None:
    """Part 16.4 exact configuration: 2 batches x 10 sets x 3 questions = 60 records."""
    settings = AppSettings(
        data_dir=tmp_path / ".distillkit",
        output_directory=tmp_path / "generated_datasets",
    )
    engine = BatchExecutionEngine(settings)
    cfg = GenerationConfig(
        domain="cybersecurity",
        number_of_batches=2,
        sets_per_batch=10,
        questions_per_set=3,
        provider="ollama",
        model="qwen3:8b",
        difficulty_distribution=DifficultyDistribution(
            beginner=30, intermediate=40, advanced=30, expert=0
        ),
        question_types=[
            QuestionType.CONCEPTUAL,
            QuestionType.TECHNICAL,
            QuestionType.SCENARIO_BASED,
        ],
        output_directory=str(settings.output_directory),
        execution=ExecutionConfig(
            max_concurrent_requests=2,
            retry_delay_seconds=0.0,
            enable_similarity_dedup=False,
        ),
    )

    meta = engine.create_job(cfg, job_id="accept01")
    assert meta.total_sets == 20
    assert meta.total_questions == 60

    provider = DeterministicMockProvider()
    result = await engine.run_job("accept01", provider=provider)
    assert result.status == JobStatus.COMPLETED
    assert result.completed_questions == 60
    assert result.failed_questions == 0
    assert provider.question_calls == 20
    assert provider.answer_calls == 60

    job_dir = Path(result.output_dir)
    assert (job_dir / "metadata.json").is_file()
    assert (job_dir / "config.json").is_file()
    assert (job_dir / "progress.json").is_file()

    for b in ("batch_001", "batch_002"):
        b_dir = job_dir / b
        assert (b_dir / "questions.json").is_file()
        assert (b_dir / "answers.json").is_file()
        assert (b_dir / "dataset.json").is_file()
        assert (b_dir / "dataset.jsonl").is_file()
        ds = json.loads((b_dir / "dataset.json").read_text(encoding="utf-8"))
        assert len(ds["records"]) == 30

    final_dir = job_dir / "final_dataset"
    final_json = json.loads((final_dir / "dataset.json").read_text(encoding="utf-8"))
    assert len(final_json["records"]) == 60

    clean_lines = (final_dir / "instruction_format.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(clean_lines) == 60
    first_clean = json.loads(clean_lines[0])
    assert set(first_clean.keys()) == {"instruction", "output"}

    stats = json.loads((final_dir / "statistics.json").read_text(encoding="utf-8"))
    assert stats["completed_records"] == 60
    assert stats["failed_records"] == 0
    assert stats["token_usage"] == {
        "responses": 80,
        "prompt_tokens": None,
        "completion_tokens": None,
        "prompt_responses": 0,
        "completion_responses": 0,
    }


async def test_pause_resume_and_retry_failed(tmp_path: Path) -> None:
    settings = AppSettings(
        data_dir=tmp_path / ".distillkit",
        output_directory=tmp_path / "generated_datasets",
    )
    engine = BatchExecutionEngine(settings)
    cfg = GenerationConfig(
        domain="Cybersecurity",
        number_of_batches=2,
        sets_per_batch=2,
        questions_per_set=2,
        model="qwen3:8b",
        output_directory=str(settings.output_directory),
        execution=ExecutionConfig(
            max_retries=0,
            retry_delay_seconds=0.0,
            enable_similarity_dedup=False,
        ),
    )
    engine.create_job(cfg, job_id="resume01")

    # Fail one specific question on first run, and request stop after 1st set
    provider1 = DeterministicMockProvider(fail_question_ids={"cybersec_000001"})

    orig_execute_set = engine._execute_set

    async def _stop_after_first_set(*args: Any, **kwargs: Any) -> None:
        await orig_execute_set(*args, **kwargs)
        engine.request_stop("resume01")

    engine._execute_set = _stop_after_first_set  # type: ignore[method-assign]
    stopped = await engine.run_job("resume01", provider=provider1)
    assert stopped.status == JobStatus.STOPPED
    assert provider1.question_calls == 1

    # Restore method and resume; set 1 should NOT be regenerated
    engine._execute_set = orig_execute_set  # type: ignore[method-assign]
    provider2 = DeterministicMockProvider(fail_question_ids={"cybersec_000001"})
    provider2._q_counter = 2
    resumed = await engine.resume_job("resume01", provider=provider2)
    assert resumed.status == JobStatus.COMPLETED_WITH_ERRORS
    assert resumed.completed_questions == 7
    assert resumed.failed_questions == 1
    assert provider2.question_calls == 3  # Only the remaining 3 sets!

    # Now retry failed records with a healthy provider
    provider3 = DeterministicMockProvider()
    retry_res = await engine.retry_failed_records("resume01", provider=provider3)
    assert retry_res == {"retried": 1, "recovered": 1, "still_failed": 0}
    final_job = engine.db.get_job("resume01")
    assert final_job is not None
    assert final_job["status"] == JobStatus.COMPLETED.value


async def test_single_set_question_validation_error_does_not_abort_job(tmp_path: Path) -> None:
    settings = AppSettings(
        data_dir=tmp_path / ".distillkit",
        output_directory=tmp_path / "generated_datasets",
    )
    engine = BatchExecutionEngine(settings)
    cfg = GenerationConfig(
        domain="CISA KEV",
        number_of_batches=1,
        sets_per_batch=3,
        questions_per_set=2,
        model="qwen3:8b",
        output_directory=str(settings.output_directory),
        execution=ExecutionConfig(
            max_retries=0,
            retry_delay_seconds=0.0,
            enable_similarity_dedup=False,
            max_question_regeneration_attempts=2,
        ),
    )
    engine.create_job(cfg, job_id="qfail01")

    class _FailSecondSetProvider(DeterministicMockProvider):
        async def generate(
            self,
            *,
            model_name: str,
            messages: list[dict[str, str]],
            temperature: float = 0.7,
            max_tokens: int = 2048,
            json_mode: bool = False,
        ) -> ProviderResult:
            user_text = messages[-1]["content"]
            if "QUESTION COUNT:" in user_text and "SET:\n2\n" in user_text:
                return ProviderResult(
                    content="not valid json at all",
                    model=model_name,
                    provider=self.name,
                    duration_seconds=0.01,
                )
            return await super().generate(
                model_name=model_name,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                json_mode=json_mode,
            )

    meta = await engine.run_job("qfail01", provider=_FailSecondSetProvider())
    assert meta.status == JobStatus.COMPLETED_WITH_ERRORS
    assert meta.completed_questions == 4  # sets 1 and 3 succeeded (2 questions each)

    batch_id = engine.db.get_batches("qfail01")[0]["batch_id"]
    sets = {s["set_number"]: s["status"] for s in engine.db.get_sets_for_batch(batch_id)}
    assert sets[1] == "COMPLETED"
    assert sets[2] == "FAILED"
    assert sets[3] == "COMPLETED"

    logs = engine.db.get_logs("qfail01", limit=50)
    assert any(
        log["level"] == "ERROR" and "Set 2" in log["message"] for log in logs
    )
