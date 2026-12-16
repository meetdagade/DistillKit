"""Unit tests for Episode 3 & 4: question generator, answer generator, deduplication, and validator."""

from __future__ import annotations

import json
from typing import Any

import pytest

from distillkit.core.config import ExecutionConfig, GenerationConfig
from distillkit.core.exceptions import QuestionValidationError
from distillkit.core.models import (
    DatasetRecord,
    GeneratedQuestion,
    ModelInfo,
    RecordStatus,
)
from distillkit.generators import (
    AnswerGenerator,
    QuestionDeduplicator,
    QuestionGenerator,
)
from distillkit.providers.base import BaseModelProvider, ProviderResult
from distillkit.validators import DatasetValidator


class FakeProvider(BaseModelProvider):
    """Deterministic fake provider for testing generators."""

    name = "fake"

    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self.calls: list[list[dict[str, str]]] = []

    async def list_models(self) -> list[ModelInfo]:
        return [ModelInfo(name="fake-model", identifier="fake-model", provider="fake")]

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
        self.calls.append(messages)
        if not self._responses:
            raise RuntimeError("No more fake responses.")
        content = self._responses.pop(0)
        return ProviderResult(content=content, model=model_name, provider=self.name, duration_seconds=0.05)


def test_deduplicator_exact_normalized_and_similar() -> None:
    dedup = QuestionDeduplicator(similarity_threshold=0.85, enable_similarity=True)
    dedup.register("What is SQL injection?")

    is_dup, _ = dedup.is_duplicate("what is sql injection")
    assert is_dup is True

    is_dup2, reason2 = dedup.is_duplicate("What is SQL injection attack?")
    assert is_dup2 is True
    assert reason2 is not None and "similarity" in reason2

    is_dup3, _ = dedup.is_duplicate("How does TLS mutual authentication work?")
    assert is_dup3 is False


def test_deduplicator_exact_hash_only_allows_similar_kev_questions() -> None:
    dedup = QuestionDeduplicator(similarity_threshold=0.80, enable_similarity=False)
    q1 = (
        "How should an incident response team triage CVE-2024-12345 affecting "
        "Acme Firewall OS according to the CISA KEV record?"
    )
    q2 = (
        "How should an incident response team prioritize CVE-2024-12345 affecting "
        "Acme Firewall OS for remediation under CISA KEV due dates?"
    )
    dedup.register(q1)

    # Exact / normalized duplicate is still rejected in O(1)
    is_exact, exact_reason = dedup.is_duplicate(q1.lower().replace("?", ""))
    assert is_exact is True
    assert exact_reason == "exact_or_normalized_duplicate"

    # Distinct KEV question sharing CVE/vendor/product is allowed when similarity dedup is off
    is_sim, sim_reason = dedup.is_duplicate(q2)
    assert is_sim is False
    assert sim_reason is None


async def test_question_generator_regeneration_and_count() -> None:
    # First response has 1 duplicate and 1 valid; second response supplies the 2nd valid question
    resp1 = json.dumps(
        {
            "questions": [
                {"question_id": "q1", "question": "Explain buffer overflow vulnerabilities.", "type": "conceptual", "difficulty": "beginner"},
                {"question_id": "q2", "question": "Explain buffer overflow vulnerabilities!", "type": "conceptual", "difficulty": "beginner"},
            ]
        }
    )
    resp2 = json.dumps(
        {
            "questions": [
                {"question_id": "q3", "question": "How does ASLR mitigate memory corruption exploits?", "type": "technical", "difficulty": "intermediate"},
            ]
        }
    )
    provider = FakeProvider([resp1, resp2])
    cfg = GenerationConfig(
        domain="Cybersecurity",
        number_of_batches=1,
        questions_per_set=2,
        model="fake-model",
        execution=ExecutionConfig(retry_delay_seconds=0.0, max_question_regeneration_attempts=3),
    )
    gen = QuestionGenerator(provider, cfg)
    questions = await gen.generate_set(batch_number=1, set_number=1)
    assert len(questions) == 2
    assert questions[0].question_id == "cybersec_000001"
    assert questions[1].question_id == "cybersec_000002"
    assert gen.deduplicator.rejected_count == 1


async def test_question_generator_fails_when_incomplete() -> None:
    provider = FakeProvider(["not valid json", "still bad"])
    cfg = GenerationConfig(
        domain="Cybersecurity",
        number_of_batches=1,
        questions_per_set=2,
        model="fake-model",
        execution=ExecutionConfig(retry_delay_seconds=0.0, max_question_regeneration_attempts=2),
    )
    gen = QuestionGenerator(provider, cfg)
    with pytest.raises(QuestionValidationError):
        await gen.generate_set(batch_number=1, set_number=1)


async def test_answer_generator_id_mismatch_retry_and_failure() -> None:
    q = GeneratedQuestion(
        question_id="cybersec_000001",
        question="What is CSRF?",
        type="conceptual",
        difficulty="beginner",
    )
    # 1st attempt: wrong ID, 2nd attempt: valid
    resp1 = json.dumps({"question_id": "wrong_id", "answer": "CSRF is...", "status": "completed"})
    resp2 = json.dumps({"question_id": "cybersec_000001", "answer": "Cross-Site Request Forgery...", "status": "completed"})
    provider = FakeProvider([resp1, resp2])
    cfg = GenerationConfig(
        domain="Cybersecurity",
        number_of_batches=1,
        questions_per_set=1,
        model="fake-model",
        execution=ExecutionConfig(retry_delay_seconds=0.0, max_retries=2),
    )
    ans_gen = AnswerGenerator(provider, cfg)
    rec = await ans_gen.generate_answer(q, batch_number=1, set_number=1)
    assert rec.status == RecordStatus.COMPLETED
    assert rec.retry_count == 1
    assert "Cross-Site Request Forgery" in rec.answer

    # Test permanent failure does NOT invent placeholder answer
    provider_fail = FakeProvider(["", "{}"])
    ans_gen_fail = AnswerGenerator(provider_fail, cfg.model_copy(update={"execution": ExecutionConfig(max_retries=1, retry_delay_seconds=0.0)}))
    failed_rec = await ans_gen_fail.generate_answer(q, batch_number=1, set_number=1)
    assert failed_rec.status == RecordStatus.FAILED
    assert failed_rec.answer == ""
    assert failed_rec.error_message is not None


def test_dataset_validator_rule_based() -> None:
    validator = DatasetValidator()
    records = [
        DatasetRecord(
            id="c_1", domain="cybersecurity", batch=1, set=1,
            question="Explain XSS.", answer="Cross-site scripting...",
            difficulty="beginner", question_type="conceptual",
            teacher_model="qwen3:8b", status=RecordStatus.COMPLETED,
        ),
        DatasetRecord(
            id="c_2", domain="cybersecurity", batch=1, set=1,
            question="Explain XSS.", answer="",
            difficulty="beginner", question_type="conceptual",
            teacher_model="qwen3:8b", status=RecordStatus.FAILED,
            error_message="timeout",
        ),
    ]
    report = validator.validate_records(records)
    assert report.total_records == 2
    assert report.duplicate_questions == 1
    assert report.valid_records == 1
    assert report.factually_verified is False
