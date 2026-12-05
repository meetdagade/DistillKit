"""Rule-based and optional model-assisted dataset validation."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from distillkit.core.models import DatasetRecord, DifficultyLevel, RecordStatus
from distillkit.generators.deduplication import normalize_question_text
from distillkit.generators.json_utils import extract_json_object
from distillkit.providers.base import BaseModelProvider


class ValidationIssue(BaseModel):
    """A single validation finding on a dataset record."""

    record_id: str
    rule: str
    severity: str  # "error" or "warning"
    message: str


class ValidationReport(BaseModel):
    """Summary of dataset validation results."""

    total_records: int
    valid_records: int
    invalid_records: int
    duplicate_ids: int = 0
    duplicate_questions: int = 0
    issues: list[ValidationIssue] = Field(default_factory=list)
    model_assisted_evaluations: list[dict[str, Any]] = Field(default_factory=list)
    factually_verified: bool = False


class DatasetValidator:
    """Validates generated datasets using deterministic rules and optional model evaluation."""

    VALID_DIFFICULTIES = {d.value for d in DifficultyLevel}

    def validate_records(self, records: list[DatasetRecord]) -> ValidationReport:
        """Mode A: Deterministic rule-based validation."""
        issues: list[ValidationIssue] = []
        seen_ids: set[str] = set()
        seen_questions: set[str] = set()
        duplicate_ids = 0
        duplicate_questions = 0
        invalid_record_ids: set[str] = set()

        for rec in records:
            if rec.id in seen_ids:
                duplicate_ids += 1
                invalid_record_ids.add(rec.id)
                issues.append(
                    ValidationIssue(
                        record_id=rec.id,
                        rule="unique_id",
                        severity="error",
                        message=f"Duplicate record ID {rec.id!r}.",
                    )
                )
            seen_ids.add(rec.id)

            norm_q = normalize_question_text(rec.question)
            if not norm_q:
                invalid_record_ids.add(rec.id)
                issues.append(
                    ValidationIssue(
                        record_id=rec.id,
                        rule="non_empty_question",
                        severity="error",
                        message="Question text is empty.",
                    )
                )
            elif norm_q in seen_questions:
                duplicate_questions += 1
                invalid_record_ids.add(rec.id)
                issues.append(
                    ValidationIssue(
                        record_id=rec.id,
                        rule="unique_question",
                        severity="error",
                        message="Duplicate question text detected.",
                    )
                )
            seen_questions.add(norm_q)

            if rec.status == RecordStatus.COMPLETED and not rec.answer.strip():
                invalid_record_ids.add(rec.id)
                issues.append(
                    ValidationIssue(
                        record_id=rec.id,
                        rule="non_empty_answer",
                        severity="error",
                        message="Completed record has an empty answer.",
                    )
                )
            elif rec.status == RecordStatus.FAILED:
                invalid_record_ids.add(rec.id)
                issues.append(
                    ValidationIssue(
                        record_id=rec.id,
                        rule="record_status",
                        severity="warning",
                        message=f"Record failed generation: {rec.error_message or 'unknown'}",
                    )
                )

            if rec.difficulty.lower() not in self.VALID_DIFFICULTIES:
                issues.append(
                    ValidationIssue(
                        record_id=rec.id,
                        rule="valid_difficulty",
                        severity="warning",
                        message=f"Unexpected difficulty value {rec.difficulty!r}.",
                    )
                )

        valid_count = len(records) - len(invalid_record_ids)
        return ValidationReport(
            total_records=len(records),
            valid_records=max(0, valid_count),
            invalid_records=len(invalid_record_ids),
            duplicate_ids=duplicate_ids,
            duplicate_questions=duplicate_questions,
            issues=issues,
            factually_verified=False,
        )

    async def evaluate_with_model(
        self,
        records: list[DatasetRecord],
        provider: BaseModelProvider,
        evaluator_model: str,
        *,
        sample_limit: int = 10,
    ) -> list[dict[str, Any]]:
        """Mode B: Optional model-assisted quality evaluation (not factual verification)."""
        evaluations: list[dict[str, Any]] = []
        for rec in records:
            if rec.status != RecordStatus.COMPLETED:
                continue
            if len(evaluations) >= sample_limit:
                break
            prompt = (
                "Evaluate the following synthetic Q&A pair for clarity, relevance, and completeness.\n"
                "Return JSON only: {\"relevance\": 1-5, \"completeness\": 1-5, \"notes\": \"...\"}\n\n"
                f"Domain: {rec.domain}\nQuestion: {rec.question}\nAnswer: {rec.answer}"
            )
            try:
                res = await provider.generate(
                    model_name=evaluator_model,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.1,
                    max_tokens=256,
                    json_mode=True,
                )
                parsed = extract_json_object(res.content)
                evaluations.append(
                    {
                        "record_id": rec.id,
                        "evaluator_model": evaluator_model,
                        "factually_verified": False,
                        "assessment": parsed,
                    }
                )
            except Exception as exc:
                evaluations.append(
                    {
                        "record_id": rec.id,
                        "evaluator_model": evaluator_model,
                        "factually_verified": False,
                        "error": str(exc),
                    }
                )
        return evaluations
