"""Answer generation engine with validation, retries, and failure tracking."""

from __future__ import annotations

import asyncio

from pydantic import ValidationError

from distillkit.core.config import GenerationConfig
from distillkit.core.exceptions import AnswerValidationError, ModelGenerationError
from distillkit.core.models import (
    DatasetRecord,
    GeneratedAnswer,
    GeneratedQuestion,
    RecordStatus,
)
from distillkit.generators.json_utils import extract_json_object
from distillkit.providers.base import BaseModelProvider

ANSWER_SYSTEM_PROMPT = (
    "You are an expert subject-matter assistant. "
    "Provide technically accurate, clear, and complete answers in valid JSON format only."
)


def build_answer_prompt(
    config: GenerationConfig,
    question: GeneratedQuestion,
    *,
    source_context: str | None = None,
) -> str:
    """Build the structured answer-generation prompt for a single question."""
    extra_rules: list[str] = []
    if config.language and config.language.lower() != "english":
        extra_rules.append(f"Write the answer in {config.language}.")
    if config.expected_answer_length:
        extra_rules.append(f"Expected answer length: {config.expected_answer_length}.")
    if source_context:
        extra_rules.append(
            "Use the provided SOURCE CONTEXT and clearly distinguish source-supported claims from inference."
        )

    extra_block = "\n".join(f"- {r}" for r in extra_rules)
    context_block = f"\nSOURCE CONTEXT:\n{source_context}\n" if source_context else ""

    return (
        f"DOMAIN:\n{config.domain}\n\n"
        f"QUESTION_ID:\n{question.question_id}\n\n"
        f"QUESTION:\n{question.question}\n\n"
        f"DIFFICULTY:\n{question.difficulty}\n\n"
        f"QUESTION TYPE:\n{question.type}\n"
        f"{context_block}\n"
        "TASK:\n\n"
        "Provide a technically accurate, informative and complete answer.\n\n"
        "Requirements:\n\n"
        "1. Answer the exact question.\n"
        "2. Remain within the selected domain.\n"
        "3. Explain important concepts clearly.\n"
        "4. Use examples where useful.\n"
        "5. Include technical detail appropriate to the difficulty.\n"
        "6. Do not invent references, experimental results or facts.\n"
        "7. If you cannot answer confidently, explicitly state uncertainty.\n"
        "8. Return the answer as structured JSON.\n"
        f"{extra_block}\n\n"
        "Return:\n\n"
        "{\n"
        f'  "question_id": "{question.question_id}",\n'
        '  "answer": "...",\n'
        '  "status": "completed"\n'
        "}"
    )


class AnswerGenerator:
    """Generates and validates teacher-model answers for individual questions."""

    def __init__(self, provider: BaseModelProvider, config: GenerationConfig) -> None:
        self.provider = provider
        self.config = config
        self.total_duration_seconds: float = 0.0
        self.retry_count: int = 0

    async def generate_answer(
        self,
        question: GeneratedQuestion,
        *,
        batch_number: int,
        set_number: int,
        source_context: str | None = None,
    ) -> DatasetRecord:
        """Obtain and validate an answer for one question, with bounded retries."""
        teacher_model = self.config.effective_teacher_model
        max_attempts = self.config.execution.max_retries + 1
        last_error = "Unknown error"
        attempts_used = 0

        for attempt in range(1, max_attempts + 1):
            attempts_used = attempt
            prompt = build_answer_prompt(
                self.config, question, source_context=source_context
            )
            messages: list[dict[str, str]] = [
                {"role": "system", "content": ANSWER_SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ]

            try:
                result = await self.provider.generate(
                    model_name=teacher_model,
                    messages=messages,
                    temperature=self.config.provider_config.temperature,
                    max_tokens=self.config.provider_config.max_tokens,
                    json_mode=True,
                )
                self.total_duration_seconds += result.duration_seconds
                raw_obj = extract_json_object(result.content)
                parsed = GeneratedAnswer.model_validate(raw_obj)

                if parsed.question_id != question.question_id:
                    raise AnswerValidationError(
                        f"Question-answer ID mismatch: expected {question.question_id!r}, "
                        f"got {parsed.question_id!r}."
                    )
                if not parsed.answer.strip():
                    raise AnswerValidationError("Model returned an empty answer.")

                return DatasetRecord(
                    id=question.question_id,
                    domain=self.config.domain_slug(),
                    batch=batch_number,
                    set=set_number,
                    question=question.question,
                    answer=parsed.answer.strip(),
                    difficulty=question.difficulty,
                    question_type=question.type,
                    teacher_model=teacher_model,
                    status=RecordStatus.COMPLETED,
                    retry_count=attempt - 1,
                    source_reference=question.source_reference,
                )
            except (ModelGenerationError, AnswerValidationError, ValueError, ValidationError) as exc:
                last_error = str(exc)
                if attempt < max_attempts:
                    self.retry_count += 1
                    await asyncio.sleep(self.config.execution.retry_delay_seconds)

        return DatasetRecord(
            id=question.question_id,
            domain=self.config.domain_slug(),
            batch=batch_number,
            set=set_number,
            question=question.question,
            answer="",
            difficulty=question.difficulty,
            question_type=question.type,
            teacher_model=teacher_model,
            status=RecordStatus.FAILED,
            retry_count=max(0, attempts_used - 1),
            error_message=last_error,
            source_reference=question.source_reference,
        )
