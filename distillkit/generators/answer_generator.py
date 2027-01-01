"""Answer generation engine with validation, retries, and failure tracking."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from typing import Any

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
    if config.custom_instructions:
        extra_rules.append(f"Additional instructions: {config.custom_instructions}")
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
        '8. Return the answer as structured JSON with "answer" as a single Markdown/plain-text string (not a nested JSON object or array).\n'
        f"{extra_block}\n\n"
        "Return:\n\n"
        "{\n"
        f'  "question_id": "{question.question_id}",\n'
        '  "answer": "...",\n'
        '  "status": "completed"\n'
        "}"
    )


def _flatten_structured_answer(value: Any, *, _depth: int = 0) -> str:
    """Convert a structured dict/list answer from small local models into readable Markdown."""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, dict):
        lines: list[str] = []
        for k, v in value.items():
            label = str(k).replace("_", " ").strip().title()
            rendered = _flatten_structured_answer(v, _depth=_depth + 1)
            if not rendered:
                continue
            if "\n" in rendered:
                lines.append(f"**{label}:**\n{rendered}")
            else:
                lines.append(f"**{label}:** {rendered}")
        return "\n\n".join(lines) if _depth == 0 else "\n".join(f"- {line}" for line in lines)
    if isinstance(value, list):
        items = [_flatten_structured_answer(item, _depth=_depth + 1) for item in value]
        return "\n".join(f"- {item}" for item in items if item)
    return "" if value is None else str(value).strip()


class AnswerGenerator:
    """Generates and validates teacher-model answers for individual questions."""

    def __init__(
        self,
        provider: BaseModelProvider,
        config: GenerationConfig,
        *,
        record_usage: Callable[[int | None, int | None], None] | None = None,
    ) -> None:
        self.provider = provider
        self.record_usage = record_usage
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
                if self.record_usage is not None:
                    self.record_usage(result.prompt_tokens, result.completion_tokens)
                self.total_duration_seconds += result.duration_seconds
                raw_obj = extract_json_object(result.content)
                if isinstance(raw_obj.get("answer"), (dict, list)):
                    raw_obj["answer"] = _flatten_structured_answer(raw_obj["answer"])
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
                if isinstance(exc, ModelGenerationError) and (
                    exc.details.get("retryable") is False
                    or exc.details.get("error_code") == "daily_quota_exhausted"
                ):
                    raise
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
