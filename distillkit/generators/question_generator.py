"""Question generation engine with Pydantic validation and bounded regeneration."""

from __future__ import annotations

import asyncio
from collections.abc import Callable

from pydantic import ValidationError

from distillkit.core.config import GenerationConfig
from distillkit.core.exceptions import ModelGenerationError, QuestionValidationError
from distillkit.core.models import GeneratedQuestion, QuestionBatchResponse
from distillkit.generators.deduplication import QuestionDeduplicator
from distillkit.generators.json_utils import extract_json_object
from distillkit.providers.base import BaseModelProvider

QUESTION_SYSTEM_PROMPT = (
    "You are a specialized synthetic dataset question generator. "
    "You always return valid JSON only, strictly matching the requested schema, "
    "without answers or extra commentary."
)


def build_question_prompt(
    config: GenerationConfig,
    *,
    batch_number: int,
    set_number: int,
    question_count: int,
    previous_questions: list[str],
    source_context: str | None = None,
) -> str:
    """Build the structured question-generation prompt for a single set."""
    q_types = ", ".join(qt.value for qt in config.question_types)
    instructions_parts: list[str] = []
    if config.custom_instructions:
        instructions_parts.append(config.custom_instructions)
    if config.topics_to_include:
        instructions_parts.append(f"Topics to include: {', '.join(config.topics_to_include)}.")
    if config.topics_to_exclude:
        instructions_parts.append(f"Topics to exclude: {', '.join(config.topics_to_exclude)}.")
    if config.language and config.language.lower() != "english":
        instructions_parts.append(f"Write all questions in {config.language}.")
    if config.question_length:
        instructions_parts.append(f"Target question length: {config.question_length}.")

    custom_block = "\n".join(instructions_parts) if instructions_parts else "None"
    prev_block = (
        "\n".join(f"- {q}" for q in previous_questions) if previous_questions else "None"
    )
    context_block = f"\nSOURCE CONTEXT:\n{source_context}\n" if source_context else ""
    source_req = (
        "\n11. Ground every question strictly in the SOURCE CONTEXT and set "
        '"source_reference" to the exact source identifier (e.g., CVE ID) from SOURCE CONTEXT.'
        if source_context
        else ""
    )
    source_ref_schema = ',\n      "source_reference": "..."' if source_context else ""

    return (
        f"DOMAIN:\n{config.domain}\n\n"
        f"BATCH:\n{batch_number}\n\n"
        f"SET:\n{set_number}\n\n"
        f"QUESTION COUNT:\n{question_count}\n\n"
        f"DIFFICULTY DISTRIBUTION:\n{config.difficulty_distribution.to_prompt_string()}\n\n"
        f"QUESTION TYPES:\n{q_types}\n\n"
        f"USER INSTRUCTIONS:\n{custom_block}\n\n"
        f"PREVIOUS QUESTIONS:\n{prev_block}\n"
        f"{context_block}\n"
        "TASK:\n\n"
        f"Generate exactly {question_count} distinct questions.\n\n"
        "Requirements:\n\n"
        "1. Every question must belong to the selected domain.\n"
        "2. Follow the requested difficulty distribution.\n"
        "3. Follow the selected question types.\n"
        "4. Avoid duplicate and near-duplicate questions.\n"
        "5. Avoid vague or meaningless questions.\n"
        "6. Make questions independently answerable.\n"
        "7. Do not provide answers.\n"
        "8. Return structured JSON only.\n"
        "9. Include a stable question ID.\n"
        "10. Include question type and difficulty."
        f"{source_req}\n\n"
        "Return:\n\n"
        "{\n"
        '  "questions": [\n'
        "    {\n"
        '      "question_id": "...",\n'
        '      "question": "...",\n'
        '      "type": "...",\n'
        f'      "difficulty": "..."{source_ref_schema}\n'
        "    }\n"
        "  ]\n"
        "}"
    )


class QuestionGenerator:
    """Generates, validates, and deduplicates question sets using a model provider."""

    def __init__(
        self,
        provider: BaseModelProvider,
        config: GenerationConfig,
        deduplicator: QuestionDeduplicator | None = None,
        *,
        record_usage: Callable[[int | None, int | None], None] | None = None,
    ) -> None:
        self.provider = provider
        self.record_usage = record_usage
        self.config = config
        self.deduplicator = deduplicator or QuestionDeduplicator(
            similarity_threshold=config.execution.similarity_threshold,
            enable_similarity=config.execution.enable_similarity_dedup,
            similarity_window_size=config.execution.similarity_window_size,
        )
        self.total_duration_seconds: float = 0.0
        self.retry_count: int = 0

    def _make_stable_id(self, batch_number: int, set_number: int, index_in_set: int) -> str:
        prefix = self.config.domain_slug()[:8] or "ds"
        effective_batch = batch_number + self.config.batch_number_offset
        global_idx = (
            (effective_batch - 1) * self.config.sets_per_batch * self.config.questions_per_set
            + (set_number - 1) * self.config.questions_per_set
            + index_in_set
        )
        return f"{prefix}_{global_idx:06d}"

    async def generate_set(
        self,
        *,
        batch_number: int,
        set_number: int,
        source_context: str | None = None,
    ) -> list[GeneratedQuestion]:
        """Generate exactly `questions_per_set` unique validated questions for a set."""
        target_count = self.config.questions_per_set
        accepted: list[GeneratedQuestion] = []
        max_attempts = self.config.execution.max_question_regeneration_attempts
        last_error: str = ""

        for attempt in range(1, max_attempts + 1):
            needed = target_count - len(accepted)
            if needed <= 0:
                break

            prompt = build_question_prompt(
                self.config,
                batch_number=batch_number,
                set_number=set_number,
                question_count=needed,
                previous_questions=self.deduplicator.recent_questions(50),
                source_context=source_context,
            )
            messages: list[dict[str, str]] = [
                {"role": "system", "content": QUESTION_SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ]

            try:
                result = await self.provider.generate(
                    model_name=self.config.model,
                    messages=messages,
                    temperature=self.config.provider_config.temperature,
                    max_tokens=self.config.provider_config.max_tokens,
                    json_mode=True,
                )
                if self.record_usage is not None:
                    self.record_usage(result.prompt_tokens, result.completion_tokens)
                self.total_duration_seconds += result.duration_seconds
                raw_obj = extract_json_object(result.content)
                parsed = QuestionBatchResponse.model_validate(raw_obj)
            except (ModelGenerationError, ValueError, ValidationError) as exc:
                if isinstance(exc, ModelGenerationError) and (
                    exc.details.get("retryable") is False
                    or exc.details.get("error_code") == "daily_quota_exhausted"
                ):
                    raise
                last_error = str(exc)
                self.retry_count += 1
                if attempt < max_attempts:
                    await asyncio.sleep(self.config.execution.retry_delay_seconds)
                continue

            for q in parsed.questions:
                if len(accepted) >= target_count:
                    break
                is_dup, _reason = self.deduplicator.is_duplicate(q.question)
                if is_dup:
                    self.deduplicator.rejected_count += 1
                    continue
                self.deduplicator.register(q.question)
                stable_id = self._make_stable_id(batch_number, set_number, len(accepted) + 1)
                accepted.append(
                    GeneratedQuestion(
                        question_id=stable_id,
                        question=q.question.strip(),
                        type=q.type.strip().lower(),
                        difficulty=q.difficulty.strip().lower(),
                        source_reference=q.source_reference,
                    )
                )

            if len(accepted) < target_count:
                self.retry_count += 1
                last_error = (
                    f"Generated {len(accepted)}/{target_count} unique valid questions."
                )

        if len(accepted) != target_count:
            raise QuestionValidationError(
                f"Failed to generate {target_count} valid unique questions for "
                f"batch {batch_number}, set {set_number} after {max_attempts} attempts: {last_error}"
            )

        return accepted
