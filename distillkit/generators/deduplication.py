"""Question deduplication across sets and batches."""

from __future__ import annotations

import re
import string
from difflib import SequenceMatcher


def normalize_question_text(text: str) -> str:
    """Normalize question text for exact/near-duplicate comparison."""
    lowered = text.lower().strip()
    no_punct = lowered.translate(str.maketrans("", "", string.punctuation))
    return re.sub(r"\s+", " ", no_punct).strip()


class QuestionDeduplicator:
    """Tracks previously accepted questions and detects exact, normalized, and similar duplicates."""

    def __init__(
        self,
        *,
        similarity_threshold: float = 0.85,
        enable_similarity: bool = True,
        existing_questions: list[str] | None = None,
    ) -> None:
        self.similarity_threshold = similarity_threshold
        self.enable_similarity = enable_similarity
        self._normalized_seen: set[str] = set()
        self._raw_seen: list[str] = []
        self.rejected_count: int = 0

        if existing_questions:
            for q in existing_questions:
                self.register(q)

    def is_duplicate(self, question_text: str) -> tuple[bool, str | None]:
        """Return (True, reason) if the question duplicates an existing one."""
        norm = normalize_question_text(question_text)
        if not norm:
            return True, "empty_after_normalization"
        if norm in self._normalized_seen:
            return True, "exact_or_normalized_duplicate"

        if self.enable_similarity:
            for prev_norm in self._normalized_seen:
                ratio = SequenceMatcher(None, norm, prev_norm).ratio()
                if ratio >= self.similarity_threshold:
                    return True, f"similarity_duplicate({ratio:.2f})"
        return False, None

    def register(self, question_text: str) -> None:
        """Record an accepted question so future checks compare against it."""
        norm = normalize_question_text(question_text)
        if norm and norm not in self._normalized_seen:
            self._normalized_seen.add(norm)
            self._raw_seen.append(question_text.strip())

    def recent_questions(self, limit: int = 50) -> list[str]:
        """Return the most recent accepted questions for prompt context."""
        return self._raw_seen[-limit:]
