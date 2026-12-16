"""Question deduplication across sets and batches."""

from __future__ import annotations

import hashlib
import re
import string
from collections import Counter, deque
from collections.abc import Iterable
from difflib import SequenceMatcher
from typing import Any


def normalize_question_text(text: str) -> str:
    """Normalize question text for exact/near-duplicate comparison."""
    lowered = text.lower().strip()
    no_punct = lowered.translate(str.maketrans("", "", string.punctuation))
    return re.sub(r"\s+", " ", no_punct).strip()


def hash_normalized_question(norm_text: str) -> bytes:
    """Return a compact 16-byte BLAKE2b digest for normalized question text."""
    return hashlib.blake2b(norm_text.encode("utf-8"), digest_size=16).digest()


class QuestionDeduplicator:
    """Tracks accepted questions using O(1) exact-hash lookup and bounded sliding-window similarity."""

    def __init__(
        self,
        *,
        similarity_threshold: float = 0.85,
        enable_similarity: bool = True,
        similarity_window_size: int = 500,
        existing_questions: Iterable[str] | None = None,
        db: Any | None = None,
        job_id: str | None = None,
        max_in_memory_hashes: int = 100_000,
    ) -> None:
        self.similarity_threshold = similarity_threshold
        self.enable_similarity = enable_similarity
        self.similarity_window_size = max(0, similarity_window_size)
        self._db = db
        self._job_id = job_id
        self._max_in_memory_hashes = max(1, max_in_memory_hashes)
        self._exact_hashes: set[bytes] = set()
        self._hash_fifo: deque[bytes] = deque()
        self._recent_normalized: deque[str] = deque(maxlen=self.similarity_window_size)
        self._recent_counts: deque[tuple[str, int, Counter[str]]] = deque(
            maxlen=self.similarity_window_size
        )
        self._recent_raw: deque[str] = deque(maxlen=max(self.similarity_window_size, 50))
        self.rejected_count: int = 0

        if existing_questions:
            for q in existing_questions:
                self.register(q)

    def _remember_hash(self, q_hash: bytes) -> None:
        if q_hash in self._exact_hashes:
            return
        if self._db is not None and len(self._exact_hashes) >= self._max_in_memory_hashes:
            oldest = self._hash_fifo.popleft()
            self._exact_hashes.discard(oldest)
        self._exact_hashes.add(q_hash)
        if self._db is not None:
            self._hash_fifo.append(q_hash)

    def is_duplicate(self, question_text: str) -> tuple[bool, str | None]:
        """Return (True, reason) if the question duplicates an existing one."""
        norm = normalize_question_text(question_text)
        if not norm:
            return True, "empty_after_normalization"

        q_hash = hash_normalized_question(norm)
        if q_hash in self._exact_hashes:
            return True, "exact_or_normalized_duplicate"

        if self._db is not None and self._job_id is not None:
            if self._db.has_question_hash(self._job_id, q_hash):
                self._remember_hash(q_hash)
                return True, "exact_or_normalized_duplicate"

        if self.enable_similarity and self._recent_counts:
            norm_len = len(norm)
            norm_counts = Counter(norm)
            threshold = self.similarity_threshold
            for prev_norm, prev_len, prev_counts in self._recent_counts:
                total_len = norm_len + prev_len
                if (2.0 * min(norm_len, prev_len)) / total_len < threshold:
                    continue
                min_needed = threshold * total_len * 0.5
                overlap = 0
                for ch, cnt in norm_counts.items():
                    if ch in prev_counts:
                        p_cnt = prev_counts[ch]
                        overlap += cnt if cnt < p_cnt else p_cnt
                if overlap < min_needed:
                    continue
                ratio = SequenceMatcher(None, norm, prev_norm).ratio()
                if ratio >= threshold:
                    return True, f"similarity_duplicate({ratio:.2f})"
        return False, None

    def register(self, question_text: str) -> None:
        """Record an accepted question so future checks compare against it."""
        norm = normalize_question_text(question_text)
        if not norm:
            return
        q_hash = hash_normalized_question(norm)
        is_new_in_mem = q_hash not in self._exact_hashes
        self._remember_hash(q_hash)
        if is_new_in_mem:
            if self.similarity_window_size > 0:
                self._recent_normalized.append(norm)
                self._recent_counts.append((norm, len(norm), Counter(norm)))
            self._recent_raw.append(question_text.strip())

    def recent_questions(self, limit: int = 50) -> list[str]:
        """Return the most recent accepted questions for prompt context."""
        if limit <= 0:
            return []
        return list(self._recent_raw)[-limit:]
