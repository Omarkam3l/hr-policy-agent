"""14 · semantic_caching — in-memory semantic cache for repeated HR questions.

Caches (question embedding -> grounded answer) pairs using cosine similarity
against config.SEMANTIC_CACHE_THRESHOLD (default 0.93), bounded by:
  - config.SEMANTIC_CACHE_MAX_ENTRIES (LRU eviction)
  - config.SEMANTIC_CACHE_TTL_SECONDS (time-to-live expiry)

Safety & conversation-memory rules for callers (pipeline.py):
  1. Always run guardrails.check_input() BEFORE lookup — never serve a cached
     answer to a blocked prompt.
  2. Only call store() AFTER guardrails.check_output() passes — never cache
     an unsafe answer.
  3. On a cache hit, call thread_memory.record_turn() so follow-ups ("tell me
     more about that") still have the cached turn in conversation memory.
  4. Skip cache lookup/store on context-dependent follow-up turns when prior
     thread history exists, so vague follow-ups don't collide across topics.
"""

from __future__ import annotations

import logging
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from langsmith import traceable

from hr_policy_rag.assisstant import config

logger = logging.getLogger(__name__)


@dataclass
class _CacheEntry:
    question: str
    answer: str
    vector: np.ndarray  # L2-normalized float32 vector
    created_at: float


def _normalize_text(text: str) -> str:
    return " ".join(text.strip().lower().split())


def _normalize_vector(raw: list[float] | np.ndarray) -> np.ndarray:
    vec = np.asarray(raw, dtype=np.float32)
    norm = float(np.linalg.norm(vec))
    if norm == 0.0:
        return vec
    return vec / norm


@lru_cache(maxsize=1)
def _default_embedder() -> Callable[[str], list[float]]:
    from hr_policy_rag.assisstant.embeddings import create_embeddings

    embeddings = create_embeddings()
    return embeddings.embed_query


class SemanticCache:
    """Thread-safe in-memory semantic cache with exact-match fast path,
    cosine-similarity lookup, TTL expiration, and LRU eviction."""

    def __init__(
        self,
        *,
        threshold: float = config.SEMANTIC_CACHE_THRESHOLD,
        max_entries: int = config.SEMANTIC_CACHE_MAX_ENTRIES,
        ttl_seconds: int = config.SEMANTIC_CACHE_TTL_SECONDS,
        embed_fn: Callable[[str], list[float]] | None = None,
    ) -> None:
        self.threshold = threshold
        self.max_entries = max_entries
        self.ttl_seconds = ttl_seconds
        self._embed_fn = embed_fn
        self._entries: OrderedDict[str, _CacheEntry] = OrderedDict()
        self._lock = threading.Lock()
        self.hits = 0
        self.misses = 0

    def _embed(self, text: str) -> np.ndarray:
        embed_fn = self._embed_fn or _default_embedder()
        return _normalize_vector(embed_fn(text))

    def _prune_expired_locked(self, now: float) -> None:
        if self.ttl_seconds <= 0:
            self._entries.clear()
            return
        expired = [
            key
            for key, entry in self._entries.items()
            if (now - entry.created_at) > self.ttl_seconds
        ]
        for key in expired:
            del self._entries[key]

    def lookup(
        self,
        question: str,
        *,
        vector: np.ndarray | None = None,
    ) -> tuple[str | None, float, np.ndarray | None]:
        """Search the cache for an exact or semantically equivalent question.

        Returns:
            (answer_or_none, similarity_score, normalized_query_vector)
            Passing the returned vector into `store(..., vector=vec)` avoids
            re-embedding the same question on a cache miss.
        """
        norm_key = _normalize_text(question)
        if not norm_key or self.max_entries <= 0:
            return None, 0.0, vector

        now = time.monotonic()

        # 1. Exact normalized match fast path (0ms, no embedding call)
        with self._lock:
            self._prune_expired_locked(now)
            exact = self._entries.get(norm_key)
            if exact is not None:
                self._entries.move_to_end(norm_key)
                self.hits += 1
                logger.info("Semantic cache EXACT hit for %r", question[:60])
                return exact.answer, 1.0, exact.vector
            has_entries = bool(self._entries)

        # 2. Compute embedding once (outside lock so network I/O doesn't block other threads)
        query_vec = vector
        if query_vec is None:
            try:
                query_vec = self._embed(question)
            except Exception:
                logger.warning("Semantic cache embedding failed on lookup; treating as miss", exc_info=True)
                with self._lock:
                    self.misses += 1
                return None, 0.0, None

        if not has_entries:
            with self._lock:
                self.misses += 1
            return None, 0.0, query_vec

        # 3. Cosine similarity scan across unexpired entries (dot product of unit vectors)
        with self._lock:
            self._prune_expired_locked(time.monotonic())
            best_key: str | None = None
            best_score = -1.0
            for key, entry in self._entries.items():
                score = float(np.dot(entry.vector, query_vec))
                if score > best_score:
                    best_score = score
                    best_key = key

            if best_key is not None and best_score >= self.threshold:
                hit_entry = self._entries[best_key]
                self._entries.move_to_end(best_key)
                self.hits += 1
                logger.info(
                    "Semantic cache HIT (score=%.4f >= %.2f): %r -> %r",
                    best_score,
                    self.threshold,
                    question[:50],
                    hit_entry.question[:50],
                )
                return hit_entry.answer, best_score, query_vec

            self.misses += 1
            return None, max(best_score, 0.0), query_vec

    def store(
        self,
        question: str,
        answer: str,
        *,
        vector: np.ndarray | None = None,
    ) -> None:
        """Insert or refresh a (question, answer) entry in the cache."""
        norm_key = _normalize_text(question)
        if not norm_key or not answer or self.max_entries <= 0:
            return

        query_vec = vector
        if query_vec is None:
            try:
                query_vec = self._embed(question)
            except Exception:
                logger.warning("Semantic cache embedding failed on store; skipping cache write", exc_info=True)
                return

        now = time.monotonic()
        with self._lock:
            self._prune_expired_locked(now)
            self._entries[norm_key] = _CacheEntry(
                question=question.strip(),
                answer=answer,
                vector=query_vec,
                created_at=now,
            )
            self._entries.move_to_end(norm_key)
            while len(self._entries) > self.max_entries:
                self._entries.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self.hits = 0
            self.misses = 0

    def stats(self) -> dict[str, int | float]:
        with self._lock:
            self._prune_expired_locked(time.monotonic())
            total = self.hits + self.misses
            return {
                "size": len(self._entries),
                "max_entries": self.max_entries,
                "hits": self.hits,
                "misses": self.misses,
                "hit_rate": round(self.hits / total, 4) if total else 0.0,
            }


@lru_cache(maxsize=1)
def get_semantic_cache() -> SemanticCache:
    """Process-wide singleton semantic cache."""
    return SemanticCache()


@traceable(name="semantic_cache_lookup")
def lookup_cache(question: str) -> tuple[str | None, float, np.ndarray | None]:
    """LangSmith-traced lookup on the shared semantic cache."""
    return get_semantic_cache().lookup(question)


@traceable(name="semantic_cache_store")
def store_in_cache(
    question: str,
    answer: str,
    *,
    vector: np.ndarray | None = None,
) -> None:
    """LangSmith-traced store on the shared semantic cache."""
    get_semantic_cache().store(question, answer, vector=vector)


def clear_cache() -> None:
    """Clear the shared semantic cache (useful in tests or after re-ingestion)."""
    get_semantic_cache().clear()
