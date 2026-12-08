"""07 · embeddings — turn text into vectors using Jina.

Jina uses a plain API key (JINA_API_KEY) and has a free-tier concurrency cap
(2 concurrent requests). RetryingJinaEmbeddings adds automatic short backoff
on transient 429 / concurrency-limit errors so batch evals and parallel UI
requests stay reliable."""

from __future__ import annotations

import logging
import time
from typing import List

from langchain_community.embeddings import JinaEmbeddings

from hr_policy_rag.assisstant import config

logger = logging.getLogger(__name__)


class RetryingJinaEmbeddings(JinaEmbeddings):
    """JinaEmbeddings with automatic backoff on 429 / concurrency-limit errors."""

    max_retries: int = 4

    def _call_with_retry(self, fn, *args, **kwargs):
        for attempt in range(self.max_retries + 1):
            try:
                return fn(*args, **kwargs)
            except Exception as exc:
                msg = str(exc).lower()
                retryable = any(
                    token in msg
                    for token in ("concurrency limit", "429", "too many requests", "timeout", "502", "503", "504")
                )
                if not retryable or attempt == self.max_retries:
                    raise
                delay = 0.8 * (attempt + 1)
                logger.warning(
                    "Jina embeddings transient error (%s); retrying in %.1fs (%d/%d)...",
                    exc,
                    delay,
                    attempt + 1,
                    self.max_retries,
                )
                time.sleep(delay)
        raise RuntimeError("Jina embeddings retry loop exhausted without returning or raising.")

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return self._call_with_retry(super().embed_documents, texts)

    def embed_query(self, text: str) -> List[float]:
        return self._call_with_retry(super().embed_query, text)


def create_embeddings() -> RetryingJinaEmbeddings:
    """Return a Jina embeddings model with concurrency-limit retry."""
    return RetryingJinaEmbeddings(
        jina_api_key=config.JINA_API_KEY,
        model_name=config.EMBEDDING_MODEL_NAME,
    )
