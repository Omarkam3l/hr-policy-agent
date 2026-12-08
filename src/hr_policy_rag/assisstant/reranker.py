"""10 · reranker — re-rank retrieved candidates with Jina's cross-encoder.

Retrieval (08) is fast but rough; the reranker reads the question and each
candidate chunk *together* and re-scores the shortlist. Plain REST call — no
extra SDK beyond `requests`. See https://jina.ai/reranker/
"""

from __future__ import annotations

import logging
import time

import requests
from langchain_core.documents import Document

from hr_policy_rag.assisstant import config

logger = logging.getLogger(__name__)


def rerank_with_scores(
    query: str,
    candidates: list[Document],
    top_n: int = config.TOP_K_RESULTS,
) -> list[tuple[Document, float]]:
    """Re-rank `candidates` (a wide shortlist — see RERANK_CANDIDATE_K) and
    return the top `top_n` (Document, score) pairs, best first."""
    if not candidates or top_n <= 0:
        return []

    config.validate_config(("JINA_API_KEY",))

    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {config.JINA_API_KEY}",
    }
    payload = {
        "model": config.RERANKER_MODEL_NAME,
        "query": query,
        "top_n": min(top_n, len(candidates)),
        "documents": [c.page_content for c in candidates],
        "return_documents": False,
    }

    response = None
    for attempt in range(4):
        response = requests.post(
            config.JINA_RERANK_URL,
            headers=headers,
            json=payload,
            timeout=30,
        )
        if response.status_code not in (429, 500, 502, 503, 504) or attempt == 3:
            break
        delay = 1.0 * (attempt + 1)
        logger.warning(
            "Jina reranker HTTP %d; retrying in %.1fs (%d/3)...",
            response.status_code,
            delay,
            attempt + 1,
        )
        time.sleep(delay)

    assert response is not None
    response.raise_for_status()
    # each result carries an "index" back into the original candidates list
    ranked = response.json()["results"]
    return [(candidates[r["index"]], r["relevance_score"]) for r in ranked]


def rerank(
    query: str,
    candidates: list[Document],
    top_n: int = config.TOP_K_RESULTS,
) -> list[Document]:
    """Just the re-ordered Documents, no scores. Thin wrapper around rerank_with_scores()."""
    return [doc for doc, _score in rerank_with_scores(query, candidates, top_n)]
