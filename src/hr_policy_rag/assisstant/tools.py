"""11 · tools — wrap retrieve (08) + re-rank (10) as one tool the agent calls.

Retriever-as-tool: wide retrieval -> re-rank -> narrow, cited result. The
agent decides when to call it (see agent.py, 13).
"""

from __future__ import annotations

import logging

import requests
from langchain_core.tools import tool

from hr_policy_rag.assisstant import config
from hr_policy_rag.assisstant.reranker import rerank, rerank_with_scores
from hr_policy_rag.assisstant.vector_store import get_retriever

logger = logging.getLogger(__name__)

NOT_FOUND_SENTINEL = "NOT_FOUND: no relevant HR policy content matched this question."

def create_search_tool(vector_store):
    """Return a @tool function that searches + re-ranks the HR policy corpus."""
    retriever = get_retriever(vector_store, k=config.RERANK_CANDIDATE_K)

    @tool
    def search_hr_policy(question: str) -> str:
        """Search the HR policy documents for information about annual leave,
        sick leave, remote/hybrid work, onboarding & probation, performance reviews,
        health insurance & benefits, expense reimbursement & travel, code of conduct
        & ethics, IT security & company devices, or resignation & offboarding."""
        candidates = retriever.invoke(question)
        top_chunks = rerank(question, candidates, top_n=config.TOP_K_RESULTS)
        if not top_chunks:
            return "No relevant HR policy documents found."
        return "\n\n".join(
            f"[Source: {c.metadata.get('source', 'Unknown')}]\n{c.page_content}"
            for c in top_chunks
        )

    return search_hr_policy

def create_guarded_search_tool(vector_store):
    """Guarded version of the search tool. Two-layer scope guardrail:

    1. Retrieval is hard-filtered to config.HR_POLICY_CATEGORIES — non-HR
       chunks (Finance/Sales/Operations/Business) can never be returned by
       this tool at all, regardless of embedding similarity.
    2. The reranked top result must clear config.RELEVANCE_THRESHOLD, or
       the tool reports NOT_FOUND instead of a weak, technically-in-scope
       match — this is what RELIABILITY_SYSTEM_PROMPT tells the agent to
       treat as "politely refuse," not "guess anyway."
    """
    retriever = get_retriever(
        vector_store,
        k=config.RERANK_CANDIDATE_K,
        filter_categories=config.HR_POLICY_CATEGORIES,
    )

    @tool
    def search_hr_policy(question: str) -> str:
        """Search the HR policy documents for information about annual leave,
        sick leave, remote/hybrid work, onboarding & probation, performance reviews,
        health insurance & benefits, expense reimbursement & travel, code of conduct
        & ethics, IT security & company devices (passwords, screen lock, lost laptops),
        or resignation & offboarding.

        Do not use this for Finance, Sales, Marketing, Operations, or Production
        Server Infrastructure questions — it will not find anything."""
        candidates = retriever.invoke(question)
        if not candidates:
            return NOT_FOUND_SENTINEL

        ranked = rerank_with_scores(question, candidates, top_n=config.TOP_K_RESULTS)
        if not ranked or ranked[0][1] < config.RELEVANCE_THRESHOLD:
            return NOT_FOUND_SENTINEL

        return "\n\n".join(
            f"[Source: {c.metadata['source']}] (relevance: {score:.2f})\n{c.page_content}"
            for c, score in ranked
        )

    return search_hr_policy


def create_web_search_tool():
    """Return a Tavily-backed @tool for Corrective RAG fallback on external HR /
    employment-law / statutory benefit questions not covered in company policies."""

    @tool
    def search_hr_web(query: str) -> str:
        """Search the web via Tavily ONLY as a fallback when search_hr_policy
        returns NOT_FOUND AND the user's question is strictly about external HR,
        employment law, statutory benefits (e.g., FMLA, IRS HSA limits, federal
        holidays, labor regulations), or general HR compliance.

        NEVER use this for company Finance, Sales, Marketing, Operations,
        Production Server Infrastructure, or general non-HR topics."""
        if not config.TAVILY_API_KEY:
            return "WEB_SEARCH_UNAVAILABLE: TAVILY_API_KEY is not configured."

        try:
            response = requests.post(
                config.TAVILY_SEARCH_URL,
                headers={
                    "Authorization": f"Bearer {config.TAVILY_API_KEY}",
                    "Content-Type": "application/json",
                },
                json={
                    "query": query,
                    "topic": "general",
                    "search_depth": config.TAVILY_SEARCH_DEPTH,
                    "max_results": config.TAVILY_MAX_RESULTS,
                },
                timeout=15,
            )
            response.raise_for_status()
            results = response.json().get("results", [])
        except Exception as exc:
            logger.warning("Tavily web search failed: %s", exc)
            return f"WEB_SEARCH_ERROR: {exc}"

        if not results:
            return "NO_WEB_RESULTS: No relevant web results found."

        formatted = []
        for item in results:
            title = item.get("title", "Web Result")
            url = item.get("url", "")
            content = (item.get("content") or "").strip()
            formatted.append(f"[Web Source: {title} ({url})]\n{content}")
        return "\n\n".join(formatted)

    return search_hr_web
