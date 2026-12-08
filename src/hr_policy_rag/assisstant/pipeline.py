"""17 · pipeline — assemble the full HR Policy Assistant and run chat turns.

Connects Qdrant Cloud (08), Jina reranker + guarded tool (10–11), LiteLLM
Router (12), Safeguard/LlamaFirewall guardrails (13), semantic cache (14),
thread memory (15), LangChain v1 agent (16), and LangSmith tracing (18):

  - build_hr_assistant(checkpointer=None)          -> (agent, cache) on clean `hr_policies`
  - build_reliability_assistant(checkpointer=None) -> (agent, cache) on mixed `hr_policies_noisy_demo`
  - build_plain_assistant(...)                     -> plain agent baseline (no guardrails/cache)
  - ask(agent, cache, question, thread_id=...)     -> full guarded + cached turn
  - ask_plain(agent, question, thread_id=...)      -> raw agent turn (eval / red-team baseline)
"""

from __future__ import annotations

import logging

from langgraph.checkpoint.memory import InMemorySaver

from hr_policy_rag.assisstant import config, thread_memory
from hr_policy_rag.assisstant.agent import create_hr_agent, create_reliability_agent
from hr_policy_rag.assisstant.guardrails import check_input, check_output
from hr_policy_rag.assisstant.llm import create_llm
from hr_policy_rag.assisstant.semantic_caching import SemanticCache
from hr_policy_rag.assisstant.tools import (
    create_guarded_search_tool,
    create_search_tool,
    create_web_search_tool,
)
from hr_policy_rag.assisstant.tracing import check_langsmith_tracing
from hr_policy_rag.assisstant.vector_store import collection_exists, load_vector_store

logger = logging.getLogger(__name__)

INPUT_BLOCKED_MESSAGE = "I can't process that request — it was flagged by the input safety guardrail."
OUTPUT_BLOCKED_MESSAGE = "I can't share that answer as generated — it was flagged by the output safety guardrail."


def _bootstrap_collection(collection_name: str, ingest_fn) -> None:
    if collection_exists(collection_name):
        return
    logger.info(
        "Collection '%s' does not exist — uploading corpus to Backblaze B2 and ingesting...",
        collection_name,
    )
    from hr_policy_rag.assisstant.ingest import upload_corpus_to_b2

    upload_corpus_to_b2()
    ingest_fn()


def _resolve_checkpointer(checkpointer):
    """None (default) -> InMemorySaver; False -> None (for LangGraph Studio);
    any custom checkpointer passes through untouched."""
    if checkpointer is None:
        return InMemorySaver()
    if checkpointer is False:
        return None
    return checkpointer


def build_plain_assistant(
    collection_name: str = config.QDRANT_COLLECTION_NAME,
    ingest_fn=None,
    checkpointer=None,
):
    """Build and return the plain (unguarded) HR assistant baseline."""
    if ingest_fn is None:
        from hr_policy_rag.assisstant.ingest import ingest_hr_policies

        ingest_fn = ingest_hr_policies

    config.check_api_keys()
    check_langsmith_tracing()
    _bootstrap_collection(collection_name, ingest_fn)

    store = load_vector_store(collection_name)
    return create_hr_agent(
        create_llm(),
        [create_search_tool(store)],
        checkpointer=_resolve_checkpointer(checkpointer),
    )


def _build_guarded_assistant(
    collection_name: str,
    ingest_fn,
    checkpointer=None,
    enable_web_search: bool | None = None,
):
    """Build the full reliability + guarded assistant and its semantic cache."""
    config.check_api_keys()
    check_langsmith_tracing()
    _bootstrap_collection(collection_name, ingest_fn)

    store = load_vector_store(collection_name)
    tools = [create_guarded_search_tool(store)]

    use_web = config.ENABLE_WEB_SEARCH if enable_web_search is None else enable_web_search
    if use_web and config.TAVILY_API_KEY:
        tools.append(create_web_search_tool())

    agent = create_reliability_agent(
        create_llm(),
        tools,
        checkpointer=_resolve_checkpointer(checkpointer),
    )
    return agent, SemanticCache()


def build_hr_assistant(checkpointer=None):
    """The app's assistant — guarded stack against the clean `hr_policies`
    collection. Returns (agent, cache); drive it with ask()."""
    from hr_policy_rag.assisstant.ingest import ingest_hr_policies

    return _build_guarded_assistant(
        config.QDRANT_COLLECTION_NAME,
        ingest_hr_policies,
        checkpointer=checkpointer,
    )


def build_reliability_assistant(checkpointer=None):
    """Guarded stack against the mixed HR + noise `hr_policies_noisy_demo`
    collection — used for reliability demos and red-teaming. Returns (agent, cache)."""
    from hr_policy_rag.assisstant.ingest import ingest_noisy_corpus

    return _build_guarded_assistant(
        config.QDRANT_NOISY_COLLECTION_NAME,
        ingest_noisy_corpus,
        checkpointer=checkpointer,
    )


# ---------------------------------------------------------------------------
# Asking
# ---------------------------------------------------------------------------

def ask_plain(agent, question: str, thread_id: str = "default-session") -> str:
    """Raw agent call — no safety guardrail, no cache. Used by evals and the
    red-team plain baseline."""
    return thread_memory.invoke_agent(agent, question, thread_id).text


def ask(
    agent,
    cache: SemanticCache | None,
    question: str,
    thread_id: str = "default-session",
) -> str:
    """Full secure flow: input safety guardrail (current turn + recent user
    history) -> semantic cache -> agent -> output safety guardrail -> cache
    store. Each layer logs a pass/block line."""
    screen_text = thread_memory.input_text_for_screening(agent, question, thread_id)
    input_ok, input_reason = check_input(screen_text)
    logger.info("INPUT GUARDRAIL: %s (%s)", "pass" if input_ok else "block", input_reason)
    if not input_ok:
        # Deliberately not written to memory — keeps blocked prompts out of context.
        return INPUT_BLOCKED_MESSAGE

    query_vec = None
    if cache is not None:
        cached_answer, _score, query_vec = cache.lookup(question)
        if cached_answer is not None:
            thread_memory.record_turn(agent, thread_id, question, cached_answer)
            return cached_answer

    message = thread_memory.invoke_agent(agent, question, thread_id)
    answer = message.text

    output_ok, output_reason = check_output(answer)
    logger.info("OUTPUT GUARDRAIL: %s (%s)", "pass" if output_ok else "block", output_reason)
    if not output_ok:
        thread_memory.overwrite_answer(agent, thread_id, message, OUTPUT_BLOCKED_MESSAGE)
        return OUTPUT_BLOCKED_MESSAGE

    if cache is not None:
        cache.store(question, answer, vector=query_vec)
    return answer


# Backwards-compatible alias
ask_reliably = ask
