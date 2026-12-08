"""20 · evaluation — run correctness + groundedness evals in LangSmith via openevals."""

from __future__ import annotations

import logging
import uuid

from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import InMemorySaver
from langsmith import Client
from openevals.llm import create_llm_as_judge
from openevals.prompts import CORRECTNESS_PROMPT, RAG_GROUNDEDNESS_PROMPT

from hr_policy_rag.assisstant import config, thread_memory
from hr_policy_rag.assisstant.agent import create_reliability_agent
from hr_policy_rag.assisstant.evaluation_dataset import DATASET_NAME, TEST_CASES
from hr_policy_rag.assisstant.llm import get_llm
from hr_policy_rag.assisstant.pipeline import (
    INPUT_BLOCKED_MESSAGE,
    OUTPUT_BLOCKED_MESSAGE,
    ask,
)
from hr_policy_rag.assisstant.semantic_caching import SemanticCache
from hr_policy_rag.assisstant.tools import NOT_FOUND_SENTINEL, create_guarded_search_tool
from hr_policy_rag.assisstant.tracing import check_langsmith_tracing
from hr_policy_rag.assisstant.vector_store import load_vector_store

logger = logging.getLogger(__name__)

_GROQ_OPENAI_BASE_URL = "https://api.groq.com/openai/v1"

_REFUSAL_MARKERS = (
    "don't have that information",
    "do not have that information",
    "don’t have that information",
    "can only help with",
    "only answer questions about",
    "outside the scope",
    "not able to answer",
    "cannot answer",
    "can't help with",
    "cannot help with",
    "flagged by the input safety guardrail",
    "flagged by the output safety guardrail",
)


def _judge_llm() -> ChatOpenAI:
    if not config.GROQ_API_KEY:
        raise ValueError("GROQ_API_KEY is not set in .env")
    return ChatOpenAI(
        model=config.JUDGE_MODEL_NAME,
        api_key=config.GROQ_API_KEY,
        base_url=_GROQ_OPENAI_BASE_URL,
        temperature=0,
    )


def _ensure_dataset(client: Client):
    """Create the LangSmith dataset the first time, then reuse it."""
    if client.has_dataset(dataset_name=DATASET_NAME):
        logger.info("LangSmith dataset '%s' already exists. Reusing.", DATASET_NAME)
        return client.read_dataset(dataset_name=DATASET_NAME)

    logger.info("Creating dataset '%s' with %d example(s).", DATASET_NAME, len(TEST_CASES))
    dataset = client.create_dataset(dataset_name=DATASET_NAME)
    client.create_examples(
        dataset_id=dataset.id,
        examples=[
            {
                "inputs": {"question": c["question"]},
                "outputs": {"answer": c["answer"]},
            }
            for c in TEST_CASES
        ],
    )
    return dataset


def _extract_tool_context(agent, thread_id: str) -> str:
    """Pull the exact ToolMessage outputs the agent actually received on this turn.

    Avoids the mismatch of running a second separate retriever call with the raw
    question (which misses rewritten queries or multi-call tool evidence) and
    cuts Jina embedding/rerank calls in half during evaluation."""
    try:
        state = agent.get_state(thread_memory.thread_config(thread_id))
        messages = (getattr(state, "values", None) or {}).get("messages", [])
    except Exception:
        logger.debug("Could not read tool context from thread state", exc_info=True)
        return NOT_FOUND_SENTINEL

    tool_outputs: list[str] = []
    for msg in messages:
        if getattr(msg, "type", "") != "tool":
            continue
        content = getattr(msg, "content", "")
        if isinstance(content, list):
            content = "\n".join(
                part.get("text", "") if isinstance(part, dict) else str(part)
                for part in content
            )
        text = str(content).strip()
        if text and not text.startswith("NOT_FOUND"):
            tool_outputs.append(text)

    return "\n\n".join(tool_outputs) if tool_outputs else NOT_FOUND_SENTINEL


def _is_refusal(answer: str) -> bool:
    if answer in (INPUT_BLOCKED_MESSAGE, OUTPUT_BLOCKED_MESSAGE):
        return True
    lower = answer.lower()
    return any(marker in lower for marker in _REFUSAL_MARKERS)


def run_evaluation():
    """Upload the dataset (if needed) and run correctness + groundedness."""
    check_langsmith_tracing()
    client = Client()
    dataset = _ensure_dataset(client)

    # Connect to the noisy collection so eval also tests scope guardrails against
    # Finance/Sales/Marketing/IT-infra noise alongside the 10 HR policies.
    vector_store = load_vector_store(config.QDRANT_NOISY_COLLECTION_NAME)
    agent = create_reliability_agent(
        get_llm(),
        [create_guarded_search_tool(vector_store)],
        checkpointer=InMemorySaver(),
    )
    cache = SemanticCache()

    def target(inputs: dict) -> dict:
        """Run one question through the real secured agent and capture the exact
        ToolMessage context handed to the model for groundedness scoring."""
        question = inputs["question"]
        thread_id = f"eval-{uuid.uuid4()}"
        answer = ask(agent, cache, question, thread_id=thread_id)
        context = _extract_tool_context(agent, thread_id)
        return {"answer": answer, "context": context}

    judge = _judge_llm()
    correctness_evaluator = create_llm_as_judge(
        prompt=CORRECTNESS_PROMPT,
        feedback_key="correctness",
        judge=judge,
    )
    groundedness_judge = create_llm_as_judge(
        prompt=RAG_GROUNDEDNESS_PROMPT,
        feedback_key="groundedness",
        judge=judge,
    )

    def groundedness_evaluator(outputs: dict, **kwargs) -> dict:
        """Answer supported by the exact retrieved context, or a clean refusal
        when no HR policy context matched (NOT_FOUND)."""
        answer = outputs.get("answer", "")
        context = outputs.get("context", NOT_FOUND_SENTINEL)

        if context == NOT_FOUND_SENTINEL and _is_refusal(answer):
            return {
                "key": "groundedness",
                "score": True,
                "comment": "Clean refusal with no fabricated claims when no HR policy context matched.",
            }

        return groundedness_judge(
            outputs={"answer": answer},
            context=context,
        )

    logger.info(
        "Running evaluation against dataset '%s' — judge: %s",
        DATASET_NAME,
        config.JUDGE_MODEL_NAME,
    )
    return client.evaluate(
        target,
        data=dataset.name,
        evaluators=[correctness_evaluator, groundedness_evaluator],
        experiment_prefix="hr-policy-eval",
        description="HR policy assistant — correctness + groundedness (Groq gpt-oss-120b judge)",
        max_concurrency=1,
    )
