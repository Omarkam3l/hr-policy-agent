"""01 · config — central configuration for the HR Policy RAG assistant.

Loads environment variables from the project root `.env` file and groups all
settings by domain: paths, secrets, models, storage, retrieval, caching,
guardrails, and observability.
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[3]
load_dotenv(PROJECT_ROOT / ".env")

DATA_DIR = PROJECT_ROOT / "data" / "raw"
HR_POLICIES_DIR = DATA_DIR / "hr-policies"
OTHER_DATA_DIR = DATA_DIR / "other-data"

# ---------------------------------------------------------------------------
# API Keys & Credentials
# ---------------------------------------------------------------------------
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "").strip()
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()
GROQ_GUARDRAIL_API_KEY = (os.getenv("GROQ_GUARDRAIL_API_KEY") or GROQ_API_KEY).strip()
HUGGINGFACE_API_KEY = os.getenv("HUGGINGFACE_API_KEY", "").strip()
NVIDIA_API_KEY = os.getenv("NVIDIA_API_KEY", "").strip()

JINA_API_KEY = os.getenv("JINA_API_KEY", "").strip()

QDRANT_URL = (os.getenv("QDRANT_URL") or os.getenv("QDRANT_CLOUD_URL") or "").strip()
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY", "").strip()

B2_KEY_ID = os.getenv("B2_KEY_ID", "").strip()
B2_APPLICATION_KEY = os.getenv("B2_APPLICATION_KEY", "").strip()

LANGSMITH_API_KEY = os.getenv("LANGSMITH_API_KEY", "").strip()

TAVILY_API_KEY = os.getenv("TAVILY_API_KEY", "").strip()

# ---------------------------------------------------------------------------
# LLM & Evaluation Models
# ---------------------------------------------------------------------------
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "groq").strip().lower()
LLM_MODEL_NAME = os.getenv("LLM_MODEL_NAME", "qwen/qwen3.8-27b").strip()
LLM_FALLBACK_MODEL_NAME = os.getenv("LLM_FALLBACK_MODEL_NAME", "z-ai/glm-5.3-flash").strip()
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.0"))
OPENROUTER_BASE_URL = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1").strip()

JUDGE_MODEL_NAME = os.getenv("JUDGE_MODEL_NAME", "openai/gpt-oss-120b").strip()

# ---------------------------------------------------------------------------
# Embeddings & Reranker (Jina AI)
# ---------------------------------------------------------------------------
JINA_EMBEDDINGS_URL = "https://api.jina.ai/v1/embeddings"
JINA_RERANK_URL = "https://api.jina.ai/v1/rerank"
EMBEDDING_MODEL_NAME = os.getenv("EMBEDDING_MODEL_NAME", "jina-embeddings-v2-base-en").strip()
EMBEDDING_DIMENSION = int(os.getenv("EMBEDDING_DIMENSION", "768"))
RERANKER_MODEL_NAME = os.getenv(
    "RERANKER_MODEL_NAME", "jina-reranker-v2-base-multilingual"
).strip()

# ---------------------------------------------------------------------------
# Vector Store (Qdrant Cloud — dense + BM25 sparse hybrid)
# ---------------------------------------------------------------------------
QDRANT_COLLECTION_NAME = os.getenv("QDRANT_COLLECTION_NAME", "hr_policies").strip()
QDRANT_NOISY_COLLECTION_NAME = os.getenv(
    "QDRANT_NOISY_COLLECTION_NAME", "hr_policies_noisy_demo"
).strip()
QDRANT_DENSE_VECTOR_NAME = "dense"
QDRANT_SPARSE_VECTOR_NAME = "bm25"
SPARSE_MODEL_NAME = os.getenv("SPARSE_MODEL_NAME", "Qdrant/bm25").strip()

# ---------------------------------------------------------------------------
# Object Storage (Backblaze B2 — S3-compatible raw -> processed zones)
# ---------------------------------------------------------------------------
B2_BUCKET_NAME = os.getenv("B2_BUCKET_NAME", "hr-policy").strip()
B2_ENDPOINT_URL = os.getenv("B2_ENDPOINT_URL", "https://s3.us-east-005.backblazeb2.com").strip()

B2_HR_PREFIX = "raw/hr-policies/"
B2_NOISE_PREFIX = "raw/other-data/"
PROCESSED_HR_PREFIX = "processed/hr-policies/"
PROCESSED_NOISE_PREFIX = "processed/other-data/"

# ---------------------------------------------------------------------------
# Chunking, Retrieval & Policy Scope
# ---------------------------------------------------------------------------
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "500"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "60"))
TOP_K_RESULTS = int(os.getenv("TOP_K_RESULTS", "6"))
RERANK_CANDIDATE_K = int(os.getenv("RERANK_CANDIDATE_K", "12"))
RELEVANCE_THRESHOLD = float(os.getenv("RELEVANCE_THRESHOLD", "0.35"))

HR_POLICY_CATEGORIES = {
    "annual_leave",
    "code_of_conduct",
    "expense_reimbursement",
    "health_insurance",
    "it_security",
    "onboarding_probation",
    "performance_review",
    "remote_work",
    "resignation_offboarding",
    "sick_leave",
}

# ---------------------------------------------------------------------------
# Semantic Cache
# ---------------------------------------------------------------------------
SEMANTIC_CACHE_THRESHOLD = float(os.getenv("SEMANTIC_CACHE_THRESHOLD", "0.93"))
SEMANTIC_CACHE_MAX_ENTRIES = int(os.getenv("SEMANTIC_CACHE_MAX_ENTRIES", "500"))
SEMANTIC_CACHE_TTL_SECONDS = int(os.getenv("SEMANTIC_CACHE_TTL_SECONDS", "3600"))

# ---------------------------------------------------------------------------
# Guardrails
# ---------------------------------------------------------------------------
GUARDRAIL_PROVIDER = os.getenv("GUARDRAIL_PROVIDER", "safeguard").strip().lower()  # "safeguard" | "llamafirewall" | "none"
GUARDRAIL_MODEL_NAME = os.getenv("GUARDRAIL_MODEL_NAME", "openai/gpt-oss-safeguard-20b").strip()
GUARDRAIL_FAIL_OPEN_INPUT = os.getenv("GUARDRAIL_FAIL_OPEN_INPUT", "false").strip().lower() == "true"
GUARDRAIL_FAIL_OPEN_OUTPUT = os.getenv("GUARDRAIL_FAIL_OPEN_OUTPUT", "true").strip().lower() == "true"
GUARDRAIL_HISTORY_TURNS = int(os.getenv("GUARDRAIL_HISTORY_TURNS", "6"))

# ---------------------------------------------------------------------------
# Web Search Fallback (Tavily — Corrective RAG for external HR / labor-law info)
# ---------------------------------------------------------------------------
ENABLE_WEB_SEARCH = os.getenv("ENABLE_WEB_SEARCH", "true").strip().lower() == "true"
TAVILY_SEARCH_URL = "https://api.tavily.com/search"
TAVILY_MAX_RESULTS = int(os.getenv("TAVILY_MAX_RESULTS", "3"))
TAVILY_SEARCH_DEPTH = os.getenv("TAVILY_SEARCH_DEPTH", "basic").strip().lower()

# ---------------------------------------------------------------------------
# Observability (LangSmith)
# ---------------------------------------------------------------------------
LANGSMITH_TRACING = os.getenv("LANGSMITH_TRACING", "false").strip().lower() == "true"
LANGSMITH_ENDPOINT = os.getenv("LANGSMITH_ENDPOINT", "https://api.smith.langchain.com").strip()
LANGSMITH_PROJECT = os.getenv("LANGSMITH_PROJECT", "hr-policy-assistant").strip()
LANGSMITH_AGENT_ID = os.getenv("LANGSMITH_AGENT_ID", "").strip()
LANGSMITH_AGENT_ENVIRONMENT = os.getenv("LANGSMITH_AGENT_ENVIRONMENT", "local").strip()

# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------
_CONFIG_VALUES = {
    "OPENROUTER_API_KEY": OPENROUTER_API_KEY,
    "GROQ_API_KEY": GROQ_API_KEY,
    "GROQ_GUARDRAIL_API_KEY": GROQ_GUARDRAIL_API_KEY,
    "HUGGINGFACE_API_KEY": HUGGINGFACE_API_KEY,
    "NVIDIA_API_KEY": NVIDIA_API_KEY,
    "QDRANT_URL": QDRANT_URL,
    "QDRANT_API_KEY": QDRANT_API_KEY,
    "JINA_API_KEY": JINA_API_KEY,
    "LANGSMITH_API_KEY": LANGSMITH_API_KEY,
    "B2_KEY_ID": B2_KEY_ID,
    "B2_APPLICATION_KEY": B2_APPLICATION_KEY,
    "B2_BUCKET_NAME": B2_BUCKET_NAME,
    "B2_ENDPOINT_URL": B2_ENDPOINT_URL,
    "TAVILY_API_KEY": TAVILY_API_KEY,
}


def validate_config(
    required: tuple[str, ...] = ("GROQ_API_KEY", "QDRANT_URL", "QDRANT_API_KEY", "JINA_API_KEY"),
) -> None:
    """Raise ValueError if any required environment variable is missing."""
    missing = [name for name in required if not _CONFIG_VALUES.get(name)]
    if missing:
        raise ValueError(
            f"Missing required environment variable(s) in .env: {', '.join(missing)}"
        )


check_api_keys = validate_config
