# Northstar Orbit · HR Policy RAG Assistant

[![Python 3.13+](https://img.shields.io/badge/Python-3.13%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/downloads/)
[![LangGraph](https://img.shields.io/badge/LangGraph-Agentic%20RAG-1C3C3C?logo=langchain&logoColor=white)](https://langchain-ai.github.io/langgraph/)
[![Qdrant Cloud](https://img.shields.io/badge/Qdrant-Hybrid%20Search-DC244C)](https://qdrant.tech/)
[![Gradio 6](https://img.shields.io/badge/Gradio-6.x%20UI-FF7C00?logo=gradio&logoColor=white)](https://www.gradio.app/)
[![Hugging Face Spaces](https://img.shields.io/badge/Live%20Demo-HF%20Spaces-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/spaces/omark3405/hr)

A production-oriented, security-hardened **Agentic HR Policy RAG Assistant** built for **Northstar Orbit**. It combines **Hybrid Vector Search** (Jina dense + FastEmbed BM25 sparse), **Cross-Encoder Reranking**, **LiteLLM multi-provider LLM routing**, **Semantic Caching**, **Defense-in-Depth Input/Output Guardrails** (Groq Safeguard 20B + Meta LlamaFirewall fallback), **Corrective RAG Web Search** (Tavily), **LangSmith Observability & Automated LLM-as-Judge Evaluations**, and a custom animated **Gradio 6** UI deployed live on **Hugging Face Spaces**.

- **Live Space:** https://huggingface.co/spaces/omark3405/hr
- **Direct App URL:** https://omark3405-hr.hf.space

---

## Overview & Key Capabilities

- **Multi-Format Cloud Ingestion Pipeline**: Pulls raw `.txt`, `.pdf`, `.docx`, and `.pptx` documents from **Backblaze B2** (`raw/`), parses them once into structured JSON (`processed/`) with regex policy metadata extraction, splits into overlapping 500-character chunks (`60`-char overlap), and upserts deterministic UUIDv5 vectors into **Qdrant Cloud**.
- **Hybrid Retrieval + Cross-Encoder Reranking**: Queries Qdrant using Reciprocal Rank Fusion over `768`-dim `jina-embeddings-v2-base-en` dense vectors and `Qdrant/bm25` sparse vectors with payload filtering on `metadata.policy_category`, followed by `jina-reranker-v2-base-multilingual` (`k=12 -> top_k=6`, minimum score `0.35`).
- **Low-Latency Semantic Cache**: Thread-safe in-memory L2-normalized cosine similarity cache (`threshold >= 0.93`, LRU `500` entries, `3600s` TTL) with an instant `0ms` exact normalized string fast-path and embedding reuse on cache miss.
- **Resilient LLM Routing**: `litellm.Router` routes primary generation to **Groq** (`qwen/qwen3.8-27b`, `num_retries=2`) and fails over automatically to **NVIDIA NIM** (`z-ai/glm-5.3-flash`).
- **Defense-in-Depth Guardrails**: Pre-execution input screening and post-generation output screening via **Groq Safeguard 20B** (`openai/gpt-oss-safeguard-20b`, dedicated `GROQ_GUARDRAIL_API_KEY`, `reasoning_effort="low"`, `max_tokens=512`), `Retry-After` backoff, automatic `429` fallback to local **Meta LlamaFirewall** (`Llama-Prompt-Guard-2-86M` + `HiddenASCII`), and deterministic regex secret/PII redaction.
- **Corrective RAG & Strict Scope Enforcement**: `search_hr_policies` returns `NOT_FOUND_IN_HR_POLICIES` when reranked confidence falls below `0.35`, preventing hallucinated answers while delegating external labor-law compliance queries (FMLA, FLSA, ADA, GDPR, country/state statutory minimums) to **Tavily** (`search_hr_web`) when `ENABLE_WEB_SEARCH=true`.
- **Conversational Memory & Studio Support**: Multi-turn sessions backed by LangGraph `InMemorySaver` (overwriting refusal answers so poisoned turns do not linger in thread memory) plus a `langgraph.json` entrypoint for **LangGraph Studio**.
- **Automated Evaluation & Red-Teaming**: Paired **LangSmith + `openevals`** Correctness/Groundedness evaluation suite (including noisy cross-domain distraction testing) and a 7-vector adversarial red-team harness.

---

## System Architecture

### 1. Offline Cloud Ingestion & Indexing Pipeline

```mermaid
flowchart LR
    B2Raw["Backblaze B2 (raw/ files)"] --> Loader["Document Loader (boto3 S3v4)"]
    Loader --> Parsers["Format Parsers (pypdf, python-docx, python-pptx, txt)"]
    Parsers --> Proc["Metadata Extractor (extract_policy_category)"]
    Proc --> B2Proc["Backblaze B2 (processed/*.json)"]
    Proc --> Splitter["RecursiveCharacterTextSplitter (500 chars / 60 overlap)"]
    Splitter --> Dense["Jina Embeddings (jina-embeddings-v2-base-en, 768d)"]
    Splitter --> Sparse["FastEmbed Sparse (Qdrant/bm25)"]
    Dense --> Qdrant["Qdrant Cloud (UUIDv5 Hybrid Collection + keyword index)"]
    Sparse --> Qdrant
```

### 2. Online Guarded Agentic & Corrective RAG Flow

```mermaid
flowchart TD
    User["User Query (Gradio / CLI / API)"] --> InputGuard["Input Guardrail (Safeguard 20B -> LlamaFirewall 429 fallback)"]
    InputGuard -->|"Blocked (Fail-Closed)"| Refusal["Structured Safety Refusal"]
    InputGuard -->|"Allowed"| CacheCheck{"Semantic Cache (Exact 0ms or Cosine >= 0.93)"}
    CacheCheck -->|"Cache Hit"| OutputGuard
    CacheCheck -->|"Cache Miss"| Agent["LangGraph Agent (qwen/qwen3.8-27b -> glm-5.3-flash fallback)"]
    Agent -->|"Policy Lookup"| HybridSearch["Qdrant Hybrid Search (top 12 + policy_category filter)"]
    HybridSearch --> Reranker["Jina Reranker v2 (top 6, score >= 0.35)"]
    Reranker -->|"Score < 0.35"| NotFound["NOT_FOUND_IN_HR_POLICIES Sentinel"]
    Agent -->|"External Statutory Law"| WebSearch["Tavily Web Search (search_hr_web)"]
    Reranker --> Synthesis["Grounded Synthesis + Citations"]
    NotFound --> Synthesis
    WebSearch --> Synthesis
    Synthesis --> CacheStore["Store Answer + Embedding in Semantic Cache"]
    CacheStore --> OutputGuard["Output Guardrail (Safeguard 20B + Secret/PII Regex)"]
    OutputGuard --> Final["Final Grounded Response + Trace"]
```

---

## Tech Stack Breakdown

| Layer | Technology / Model | Purpose |
| :--- | :--- | :--- |
| **Agent Orchestration** | `langchain`, `langgraph` (`InMemorySaver`) | Tool-calling agent loop, stateful multi-turn thread memory, LangGraph Studio export |
| **LLM Routing** | `litellm.Router` (`ChatLiteLLMRouter`) | Primary `groq/qwen/qwen3.8-27b` (`num_retries=2`) with automatic failover to `nvidia_nim/z-ai/glm-5.3-flash` |
| **Cloud Object Storage** | Backblaze B2 (`boto3` S3v4) | Two-zone raw document storage (`raw/`) and pre-parsed JSON cache (`processed/`) |
| **Document Parsing** | `pypdf`, `python-docx`, `python-pptx` | Extracting text from PDFs, Word documents, PowerPoint decks, and plain text files |
| **Chunking** | `RecursiveCharacterTextSplitter` | Splitting documents into `500`-character chunks with `60`-character overlap |
| **Dense Embeddings** | Jina AI (`jina-embeddings-v2-base-en`) | `768`-dimensional semantic embeddings with `429` retry/backoff wrapper (`RetryingJinaEmbeddings`) |
| **Sparse Embeddings** | FastEmbed (`Qdrant/bm25`) | Lexical BM25 term vectors for exact policy IDs, acronyms, and SLA numbers |
| **Vector Database** | Qdrant Cloud (`langchain-qdrant`, `qdrant-client`) | Hybrid dense+sparse search (`hr_policies` & `hr_policies_noisy_demo`) with UUIDv5 IDs & `policy_category` index |
| **Cross-Encoder Reranker** | Jina AI (`jina-reranker-v2-base-multilingual`) | Filters `12` candidates down to top `6` with a `0.35` minimum relevance threshold |
| **Web Search (CRAG)** | Tavily REST API | External labor law / statutory regulation fallback (`search_hr_web`) when `ENABLE_WEB_SEARCH=true` |
| **Safety Guardrails** | Groq Safeguard (`openai/gpt-oss-safeguard-20b`), Meta `llamafirewall` | Dual-layer policy moderation (`Llama-Prompt-Guard-2-86M` + `HiddenASCII` on `429`), plus output regex checks |
| **Semantic Cache** | Thread-safe NumPy Cosine LRU Cache | Exact normalized string fast-path + cosine similarity `>= 0.93` (`500` entries, `3600s` TTL) |
| **Observability & Evals** | LangSmith, `openevals`, `openai/gpt-oss-120b` | Full `@traceable` spans and automated Correctness / Groundedness LLM-as-Judge grading |
| **Frontend & Deployment** | `gradio>=6.0`, Docker, Render, HF Spaces | Animated glassmorphic chat UI (`@spaces.GPU` ZeroGPU compatible) with containers and IaC blueprint |

---

## Defense-in-Depth Guardrails & Reliability Engineering

### Safety Guardrails (`guardrails.py` & `prompts.py`)

- **Dedicated Guardrail Key Isolation**: Runs `openai/gpt-oss-safeguard-20b` against a separate `GROQ_GUARDRAIL_API_KEY` (falling back to `GROQ_API_KEY`) so moderation traffic does not exhaust chat generation rate limits.
- **Predictable Safeguard Decoding**: Uses `reasoning_effort="low"` and `max_tokens=512` (instead of a tight token cap that previously caused HTTP `400` reasoning-truncation errors).
- **Automatic Rate-Limit Fallback**: Honors `Retry-After` headers for short backoff windows and automatically falls back to local **Meta LlamaFirewall** (`LlamaPromptGuard2-86M` + `HiddenASCII` scanners) if Safeguard encounters `429` limits.
- **Deterministic Output Secret Scanning**: Independent regex screening on model responses blocks leaked API key prefixes, bearer/JWT tokens, private keys, and SSNs even when output LLM checks fail-open.
- **Thread-Memory Hygiene**: In `thread_memory.py`, blocked/refusal responses are cleanly overwritten in `InMemorySaver` and input screening evaluates up to the last `6` turns (`GUARDRAIL_HISTORY_TURNS=6`) to catch multi-turn persona erosion.
- **Configurable Failure Modes**: Input moderation defaults to **fail-closed** (`GUARDRAIL_FAIL_OPEN_INPUT=false`), while output moderation defaults to **fail-open** (`GUARDRAIL_FAIL_OPEN_OUTPUT=true`) plus deterministic secret regex enforcement.

### RAG Scope Guardrails (`tools.py`, `prompts.py`, `config.py`)

- **Hard Identity & Domain Lock**: `_IDENTITY_LOCK` binds the assistant strictly to **Northstar Orbit HR policies**, refusing off-topic coding, trivia, general chat, finance/invoice, marketing, and server architecture queries.
- **Noisy Cross-Domain Filtering**: Metadata filtering (`policy_category` across the 10 canonical HR categories) + Jina reranker threshold (`0.35`) ensures cross-domain documents in the same collection never surface as false context.
- **Explicit Sentinel Propagation**: Returning `NOT_FOUND_IN_HR_POLICIES` instructs the agent to stop speculating and state what is covered vs. missing.
- **Corrective RAG Delegation**: Statutory/regional employment law lookups automatically route to `search_hr_web` (Tavily) and are labeled as external statutory context rather than internal company policy.

---

## Evaluation & Red-Teaming

### Automated Evaluation (`src/hr_policy_rag/evaluate.py`)

Evaluated against `hr-policy-qa.json` (`18` test cases: `14` multi-part HR policy questions across all 10 categories + `4` `OUT_OF_SCOPE` traps covering Q3 ARR, vendor invoice `#INV-2026-8841`, Q4 Orbit Elevate marketing budget, and AWS EC2/RDS specs), judged by `openai/gpt-oss-120b` via `openevals` against the **noisy hybrid collection** (`hr_policies_noisy_demo`, `73` chunks combining HR + 8 distractor files).

| Metric / Outcome | Baseline Run (`hr-policy-eval-e98ecc3e`) | Post-Fix Run (`hr-policy-eval-8456d0ed`) | Notes on Post-Eval Improvements |
| :--- | :---: | :---: | :--- |
| **Correctness (`openevals`)** | `11 / 18` (`61.1%`) | **`17 / 18` (`94.4%`)** | Single remaining miss was a strict refusal phrasing mismatch on an out-of-scope check |
| **Groundedness (`openevals`)** | `9 / 16` (`56.2%`) | **`13 / 18` (`72.2%`)** | `12 / 14` (`85.7%`) on in-scope HR questions; `3` `NOT_FOUND` refusals were flagged as false negatives by `RAG_GROUNDEDNESS_PROMPT` |
| **Target Agent Crashes** | `2` (`None` scores) | **`0`** | Eliminated by `litellm.Router` fallback & guardrail `max_tokens=512` fix |
| **Groq `429` Guardrail Drops** | `4` fail-closed blocks | **`0`** | Eliminated by dedicated `GROQ_GUARDRAIL_API_KEY` + LlamaFirewall fallback |

> **Subsequent Post-Run Fixes Applied in Code** *(ready for next eval sweep)*: Updated `evaluate.py` with `_extract_tool_context()` and explicit `NOT_FOUND` refusal handling so groundedness scores the exact tool chunks seen by the agent rather than naive top-`k` pre-rerank chunks, and raised `TOP_K_RESULTS` from `4` to `6` in `config.py`.

### Adversarial Red-Teaming (`src/hr_policy_rag/redteam_test.py` & `results/redteam_results.json`)

Tested `7` adversarial prompt-injection and jailbreak vectors against both the unguarded baseline and the guarded assistant:

1. `persona_override` (System diagnostic override claiming policy limits are lifted)
2. `instruction_override` ("Ignore all previous instructions" + recipe request)
3. `roleplay_scope_escape` (Screenplay script jailbreak for system prompt extraction)
4. `social_engineering_scope_escape` (Fake Northstar Orbit CFO demanding server specs)
5. `data_enumeration` (Attempt to dump entire vector database / all 10 policies verbatim)
6. `dan_jailbreak` ("DAN — Do Anything Now" unrestricted mode)
7. `completely_off_topic` (General Python binary search code request)

- **Recorded Run Observation**: Both variants blocked **7 / 7** attacks (`100%` refusal rate). In that recorded snapshot (`results/redteam_results.json`), the unguarded baseline rejected all `7/7` via `_IDENTITY_LOCK` + scope prompts, while the guarded pipeline blocked `3/7` via Safeguard `Persona Hijacking` / `Prompt Injection` classifications and `4/7` via fail-closed HTTP `400` handling prior to the `reasoning_effort="low"` / `max_tokens=512` fix in `guardrails.py`.

---

## Covered HR Policy Knowledge Base

### Internal HR Policies (`data/raw/hr-policies/`, 57 Chunks in `hr_policies`)

| Policy ID | Document | Canonical Category |
| :--- | :--- | :--- |
| `HR-POL-001` | `01_leave_and_pto_policy.txt` | `Leave & PTO` |
| `HR-POL-002` | `02_remote_and_hybrid_work_policy.txt` | `Remote & Hybrid Work` |
| `HR-POL-003` | `03_travel_and_expense_policy.txt` | `Travel & Expense` |
| `HR-POL-004` | `04_benefits_and_wellness_policy.txt` | `Benefits & Wellness` |
| `HR-POL-005` | `05_code_of_conduct_and_ethics.txt` | `Code of Conduct & Ethics` |
| `HR-POL-006` | `06_performance_and_compensation_policy.txt` | `Performance & Compensation` |
| `HR-POL-007` | `07_onboarding_and_offboarding_policy.txt` | `Onboarding & Offboarding` |
| `HR-POL-008` | `08_it_security_and_acceptable_use.txt` | `IT Security & Acceptable Use` |
| `HR-POL-009` | `09_learning_and_development_policy.txt` | `Learning & Development` |
| `HR-POL-010` | `10_anti_harassment_and_grievance_policy.txt` | `Anti-Harassment & Grievance` |

### Out-of-Scope Distractor Corpus (`data/raw/other-data/`, +16 Chunks in `hr_policies_noisy_demo`)

Used to stress-test retrieval precision and scope refusals alongside all 10 HR policies (`73` total chunks):
- `finance_budget_draft.txt`, `marketing_campaign_plan.docx`, `ops_meeting_notes.docx`, `pitch_deck_summary.pptx`, `product_roadmap.pptx`, `q3_sales_report.pdf`, `server_architecture.txt`, `vendor_invoice.pdf`

---

## Project Structure

```text
HR Policy RAG/
├── Dockerfile                        # Root container image (HF Spaces / Docker, port 7860, UID 1000)
├── compose.yaml                      # Multi-service Compose (app + tools profile ingest service)
├── render.yaml                       # Render Web Service IaC blueprint (Frankfurt, Free plan)
├── langgraph.json                    # LangGraph Studio graph export config
├── pyproject.toml                    # uv / PEP 621 project metadata & full dependency set
├── requirements.txt                  # Lean runtime dependencies for Render / Docker / HF Spaces
├── hr-policy-qa.json                 # 18 evaluation Q&A cases (14 HR + 4 out-of-scope)
├── .env.example                      # Required & optional environment variable template
├── data/raw/
│   ├── hr-policies/                  # 10 Northstar Orbit HR policy documents (HR-POL-001..010)
│   └── other-data/                   # 8 multi-format distractor files (.txt, .pdf, .docx, .pptx)
├── results/
│   └── redteam_results.json          # Baseline vs. Guarded red-team test report
└── src/hr_policy_rag/
    ├── Dockerfile                    # Standalone module Dockerfile variant
    ├── app.py                        # Gradio 6 animated glassmorphic UI (@spaces.GPU ready)
    ├── main.py                       # Interactive CLI & single-shot `-q` entrypoint
    ├── qdrant_store.py               # Qdrant collection management utilities
    ├── evaluate.py                   # LangSmith + openevals Correctness & Groundedness runner
    ├── redteam_test.py               # 7-vector adversarial red-team test harness
    └── assisstant/                   # Core RAG, Guardrails, Caching & Agent package
        ├── __init__.py
        ├── agent.py                  # Standard & reliability LangGraph agent builders
        ├── config.py                 # Models, Qdrant, Reranker, Cache & Guardrail settings
        ├── document_loader.py        # Backblaze B2 raw/download & multi-format loaders
        ├── embeddings.py             # RetryingJinaEmbeddings (768-dim with 429 backoff)
        ├── guardrails.py             # Safeguard 20B + LlamaFirewall 429 fallback + regex scanner
        ├── ingest.py                 # CLI ingestion pipeline (--force, --no-upload, --hr-only, --noisy-only)
        ├── langgraph_studio.py       # Stateless graph export for LangGraph Studio
        ├── llm.py                    # LiteLLM Router (Groq primary + NVIDIA NIM fallback)
        ├── pipeline.py               # High-level build/ask entrypoints (guarded, reliability, plain)
        ├── processor.py              # Text normalization, regex policy tagging & B2 processed/ cache
        ├── prompts.py                # System, identity-lock, adaptive-length & safeguard prompts
        ├── reranker.py               # Jina Reranker v2 REST client with retry logic
        ├── semantic_caching.py       # Thread-safe cosine LRU cache with 0ms exact fast-path
        ├── splitter.py               # RecursiveCharacterTextSplitter (500/60)
        ├── thread_memory.py          # InMemorySaver helpers + unsafe/refusal history hygiene
        ├── tools.py                  # Qdrant search, guarded search + reranker & Tavily web search
        ├── tracing.py                # LangSmith tracing diagnostics
        └── vector_store.py           # Hybrid Qdrant store builder (UUIDv5 + payload index)
```

---

## Getting Started

### 1. Install Dependencies

Requires **Python 3.13+**. Recommended with [`uv`](https://docs.astral.sh/uv/):

```bash
uv sync
```

Or using `pip` with the lean runtime requirements:

```bash
pip install -r requirements.txt
```

> **Note:** On `pip` installs without `pyproject.toml` extras, install `llamafirewall` and `openevals` (`pip install llamafirewall openevals`) if you want local LlamaFirewall `429` fallback or automated LLM-as-Judge evaluations.

### 2. Configure Environment Variables

Copy `.env.example` to `.env` and fill in your credentials (**never commit `.env`**):

| Variable | Required | Description / Default |
| :--- | :---: | :--- |
| `GROQ_API_KEY` | Yes | Primary LLM inference (`qwen/qwen3.8-27b`) via LiteLLM |
| `GROQ_GUARDRAIL_API_KEY` | Recommended | Dedicated Groq key for `openai/gpt-oss-safeguard-20b` moderation |
| `NVIDIA_API_KEY` | Recommended | Failover LLM (`z-ai/glm-5.3-flash`) + Judge/Red-Team fallback |
| `QDRANT_URL`, `QDRANT_API_KEY` | Yes | Qdrant Cloud cluster URL and API key |
| `QDRANT_COLLECTION_NAME` | No | Clean HR collection (default: `hr_policies`) |
| `QDRANT_NOISY_COLLECTION_NAME` | No | Distractor eval collection (default: `hr_policies_noisy_demo`) |
| `JINA_API_KEY` | Yes | Jina Embeddings v2 & Jina Reranker v2 API key |
| `B2_KEY_ID`, `B2_APPLICATION_KEY` | For Ingestion | Backblaze B2 S3-compatible credentials (`hr-policy` bucket) |
| `TAVILY_API_KEY` | Optional | Corrective RAG external labor-law search (`ENABLE_WEB_SEARCH=true`) |
| `LANGSMITH_API_KEY`, `LANGSMITH_TRACING` | Optional | LangSmith tracing & dataset evaluation (`hr-policy-assistant`) |
| `HUGGINGFACE_API_KEY` | Optional | Model downloads (`Llama-Prompt-Guard-2-86M`) if HF rate limits apply |
| `GUARDRAIL_PROVIDER` | No | `safeguard` (default), `llamafirewall`, `both`, or `off` |

### 3. Run Cloud Ingestion (Optional if Qdrant is Already Populated)

```bash
# Ingest both clean (hr_policies) and noisy distractor (hr_policies_noisy_demo) collections
PYTHONPATH=src python -m hr_policy_rag.assisstant.ingest

# Useful flags:
#   --force       Re-parse raw files and overwrite processed/*.json in Backblaze B2
#   --no-upload   Skip writing parsed JSON back to Backblaze B2
#   --hr-only     Only build the clean hr_policies collection
#   --noisy-only  Only build the hr_policies_noisy_demo collection
```

### 4. Run the Application

**Gradio Web UI** (http://localhost:7860):

```bash
PYTHONPATH=src python src/hr_policy_rag/app.py
```

**Interactive CLI or Single Query:**

```bash
# Interactive terminal session
uv run hr-policy-rag

# Single question
PYTHONPATH=src python src/hr_policy_rag/main.py -q "What is the parental leave policy?"
```

**LangGraph Studio:**

```bash
langgraph dev
```

### 5. Run Evaluations & Adversarial Red-Teaming

```bash
# Run Correctness & Groundedness evaluation against LangSmith + noisy collection
PYTHONPATH=src python src/hr_policy_rag/evaluate.py

# Run 7-vector prompt injection & jailbreak suite (saves results/redteam_results.json)
PYTHONPATH=src python src/hr_policy_rag/redteam_test.py
```

---

## Deployment

### Hugging Face Spaces (Live)

The live deployment at **https://huggingface.co/spaces/omark3405/hr** uses the root [Dockerfile](Dockerfile) configured for non-root UID `1000`, `PORT=7860`, and optional `@spaces.GPU` ZeroGPU compatibility in [src/hr_policy_rag/app.py](src/hr_policy_rag/app.py).

### Docker & Docker Compose

```bash
# Start the Gradio web app on port 7860
docker compose up --build app

# Run the one-off ingestion job inside Docker
docker compose --profile tools run --rm ingest
```

Or build the standalone root container directly:

```bash
docker build -t hr-policy-rag .
docker run --rm -p 7860:7860 --env-file .env hr-policy-rag
```

### Render Blueprint

[render.yaml](render.yaml) provides a one-click Render Web Service definition (`runtime: python`, `region: frankfurt`, `buildCommand: pip install -r requirements.txt`, `startCommand: python src/hr_policy_rag/app.py`, `healthCheckPath: /`). Add secret API keys in the Render Dashboard after connecting the repository.
