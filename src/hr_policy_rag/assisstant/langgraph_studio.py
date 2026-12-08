"""19 · langgraph_studio — entry point for LangGraph Studio (`langgraph dev`).

Exposes the agent's compiled graph so Studio can visualize and step
through it (nodes, edges, state at each step, tool calls) in the browser.
Connects to the clean HR Qdrant collection at import time — run ingestion first.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Allow `langgraph dev` to import `hr_policy_rag` without requiring `pip install -e .`
_SRC_DIR = str(Path(__file__).resolve().parents[2])
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from hr_policy_rag.assisstant.logging_config import configure_logging
from hr_policy_rag.assisstant.pipeline import build_hr_assistant

configure_logging()

# LangGraph Studio provides its own persistence/checkpointer, so checkpointer=False
agent, _cache = build_hr_assistant(checkpointer=False)

# langgraph.json points at this module-level name
graph = agent
