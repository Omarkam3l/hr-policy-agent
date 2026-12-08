"""CLI entry point for the HR Policy Assistant.

Usage:
    python src/hr_policy_rag/main.py
    python src/hr_policy_rag/main.py -q "How many annual leave days do I get?"
"""

from __future__ import annotations

import argparse
import sys
import uuid
from pathlib import Path

# Allow running directly via `python src/hr_policy_rag/main.py` without PYTHONPATH
_SRC_DIR = str(Path(__file__).resolve().parents[1])
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from hr_policy_rag.assisstant.logging_config import configure_logging
from hr_policy_rag.assisstant.pipeline import ask, build_hr_assistant


def run_chat() -> None:
    """Start an interactive multi-turn terminal chat session."""
    agent, cache = build_hr_assistant()
    thread_id = f"cli-{uuid.uuid4().hex[:8]}"

    print("\nHR Policy Assistant ready. Type 'reset' for a new thread, or 'exit' to quit.\n")
    while True:
        try:
            question = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye.")
            break

        if not question:
            continue
        if question.lower() in {"exit", "quit", "q"}:
            print("Goodbye.")
            break
        if question.lower() == "reset":
            thread_id = f"cli-{uuid.uuid4().hex[:8]}"
            print("(Started a fresh conversation thread.)\n")
            continue

        answer = ask(agent, cache, question, thread_id=thread_id)
        print(f"\nAssistant:\n{answer}\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="HR Policy RAG Assistant CLI")
    parser.add_argument("-q", "--question", type=str, help="Ask a single question and exit.")
    args = parser.parse_args()

    configure_logging()

    if args.question:
        agent, cache = build_hr_assistant(checkpointer=False)
        print(ask(agent, cache, args.question))
        return

    run_chat()


if __name__ == "__main__":
    main()
