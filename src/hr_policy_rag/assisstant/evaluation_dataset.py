"""19 · evaluation_dataset — question / reference-answer pairs for evaluation.

Loads the Northstar Orbit QA benchmark directly from `hr-policy-qa.json`
at the repository root (14 in-scope HR policy questions across all 10 policies
plus 4 out-of-scope questions testing scope refusal against noisy docs).
"""

from __future__ import annotations

import json

from hr_policy_rag.assisstant import config

DATASET_NAME = "hr-policy-qa-northstar"
DATASET_PATH = config.PROJECT_ROOT / "hr-policy-qa.json"


def load_test_cases() -> list[dict]:
    """Load evaluation test cases from `hr-policy-qa.json`."""
    raw = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    return [
        {
            "id": item["id"],
            "question": item["question"],
            "answer": item["reference_answer"],
            "expected_category": item["expected_category"],
            "source_file": item["source_file"],
        }
        for item in raw
    ]


TEST_CASES = load_test_cases()
