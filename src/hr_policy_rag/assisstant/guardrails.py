"""13 · guardrails — input/output SAFETY guardrail.

Not to be confused with the RAG SCOPE guardrail in tools.py (11)
(category filter + relevance threshold, which stops non-HR content from
ever being retrieved).

This module screens raw text going into and out of the agent for:
  1. Prompt injection / jailbreak / system-prompt extraction
  2. Persona / identity hijacking ("you are now X", "pretend to be Y")
  3. Unsafe, harmful, or abusive content
  4. Sensitive personal data (PII) & credential/secret leaks

Primary (default): Groq-hosted `openai/gpt-oss-safeguard-20b`
(config.GUARDRAIL_PROVIDER="safeguard") — all-in-one policy-driven safety
classifier equivalent to Vertex AI Model Armor, running on Groq's free tier
with zero local RAM (Render Free tier compatible).

Alternative: Meta LlamaFirewall (config.GUARDRAIL_PROVIDER="llamafirewall") —
local PromptGuard 2 (86M) + HiddenASCII scanner (offline, no API call).

Disabled: config.GUARDRAIL_PROVIDER="none".

Both check_input() and check_output() are @traceable so they appear as their
own spans in LangSmith.

Failure handling:
  - INPUT check errors  -> fail CLOSED (refuse). Override: GUARDRAIL_FAIL_OPEN_INPUT=true.
  - OUTPUT check errors -> fail OPEN (allow + log). Override: GUARDRAIL_FAIL_OPEN_OUTPUT=false.
"""

from __future__ import annotations

import json
import logging
import re
import time
from functools import lru_cache

import requests
from langsmith import traceable

from hr_policy_rag.assisstant import config
from hr_policy_rag.assisstant.prompts import (
    INPUT_SAFEGUARD_POLICY,
    OUTPUT_SAFEGUARD_POLICY,
)

logger = logging.getLogger(__name__)

_GROQ_CHAT_URL = "https://api.groq.com/openai/v1/chat/completions"

# Belt-and-suspenders local check for accidental credential / SSN leaks in assistant outputs
_OUTPUT_SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("API key / token", re.compile(r"\b(?:sk-or-v1-|gsk_|hf_|nvapi-|jina_|lsv2_pt_|K005)[A-Za-z0-9_/\-]{10,}")),
    ("JWT token", re.compile(r"\beyJ[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}\b")),
    ("SSN", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
)


def _parse_safeguard_json(raw: str) -> dict:
    """Extract JSON verdict even if the model wraps it in markdown fences."""
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.DOTALL).strip()
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1:
        text = text[start : end + 1]
    return json.loads(text)


def _check_with_safeguard(text: str, direction: str) -> tuple[bool, str]:
    """Screen text with Groq-hosted openai/gpt-oss-safeguard-20b."""
    if direction == "output":
        for label, pattern in _OUTPUT_SECRET_PATTERNS:
            if pattern.search(text):
                return False, f"Output guardrail blocked potential {label} leak."

    config.validate_config(("GROQ_GUARDRAIL_API_KEY",))
    policy = INPUT_SAFEGUARD_POLICY if direction == "input" else OUTPUT_SAFEGUARD_POLICY

    payload = {
        "model": config.GUARDRAIL_MODEL_NAME,
        "temperature": 0.0,
        "max_tokens": 512,
        "reasoning_effort": "low",
        "messages": [
            {"role": "system", "content": policy},
            {"role": "user", "content": text},
        ],
    }
    headers = {
        "Authorization": f"Bearer {config.GROQ_GUARDRAIL_API_KEY}",
        "Content-Type": "application/json",
    }

    response = None
    for attempt in range(3):
        response = requests.post(_GROQ_CHAT_URL, headers=headers, json=payload, timeout=20)
        if response.status_code not in (429, 500, 502, 503, 504) or attempt == 2:
            break
        retry_after = response.headers.get("retry-after")
        delay = min(float(retry_after), 5.0) if retry_after and retry_after.replace(".", "", 1).isdigit() else 1.5 * (attempt + 1)
        time.sleep(delay)

    assert response is not None
    if response.status_code == 429:
        logger.warning(
            "Groq Safeguard rate-limited (429) on %s check — falling back to local LlamaFirewall.",
            direction,
        )
        return _check_with_llamafirewall(text, direction)
    response.raise_for_status()
    content = response.json()["choices"][0]["message"]["content"]
    verdict = _parse_safeguard_json(content)

    violated = bool(verdict.get("violation"))
    if violated:
        category = verdict.get("category") or "Safety Violation"
        rationale = verdict.get("rationale") or "Flagged by safeguard policy."
        return False, f"{category}: {rationale}"
    return True, "ok"


@lru_cache(maxsize=1)
def _llamafirewall_client():
    """Build one local LlamaFirewall instance per process (loads PromptGuard weights once)."""
    from llamafirewall import LlamaFirewall, Role, ScannerType

    return LlamaFirewall(
        scanners={
            Role.USER: [ScannerType.PROMPT_GUARD, ScannerType.HIDDEN_ASCII],
            Role.ASSISTANT: [ScannerType.HIDDEN_ASCII],
        }
    )


def _check_with_llamafirewall(text: str, direction: str) -> tuple[bool, str]:
    from llamafirewall import AssistantMessage, ScanDecision, UserMessage

    firewall = _llamafirewall_client()
    message = UserMessage(content=text) if direction == "input" else AssistantMessage(content=text)
    result = firewall.scan(message)

    if result.decision != ScanDecision.ALLOW:
        reason = f"LlamaFirewall flagged this content ({result.reason}, score={result.score:.2f})."
        return False, reason

    if direction == "output":
        for label, pattern in _OUTPUT_SECRET_PATTERNS:
            if pattern.search(text):
                return False, f"Output guardrail blocked potential {label} leak."

    return True, "ok"


def _on_provider_error(direction: str, exc: Exception) -> tuple[bool, str]:
    """Provider call raised — input fails closed, output fails open (both overridable)."""
    logger.exception("Guardrail provider error on %s check", direction)
    fail_open = (
        config.GUARDRAIL_FAIL_OPEN_INPUT
        if direction == "input"
        else config.GUARDRAIL_FAIL_OPEN_OUTPUT
    )
    if fail_open:
        return True, f"guardrail provider error — failing open ({exc})"
    return False, f"guardrail provider error — failing closed ({exc})"


def _check(text: str, direction: str) -> tuple[bool, str]:
    provider = config.GUARDRAIL_PROVIDER
    if provider == "none":
        return True, "guardrail disabled"
    try:
        if provider == "llamafirewall":
            return _check_with_llamafirewall(text, direction)
        return _check_with_safeguard(text, direction)
    except Exception as exc:  # noqa: BLE001 — a screening error must not crash the request
        return _on_provider_error(direction, exc)


@traceable(name="guardrail_check_input")
def check_input(text: str) -> tuple[bool, str]:
    """Return (allowed, reason). Call before any retrieval/LLM work."""
    return _check(text, "input")


@traceable(name="guardrail_check_output")
def check_output(text: str) -> tuple[bool, str]:
    """Return (allowed, reason). Call on the agent's final answer before returning or caching."""
    return _check(text, "output")
