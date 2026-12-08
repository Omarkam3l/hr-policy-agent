"""12 · llm — connect to the chat model via LiteLLM Router (Groq primary + NVIDIA NIM fallback)."""

from __future__ import annotations

from functools import lru_cache

import litellm
from langchain_litellm import ChatLiteLLMRouter
from litellm import Router

from hr_policy_rag.assisstant import config

litellm.drop_params = True

_PRIMARY_GROUP = "hr-llm"
_FALLBACK_GROUP = "hr-llm-fallback"


def _with_provider_prefix(model_name: str, provider_prefix: str) -> str:
    """Ensure LiteLLM sees the expected provider prefix (e.g. 'groq/' or 'nvidia_nim/')."""
    prefix = f"{provider_prefix}/"
    return model_name if model_name.startswith(prefix) else f"{prefix}{model_name}"


@lru_cache(maxsize=1)
def _get_router() -> Router:
    """Build and cache the LiteLLM Router with primary + fallback deployments."""
    config.validate_config(("GROQ_API_KEY",))

    model_list: list[dict] = [
        {
            "model_name": _PRIMARY_GROUP,
            "litellm_params": {
                "model": _with_provider_prefix(config.LLM_MODEL_NAME, "groq"),
                "api_key": config.GROQ_API_KEY,
                "temperature": config.LLM_TEMPERATURE,
            },
        }
    ]

    fallbacks: list[dict[str, list[str]]] = []
    if config.NVIDIA_API_KEY and config.LLM_FALLBACK_MODEL_NAME:
        model_list.append(
            {
                "model_name": _FALLBACK_GROUP,
                "litellm_params": {
                    "model": _with_provider_prefix(config.LLM_FALLBACK_MODEL_NAME, "nvidia_nim"),
                    "api_key": config.NVIDIA_API_KEY,
                    "temperature": config.LLM_TEMPERATURE,
                },
            }
        )
        fallbacks.append({_PRIMARY_GROUP: [_FALLBACK_GROUP]})

    return Router(
        model_list=model_list,
        num_retries=2,
        fallbacks=fallbacks,
    )


def get_llm(temperature: float | None = None) -> ChatLiteLLMRouter:
    """Return a LangChain ChatLiteLLMRouter backed by the cached LiteLLM Router."""
    return ChatLiteLLMRouter(
        router=_get_router(),
        model_name=_PRIMARY_GROUP,
        temperature=config.LLM_TEMPERATURE if temperature is None else temperature,
    )


create_llm = get_llm
