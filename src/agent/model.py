from __future__ import annotations

import uuid

from langchain_core.language_models import BaseChatModel
from langchain_openai import ChatOpenAI

from agent.settings import Settings


def _default_headers(settings: Settings) -> dict[str, str]:
    return {
        "x-opencode-session": f"agent-evals-{uuid.uuid4()}",
        "User-Agent": f"agent-evals/{settings.agent_config.agent_version}",
    }


def make_model(settings: Settings) -> BaseChatModel:
    config = settings.agent_config
    return ChatOpenAI(
        model=settings.model,
        api_key=settings.api_key,
        base_url=settings.base_url,
        temperature=config.temperature,
        timeout=config.timeout_sec,
        max_retries=config.max_retries,
        default_headers=_default_headers(settings),
    )
