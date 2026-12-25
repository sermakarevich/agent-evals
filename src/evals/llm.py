from __future__ import annotations

import os
import uuid
from dataclasses import dataclass, field

from langchain_core.language_models import BaseChatModel
from langchain_openai import ChatOpenAI


@dataclass(frozen=True)
class LLMConfig:
    default_base_url: str = "https://opencode.ai/zen/v1"
    default_model: str = "muse-spark-1.3"
    openai_default_base_url: str = "https://api.openai.com/v1"
    openai_default_model: str = "gpt-4o-mini"
    temperature: float = 0.0
    timeout_sec: int = 120
    max_retries: int = 0
    client_version: str = "0.1.0"


@dataclass(frozen=True)
class LLMSettings:
    api_key: str
    base_url: str
    model: str
    config: LLMConfig = field(default_factory=LLMConfig)


def _usable_env_value(name: str) -> str | None:
    value = os.environ.get(name, "").strip()
    return None if value in ("", "REPLACE_ME") else value


def api_key_from_env() -> str:
    for var in ("OPENCODE_API_KEY", "OPENAI_API_KEY"):
        value = _usable_env_value(var)
        if value is not None:
            return value
    return ""


def _required_api_key_from_env() -> str:
    api_key = api_key_from_env()
    if not api_key:
        raise SystemExit(
            "Set OPENAI_API_KEY (or OPENCODE_API_KEY) for live runs, or run `just test`."
        )
    return api_key


def _is_opencode_key_present() -> bool:
    return _usable_env_value("OPENCODE_API_KEY") is not None


def _env_value_or_default(name: str, fallback: str) -> str:
    value = _usable_env_value(name)
    return fallback if value is None else value


def base_url_from_env(config: LLMConfig) -> str:
    if _is_opencode_key_present():
        return _env_value_or_default("OPENCODE_BASE_URL", config.default_base_url)
    return _env_value_or_default("OPENAI_BASE_URL", config.openai_default_base_url)


def _model_from_env(config: LLMConfig) -> str:
    if _is_opencode_key_present():
        return _env_value_or_default("OPENCODE_MODEL", config.default_model)
    return _env_value_or_default("OPENAI_MODEL", config.openai_default_model)


def load_llm_settings(config: LLMConfig) -> LLMSettings:
    return LLMSettings(
        api_key=_required_api_key_from_env(),
        base_url=base_url_from_env(config),
        model=_model_from_env(config),
        config=config,
    )


def _default_headers(settings: LLMSettings) -> dict[str, str]:
    headers = {"User-Agent": f"agent-evals/{settings.config.client_version}"}
    if "opencode" in settings.base_url.lower():
        headers["x-opencode-session"] = f"agent-evals-{uuid.uuid4()}"
    return headers


def make_model(settings: LLMSettings) -> BaseChatModel:
    config = settings.config
    return ChatOpenAI(
        model=settings.model,
        api_key=settings.api_key,
        base_url=settings.base_url,
        temperature=config.temperature,
        timeout=config.timeout_sec,
        max_retries=config.max_retries,
        default_headers=_default_headers(settings),
    )
