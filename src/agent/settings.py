from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def _default_data_dir() -> Path:
    return Path(__file__).resolve().parent.parent.parent / "data"


@dataclass(frozen=True)
class AgentConfig:
    default_base_url: str = "https://opencode.ai/zen/v1"  # base URL when provider env var is unset
    default_model: str = "muse-spark-1.3"  # model when the provider env var is unset
    openai_default_base_url: str = "https://api.openai.com/v1"  # OpenAI base URL when unset
    openai_default_model: str = "gpt-4o-mini"  # OpenAI model when its env var is unset
    default_toolset: str = "full"  # toolset when a run does not name one
    default_prompt_version: str = "v1"  # prompt version when PROMPT_VERSION is unset
    max_steps: int = 6  # maximum model calls per user message; the last call gets no tools
    min_recursion_limit: int = 12  # safety net: minimum graph recursion limit for a run
    recursion_steps_multiplier: int = 3  # recursion limit added per allowed model step
    recursion_steps_margin: int = 4  # recursion limit added beyond the per-step allowance
    temperature: float = 0.0  # chat model sampling temperature
    return_window_days: int = 30  # days after delivery during which an order can be refunded
    timeout_sec: int = 120  # chat model request timeout in seconds
    max_retries: int = 0  # chat model retries after a failed request
    agent_name: str = "shopdesk-agent"  # agent name recorded in ATIF trajectories
    agent_version: str = "0.1.0"  # agent version recorded in ATIF trajectories
    data_dir: Path = field(default_factory=_default_data_dir)  # orders.json and policies/


@dataclass(frozen=True)
class Settings:
    api_key: str  # API key for the chat provider
    base_url: str  # resolved base URL for the chat provider
    model: str  # resolved model name for the chat provider
    agent_config: AgentConfig = field(default_factory=AgentConfig)  # tuning knobs for agent runs


def _usable_env_value(name: str) -> str | None:
    value = os.environ.get(name, "").strip()
    if _env_value_is_unusable(value):
        return None
    return value


def _env_value_is_unusable(value: str) -> bool:
    return value in ("", "REPLACE_ME")


def _required_api_key_from_env() -> str:
    api_key = api_key_from_env()
    if not api_key:
        raise SystemExit(
            "Set OPENCODE_API_KEY (or OPENAI_API_KEY) for live runs, or use --offline / `just test`."
        )
    return api_key


def api_key_from_env() -> str:
    for var in ("OPENCODE_API_KEY", "OPENAI_API_KEY"):
        value = _usable_env_value(var)
        if value is not None:
            return value
    return ""


def _is_opencode_key_present() -> bool:
    return _usable_env_value("OPENCODE_API_KEY") is not None


def _env_value_or_default(name: str, fallback: str) -> str:
    value = _usable_env_value(name)
    if value is None:
        return fallback
    return value


def base_url_from_env(config: AgentConfig) -> str:
    if _is_opencode_key_present():
        return _env_value_or_default("OPENCODE_BASE_URL", config.default_base_url)
    return _env_value_or_default("OPENAI_BASE_URL", config.openai_default_base_url)


def _model_from_env(config: AgentConfig) -> str:
    if _is_opencode_key_present():
        return _env_value_or_default("OPENCODE_MODEL", config.default_model)
    return _env_value_or_default("OPENAI_MODEL", config.openai_default_model)


def load_settings(config: AgentConfig) -> Settings:
    return Settings(
        api_key=_required_api_key_from_env(),
        base_url=base_url_from_env(config),
        model=_model_from_env(config),
        agent_config=config,
    )
