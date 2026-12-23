from __future__ import annotations

from langchain_core.language_models import BaseChatModel
from langchain_openai import ChatOpenAI

from agent.message_reading import text_of
from agent.settings import AgentConfig, api_key_from_env, base_url_from_env
from evals.contracts import RunContext
from evals.settings import EvalConfig


class JudgeUnavailable(Exception):
    pass


def missing_judge_prerequisite(judge_model: str) -> str:
    if not api_key_from_env():
        return "no API key"
    if not judge_model:
        return "no judge.model set"
    return ""


def make_judge_client(
    *,
    judge_model: str,
    judge_temperature: float,
    agent_config: AgentConfig,
    eval_config: EvalConfig,
) -> BaseChatModel | None:
    if missing_judge_prerequisite(judge_model):
        return None
    return ChatOpenAI(
        model=judge_model,
        api_key=api_key_from_env(),
        base_url=base_url_from_env(agent_config),
        temperature=judge_temperature,
        timeout=eval_config.judge_timeout_sec,
        max_retries=eval_config.judge_max_retries,
    )


def ask_judge(messages: list[tuple[str, str]], ctx: RunContext) -> str:
    if ctx.judge_client is None:
        missing = missing_judge_prerequisite(ctx.judge_model) or "no judge client was built"
        raise JudgeUnavailable(f"the judge cannot run: {missing}")
    return text_of(ctx.judge_client.invoke(messages))
