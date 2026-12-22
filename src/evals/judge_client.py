from __future__ import annotations

from langchain_core.language_models import BaseChatModel
from langchain_openai import ChatOpenAI

from agent.message_reading import text_of
from agent.settings import api_key_from_env, base_url_from_env
from evals.contracts import RunContext


class JudgeUnavailable(Exception):
    pass


def missing_judge_prerequisite(judge_model: str) -> str:
    if not api_key_from_env():
        return "no API key"
    if not judge_model:
        return "no judge.model set"
    return ""


def _make_judge_client(ctx: RunContext) -> BaseChatModel:
    return ChatOpenAI(
        model=ctx.judge_model,
        api_key=api_key_from_env(),
        base_url=base_url_from_env(ctx.agent_config),
        temperature=ctx.judge_temperature,
        timeout=ctx.eval_config.judge_timeout_sec,
        max_retries=ctx.eval_config.judge_max_retries,
    )


def ask_judge(messages: list[tuple[str, str]], ctx: RunContext) -> str:
    missing = missing_judge_prerequisite(ctx.judge_model)
    if missing:
        raise JudgeUnavailable(f"the judge cannot run: {missing}")
    return text_of(_make_judge_client(ctx).invoke(messages))
