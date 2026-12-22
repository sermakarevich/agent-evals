from __future__ import annotations

from langchain_core.messages import AIMessage, BaseMessage, ToolMessage

from agent.message_reading import text_of
from agent.trace.schema import SCHEMA_VERSION

_STEP_SOURCES = {"human": "user", "system": "system"}
_TOKEN_COUNTS = ("prompt_tokens", "completion_tokens", "cached_tokens")


def _tool_calls_field(msg: AIMessage, step_id: int) -> dict:
    if not msg.tool_calls:
        return {}
    calls = [
        {
            "tool_call_id": call["id"] or f"call-{step_id}-{index}",
            "function_name": call["name"],
            "arguments": call["args"],
        }
        for index, call in enumerate(msg.tool_calls)
    ]
    return {"tool_calls": calls, "observation": {"results": []}}


def _malformed_tool_calls_field(msg: AIMessage) -> dict:
    malformed = [dict(call) for call in msg.invalid_tool_calls]
    return {"extra": {"malformed_tool_calls": malformed}} if malformed else {}


def _tokens_field(msg: AIMessage) -> dict:
    usage = msg.usage_metadata
    if usage is None:
        return {}
    tokens = {"prompt_tokens": usage["input_tokens"], "completion_tokens": usage["output_tokens"]}
    cached = usage.get("input_token_details", {}).get("cache_read")
    return {"metrics": tokens if cached is None else {**tokens, "cached_tokens": cached}}


def _agent_step(msg: AIMessage, step_id: int, *, made_by_model: bool) -> dict:
    return {
        "step_id": step_id,
        "source": "agent",
        "message": text_of(msg),
        "llm_call_count": int(made_by_model),
        **_tool_calls_field(msg, step_id),
        **_malformed_tool_calls_field(msg),
        **_tokens_field(msg),
    }


def _other_step(msg: BaseMessage, step_id: int) -> dict:
    return {"step_id": step_id, "source": _STEP_SOURCES[msg.type], "message": text_of(msg)}


def _observation(msg: ToolMessage) -> dict:
    return {"source_call_id": msg.tool_call_id, "content": text_of(msg)}


def _steps_from(messages: list[BaseMessage], scripted: int) -> list[dict]:
    steps: list[dict] = []
    for position, msg in enumerate(messages):
        if isinstance(msg, ToolMessage):
            steps[-1].setdefault("observation", {"results": []})["results"].append(
                _observation(msg)
            )
        elif isinstance(msg, AIMessage):
            steps.append(_agent_step(msg, len(steps) + 1, made_by_model=position >= scripted))
        else:
            steps.append(_other_step(msg, len(steps) + 1))
    return steps


def _token_totals(steps: list[dict]) -> dict:
    reported = [step["metrics"] for step in steps if "metrics" in step]
    return {
        f"total_{name}": sum(tokens.get(name, 0) for tokens in reported)
        for name in _TOKEN_COUNTS
        if any(name in tokens for tokens in reported)
    }


def _final_metrics(steps: list[dict], elapsed_ms: int | None) -> dict:
    counts = {
        "llm_call_count": sum(step.get("llm_call_count", 0) for step in steps),
        "tool_call_count": sum(len(step.get("tool_calls", [])) for step in steps),
    }
    return {
        "total_steps": len(steps),
        **_token_totals(steps),
        "extra": counts if elapsed_ms is None else {**counts, "elapsed_ms": elapsed_ms},
    }


def to_atif(
    messages: list[BaseMessage],
    *,
    agent_name: str,
    agent_version: str,
    model_name: str,
    session_id: str,
    scripted: int = 0,  # how many of the first messages the caller wrote, not the model
    elapsed_ms: int | None = None,
) -> dict:
    steps = _steps_from(messages, scripted)
    return {
        "schema_version": SCHEMA_VERSION,
        "session_id": session_id,
        "agent": {"name": agent_name, "version": agent_version, "model_name": model_name},
        "steps": steps,
        "final_metrics": _final_metrics(steps, elapsed_ms),
    }
