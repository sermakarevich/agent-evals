from __future__ import annotations

import json
from pathlib import Path

from pydantic import Field

from evals.contracts import RunContext, TargetInput, TargetResult, ToolCall

NAME = "saved_trajectory"
USES_AGENT_SETTINGS = False
TOOLS = None
USES_MODEL = False


class Input(TargetInput):
    path: str = Field(min_length=1)
    outcome: str | None = None
    side_effects: dict = Field(default_factory=dict)


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _message_text(message: object) -> str:
    if isinstance(message, str):
        return message
    if isinstance(message, list):
        return "".join(
            part["text"]
            for part in message
            if isinstance(part, dict) and isinstance(part.get("text"), str)
        )
    return ""


def _extract_from_steps(steps: list) -> tuple[str, list[ToolCall], int]:
    tool_calls: list[ToolCall] = []
    model_calls = 0
    last_agent_step: dict | None = None
    for step in steps:
        if not isinstance(step, dict) or step.get("source") != "agent":
            continue
        last_agent_step = step
        llm_count = step.get("llm_call_count")
        model_calls += llm_count if _is_int(llm_count) else 1
        raw_calls = step.get("tool_calls")
        if not isinstance(raw_calls, list):
            continue
        for call in raw_calls:
            if not isinstance(call, dict) or not isinstance(call.get("function_name"), str):
                continue
            raw_args = call.get("arguments")
            args = dict(raw_args) if isinstance(raw_args, dict) else {}
            tool_calls.append(
                ToolCall(name=call["function_name"], args=args, model_call=model_calls)
            )
    has_final_answer = last_agent_step is not None and not last_agent_step.get("tool_calls")
    answer = _message_text(last_agent_step.get("message")) if has_final_answer else ""
    return answer, tool_calls, model_calls


def _recorded_elapsed_ms(trajectory: dict) -> int | None:
    metrics = trajectory.get("final_metrics")
    if not isinstance(metrics, dict):
        return None
    extra = metrics.get("extra")
    if not isinstance(extra, dict):
        return None
    elapsed = extra.get("elapsed_ms")
    return elapsed if _is_int(elapsed) else None


def invoke(case_input: Input, ctx: RunContext) -> TargetResult:
    raw = Path(case_input.path)
    file_path = raw if raw.is_absolute() else ctx.spec.root_dir / raw
    doc = json.loads(file_path.read_text(encoding="utf-8"))
    if not isinstance(doc, dict):
        raise TypeError(f"trajectory file {file_path} must contain a JSON object")
    steps = doc.get("steps")
    answer, tool_calls, model_calls = _extract_from_steps(steps if isinstance(steps, list) else [])
    metadata: dict = {"path": case_input.path}
    recorded = _recorded_elapsed_ms(doc)
    if recorded is not None:
        metadata["recorded_elapsed_ms"] = recorded
    return TargetResult(
        answer=answer,
        tool_calls=tool_calls,
        model_calls=model_calls,
        trajectory=doc,
        outcome=case_input.outcome,
        side_effects=dict(case_input.side_effects),
        metadata=metadata,
    )
