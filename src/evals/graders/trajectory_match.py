from __future__ import annotations

import json
from collections import Counter
from typing import Literal

from pydantic import PositiveInt, model_validator

from evals.contracts import Case, Grade, GraderSettings, RunContext, TargetResult, ToolCall
from evals.graders._grade import pass_or_fail

NAME = "trajectory_match"
USES_JUDGE = False

MatchMode = Literal["strict", "in_order", "unordered"]


class Settings(GraderSettings):
    expected_tools: list[str] | None = None
    match_mode: MatchMode = "strict"
    max_tool_calls: PositiveInt | None = None
    forbid_duplicate_calls: bool = False
    max_tokens: PositiveInt | None = None

    @model_validator(mode="after")
    def _has_something_to_check(self) -> Settings:
        has_rule = (
            self.expected_tools is not None
            or self.max_tool_calls is not None
            or self.forbid_duplicate_calls
            or self.max_tokens is not None
        )
        if not has_rule:
            raise ValueError(
                "set at least one of expected_tools, max_tool_calls, "
                "forbid_duplicate_calls, max_tokens"
            )
        return self

    def tool_names(self) -> set[str]:
        return set(self.expected_tools or ())


def _is_in_order_subsequence(expected: list[str], actual: list[str]) -> bool:
    iterator = iter(actual)
    return all(tool in iterator for tool in expected)


def _sequence_failure(settings: Settings, actual: list[str]) -> str:
    if settings.expected_tools is None:
        return ""
    want = settings.expected_tools
    if settings.match_mode == "strict" and actual != want:
        return f"tool sequence {actual} != expected {want}"
    if settings.match_mode == "in_order" and not _is_in_order_subsequence(want, actual):
        return f"tool sequence {actual} missing ordered subsequence {want}"
    if settings.match_mode == "unordered" and Counter(actual) != Counter(want):
        return f"tool multiset {sorted(actual)} != expected {sorted(want)}"
    return ""


def _tool_count_failure(settings: Settings, actual: list[str]) -> str:
    if settings.max_tool_calls is not None and len(actual) > settings.max_tool_calls:
        return f"made {len(actual)} tool calls (limit {settings.max_tool_calls})"
    return ""


def _call_signature(call: ToolCall) -> tuple[str, str]:
    return (call.name, json.dumps(call.args, sort_keys=True))


def _duplicate_calls_failure(settings: Settings, calls: list[ToolCall]) -> str:
    if not settings.forbid_duplicate_calls:
        return ""
    counts = Counter(_call_signature(call) for call in calls)
    duplicates = sorted(name for (name, _), count in counts.items() if count > 1)
    return f"duplicate tool calls with identical args: {duplicates}" if duplicates else ""


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _total_tokens_in(trajectory: dict) -> int | None:
    metrics = trajectory.get("final_metrics")
    if not isinstance(metrics, dict):
        return None
    prompt = metrics.get("total_prompt_tokens")
    completion = metrics.get("total_completion_tokens")
    if _is_int(prompt) and _is_int(completion):
        return int(prompt) + int(completion)
    return None


def _token_budget_failure(settings: Settings, trajectory: dict) -> str:
    if settings.max_tokens is None:
        return ""
    total = _total_tokens_in(trajectory)
    if total is None:
        return "trajectory did not report token counts"
    if total > settings.max_tokens:
        return f"used {total} tokens (limit {settings.max_tokens})"
    return ""


def grade(settings: Settings, case: Case, result: TargetResult, ctx: RunContext) -> Grade:
    actual = [call.name for call in result.tool_calls]
    failures = [
        _sequence_failure(settings, actual),
        _tool_count_failure(settings, actual),
        _duplicate_calls_failure(settings, result.tool_calls),
        _token_budget_failure(settings, result.trajectory),
    ]
    failure = "; ".join(f for f in failures if f)
    details: dict = {"tool_sequence": actual, "tool_call_count": len(actual)}
    tokens = _total_tokens_in(result.trajectory)
    if tokens is not None:
        details["total_tokens"] = tokens
    return pass_or_fail(NAME, failure, details)
