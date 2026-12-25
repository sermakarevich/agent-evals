from __future__ import annotations

import json
import re

from pydantic import Field

from evals.contracts import Case, Grade, GraderSettings, RunContext, TargetResult
from evals.judge_client import ask_judge
from evals.settings import EvalConfig

NAME = "llm_judge"
USES_JUDGE = True
_SCORE_LINE = re.compile(r"^\s*SCORE:\s*([0-9]*\.?[0-9]+)\s*$", re.MULTILINE)


class Settings(GraderSettings):
    rubric: str = Field(min_length=1)
    rubric_version: str = ""
    reference_answer: str = ""
    threshold: float | None = Field(default=None, ge=0, le=1)
    include_trajectory: bool = False


def _input_as_text(case: Case) -> str:
    if set(case.input) == {"prompt"}:
        return case.input["prompt"]
    return json.dumps(case.input, ensure_ascii=False)


def _format_step(step: dict) -> str:
    lines = [f"[{step.get('step_id', '?')}] {step.get('source', 'unknown')}:"]
    message = step.get("message")
    if message:
        lines.append(f"  message: {message}")
    for call in step.get("tool_calls") or []:
        args = json.dumps(call.get("arguments", {}), sort_keys=True, ensure_ascii=False)
        lines.append(f"  tool_call: {call.get('function_name')}({args})")
    obs = step.get("observation")
    if isinstance(obs, dict):
        for item in obs.get("results") or []:
            lines.append(f"  tool_result: {item.get('content', '')}")
    return "\n".join(lines)


def format_trajectory(trajectory: dict) -> str:
    steps = trajectory.get("steps")
    if not isinstance(steps, list) or not steps:
        return ""
    return "\n".join(_format_step(step) for step in steps if isinstance(step, dict))


def judge_messages(settings: Settings, case: Case, result: TargetResult) -> list[tuple[str, str]]:
    target_label = "AGENT TRAJECTORY AND ANSWER" if settings.include_trajectory else "AGENT ANSWER"
    user_lines = [
        f"INPUT: {_input_as_text(case)}",
        f"REFERENCE ANSWER: {settings.reference_answer}",
    ]
    if settings.include_trajectory:
        user_lines.append(f"TRAJECTORY:\n{format_trajectory(result.trajectory)}")
    user_lines.append(f"AGENT ANSWER: {result.answer}")
    return [
        (
            "system",
            (
                f"You are a strict evaluator. Score {target_label} against RUBRIC.\n"
                f"RUBRIC: {settings.rubric}\n"
                "Reply in exactly this format:\n"
                "SCORE: <number between 0 and 1>\n"
                "REASON: <one line>"
            ),
        ),
        ("user", "\n".join(user_lines)),
    ]


def _reason_line_in(text: str) -> str:
    reason_match = re.search(r"REASON:\s*(.+)", text, re.DOTALL)
    lines = reason_match.group(1).strip().splitlines() if reason_match else []
    return lines[0] if lines else ""


def _unit_score_in(text: str) -> float | None:
    match = _SCORE_LINE.search(text)
    score = float(match.group(1)) if match else None
    return score if score is not None and 0.0 <= score <= 1.0 else None


def parse_score(text: str) -> tuple[float | None, str]:
    reason = _reason_line_in(text)
    score = _unit_score_in(text)
    if score is None:
        return None, reason or "judge reply unparseable"
    return score, reason


def _threshold(settings: Settings, ctx: RunContext) -> float:
    default = ctx.eval_config.default_judge_threshold
    return default if settings.threshold is None else settings.threshold


def _unparseable_grade(reply_text: str, eval_config: EvalConfig, details: dict) -> Grade:
    preview = reply_text[: eval_config.judge_error_preview_chars]
    return Grade(NAME, False, 0.0, f"judge reply unparseable: {preview!r}", details=details)


def _judge_details(settings: Settings, judge_model: str, threshold: float) -> dict:
    return {
        "judge_model": judge_model,
        "threshold": threshold,
        "rubric_version": settings.rubric_version,
        "include_trajectory": settings.include_trajectory,
    }


def _graded_judge_result(score: float, reason: str, threshold: float, details: dict) -> Grade:
    passed = score >= threshold
    prefix = f"[judge={details['judge_model']} score={score:.2f} threshold={threshold}] "
    return Grade(NAME, passed, score, prefix + reason, details={**details, "score": score})


def grade(settings: Settings, case: Case, result: TargetResult, ctx: RunContext) -> Grade:
    threshold = _threshold(settings, ctx)
    details = _judge_details(settings, ctx.judge_model, threshold)
    if settings.include_trajectory and not format_trajectory(result.trajectory):
        return Grade(
            NAME,
            False,
            0.0,
            f"target {case.target!r} has no trajectory steps to judge",
            details=details,
        )
    reply_text = ask_judge(judge_messages(settings, case, result), ctx)
    score, reason = parse_score(reply_text)
    if score is None:
        return _unparseable_grade(reply_text, ctx.eval_config, details)
    return _graded_judge_result(score, reason, threshold, details)
