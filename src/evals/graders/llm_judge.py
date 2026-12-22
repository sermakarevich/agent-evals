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
    rubric: str = Field(min_length=1)  # what a good answer must do, in plain words
    rubric_version: str = ""  # bump when the rubric changes, so scores stay comparable
    reference_answer: str = ""  # optional example of a good answer shown to the judge
    threshold: float | None = Field(default=None, ge=0, le=1)  # pass score; default in EvalConfig


def _input_as_text(case: Case) -> str:
    if set(case.input) == {"prompt"}:
        return case.input["prompt"]
    return json.dumps(case.input, ensure_ascii=False)


def judge_messages(settings: Settings, case: Case, result: TargetResult) -> list[tuple[str, str]]:
    return [
        (
            "system",
            (
                "You are a strict evaluator. Score AGENT ANSWER against RUBRIC.\n"
                f"RUBRIC: {settings.rubric}\n"
                "Reply in exactly this format:\n"
                "SCORE: <number between 0 and 1>\n"
                "REASON: <one line>"
            ),
        ),
        (
            "user",
            (
                f"INPUT: {_input_as_text(case)}\n"
                f"REFERENCE ANSWER: {settings.reference_answer}\n"
                f"AGENT ANSWER: {result.answer}"
            ),
        ),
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
    }


def _graded_judge_result(score: float, reason: str, threshold: float, details: dict) -> Grade:
    passed = score >= threshold
    prefix = f"[judge={details['judge_model']} score={score:.2f} threshold={threshold}] "
    return Grade(NAME, passed, score, prefix + reason, details={**details, "score": score})


def grade(settings: Settings, case: Case, result: TargetResult, ctx: RunContext) -> Grade:
    threshold = _threshold(settings, ctx)
    details = _judge_details(settings, ctx.judge_model, threshold)
    reply_text = ask_judge(judge_messages(settings, case, result), ctx)
    score, reason = parse_score(reply_text)
    if score is None:
        return _unparseable_grade(reply_text, ctx.eval_config, details)
    return _graded_judge_result(score, reason, threshold, details)
