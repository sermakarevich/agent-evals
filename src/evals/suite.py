from __future__ import annotations

import time
import traceback
import uuid
from pathlib import Path

from evals.cases.selection import require_judge_for_full_tier, skip_reason
from evals.contracts import Case, Grade, RunContext, RunOptions, RunResult, TargetResult
from evals.params import RunParams, build_context, context_with_case_overrides
from evals.registry import Registry
from evals.reporting.artifacts import (
    run_folder,
    write_case_artifacts,
    write_case_error_artifact,
    write_params_artifact,
    write_summary_artifact,
)
from evals.reporting.summary import run_summary_markdown
from evals.settings import EvalConfig


def new_session_id() -> str:
    return f"suite-{uuid.uuid4().hex[:8]}"


def _error_text(exc: Exception) -> str:
    return f"{type(exc).__name__}: {exc}"


def _grade_one(
    name: str, case: Case, result: TargetResult, ctx: RunContext, registry: Registry
) -> Grade:
    grader = registry.graders[name]
    try:
        settings = grader.settings.model_validate(case.graders[name])
        return grader.grade(settings, case, result, ctx)
    except Exception as exc:  # noqa: BLE001 — one broken grader must not hide the other grades
        return Grade(name, False, 0.0, f"grader crashed: {_error_text(exc)}")


def grade_case(
    case: Case, result: TargetResult, ctx: RunContext, *, registry: Registry
) -> list[Grade]:
    return [_grade_one(name, case, result, ctx, registry) for name in case.graders]


def _invoke_target(case: Case, ctx: RunContext, registry: Registry) -> TargetResult:
    target = registry.targets[case.target]
    started_at = time.monotonic()
    result = target.invoke(target.input.model_validate(case.input), ctx)
    result.elapsed_ms = int((time.monotonic() - started_at) * 1000)
    return result


def _graded_result(case: Case, repeat: int, result: TargetResult, grades: list[Grade]) -> RunResult:
    return RunResult(
        case=case.name,
        target=case.target,
        answer=result.answer,
        passed=all(grade.passed for grade in grades),
        repeat=repeat,
        grades={grade.grader: grade.passed for grade in grades},
        failures={grade.grader: grade.reason for grade in grades if not grade.passed},
        tool_names=[call.get("name", "") for call in result.tool_calls],
        model_calls=result.model_calls,
    )


def _errored_result(case: Case, repeat: int, error: str) -> RunResult:
    return RunResult(
        case=case.name, target=case.target, answer="", passed=False, repeat=repeat, error=error
    )


def _run_grade_and_save(
    case: Case, repeat: int, *, ctx: RunContext, registry: Registry, out_dir: Path
) -> RunResult:
    result = _invoke_target(case, ctx, registry)
    grades = grade_case(case, result, ctx, registry=registry)
    run = _graded_result(case, repeat, result, grades)
    write_case_artifacts(out_dir, case, result, grades, run.passed)
    return run


def run_once(
    case: Case, repeat: int, *, ctx: RunContext, registry: Registry, out_dir: Path
) -> RunResult:
    started_at = time.monotonic()
    try:
        run = _run_grade_and_save(case, repeat, ctx=ctx, registry=registry, out_dir=out_dir)
    except Exception as exc:  # noqa: BLE001 — one crashing case must not stop the suite
        write_case_error_artifact(out_dir, case, _error_text(exc), traceback.format_exc())
        run = _errored_result(case, repeat, _error_text(exc))
    run.seconds = time.monotonic() - started_at
    return run


def _skipped_result(case: Case, reason: str) -> RunResult:
    return RunResult(
        case=case.name,
        target=case.target,
        answer="",
        passed=False,
        skipped=True,
        skip_reason=reason,
    )


def _results_for_case(
    case: Case,
    *,
    ctx: RunContext,
    registry: Registry,
    session_dir: Path,
    repeats: int,
    options: RunOptions,
) -> list[RunResult]:
    reason = skip_reason(case, options, ctx.judge_model, registry)
    if reason:
        return [_skipped_result(case, reason)]
    case_ctx = context_with_case_overrides(ctx, case.agent)
    return [
        run_once(
            case,
            repeat,
            ctx=case_ctx,
            registry=registry,
            out_dir=run_folder(session_dir, case.name, repeat),
        )
        for repeat in range(repeats)
    ]


def run_suite(
    cases: list[Case],  # already chosen and checked by select_cases
    model: object,
    *,
    options: RunOptions,
    registry: Registry,
    eval_config: EvalConfig,
    runs_dir: Path,
    params: RunParams,
    session_id: str,
) -> tuple[list[RunResult], Path]:
    require_judge_for_full_tier(cases, options, params.judge.model, registry)
    ctx = build_context(model, session_id=session_id, params=params, eval_config=eval_config)
    session_dir = runs_dir / session_id
    write_params_artifact(session_dir, params, options, cases)
    results = [
        run
        for case in cases
        for run in _results_for_case(
            case,
            ctx=ctx,
            registry=registry,
            session_dir=session_dir,
            repeats=params.repeats,
            options=options,
        )
    ]
    write_summary_artifact(session_dir, run_summary_markdown(results, options, params, eval_config))
    return results, session_dir
