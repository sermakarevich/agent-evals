from __future__ import annotations

import time
import traceback
import uuid
from pathlib import Path

from evals.artifacts import (
    write_case_artifacts,
    write_case_error_artifact,
    write_params_artifact,
    write_summary_artifact,
)
from evals.case_selection import (
    RunMode,
    require_judge_for_full_tier,
    select_cases,
    skip_reason,
    validate_tier,
)
from evals.case_validation import validate_cases
from evals.contracts import Case, Grade, RunContext, RunResult, TargetResult
from evals.params import RunParams, build_context, context_with_case_overrides
from evals.registry import Registry
from evals.settings import EvalConfig
from evals.summary import run_summary_markdown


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


def run_once(
    case: Case, repeat: int, *, ctx: RunContext, registry: Registry, out_dir: Path
) -> RunResult:
    started_at = time.monotonic()
    try:
        result = _invoke_target(case, ctx, registry)
    except Exception as exc:  # noqa: BLE001 — one crashing case must not stop the suite
        write_case_error_artifact(out_dir, case, _error_text(exc), traceback.format_exc())
        run = _errored_result(case, repeat, _error_text(exc))
    else:
        grades = grade_case(case, result, ctx, registry=registry)
        run = _graded_result(case, repeat, result, grades)
        write_case_artifacts(out_dir, case, result, grades, run.passed)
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
    mode: RunMode,
) -> list[RunResult]:
    reason = skip_reason(case, mode, registry)
    if reason:
        return [_skipped_result(case, reason)]
    case_ctx = context_with_case_overrides(ctx, case.agent)
    return [
        run_once(
            case, rep, ctx=case_ctx, registry=registry, out_dir=session_dir / f"{case.name}-{rep}"
        )
        for rep in range(repeats)
    ]


def run_suite(
    model: object,
    *,
    registry: Registry,
    eval_config: EvalConfig,
    runs_dir: Path,
    params: RunParams,
    dataset: str,
    tier: str,
    offline: bool,
    session_id: str,
    cases: str | None = None,
    target: str | None = None,
) -> tuple[list[RunResult], Path]:
    validate_tier(tier)
    pool = select_cases(dataset, cases, target, registry=registry)
    validate_cases(pool, registry)
    ctx = build_context(model, session_id=session_id, params=params, eval_config=eval_config)
    mode = RunMode(tier=tier, offline=offline, judge_model=ctx.judge_model)
    require_judge_for_full_tier(pool, mode, registry)
    session_dir = runs_dir / session_id
    write_params_artifact(session_dir, params, mode)
    results = [
        run
        for case in pool
        for run in _results_for_case(
            case,
            ctx=ctx,
            registry=registry,
            session_dir=session_dir,
            repeats=params.repeats,
            mode=mode,
        )
    ]
    write_summary_artifact(session_dir, run_summary_markdown(results, tier, params, eval_config))
    return results, session_dir
