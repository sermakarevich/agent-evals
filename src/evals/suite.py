from __future__ import annotations

import time
import traceback
import uuid
from pathlib import Path

from agent.settings import AgentConfig
from evals.cases.selection import require_judge_for_full_tier, skip_reason
from evals.contracts import (
    Case,
    CheckPlugin,
    CheckSettings,
    Grade,
    RunContext,
    RunOptions,
    RunResult,
    TargetResult,
)
from evals.params import RunParams, build_context, context_with_case_overrides
from evals.registry import ALL_DATASETS, Registry
from evals.reporting.artifacts import (
    run_folder,
    write_case_artifacts,
    write_case_error_artifact,
    write_params_artifact,
    write_results_artifact,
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
    except Exception as exc:  # noqa: BLE001
        return Grade(name, False, 0.0, f"grader crashed: {_error_text(exc)}", errored=True)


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


def _dataset_for_case(case: Case, options: RunOptions, registry: Registry) -> str:
    registered_dataset = registry.dataset_of(case)
    if registered_dataset:
        return registered_dataset
    return "" if options.dataset == ALL_DATASETS else options.dataset


def _graded_result(
    case: Case, repeat: int, result: TargetResult, grades: list[Grade], dataset: str
) -> RunResult:
    return RunResult(
        case=case.name,
        target=case.target,
        answer=result.answer,
        passed=all(grade.passed for grade in grades),
        dataset=dataset,
        repeat=repeat,
        grades={grade.grader: grade.passed for grade in grades},
        scores={grade.grader: grade.score for grade in grades},
        failures={grade.grader: grade.reason for grade in grades if not grade.passed},
        tool_names=[call.name for call in result.tool_calls],
        model_calls=result.model_calls,
        errored_graders=tuple(grade.grader for grade in grades if grade.errored),
    )


def _errored_result(case: Case, repeat: int, error: str, dataset: str = "") -> RunResult:
    return RunResult(
        case=case.name,
        target=case.target,
        answer="",
        passed=False,
        dataset=dataset,
        repeat=repeat,
        error=error,
    )


def _run_grade_and_save(
    case: Case, repeat: int, *, ctx: RunContext, registry: Registry, out_dir: Path, dataset: str
) -> RunResult:
    result = _invoke_target(case, ctx, registry)
    grades = grade_case(case, result, ctx, registry=registry)
    run = _graded_result(case, repeat, result, grades, dataset)
    write_case_artifacts(out_dir, case, result, grades, run.passed)
    return run


def run_once(
    case: Case,
    repeat: int,
    *,
    ctx: RunContext,
    registry: Registry,
    out_dir: Path,
    dataset: str = "",
) -> RunResult:
    started_at = time.monotonic()
    try:
        run = _run_grade_and_save(
            case, repeat, ctx=ctx, registry=registry, out_dir=out_dir, dataset=dataset
        )
    except Exception as exc:  # noqa: BLE001
        write_case_error_artifact(out_dir, case, _error_text(exc), traceback.format_exc())
        run = _errored_result(case, repeat, _error_text(exc), dataset)
    run.seconds = time.monotonic() - started_at
    return run


def _skipped_result(case: Case, reason: str, dataset: str = "") -> RunResult:
    return RunResult(
        case=case.name,
        target=case.target,
        answer="",
        passed=False,
        dataset=dataset,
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
    dataset = _dataset_for_case(case, options, registry)
    reason = skip_reason(case, options, ctx.judge_model, registry)
    if reason:
        return [_skipped_result(case, reason, dataset)]
    case_ctx = context_with_case_overrides(ctx, case.agent)
    return [
        run_once(
            case,
            repeat,
            ctx=case_ctx,
            registry=registry,
            out_dir=run_folder(session_dir, dataset, case.name, repeat),
            dataset=dataset,
        )
        for repeat in range(repeats)
    ]


def _configured_checks(
    params: RunParams, registry: Registry
) -> list[tuple[CheckPlugin, CheckSettings]]:
    configured = []
    for name, settings in sorted(params.checks.items()):
        if name not in registry.checks:
            known = ", ".join(sorted(registry.checks)) or "none registered"
            raise ValueError(f"unknown suite check {name!r}: choose from {known}")
        plugin = registry.checks[name]
        configured.append((plugin, plugin.settings.model_validate(settings)))
    return configured


def _check_one(plugin: CheckPlugin, settings: CheckSettings, results: list[RunResult]) -> Grade:
    try:
        return plugin.check(results, settings)
    except Exception as exc:  # noqa: BLE001
        return Grade(plugin.name, False, 0.0, f"check crashed: {_error_text(exc)}", errored=True)


def run_suite_checks(
    results: list[RunResult], params: RunParams, registry: Registry
) -> list[Grade]:
    return [
        _check_one(plugin, settings, results)
        for plugin, settings in _configured_checks(params, registry)
    ]


def run_suite(
    cases: list[Case],
    model: object,
    *,
    options: RunOptions,
    registry: Registry,
    eval_config: EvalConfig,
    agent_config: AgentConfig,
    judge_client: object | None,
    runs_dir: Path,
    params: RunParams,
    session_id: str,
) -> tuple[list[RunResult], Path]:
    require_judge_for_full_tier(cases, options, params.judge.model, registry)
    configured_checks = _configured_checks(params, registry)
    ctx = build_context(
        model,
        session_id=session_id,
        params=params,
        eval_config=eval_config,
        agent_config=agent_config,
        judge_client=judge_client,
    )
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
    check_grades = [_check_one(plugin, settings, results) for plugin, settings in configured_checks]
    write_results_artifact(session_dir, results, check_grades, params.pass_rule)
    write_summary_artifact(
        session_dir, run_summary_markdown(results, options, params, eval_config, check_grades)
    )
    return results, session_dir
