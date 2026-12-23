from __future__ import annotations

import argparse
import sys
from dataclasses import replace

from agent.model import make_model
from agent.settings import AgentConfig, load_settings
from evals.cases.selection import KNOWN_TIERS, any_case_uses_the_model, select_cases
from evals.contracts import NO_MODEL, Case, RunOptions, RunResult
from evals.discovery import get_registry
from evals.fake_models.shopdesk import ShopDeskFakeModel
from evals.judge_client import JudgeUnavailable, make_judge_client
from evals.params import RunParams, agent_config_for, build_context, resolve_params
from evals.registry import Registry
from evals.reporting.console import (
    print_failures,
    print_results_table,
    print_suite_checks,
    print_totals,
    verify_atif_trajectories,
)
from evals.reporting.listing import print_components
from evals.reporting.rows import runs_by_case
from evals.settings import EvalConfig
from evals.suite import new_session_id, run_suite, run_suite_checks

OFFLINE_MODEL_NAME = "fake-shopdesk"
_SUITE_OPTIONS = ("dataset", "cases", "target", "tag", "repeats", "tier")


def _parse_args(eval_config: EvalConfig) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run ShopDesk evals across targets and graders.")
    parser.add_argument("--once", help="run one prompt through full_turn and print the answer")
    parser.add_argument(
        "--dataset", help=f"dataset name or 'all' (default: {eval_config.default_dataset})"
    )
    parser.add_argument("--cases", help="comma-separated case names")
    parser.add_argument("--target", help="only cases of this target")
    parser.add_argument(
        "--tag",
        action="append",
        help="only cases with this tag (repeatable or comma-separated; any listed tag matches)",
    )
    parser.add_argument("--repeats", type=int, help="runs per case (same as --set repeats=N)")
    parser.add_argument(
        "--tier",
        choices=KNOWN_TIERS,
        help=f"when judge cases run (default: {eval_config.default_tier})",
    )
    parser.add_argument(
        "--offline", action="store_true", help="use the built-in scripted fake model"
    )
    parser.add_argument("--params", help="JSON object merged over defaults")
    parser.add_argument("--params-file", help="path to a JSON params file")
    parser.add_argument(
        "--set", action="append", default=[], help="repeatable key.path=value override"
    )
    parser.add_argument(
        "--list", action="store_true", help="list datasets, targets, graders and their settings"
    )
    return parser.parse_args()


def _params_from_args(
    args: argparse.Namespace, eval_config: EvalConfig, agent_config: AgentConfig
) -> RunParams:
    repeats = [f"repeats={args.repeats}"] if args.repeats is not None else []
    return resolve_params(
        args.params,
        args.params_file,
        [*args.set, *repeats],
        eval_config=eval_config,
        agent_config=agent_config,
    )


def _given_or(default: str, value: str | None) -> str:
    return default if value is None else value


def _case_names(text: str | None) -> tuple[str, ...] | None:
    return None if text is None else tuple(name.strip() for name in text.split(","))


def _tag_names(values: list[str] | None) -> tuple[str, ...] | None:
    if not values:
        return None
    tags = tuple(tag.strip() for value in values for tag in value.split(",") if tag.strip())
    return tags or None


def _options_from_args(args: argparse.Namespace, eval_config: EvalConfig) -> RunOptions:
    return RunOptions(
        dataset=_given_or(eval_config.default_dataset, args.dataset),
        tier=_given_or(eval_config.default_tier, args.tier),
        offline=args.offline,
        cases=_case_names(args.cases),
        target=args.target,
        tags=_tag_names(args.tag),
    )


def _live_model_and_params(
    params: RunParams, agent_config: AgentConfig
) -> tuple[object, RunParams]:
    settings = load_settings(agent_config_for(params, agent_config))
    overrides = {"model": params.model, "base_url": params.base_url}
    settings = replace(settings, **{key: value for key, value in overrides.items() if value})
    used = {"model": settings.model, "base_url": settings.base_url}
    return make_model(settings), params.model_copy(update=used)


def _offline_model_and_params(
    params: RunParams, agent_config: AgentConfig
) -> tuple[object, RunParams]:
    used = {"model": OFFLINE_MODEL_NAME, "base_url": ""}
    model = ShopDeskFakeModel(return_window_days=agent_config.return_window_days)
    return model, params.model_copy(update=used)


def _model_and_params(
    params: RunParams, *, offline: bool, agent_config: AgentConfig
) -> tuple[object, RunParams]:
    if offline:
        return _offline_model_and_params(params, agent_config)
    return _live_model_and_params(params, agent_config)


def _no_model_and_params(params: RunParams) -> tuple[None, RunParams]:
    return None, params.model_copy(update={"model": NO_MODEL, "base_url": ""})


def _model_and_params_for(
    cases: list[Case],
    params: RunParams,
    options: RunOptions,
    registry: Registry,
    agent_config: AgentConfig,
) -> tuple[object, RunParams]:
    if any_case_uses_the_model(cases, registry):
        return _model_and_params(params, offline=options.offline, agent_config=agent_config)
    return _no_model_and_params(params)


def _reject_blank_prompt(prompt: str) -> None:
    if not prompt.strip():
        raise ValueError("--once needs a prompt, got an empty one")


def _reject_suite_options(args: argparse.Namespace) -> None:
    given = [f"--{name}" for name in _SUITE_OPTIONS if getattr(args, name) is not None]
    if given:
        raise ValueError(f"--once runs one prompt and no eval cases: remove {', '.join(given)}")


def _print_once_answer(
    args: argparse.Namespace, eval_config: EvalConfig, agent_config: AgentConfig, registry: Registry
) -> int:
    _reject_blank_prompt(args.once)
    _reject_suite_options(args)
    model, params = _model_and_params(
        _params_from_args(args, eval_config, agent_config),
        offline=args.offline,
        agent_config=agent_config,
    )
    ctx = build_context(
        model,
        session_id="once",
        params=params,
        eval_config=eval_config,
        agent_config=agent_config,
        judge_client=None,
    )
    full_turn = registry.targets["full_turn"]
    print(full_turn.invoke(full_turn.input(prompt=args.once), ctx).answer)
    return 0


def _any_case_failed(results: list[RunResult], params: RunParams) -> bool:
    cases = runs_by_case(results, params.pass_rule)
    return any(not case.passed for case in cases if not case.skipped)


def _reject_run_that_checked_nothing(results: list[RunResult]) -> None:
    if all(run.skipped for run in results):
        raise ValueError("nothing was checked: every selected case was skipped")


def _run_and_report(
    args: argparse.Namespace, eval_config: EvalConfig, agent_config: AgentConfig, registry: Registry
) -> int:
    options = _options_from_args(args, eval_config)
    cases = select_cases(options, registry)
    params = _params_from_args(args, eval_config, agent_config)
    model, params = _model_and_params_for(cases, params, options, registry, agent_config)
    judge_client = make_judge_client(
        judge_model=params.judge.model,
        judge_temperature=params.judge.temperature,
        agent_config=agent_config_for(params, agent_config),
        eval_config=eval_config,
    )
    results, session_dir = run_suite(
        cases,
        model,
        options=options,
        registry=registry,
        eval_config=eval_config,
        agent_config=agent_config,
        judge_client=judge_client,
        runs_dir=eval_config.runs_dir,
        params=params,
        session_id=new_session_id(),
    )
    check_grades = run_suite_checks(results, params, registry)
    print_results_table(results, params, eval_config)
    print_failures(results, eval_config)
    print_totals(results, params.pass_rule)
    print_suite_checks(check_grades)
    bad_traces = verify_atif_trajectories(session_dir, results)
    print(f"summary: {session_dir / 'summary.md'}")
    print(f"results: {session_dir / 'results.json'}")
    _reject_run_that_checked_nothing(results)
    any_check_failed = any(not grade.passed for grade in check_grades)
    return 1 if _any_case_failed(results, params) or bad_traces or any_check_failed else 0


def _main_with_args(
    args: argparse.Namespace, eval_config: EvalConfig, agent_config: AgentConfig
) -> int:
    registry = get_registry()
    if args.list:
        print_components(registry)
        return 0
    if args.once is not None:
        return _print_once_answer(args, eval_config, agent_config, registry)
    return _run_and_report(args, eval_config, agent_config, registry)


def main() -> int:
    eval_config = EvalConfig()
    agent_config = AgentConfig()
    args = _parse_args(eval_config)
    try:
        return _main_with_args(args, eval_config, agent_config)
    except (ValueError, OSError, JudgeUnavailable) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
