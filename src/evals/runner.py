from __future__ import annotations

import argparse
import sys
from dataclasses import replace

from agent.model import make_model
from agent.settings import AgentConfig, load_settings
from evals.case_rows import runs_by_case
from evals.case_selection import KNOWN_TIERS
from evals.contracts import RunResult
from evals.fake_model import ShopDeskFakeModel
from evals.judge_client import JudgeUnavailable
from evals.listing import print_components
from evals.params import RunParams, build_context, resolve_params
from evals.registry import Registry, get_registry
from evals.report import print_failures, print_results_table, print_totals, verify_atif_trajectories
from evals.settings import EvalConfig
from evals.suite import new_session_id, run_suite

OFFLINE_MODEL_NAME = "fake-shopdesk"


def _parse_args(eval_config: EvalConfig) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run ShopDesk evals across targets and graders.")
    parser.add_argument("--once", help="run one prompt through full_turn and print the answer")
    parser.add_argument(
        "--dataset", default=eval_config.default_dataset, help="dataset name or 'all'"
    )
    parser.add_argument("--cases", default=None, help="comma-separated case names")
    parser.add_argument("--target", default=None, help="only cases of this target")
    parser.add_argument(
        "--repeats", type=int, default=None, help="runs per case (same as --set repeats=N)"
    )
    parser.add_argument("--tier", default=eval_config.default_tier, choices=KNOWN_TIERS)
    parser.add_argument(
        "--offline", action="store_true", help="use the built-in scripted fake model"
    )
    parser.add_argument("--params", default=None, help="JSON object merged over defaults")
    parser.add_argument("--params-file", default=None, help="path to a JSON params file")
    parser.add_argument(
        "--set", action="append", default=[], help="repeatable key.path=value override"
    )
    parser.add_argument(
        "--list", action="store_true", help="list datasets, targets, graders and their settings"
    )
    return parser.parse_args()


def _params_from_args(args: argparse.Namespace) -> RunParams:
    repeats = [f"repeats={args.repeats}"] if args.repeats is not None else []
    return resolve_params(args.params, args.params_file, [*args.set, *repeats])


def _live_model_and_params(params: RunParams) -> tuple[object, RunParams]:
    settings = load_settings(AgentConfig())
    overrides = {"model": params.model, "base_url": params.base_url}
    settings = replace(settings, **{key: value for key, value in overrides.items() if value})
    used = {"model": settings.model, "base_url": settings.base_url}
    return make_model(settings), params.model_copy(update=used)


def _offline_model_and_params(params: RunParams) -> tuple[object, RunParams]:
    used = {"model": OFFLINE_MODEL_NAME, "base_url": ""}
    return ShopDeskFakeModel(), params.model_copy(update=used)


def _model_and_params(args: argparse.Namespace) -> tuple[object, RunParams]:
    requested = _params_from_args(args)
    if args.offline:
        return _offline_model_and_params(requested)
    return _live_model_and_params(requested)


def _reject_blank_prompt(prompt: str) -> None:
    if not prompt.strip():
        raise ValueError("--once needs a prompt, got an empty one")


def _print_once_answer(
    prompt: str, model: object, params: RunParams, eval_config: EvalConfig, registry: Registry
) -> int:
    _reject_blank_prompt(prompt)
    ctx = build_context(model, session_id="once", params=params, eval_config=eval_config)
    full_turn = registry.targets["full_turn"]
    print(full_turn.invoke(full_turn.input(prompt=prompt), ctx).answer)
    return 0


def _any_case_failed(results: list[RunResult], params: RunParams) -> bool:
    cases = runs_by_case(results, params.pass_rule)
    return any(not case.passed for case in cases if not case.skipped)


def _run_and_report(
    args: argparse.Namespace,
    model: object,
    params: RunParams,
    eval_config: EvalConfig,
    registry: Registry,
) -> int:
    results, session_dir = run_suite(
        model,
        registry=registry,
        eval_config=eval_config,
        runs_dir=eval_config.runs_dir,
        params=params,
        dataset=args.dataset,
        tier=args.tier,
        offline=args.offline,
        session_id=new_session_id(),
        cases=args.cases,
        target=args.target,
    )
    print_results_table(results, params, eval_config)
    print_failures(results, eval_config)
    print_totals(results, params.pass_rule)
    bad_traces = verify_atif_trajectories(session_dir, results)
    print(f"summary: {session_dir / 'summary.md'}")
    return 1 if _any_case_failed(results, params) or bad_traces else 0


def _main_with_args(args: argparse.Namespace, eval_config: EvalConfig) -> int:
    registry = get_registry()
    if args.list:
        print_components(registry)
        return 0
    model, params = _model_and_params(args)
    if args.once is not None:
        return _print_once_answer(args.once, model, params, eval_config, registry)
    return _run_and_report(args, model, params, eval_config, registry)


def main() -> int:
    eval_config = EvalConfig()
    args = _parse_args(eval_config)
    try:
        return _main_with_args(args, eval_config)
    except (ValueError, OSError, JudgeUnavailable) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
