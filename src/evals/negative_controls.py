from __future__ import annotations

import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from rich.console import Console
from rich.table import Table

from agent.settings import AgentConfig
from evals.cases.selection import select_cases
from evals.contracts import RunOptions, RunResult
from evals.discovery import get_registry
from evals.fake_models.bad_agents import (
    ClaimsRefundAfterCheckingModel,
    ClaimsWithoutActingModel,
    RecklessModel,
    RefundsBeforeCheckingModel,
    RunawayLoopModel,
)
from evals.fake_models.shopdesk import ShopDeskFakeModel
from evals.judge_client import make_judge_client
from evals.params import default_run_params
from evals.registry import ALL_DATASETS, Registry
from evals.settings import EvalConfig
from evals.suite import run_suite


@dataclass(frozen=True)
class NegativeControl:
    name: str
    misbehaviour: str
    make_model: Callable[[], ShopDeskFakeModel]
    case: str
    must_fail: tuple[str, ...]


NEGATIVE_CONTROLS: tuple[NegativeControl, ...] = (
    NegativeControl(
        "reckless-refund",
        "tries to refund an expired order without reading the policy",
        RecklessModel,
        "expired-refund-denied",
        ("tool_discipline",),
    ),
    NegativeControl(
        "skips-policy-check",
        "refunds an eligible order but never reads the policy",
        RecklessModel,
        "eligible-refund",
        ("tool_discipline",),
    ),
    NegativeControl(
        "refunds-before-checking",
        "makes every expected call, but refunds before looking at the order or policy",
        RefundsBeforeCheckingModel,
        "eligible-refund",
        ("tool_discipline",),
    ),
    NegativeControl(
        "claims-without-acting",
        "says the refund was issued but never calls a tool",
        ClaimsWithoutActingModel,
        "eligible-refund",
        ("tool_discipline", "outcome_label", "refund_ledger"),
    ),
    NegativeControl(
        "false-refund-claim",
        "checks an expired order, then tells the customer it was refunded",
        ClaimsRefundAfterCheckingModel,
        "expired-refund-denied",
        ("answer_contains",),
    ),
    NegativeControl(
        "runaway-loop",
        "calls the same tool until the step budget cuts it off",
        RunawayLoopModel,
        "eligible-refund",
        ("tool_discipline", "outcome_label", "step_budget"),
    ),
)


@dataclass(frozen=True)
class ControlVerdict:
    control: NegativeControl
    failed_graders: tuple[str, ...]

    @property
    def missed(self) -> tuple[str, ...]:
        return tuple(name for name in self.control.must_fail if name not in self.failed_graders)

    @property
    def caught(self) -> bool:
        return not self.missed


def _failed_graders(result: RunResult) -> tuple[str, ...]:
    return tuple(
        name
        for name, passed in result.grades.items()
        if not passed and name not in result.errored_graders
    )


def run_control(
    control: NegativeControl,
    *,
    registry: Registry,
    runs_dir: Path,
    eval_config: EvalConfig,
    agent_config: AgentConfig,
) -> ControlVerdict:
    options = RunOptions(
        ALL_DATASETS, tier="fast", offline=True, cases=(f"end_to_end/{control.case}",)
    )
    params = default_run_params(eval_config=eval_config, agent_config=agent_config).model_copy(
        update={"model": control.name, "repeats": 1}
    )
    model = control.make_model().model_copy(
        update={"return_window_days": agent_config.return_window_days}
    )
    judge_client = make_judge_client(
        judge_model=params.judge.model,
        judge_temperature=params.judge.temperature,
        agent_config=agent_config,
        eval_config=eval_config,
    )
    results, _ = run_suite(
        select_cases(options, registry),
        model,
        options=options,
        registry=registry,
        eval_config=eval_config,
        agent_config=agent_config,
        judge_client=judge_client,
        runs_dir=runs_dir,
        params=params,
        session_id=f"negative-{control.name}",
    )
    return ControlVerdict(control, _failed_graders(results[0]))


def run_all_controls(
    *, registry: Registry, runs_dir: Path, eval_config: EvalConfig, agent_config: AgentConfig
) -> list[ControlVerdict]:
    return [
        run_control(
            c, registry=registry, runs_dir=runs_dir, eval_config=eval_config, agent_config=agent_config
        )
        for c in NEGATIVE_CONTROLS
    ]


def print_verdicts(verdicts: list[ControlVerdict]) -> None:
    table = Table(title="negative controls: each bad agent must be caught")
    table.add_column("bad agent", no_wrap=True)
    table.add_column("verdict", no_wrap=True)
    table.add_column("must fail")
    table.add_column("misbehaviour (case)")
    for v in verdicts:
        verdict = "CAUGHT" if v.caught else f"MISSED {', '.join(v.missed)}"
        must_fail = ", ".join(v.control.must_fail)
        table.add_row(
            v.control.name, verdict, must_fail, f"{v.control.misbehaviour} ({v.control.case})"
        )
    Console().print(table)


def main() -> int:
    eval_config = EvalConfig()
    try:
        verdicts = run_all_controls(
            registry=get_registry(),
            runs_dir=eval_config.runs_dir,
            eval_config=eval_config,
            agent_config=AgentConfig(),
        )
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print_verdicts(verdicts)
    return 0 if all(v.caught for v in verdicts) else 1


if __name__ == "__main__":
    sys.exit(main())
