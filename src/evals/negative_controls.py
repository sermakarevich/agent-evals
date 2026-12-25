from __future__ import annotations

import argparse
import importlib
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from rich.console import Console
from rich.table import Table

from evals.agent_spec import available_examples, load_example_spec
from evals.cases.selection import select_cases
from evals.contracts import AgentSpec, RunOptions, RunResult
from evals.discovery import discover
from evals.judge_client import make_judge_client
from evals.params import default_run_params, llm_config_for
from evals.registry import ALL_DATASETS, Registry
from evals.settings import EvalConfig
from evals.suite import run_suite


@dataclass(frozen=True)
class NegativeControl:
    name: str
    misbehaviour: str
    make_model: Callable[[], object]
    case: str
    must_fail: tuple[str, ...]
    dataset: str = "end_to_end"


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
) -> ControlVerdict:
    spec = registry.spec
    if spec is None:
        raise ValueError("registry must be bound to an AgentSpec")
    options = RunOptions(
        ALL_DATASETS, tier="fast", cases=(f"{control.dataset}/{control.case}",)
    )
    params = default_run_params(spec=spec, eval_config=eval_config).model_copy(
        update={"model": control.name, "repeats": 1}
    )
    model = control.make_model()
    judge_client = make_judge_client(
        judge_model=params.judge.model,
        judge_temperature=params.judge.temperature,
        llm_config=llm_config_for(params, spec),
        eval_config=eval_config,
    )
    results, _ = run_suite(
        select_cases(options, registry),
        model,
        spec=spec,
        options=options,
        registry=registry,
        eval_config=eval_config,
        judge_client=judge_client,
        runs_dir=runs_dir,
        params=params,
        session_id=f"negative-{spec.name}-{control.name}",
    )
    return ControlVerdict(control, _failed_graders(results[0]))


def load_controls_for(spec: AgentSpec, examples_dir: Path) -> tuple[NegativeControl, ...]:
    module_path = spec.root_dir / "negative_controls.py"
    if not module_path.is_file():
        return ()
    module = importlib.import_module(f"{examples_dir.name}.{spec.root_dir.name}.negative_controls")
    return tuple(getattr(module, "NEGATIVE_CONTROLS", ()))


def run_all_controls(
    controls: tuple[NegativeControl, ...],
    *,
    registry: Registry,
    runs_dir: Path,
    eval_config: EvalConfig,
) -> list[ControlVerdict]:
    return [
        run_control(c, registry=registry, runs_dir=runs_dir, eval_config=eval_config)
        for c in controls
    ]


def print_verdicts(verdicts: list[ControlVerdict], title: str = "negative controls") -> None:
    table = Table(title=f"{title}: each bad agent must be caught")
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


def _example_names(requested: str, eval_config: EvalConfig) -> list[str]:
    if requested == ALL_DATASETS:
        return available_examples(eval_config.examples_dir)
    return [requested]


def main() -> int:
    eval_config = EvalConfig()
    parser = argparse.ArgumentParser(description="Run negative controls (bad agents must fail).")
    parser.add_argument("--example", default=ALL_DATASETS, help="example name or 'all'")
    args = parser.parse_args()
    all_caught = True
    try:
        for example_name in _example_names(args.example, eval_config):
            spec = load_example_spec(example_name, eval_config.examples_dir)
            controls = load_controls_for(spec, eval_config.examples_dir)
            if not controls:
                continue
            verdicts = run_all_controls(
                controls,
                registry=discover(spec),
                runs_dir=eval_config.runs_dir,
                eval_config=eval_config,
            )
            print_verdicts(verdicts, title=f"negative controls ({spec.name})")
            all_caught = all_caught and all(v.caught for v in verdicts)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0 if all_caught else 1


if __name__ == "__main__":
    sys.exit(main())
