from __future__ import annotations

import json
from pathlib import Path

from rich.console import Console
from rich.table import Table

from agent.trace import validate_atif
from evals.case_rows import case_row, failure_lines, runs_by_case, totals_lines
from evals.contracts import RunResult
from evals.params import RunParams
from evals.settings import EvalConfig, PassRule

CONSOLE_COLUMNS = ("case", "result", "model calls", "answer / error")
_TABLE_CHARS_PER_COLUMN = 3


def _answer_width_left(
    rows: list[tuple[str, ...]], console_width: int, eval_config: EvalConfig
) -> int:
    fixed = sum(
        max(len(column), *(len(row[index]) for row in rows))
        for index, column in enumerate(CONSOLE_COLUMNS[:-1])
    )
    left = console_width - fixed - _TABLE_CHARS_PER_COLUMN * len(CONSOLE_COLUMNS) - 1
    return max(len(CONSOLE_COLUMNS[-1]), min(left, eval_config.answer_preview_chars))


def _with_clipped_answer(row: tuple[str, ...], width: int) -> tuple[str, ...]:
    answer = row[-1] if len(row[-1]) <= width else row[-1][: width - 1] + "…"
    return (*row[:-1], answer)


def print_results_table(
    results: list[RunResult], params: RunParams, eval_config: EvalConfig
) -> None:
    console = Console()
    cases = runs_by_case(results, params.pass_rule)
    rows = [case_row(case, eval_config.answer_preview_chars, CONSOLE_COLUMNS) for case in cases]
    width = _answer_width_left(rows, console.width, eval_config) if rows else 0
    table = Table(
        title=f"agent-evals ({len(cases)} cases, {len(results)} runs, model={params.model})"
    )
    for column in CONSOLE_COLUMNS:
        table.add_column(column, no_wrap=True)
    for row in rows:
        table.add_row(*_with_clipped_answer(row, width))
    console.print(table)


def print_failures(results: list[RunResult], eval_config: EvalConfig) -> None:
    lines = failure_lines(results)
    if lines:
        print("failures:")
    for line in lines:
        print(f"  {line[: eval_config.failure_reason_chars]}")


def print_totals(results: list[RunResult], pass_rule: PassRule) -> None:
    for line in totals_lines(results, pass_rule):
        print(line)


def _invalid_trajectory_files(session_dir: Path) -> list[Path]:
    invalid = []
    for trajectory_file in sorted(session_dir.glob("*/trajectory.json")):
        errors = validate_atif(json.loads(trajectory_file.read_text()))
        if errors:
            invalid.append(trajectory_file)
            print(f"ATIF invalid in {trajectory_file.parent.name}: {errors}")
    return invalid


def verify_atif_trajectories(session_dir: Path, results: list[RunResult]) -> int:
    traced = [run for run in results if not run.skipped and not run.error]
    invalid = _invalid_trajectory_files(session_dir)
    print(f"ATIF trajectories: {len(traced) - len(invalid)}/{len(traced)} valid in {session_dir}")
    return len(invalid)
