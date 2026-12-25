from __future__ import annotations

import json
from pathlib import Path

from rich.console import Console
from rich.table import Table

from evals.contracts import Grade, RunResult
from evals.params import RunParams
from evals.reporting.artifacts import run_folder, trajectory_file
from evals.reporting.rows import case_row, failure_lines, runs_by_case, totals_lines
from evals.reporting.stability import stability_lines
from evals.settings import EvalConfig, PassRule
from evals.trace.check import validate_atif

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


def print_stability(results: list[RunResult], pass_rule: PassRule) -> None:
    for line in stability_lines(results, pass_rule):
        print(line)


def print_suite_checks(checks: list[Grade]) -> None:
    if not checks:
        return
    print("suite checks:")
    for grade in checks:
        verdict = "PASS" if grade.passed else "FAIL"
        reason = f" — {grade.reason}" if grade.reason else ""
        print(f"  {grade.grader}: {verdict}{reason}")


def _trace_problems(trace_file: Path) -> list[str]:
    try:
        return validate_atif(json.loads(trace_file.read_text()))
    except (OSError, ValueError) as exc:
        return [f"{type(exc).__name__}: {exc}"]


def verify_atif_trajectories(session_dir: Path, results: list[RunResult]) -> int:
    finished = [run for run in results if not run.skipped and not run.error]
    folders = [run_folder(session_dir, run.dataset, run.case, run.repeat) for run in finished]
    problems = {
        folder.relative_to(session_dir).as_posix(): _trace_problems(trajectory_file(folder))
        for folder in folders
    }
    invalid = {name: errors for name, errors in problems.items() if errors}
    for name, errors in invalid.items():
        print(f"ATIF invalid in {name}: {errors}")
    print(f"ATIF trajectories: {len(folders) - len(invalid)}/{len(folders)} valid in {session_dir}")
    return len(invalid)
