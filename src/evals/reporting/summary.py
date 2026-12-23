from __future__ import annotations

import json

from evals.contracts import Grade, RunOptions, RunResult
from evals.params import RunParams
from evals.reporting.rows import COLUMNS, case_row, failure_lines, runs_by_case, totals_lines
from evals.settings import EvalConfig


def _markdown_cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")


def _markdown_table(
    results: list[RunResult], params: RunParams, eval_config: EvalConfig
) -> list[str]:
    cases = runs_by_case(results, params.pass_rule)
    rows = [case_row(case, eval_config.summary_preview_chars) for case in cases]
    return [
        "| " + " | ".join(COLUMNS) + " |",
        "|" + "---|" * len(COLUMNS),
        *("| " + " | ".join(_markdown_cell(cell) for cell in row) + " |" for row in rows),
    ]


def _suite_checks_lines(checks: list[Grade]) -> list[str]:
    if not checks:
        return []
    lines = ["## Suite checks", ""]
    for grade in checks:
        verdict = "PASS" if grade.passed else "FAIL"
        reason = f" — {_markdown_cell(grade.reason)}" if grade.reason else ""
        lines.append(f"- `{grade.grader}`: {verdict} (score {grade.score:.2f}){reason}")
    lines.append("")
    return lines


def run_summary_markdown(
    results: list[RunResult],
    options: RunOptions,
    params: RunParams,
    eval_config: EvalConfig,
    checks: list[Grade],
) -> str:
    failures = failure_lines(results) or ["none"]
    tags_text = f", tags `{', '.join(options.tags)}`" if options.tags else ""
    lines = [
        f"# Eval run: dataset `{options.dataset}`, model `{params.model}`, tier `{options.tier}`{tags_text}",
        "",
        *(f"- {line}" for line in totals_lines(results, params.pass_rule)),
        "",
        *_markdown_table(results, params, eval_config),
        "",
        "## Failures",
        "",
        *(f"- {_markdown_cell(line)}" for line in failures),
        "",
        *_suite_checks_lines(checks),
        "## Params",
        "",
        "```json",
        json.dumps(params.model_dump(), indent=2),
        "```",
        "",
    ]
    return "\n".join(lines)
