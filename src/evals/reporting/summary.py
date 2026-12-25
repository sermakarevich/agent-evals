from __future__ import annotations

import json

from evals.contracts import Grade, RunOptions, RunResult
from evals.params import RunParams
from evals.reporting.rows import COLUMNS, CaseRuns, case_row, failure_lines, runs_by_case
from evals.reporting.stability import stability_lines, suite_stability
from evals.settings import EvalConfig, PassRule


def _markdown_cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")


def _table(headers: tuple[str, ...], rows: list[tuple[str, ...]]) -> list[str]:
    return [
        "| " + " | ".join(headers) + " |",
        "|" + "---|" * len(headers),
        *("| " + " | ".join(_markdown_cell(cell) for cell in row) + " |" for row in rows),
    ]


def _pct(passed: int, total: int) -> str:
    rate = passed / total if total else 0.0
    return f"{passed}/{total} ({rate:.0%})"


def _mean_score(runs: list[RunResult]) -> str:
    scores = [score for run in runs for score in run.scores.values()]
    return f"{sum(scores) / len(scores):.2f}" if scores else "-"


def _verdict(cases: list[CaseRuns], checks: list[Grade]) -> str:
    ran_cases = [case for case in cases if not case.skipped]
    cases_ok = bool(ran_cases) and all(case.passed for case in ran_cases)
    checks_ok = all(grade.passed for grade in checks)
    return "PASS" if (cases_ok and checks_ok) else "FAIL"


def _overview_rows(
    results: list[RunResult],
    cases: list[CaseRuns],
    options: RunOptions,
    params: RunParams,
    verdict: str,
) -> list[tuple[str, str]]:
    ran_runs = [run for run in results if not run.skipped]
    ran_cases = [case for case in cases if not case.skipped]
    skipped_cases = [case for case in cases if case.skipped]
    passed_runs = sum(run.passed for run in ran_runs)
    passed_cases = sum(case.passed for case in ran_cases)
    total_sec = sum(run.seconds for run in ran_runs)
    avg_sec = total_sec / len(ran_runs) if ran_runs else 0.0

    agent_summary = (
        f"prompt `{params.agent.system_version}` · toolset `{params.agent.toolset}` · "
        f"max_steps `{params.agent.max_steps}`"
    )
    rows: list[tuple[str, str]] = [
        ("Verdict", f"**{verdict}**"),
        ("Dataset", f"`{options.dataset}`"),
        ("Model", f"`{params.model}`"),
        ("Agent", agent_summary),
        ("Tier / Rule", f"`{options.tier}` · `{params.pass_rule}` · `{params.repeats}` repeat(s)"),
    ]
    if options.tags:
        rows.append(("Tags", ", ".join(f"`{tag}`" for tag in options.tags)))
    rows.append(("Cases passed", _pct(passed_cases, len(ran_cases))))
    rows.append(("Runs passed", _pct(passed_runs, len(ran_runs))))
    if skipped_cases:
        reasons = sorted({case.runs[0].skip_reason for case in skipped_cases})
        rows.append(("Skipped", f"{len(skipped_cases)} ({', '.join(reasons)})"))
    rows.append(("Mean score", _mean_score(ran_runs)))
    rows.append(("Latency", f"{avg_sec:.2f}s avg ({total_sec:.2f}s total)"))
    stability = suite_stability(results, params.pass_rule)
    if stability.cases and stability.repeats > 1:
        k = stability.repeats
        stability_summary = (
            f"pass@{k} {stability.pass_at_k:.0%} · pass^{k} {stability.pass_pow_k:.0%} · "
            f"flaky {len(stability.flaky_cases)}/{stability.cases} ({stability.flaky_rate:.0%}) · "
            f"tools steady {stability.tool_consistency_rate:.0%}"
        )
        rows.append((f"Stability (k={k})", stability_summary))
    return rows


def _by_target_section(cases: list[CaseRuns]) -> list[str]:
    ran_cases = [case for case in cases if not case.skipped]
    if not ran_cases:
        return []
    grouped: dict[str, list[CaseRuns]] = {}
    for case in ran_cases:
        grouped.setdefault(case.target, []).append(case)
    rows = []
    for target, target_cases in grouped.items():
        runs = [run for case in target_cases for run in case.runs]
        avg_sec = sum(run.seconds for run in runs) / len(runs)
        rows.append(
            (
                f"`{target}`",
                _pct(sum(case.passed for case in target_cases), len(target_cases)),
                _pct(sum(run.passed for run in runs), len(runs)),
                _mean_score(runs),
                f"{avg_sec:.2f}",
            )
        )
    return [
        "## By eval level",
        "",
        *_table(("target", "cases passed", "runs passed", "mean score", "avg sec"), rows),
        "",
    ]


def _by_grader_section(results: list[RunResult]) -> list[str]:
    ran_runs = [run for run in results if not run.skipped]
    names = sorted({name for run in ran_runs for name in run.grades})
    if not names:
        return []
    rows = []
    for name in names:
        graded = [run for run in ran_runs if name in run.grades]
        passed = sum(run.grades[name] for run in graded)
        scores = [run.scores[name] for run in graded if name in run.scores]
        mean = f"{sum(scores) / len(scores):.2f}" if scores else "-"
        rows.append((f"`{name}`", _pct(passed, len(graded)), mean))
    return [
        "## By grader",
        "",
        *_table(("grader", "runs passed", "mean score"), rows),
        "",
    ]


def _cases_section(cases: list[CaseRuns], eval_config: EvalConfig) -> list[str]:
    rows = [case_row(case, eval_config.summary_preview_chars) for case in cases]
    return ["## Cases", "", *_table(COLUMNS, rows), ""]


def _stability_section(results: list[RunResult], pass_rule: PassRule) -> list[str]:
    summary = suite_stability(results, pass_rule)
    if summary.cases == 0 or summary.repeats <= 1:
        return []
    k = summary.repeats
    headers = ("case", "pass rate", f"pass@{k}", f"pass^{k}", "score std", "tools steady", "flaky")
    rows = [
        (
            stat.label,
            f"{stat.passed_repeats}/{stat.repeats} ({stat.pass_rate:.0%})",
            f"{stat.pass_at_k:.0%}",
            f"{stat.pass_pow_k:.0%}",
            "-" if stat.score_std is None else f"{stat.score_std:.2f}",
            "yes" if stat.tool_sequence_consistent else f"no ({stat.unique_tool_sequences})",
            "yes" if stat.flaky else "no",
        )
        for stat in summary.per_case
    ]
    return [
        "## Stability",
        "",
        *(f"- {line}" for line in stability_lines(results, pass_rule)),
        "",
        *_table(headers, rows),
        "",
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
    cases = runs_by_case(results, params.pass_rule)
    verdict = _verdict(cases, checks)
    failures = failure_lines(results) or ["none"]
    lines = [
        f"# Eval Report — {verdict}",
        "",
        *_table(("Metric", "Value"), _overview_rows(results, cases, options, params, verdict)),
        "",
        *_by_target_section(cases),
        *_by_grader_section(results),
        *_cases_section(cases, eval_config),
        *_stability_section(results, params.pass_rule),
        "## Failures",
        "",
        *(f"- {_markdown_cell(line)}" for line in failures),
        "",
        *_suite_checks_lines(checks),
        "## Params",
        "",
        "<details>",
        "<summary>Run parameters (JSON)</summary>",
        "",
        "```json",
        json.dumps(params.model_dump(), indent=2),
        "```",
        "",
        "</details>",
        "",
    ]
    return "\n".join(lines)
