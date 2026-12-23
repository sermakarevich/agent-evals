from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from evals.contracts import RunResult
from evals.settings import PassRule

COLUMNS = (
    "case",
    "target",
    "result",
    "failed graders",
    "tools",
    "model calls",
    "sec",
    "answer / error",
)


def _every_repeat_passed(passed: int, total: int) -> bool:
    return passed == total


def _most_repeats_passed(passed: int, total: int) -> bool:
    return passed * 2 > total


_PASS_RULES: dict[PassRule, tuple[str, Callable[[int, int], bool]]] = {
    "every_repeat": ("every repeat", _every_repeat_passed),
    "majority": ("most repeats", _most_repeats_passed),
}


def _case_label(dataset: str, case: str) -> str:
    return f"{dataset}/{case}" if dataset else case


@dataclass(frozen=True)
class CaseRuns:
    case: str
    target: str
    runs: list[RunResult]
    pass_rule: PassRule
    dataset: str = ""

    @property
    def label(self) -> str:
        return _case_label(self.dataset, self.case)

    @property
    def skipped(self) -> bool:
        return self.runs[0].skipped

    @property
    def passed_count(self) -> int:
        return sum(run.passed for run in self.runs)

    @property
    def passed(self) -> bool:
        _, enough_repeats_passed = _PASS_RULES[self.pass_rule]
        return not self.skipped and enough_repeats_passed(self.passed_count, len(self.runs))

    @property
    def example_run(self) -> RunResult:
        return next((run for run in self.runs if not run.passed), self.runs[0])


def runs_by_case(results: list[RunResult], pass_rule: PassRule) -> list[CaseRuns]:
    grouped: dict[tuple[str, str], list[RunResult]] = {}
    for run in results:
        grouped.setdefault((run.dataset, run.case), []).append(run)
    return [
        CaseRuns(runs[0].case, runs[0].target, runs, pass_rule, dataset=dataset)
        for (dataset, _), runs in grouped.items()
    ]


def _result_text(case: CaseRuns) -> str:
    if case.skipped:
        return f"SKIP ({case.runs[0].skip_reason})"
    verdict = "PASS" if case.passed else "FAIL"
    return f"{verdict} {case.passed_count}/{len(case.runs)}"


def _failed_graders_text(case: CaseRuns) -> str:
    failed = {name for run in case.runs for name in run.failures}
    errored = ["(crashed)"] if any(run.error for run in case.runs) else []
    return ",".join(sorted(failed) + errored)


def _model_calls_text(case: CaseRuns) -> str:
    calls = sorted(run.model_calls for run in case.runs if not run.error)
    if not calls:
        return ""
    return str(calls[0]) if calls[0] == calls[-1] else f"{calls[0]}-{calls[-1]}"


def _seconds_text(case: CaseRuns) -> str:
    return f"{sum(run.seconds for run in case.runs) / len(case.runs):.1f}"


def _answer_or_error(run: RunResult, preview_chars: int) -> str:
    return (run.error or run.answer)[:preview_chars]


def _cells(case: CaseRuns, preview_chars: int) -> tuple[str, ...]:
    if case.skipped:
        return (case.label, case.target, _result_text(case), "", "", "", "", "")
    example = case.example_run
    return (
        case.label,
        case.target,
        _result_text(case),
        _failed_graders_text(case),
        ",".join(example.tool_names) or "-",
        _model_calls_text(case),
        _seconds_text(case),
        _answer_or_error(example, preview_chars),
    )


def case_row(
    case: CaseRuns, preview_chars: int, columns: tuple[str, ...] = COLUMNS
) -> tuple[str, ...]:
    cells = dict(zip(COLUMNS, _cells(case, preview_chars), strict=True))
    return tuple(cells[column] for column in columns)


def failure_lines(results: list[RunResult]) -> list[str]:
    lines = []
    for run in results:
        label = f"{_case_label(run.dataset, run.case)} #{run.repeat}"
        if run.error:
            lines.append(f"{label} crashed: {run.error}")
        lines.extend(f"{label} {grader}: {reason}" for grader, reason in run.failures.items())
    return lines


def totals_lines(results: list[RunResult], pass_rule: PassRule) -> list[str]:
    ran = [run for run in results if not run.skipped]
    all_cases = runs_by_case(results, pass_rule)
    cases = [case for case in all_cases if not case.skipped]
    passed_runs = sum(run.passed for run in ran)
    rate = passed_runs / len(ran) if ran else 0.0
    required_repeats, _ = _PASS_RULES[pass_rule]
    lines = [
        f"runs passed: {passed_runs}/{len(ran)} ({rate:.0%})",
        f"cases passed on {required_repeats}: {sum(case.passed for case in cases)}/{len(cases)}",
    ]
    skipped = [case for case in all_cases if case.skipped]
    for reason in sorted({case.runs[0].skip_reason for case in skipped}):
        names = [case.label for case in skipped if case.runs[0].skip_reason == reason]
        lines.append(f"skipped {len(names)} ({reason}): {', '.join(names)}")
    return lines
