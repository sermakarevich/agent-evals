from __future__ import annotations

from pydantic import Field

from evals.contracts import CheckSettings, Grade, RunResult

NAME = "min_pass_rate"


class Settings(CheckSettings):
    min_rate: float = Field(ge=0.0, le=1.0)


def _runs_by_case(results: list[RunResult]) -> dict[tuple[str, str], list[RunResult]]:
    grouped: dict[tuple[str, str], list[RunResult]] = {}
    for run in results:
        grouped.setdefault((run.dataset, run.case), []).append(run)
    return grouped


def _passed_and_total_cases(results: list[RunResult]) -> tuple[int, int]:
    total = 0
    passed = 0
    for runs in _runs_by_case(results).values():
        ran = [run for run in runs if not run.skipped]
        if not ran:
            continue
        total += 1
        passed += all(run.passed for run in ran)
    return passed, total


def check(results: list[RunResult], params: Settings) -> Grade:
    passed_cases, total_cases = _passed_and_total_cases(results)
    details = {
        "passed_cases": passed_cases,
        "total_cases": total_cases,
        "min_rate": params.min_rate,
    }
    if total_cases == 0:
        return Grade(NAME, False, 0.0, "no cases ran: pass rate is undefined", details)
    pass_rate = passed_cases / total_cases
    reached_minimum = pass_rate >= params.min_rate
    reason = (
        ""
        if reached_minimum
        else (f"case pass rate {pass_rate:.0%} is below minimum {params.min_rate:.0%}")
    )
    details["pass_rate"] = pass_rate
    return Grade(NAME, reached_minimum, pass_rate, reason, details)
