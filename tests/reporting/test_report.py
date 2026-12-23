"""Results are grouped per case across repeats, and failures keep their reasons."""

from __future__ import annotations

import pytest

from evals.contracts import RunResult
from evals.reporting.rows import case_row, failure_lines, runs_by_case, totals_lines


def _run(case: str, repeat: int, failures: dict | None = None, **extra) -> RunResult:
    failures = failures or {}
    return RunResult(
        case=case,
        target="full_turn",
        answer=f"answer {repeat}",
        passed=not failures and not extra.get("error"),
        repeat=repeat,
        grades={"tool_discipline": "tool_discipline" not in failures},
        failures=failures,
        model_calls=3 + repeat,
        **extra,
    )


RESULTS = [
    _run("flaky", 0),
    _run("flaky", 1, {"tool_discipline": "missing required tools ['read_policy']"}),
    _run("flaky", 2),
    _run("steady", 0),
    _run("crashy", 0, error="RuntimeError: boom"),
    RunResult(
        case="judged",
        target="full_turn",
        answer="",
        passed=False,
        skipped=True,
        skip_reason="no API key",
    ),
]


def test_repeats_are_summarised_per_case():
    rows = {case.case: case_row(case, 40) for case in runs_by_case(RESULTS, "every_repeat")}
    assert rows["flaky"][2:4] == ("FAIL 2/3", "tool_discipline")
    assert rows["flaky"][5] == "3-5"
    assert rows["flaky"][7] == "answer 1", "the failing repeat is the one shown"
    assert rows["steady"][2] == "PASS 1/1"
    assert rows["crashy"][2:4] == ("FAIL 0/1", "(crashed)")
    assert rows["judged"][2] == "SKIP (no API key)"


def test_failure_lines_name_the_repeat_grader_and_reason():
    assert failure_lines(RESULTS) == [
        "flaky #1 tool_discipline: missing required tools ['read_policy']",
        "crashy #0 crashed: RuntimeError: boom",
    ]


def test_totals_count_runs_and_steady_cases_separately():
    assert totals_lines(RESULTS, "every_repeat") == [
        "runs passed: 3/5 (60%)",
        "cases passed on every repeat: 1/3",
        "skipped 1 (no API key): judged",
    ]


def test_the_same_case_name_in_two_datasets_stays_two_cases():
    runs = [
        _run("shared", 0, dataset="one"),
        _run("shared", 0, dataset="two"),
        _run("shared", 1, {"tool_discipline": "nope"}, dataset="two"),
    ]
    grouped = runs_by_case(runs, "every_repeat")
    assert [(case.dataset, case.case, case.label) for case in grouped] == [
        ("one", "shared", "one/shared"),
        ("two", "shared", "two/shared"),
    ]
    assert [case.passed for case in grouped] == [True, False]
    assert failure_lines(runs) == ["two/shared #1 tool_discipline: nope"]
    rows = {case.label: case_row(case, 40) for case in grouped}
    assert rows["one/shared"][0] == "one/shared"
    assert rows["two/shared"][0] == "two/shared"
    assert "cases passed on every repeat: 1/2" in totals_lines(runs, "every_repeat")


def test_majority_rule_accepts_a_case_that_passes_most_repeats():
    passed = {case.case: case.passed for case in runs_by_case(RESULTS, "majority")}
    assert passed == {"flaky": True, "steady": True, "crashy": False, "judged": False}
    assert "cases passed on most repeats: 2/3" in totals_lines(RESULTS, "majority")


@pytest.mark.parametrize(("passes", "expected"), [(1, False), (2, True)])
def test_half_of_the_repeats_is_not_a_majority(passes, expected):
    failed = {"tool_discipline": "no"}
    runs = [_run("c", i, None if i < passes else failed) for i in range(passes + 1)]
    assert runs_by_case(runs, "majority")[0].passed is expected
