"""Multi-eval stability metrics, reporting, and the min_stability suite check."""

from __future__ import annotations

import json
import math
import sys

import pytest
from conftest import fresh_registry
from pydantic import ValidationError

from evals import runner
from evals.checks import min_stability
from evals.contracts import RunResult
from evals.params import RunParams
from evals.reporting.stability import stability_lines, suite_stability
from evals.settings import EvalConfig


def _run(
    case: str,
    repeat: int,
    passed: bool,
    *,
    score: float = 1.0,
    tools: list[str] | None = None,
    **extra,
) -> RunResult:
    skipped_or_err = extra.get("skipped") or extra.get("error")
    return RunResult(
        case=case,
        target="full_turn",
        answer="ok" if passed else "bad",
        passed=passed,
        dataset="ds",
        repeat=repeat,
        grades={} if skipped_or_err else {"g": passed},
        scores={} if skipped_or_err else {"g": score},
        tool_names=[] if tools is None else tools,
        **extra,
    )


def test_suite_and_case_stability_metrics():
    results = [
        # steady pass (3/3), identical tool sequence
        _run("steady", 0, True, score=1.0, tools=["a", "b"]),
        _run("steady", 1, True, score=1.0, tools=["a", "b"]),
        _run("steady", 2, True, score=1.0, tools=["a", "b"]),
        # flaky (2/3), varying tool sequence and scores
        _run("flaky", 0, True, score=1.0, tools=["a", "b"]),
        _run("flaky", 1, False, score=0.4, tools=["a"]),
        _run("flaky", 2, True, score=1.0, tools=["a", "b"]),
        # steady fail (0/3), consistent tool sequence
        _run("always_fail", 0, False, score=0.0, tools=["a"]),
        _run("always_fail", 1, False, score=0.0, tools=["a"]),
        _run("always_fail", 2, False, score=0.0, tools=["a"]),
        # skipped case is excluded
        _run("skipped", 0, False, skipped=True, skip_reason="no judge"),
    ]
    summary = suite_stability(results)
    by_label = {stat.label: stat for stat in summary.per_case}

    assert summary.cases == 3
    assert summary.repeats == 3
    assert summary.min_repeats == 3
    assert summary.flaky_cases == ("ds/flaky",)
    assert summary.flaky_rate == pytest.approx(1 / 3)
    assert summary.consistent_rate == pytest.approx(2 / 3)
    assert summary.pass_at_k == pytest.approx(2 / 3)
    assert summary.pass_all_k == pytest.approx(1 / 3)
    assert summary.tool_consistency_rate == pytest.approx(2 / 3)

    flaky = by_label["ds/flaky"]
    assert flaky.flaky is True
    assert flaky.pass_rate == pytest.approx(2 / 3)
    assert flaky.pass_at_k == 1.0
    assert flaky.pass_pow_k == pytest.approx((2 / 3) ** 3)
    assert flaky.tool_sequence_consistent is False
    assert flaky.unique_tool_sequences == 2
    expected_std = math.sqrt(((0.2**2) + (0.4**2) + (0.2**2)) / 3)
    assert flaky.score_std == pytest.approx(expected_std)

    expected_suite_pow_k = (1.0 + (2 / 3) ** 3 + 0.0) / 3
    assert summary.pass_pow_k == pytest.approx(expected_suite_pow_k)

    lines = stability_lines(results)
    assert len(lines) == 2
    assert "stability (k=3):" in lines[0]
    assert "pass@3 67%" in lines[0]
    assert "flaky cases (1): ds/flaky (2/3)" in lines[1]


def test_stability_lines_omitted_for_single_repeat_and_empty_runs():
    assert stability_lines([_run("a", 0, True)]) == []
    assert stability_lines([_run("a", 0, False, skipped=True, skip_reason="skip")]) == []
    empty = suite_stability([])
    assert empty.cases == 0 and empty.repeats == 0 and empty.mean_score_std is None


def test_min_stability_check_discovery_and_validation():
    registry = fresh_registry()
    assert "min_stability" in registry.checks

    with pytest.raises(ValidationError, match="set at least one"):
        min_stability.Settings()


def test_min_stability_check_gates_repeats_flakiness_reliability_and_tools():
    # Single repeat must fail min_repeats=2 even if 1/1 passed
    single = [_run("a", 0, True, tools=["x"])]
    too_few = min_stability.check(single, min_stability.Settings(max_flaky_rate=0.0))
    assert not too_few.passed
    assert "need at least 2" in too_few.reason

    # Flaky + tool-inconsistent run fails all three thresholds
    flaky_runs = [
        _run("a", 0, True, tools=["x"]),
        _run("a", 1, False, tools=["y"]),
        _run("a", 2, True, tools=["x"]),
    ]
    failed = min_stability.check(
        flaky_runs,
        min_stability.Settings(
            min_pass_pow_k=0.8,
            max_flaky_rate=0.0,
            min_tool_consistency=1.0,
            min_repeats=3,
        ),
    )
    assert not failed.passed
    assert "pass^3" in failed.reason
    assert "flaky rate" in failed.reason
    assert "tool consistency" in failed.reason

    # Stable 3/3 run passes all thresholds
    stable_runs = [_run("a", i, True, tools=["x"]) for i in range(3)]
    passed = min_stability.check(
        stable_runs,
        min_stability.Settings(
            min_pass_pow_k=0.95,
            max_flaky_rate=0.0,
            min_tool_consistency=1.0,
            min_repeats=3,
        ),
    )
    assert passed.passed
    assert passed.score == 1.0


def test_multi_repeat_run_writes_stability_to_results_json_and_summary_md(run_offline):
    params = RunParams(repeats=3)
    _, session_dir = run_offline("end_to_end", cases=("eligible-refund",), params=params)

    saved = json.loads((session_dir / "results.json").read_text())
    assert saved["stability"]["repeats"] == 3
    assert saved["stability"]["pass_at_k"] == 1.0
    assert saved["stability"]["pass_pow_k"] == 1.0
    assert saved["stability"]["flaky_cases"] == []
    assert saved["stability"]["tool_consistency_rate"] == 1.0
    assert saved["cases"][0]["stability"]["repeats"] == 3
    assert saved["cases"][0]["stability"]["flaky"] is False

    summary = (session_dir / "summary.md").read_text()
    assert "## Stability" in summary
    assert "stability (k=3):" in summary
    assert "| end_to_end/eligible-refund | 3/3 (100%) | 100% | 100% |" in summary


def test_single_repeat_summary_omits_stability_section(run_offline):
    _, session_dir = run_offline("tool_only", cases=("lookup-valid-order",))
    summary = (session_dir / "summary.md").read_text()
    assert "## Stability" not in summary


def test_cli_multi_eval_prints_stability_and_runs_min_stability_check(
    tmp_path, monkeypatch, capsys
):
    monkeypatch.delenv("OPENCODE_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "evals.runner",
            "--example",
            "shopdesk",
            "--dataset",
            "trajectory",
            "--target",
            "saved_trajectory",
            "--repeats",
            "3",
            "--set",
            "checks.min_stability.max_flaky_rate=0.0",
            "--set",
            "checks.min_stability.min_pass_pow_k=1.0",
        ],
    )
    monkeypatch.setattr(runner, "EvalConfig", lambda: EvalConfig(runs_dir=tmp_path))
    assert runner.main() == 0
    out = capsys.readouterr().out
    assert "stability (k=3): pass@3 100%, pass^3 100%" in out
    assert "min_stability: PASS" in out
