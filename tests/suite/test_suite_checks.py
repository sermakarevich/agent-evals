"""Suite-level checks: configured `checks/` plugins run after grading and can fail a run."""

from __future__ import annotations

import importlib.util
import json
import shutil
import sys
from pathlib import Path

import pytest
from conftest import fresh_registry

from evals import runner
from evals.checks import min_pass_rate
from evals.contracts import CheckPlugin, CheckSettings, Grade, RunResult
from evals.params import RunParams
from evals.registry import check_from_module
from evals.reporting.artifacts import write_results_artifact
from evals.scaffold import scaffold
from evals.settings import EvalConfig
from evals.suite import run_suite_checks

EVALS_DIR = Path(__file__).resolve().parent.parent.parent / "src" / "evals"


def _run(case: str, passed: bool, *, score: float = 1.0, **extra) -> RunResult:
    never_graded = extra.get("skipped") or extra.get("error")
    return RunResult(
        case=case,
        target="full_turn",
        answer="answer",
        passed=passed,
        dataset="ds",
        grades={} if never_graded else {"g": passed},
        scores={} if never_graded else {"g": score},
        **extra,
    )


def _module_from(path: Path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _VerdictSettings(CheckSettings):
    pass


def _always_pass(results: list[RunResult], params: _VerdictSettings) -> Grade:
    return Grade("always_pass", True, 1.0, "")


def _always_fail(results: list[RunResult], params: _VerdictSettings) -> Grade:
    return Grade("always_fail", False, 0.0, "deliberately failing")


def test_min_pass_rate_is_discovered_and_registered():
    registry = fresh_registry()
    plugin = registry.checks["min_pass_rate"]
    assert plugin.settings is min_pass_rate.Settings
    assert plugin.name == "min_pass_rate" == min_pass_rate.NAME
    assert check_from_module(min_pass_rate).name == "min_pass_rate"
    assert "no_errors_example" not in registry.checks, "templates are not discovered"


def test_min_pass_rate_passes_at_the_minimum_and_fails_below_it():
    results = [_run("a", True, score=0.9), _run("b", True), _run("c", False, score=0.2)]
    passing = min_pass_rate.check(results, min_pass_rate.Settings(min_rate=0.5))
    assert passing.passed and passing.grader == "min_pass_rate"
    assert passing.score == pytest.approx(2 / 3)
    assert passing.details["passed_cases"] == 2 and passing.details["total_cases"] == 3

    failing = min_pass_rate.check(results, min_pass_rate.Settings(min_rate=0.9))
    assert not failing.passed and "below minimum" in failing.reason


def test_min_pass_rate_counts_skipped_cases_out_and_never_passes_empty_runs():
    skipped = _run("judged", False, score=0.0, skipped=True, skip_reason="no judge")
    results = [_run("a", True), _run("b", False, score=0.0), skipped]
    grade = min_pass_rate.check(results, min_pass_rate.Settings(min_rate=0.5))
    assert grade.passed and grade.details["total_cases"] == 2

    empty = min_pass_rate.check([skipped], min_pass_rate.Settings(min_rate=0.0))
    assert not empty.passed and "no cases ran" in empty.reason


def test_run_suite_checks_runs_the_configured_plugins():
    results = [_run("a", True), _run("b", False, score=0.0)]
    registry = fresh_registry()
    params = RunParams(checks={"min_pass_rate": {"min_rate": 0.75}})
    grades = run_suite_checks(results, params, registry)
    assert [(grade.grader, grade.passed) for grade in grades] == [("min_pass_rate", False)]
    assert run_suite_checks(results, RunParams(), registry) == []


def test_unknown_check_names_and_bad_settings_are_rejected_before_anything_runs():
    registry = fresh_registry()
    with pytest.raises(ValueError, match="unknown suite check 'nope'"):
        run_suite_checks([], RunParams(checks={"nope": {}}), registry)
    with pytest.raises(ValueError, match="less than or equal to 1"):
        run_suite_checks([], RunParams(checks={"min_pass_rate": {"min_rate": 1.5}}), registry)


def test_results_json_keeps_mean_scores_statuses_and_check_verdicts(tmp_path):
    runs = [
        _run("passed-case", True, repeat=0, score=1.0),
        _run("passed-case", True, repeat=1, score=0.5),
        _run("failed-case", False, score=0.25),
        _run("skipped-case", False, score=0.0, skipped=True, skip_reason="offline"),
        _run("error-case", False, score=0.0, error="RuntimeError: boom"),
    ]
    check_grade = Grade("min_pass_rate", True, 0.75, "", {"pass_rate": 0.75})
    write_results_artifact(tmp_path, runs, [check_grade], "every_repeat")

    saved = json.loads((tmp_path / "results.json").read_text())
    by_label = {entry["label"]: entry for entry in saved["cases"]}
    passed_case = by_label["ds/passed-case"]
    assert passed_case["status"] == "passed" and passed_case["repeats"] == 2
    assert passed_case["passed_repeats"] == 2
    assert passed_case["graders"] == {"g": {"passed": True, "mean_score": 0.75}}
    assert passed_case["mean_score"] == pytest.approx(0.75)
    assert by_label["ds/failed-case"]["status"] == "failed"
    assert by_label["ds/failed-case"]["graders"]["g"]["passed"] is False
    assert by_label["ds/skipped-case"]["status"] == "skipped"
    assert by_label["ds/skipped-case"]["mean_score"] is None
    assert by_label["ds/error-case"]["status"] == "error"
    assert by_label["ds/error-case"]["error"] == "RuntimeError: boom"
    assert saved["summary"] == {"cases": 4, "passed": 1, "failed": 1, "skipped": 1, "error": 1}
    assert saved["checks"][0]["name"] == "min_pass_rate"
    assert saved["checks"][0]["passed"] is True and saved["checks"][0]["score"] == 0.75


def test_a_configured_check_lands_in_results_json_and_summary(run_offline):
    params = RunParams(repeats=1, checks={"min_pass_rate": {"min_rate": 0.9}})
    results, session_dir = run_offline("tool_only", params=params)
    assert all(result.passed and result.scores for result in results)
    assert all(score == 1.0 for result in results for score in result.scores.values())

    saved = json.loads((session_dir / "results.json").read_text())
    entry = next(e for e in saved["cases"] if e["label"] == "tool_only/lookup-valid-order")
    assert entry["mean_score"] == 1.0
    assert entry["graders"]["tool_output"] == {"passed": True, "mean_score": 1.0}
    assert saved["checks"] == [
        {
            "name": "min_pass_rate",
            "passed": True,
            "score": 1.0,
            "reason": "",
            "details": {
                "passed_cases": 8,
                "total_cases": 8,
                "min_rate": 0.9,
                "pass_rate": 1.0,
            },
            "errored": False,
        }
    ]
    summary = (session_dir / "summary.md").read_text()
    assert "## Suite checks" in summary and "- `min_pass_rate`: PASS (score 1.00)" in summary


def test_without_configured_checks_results_json_and_summary_stay_plain(run_offline):
    _, session_dir = run_offline("tool_only")
    saved = json.loads((session_dir / "results.json").read_text())
    assert saved["checks"] == []
    assert "## Suite checks" not in (session_dir / "summary.md").read_text()


def test_just_new_check_copies_a_working_discoverable_template(tmp_path):
    evals_dir = tmp_path / "evals"
    checks_dir = evals_dir / "checks"
    checks_dir.mkdir(parents=True)
    shutil.copy(EVALS_DIR / "checks" / "_template.py", checks_dir / "_template.py")

    path = scaffold("check", "my_check", evals_dir, tmp_path / "datasets")
    assert path == checks_dir / "my_check.py"
    plugin = check_from_module(_module_from(path))
    assert plugin.name == "my_check"

    registry = fresh_registry()
    registry.register_check(plugin)
    assert registry.checks["my_check"] is plugin
    assert plugin.check([_run("a", True)], plugin.settings()).passed
    crashed = _run("a", False, error="RuntimeError: boom")
    assert not plugin.check([crashed], plugin.settings()).passed


@pytest.fixture
def run_command(monkeypatch, tmp_path):
    for name in ("OPENCODE_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.delenv(name, raising=False)

    def run(*args: str) -> int:
        monkeypatch.setattr(sys, "argv", ["evals.runner", *args])
        monkeypatch.setattr(runner, "EvalConfig", lambda: EvalConfig(runs_dir=tmp_path))
        return runner.main()

    return run


def test_a_failing_suite_check_fails_the_exit_code(run_command, monkeypatch, tmp_path, capsys):
    registry = fresh_registry()
    registry.register_check(CheckPlugin("always_fail", _VerdictSettings, _always_fail))
    registry.register_check(CheckPlugin("always_pass", _VerdictSettings, _always_pass))
    monkeypatch.setattr(runner, "get_registry", lambda: registry)
    base = ["--offline", "--dataset", "tool_only", "--tier", "fast", "--repeats", "1"]
    assert run_command(*base, "--set", "checks.always_fail={}") == 1
    assert run_command(*base, "--set", "checks.always_pass={}") == 0
    printed = capsys.readouterr().out
    assert "suite checks:" in printed
    assert "always_fail: FAIL — deliberately failing" in printed
    assert "always_pass: PASS" in printed

    saved = [json.loads(path.read_text()) for path in sorted(tmp_path.glob("*/results.json"))]
    verdicts = {entry["checks"][0]["name"]: entry["checks"][0]["passed"] for entry in saved}
    assert verdicts == {"always_fail": False, "always_pass": True}
    summaries = [path.read_text() for path in tmp_path.glob("*/summary.md")]
    assert any("- `always_fail`: FAIL (score 0.00)" in text for text in summaries)


def test_min_pass_rate_from_the_command_line(run_command, capsys):
    code = run_command(
        "--offline",
        "--dataset",
        "tool_only",
        "--tier",
        "fast",
        "--repeats",
        "1",
        "--set",
        "checks.min_pass_rate.min_rate=0.9",
    )
    assert code == 0
    assert "min_pass_rate: PASS" in capsys.readouterr().out


def test_an_unknown_suite_check_from_the_command_line_exits_2(run_command, capsys):
    code = run_command(
        "--offline",
        "--dataset",
        "tool_only",
        "--repeats",
        "1",
        "--set",
        "checks.nope={}",
    )
    assert code == 2
    assert "unknown suite check 'nope'" in capsys.readouterr().err
