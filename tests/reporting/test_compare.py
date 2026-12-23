"""`evals.reporting.compare`: diff two runs by case; a regression fails the diff."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from evals.reporting import compare
from evals.settings import EvalConfig


def _case(label: str, status: str, mean_score: float | None = None) -> dict:
    dataset, _, case = label.partition("/")
    entry = {
        "dataset": dataset,
        "case": case,
        "label": label,
        "status": status,
        "passed": status == "passed",
    }
    if mean_score is not None:
        entry["mean_score"] = mean_score
    return entry


def _session(folder: Path, cases: list[dict]) -> Path:
    folder.mkdir(parents=True)
    (folder / "results.json").write_text(json.dumps({"cases": cases}))
    return folder


def _baseline_candidates(tmp_path: Path) -> tuple[Path, Path]:
    baseline = _session(
        tmp_path / "baseline",
        [
            _case("ds/regressed", "passed", 0.8),
            _case("ds/improved-case", "failed", 0.4),
            _case("ds/steady", "passed", 1.0),
            _case("ds/removed-case", "passed", 0.9),
        ],
    )
    candidate = _session(
        tmp_path / "candidate",
        [
            _case("ds/regressed", "failed", 0.3),
            _case("ds/improved-case", "passed", 0.9),
            _case("ds/steady", "passed", 1.0),
            _case("ds/added-case", "failed", 0.5),
        ],
    )
    return baseline, candidate


def test_compare_classifies_every_case_and_exits_1_on_a_regression(tmp_path, capsys):
    baseline, candidate = _baseline_candidates(tmp_path)
    assert compare.main([str(baseline), str(candidate)]) == 1
    printed = capsys.readouterr().out
    for label, change in (
        ("ds/regressed", "REGRESSION"),
        ("ds/improved-case", "IMPROVED"),
        ("ds/steady", "UNCHANGED"),
        ("ds/removed-case", "REMOVED"),
        ("ds/added-case", "ADDED"),
    ):
        assert label in printed and change in printed, (label, change, printed)
    assert "0.80 -> 0.30 (-0.50)" in printed
    assert "0.40 -> 0.90 (+0.50)" in printed
    assert "regressions: 1, improved: 1, added: 1, removed: 1, unchanged: 1" in printed


def test_compare_exits_0_when_cases_only_improve(tmp_path, capsys):
    baseline = _session(tmp_path / "baseline", [_case("ds/fixed", "failed", 0.4)])
    candidate = _session(tmp_path / "candidate", [_case("ds/fixed", "passed", 0.9)])
    assert compare.main([str(baseline), str(candidate)]) == 0
    printed = capsys.readouterr().out
    assert "IMPROVED" in printed and "regressions: 0" in printed


def test_compare_exits_0_for_unchanged_runs(tmp_path, capsys):
    cases = [_case("ds/steady", "passed", 1.0), _case("ds/flaky", "failed", 0.0)]
    baseline = _session(tmp_path / "baseline", cases)
    candidate = _session(tmp_path / "candidate", cases)
    assert compare.main([str(baseline), str(candidate)]) == 0
    printed = capsys.readouterr().out
    assert printed.count("UNCHANGED") == 2 and "regressions: 0" in printed


def test_compare_without_scores_still_classifies_and_marks_the_delta(tmp_path, capsys):
    baseline = _session(tmp_path / "baseline", [_case("ds/scored", "passed")])
    candidate = _session(tmp_path / "candidate", [_case("ds/scored", "failed")])
    assert compare.main([str(baseline), str(candidate)]) == 1
    printed = capsys.readouterr().out
    assert "REGRESSION" in printed and "n/a" in printed


def test_compare_missing_or_invalid_run_folders_exit_2(tmp_path, capsys):
    candidate = _session(tmp_path / "candidate", [_case("ds/steady", "passed", 1.0)])
    empty = tmp_path / "empty"
    empty.mkdir()
    broken = tmp_path / "broken"
    broken.mkdir()
    (broken / "results.json").write_text("{not json")
    assert compare.main(["no-such-session", str(candidate)]) == 2
    assert compare.main([str(empty), str(candidate)]) == 2
    assert compare.main([str(broken), str(candidate)]) == 2
    printed = capsys.readouterr()
    assert printed.out == "" and printed.err.count("error:") == 3


@pytest.mark.parametrize("good", ["baseline", "candidate"])
def test_compare_wrong_number_of_runs_exits_2(good):
    assert compare.main([good]) == 2


def test_compare_accepts_session_names_under_the_runs_dir(tmp_path, monkeypatch, capsys):
    runs_dir = tmp_path / "runs"
    _session(runs_dir / "baseline-session", [_case("ds/steady", "passed", 1.0)])
    _session(runs_dir / "candidate-session", [_case("ds/steady", "passed", 1.0)])
    monkeypatch.setattr(compare, "EvalConfig", lambda: EvalConfig(runs_dir=runs_dir))
    assert compare.main(["baseline-session", "candidate-session"]) == 0
    assert "UNCHANGED" in capsys.readouterr().out
    outcomes = compare.load_case_outcomes("baseline-session", runs_dir)
    assert outcomes["ds/steady"].passed and outcomes["ds/steady"].mean_score == 1.0


def test_compare_reads_the_results_json_our_own_runs_write(tmp_path):
    entries = [
        {
            "dataset": "ds",
            "case": "by-mean-scores",
            "status": "passed",
            "mean_scores": {"g1": 1.0, "g2": 0.5},
        },
        {
            "dataset": "ds",
            "case": "by-graders",
            "passed": False,
            "graders": {"g1": {"passed": False, "mean_score": 0.25}},
        },
    ]
    session = _session(tmp_path / "session", entries)
    outcomes = compare.load_case_outcomes(str(session), tmp_path)
    assert outcomes["ds/by-mean-scores"].mean_score == pytest.approx(0.75)
    assert outcomes["ds/by-graders"].status == "failed"
    assert outcomes["ds/by-graders"].mean_score == pytest.approx(0.25)
