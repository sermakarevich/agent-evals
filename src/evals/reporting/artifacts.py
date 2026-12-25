from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

from evals.contracts import Case, Grade, RunOptions, RunResult, TargetResult
from evals.params import RunParams
from evals.reporting.rows import CaseRuns, runs_by_case
from evals.reporting.stability import case_stability, suite_stability
from evals.settings import PassRule


def _json_text(payload: dict) -> str:
    return json.dumps(payload, indent=2) + "\n"


def _write_json_artifact(path: Path, payload: dict) -> None:
    text = _json_text(payload)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def run_folder(session_dir: Path, dataset: str, case_name: str, repeat: int) -> Path:
    return session_dir / dataset / f"{case_name}-{repeat}"


def trajectory_file(out_dir: Path) -> Path:
    return out_dir / "trajectory.json"


def _grades_payload(case: Case, result: TargetResult, grades: list[Grade], passed: bool) -> dict:
    return {
        "case": case.name,
        "target": case.target,
        "outcome": result.outcome,
        "passed": passed,
        "model_calls": result.model_calls,
        "elapsed_ms": result.elapsed_ms,
        "side_effects": result.side_effects,
        "metadata": result.metadata,
        "grades": [
            {
                "grader": grade.grader,
                "passed": grade.passed,
                "score": grade.score,
                "reason": grade.reason,
                "details": grade.details,
                "errored": grade.errored,
            }
            for grade in grades
        ],
    }


def write_case_artifacts(
    out_dir: Path, case: Case, result: TargetResult, grades: list[Grade], passed: bool
) -> None:
    _write_json_artifact(trajectory_file(out_dir), result.trajectory)
    _write_json_artifact(out_dir / "grades.json", _grades_payload(case, result, grades, passed))


def _error_payload(case: Case, error: str, trace_text: str) -> dict:
    return {
        "case": case.name,
        "target": case.target,
        "passed": False,
        "error": error,
        "traceback": trace_text,
        "grades": [],
    }


def write_case_error_artifact(out_dir: Path, case: Case, error: str, trace_text: str) -> None:
    _write_json_artifact(out_dir / "grades.json", _error_payload(case, error, trace_text))


def write_params_artifact(
    session_dir: Path, params: RunParams, options: RunOptions, cases: list[Case]
) -> None:
    selection = {**asdict(options), "cases": [case.name for case in cases]}
    _write_json_artifact(session_dir / "params.json", {**selection, **params.model_dump()})


def _mean_score_of_runs(runs: list[RunResult]) -> float | None:
    scores = [score for run in runs for score in run.scores.values()]
    return sum(scores) / len(scores) if scores else None


def _graders_payload(runs: list[RunResult]) -> dict[str, dict]:
    names = sorted({name for run in runs for name in run.grades})
    payload = {}
    for name in names:
        graded = [run for run in runs if name in run.grades]
        scores = [run.scores[name] for run in graded if name in run.scores]
        payload[name] = {
            "passed": all(run.grades[name] for run in graded),
            "mean_score": sum(scores) / len(scores) if scores else None,
        }
    return payload


def _case_status(case: CaseRuns) -> str:
    if case.skipped:
        return "skipped"
    if any(run.error for run in case.runs):
        return "error"
    return "passed" if case.passed else "failed"


def _case_payload(case: CaseRuns) -> dict:
    stability = case_stability(case)
    return {
        "dataset": case.dataset,
        "case": case.case,
        "label": case.label,
        "status": _case_status(case),
        "passed": case.passed,
        "repeats": len(case.runs),
        "passed_repeats": case.passed_count,
        "error": next((run.error for run in case.runs if run.error), ""),
        "graders": _graders_payload(case.runs),
        "mean_score": _mean_score_of_runs(case.runs),
        "stability": None if stability is None else stability.to_dict(),
    }


def _check_payload(grade: Grade) -> dict:
    return {
        "name": grade.grader,
        "passed": grade.passed,
        "score": grade.score,
        "reason": grade.reason,
        "details": grade.details,
        "errored": grade.errored,
    }


def _results_payload(
    session_dir: Path, results: list[RunResult], checks: list[Grade], pass_rule: PassRule
) -> dict:
    cases = runs_by_case(results, pass_rule)
    payloads = [_case_payload(case) for case in cases]
    counts = {"passed": 0, "failed": 0, "skipped": 0, "error": 0}
    for payload in payloads:
        counts[payload["status"]] += 1
    return {
        "session": session_dir.name,
        "summary": {"cases": len(payloads), **counts},
        "stability": suite_stability(results, pass_rule).to_dict(),
        "cases": payloads,
        "checks": [_check_payload(grade) for grade in checks],
    }


def write_results_artifact(
    session_dir: Path, results: list[RunResult], checks: list[Grade], pass_rule: PassRule
) -> None:
    _write_json_artifact(
        session_dir / "results.json", _results_payload(session_dir, results, checks, pass_rule)
    )


def write_summary_artifact(session_dir: Path, markdown: str) -> None:
    session_dir.mkdir(parents=True, exist_ok=True)
    (session_dir / "summary.md").write_text(markdown)
