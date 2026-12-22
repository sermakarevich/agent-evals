from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

from evals.contracts import Case, Grade, RunOptions, TargetResult
from evals.params import RunParams


def _json_text(payload: dict) -> str:
    return json.dumps(payload, indent=2) + "\n"


def _write_json_artifact(path: Path, payload: dict) -> None:
    text = _json_text(payload)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def run_folder(session_dir: Path, case_name: str, repeat: int) -> Path:
    return session_dir / f"{case_name}-{repeat}"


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


def write_summary_artifact(session_dir: Path, markdown: str) -> None:
    session_dir.mkdir(parents=True, exist_ok=True)
    (session_dir / "summary.md").write_text(markdown)
