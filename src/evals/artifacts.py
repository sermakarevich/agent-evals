from __future__ import annotations

import json
from pathlib import Path

from evals.case_selection import RunMode
from evals.contracts import Case, Grade, TargetResult
from evals.params import RunParams


def _json_text(payload: dict) -> str:
    return json.dumps(payload, indent=2) + "\n"


def _write_json_artifact(path: Path, payload: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(_json_text(payload))
    return path


def write_trajectory_artifact(out_dir: Path, trajectory: dict) -> Path:
    return _write_json_artifact(out_dir / "trajectory.json", trajectory)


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


def write_grades_artifact(
    out_dir: Path, case: Case, result: TargetResult, grades: list[Grade], passed: bool
) -> Path:
    return _write_json_artifact(
        out_dir / "grades.json", _grades_payload(case, result, grades, passed)
    )


def write_case_artifacts(
    out_dir: Path, case: Case, result: TargetResult, grades: list[Grade], passed: bool
) -> tuple[Path, Path]:
    trajectory_path = write_trajectory_artifact(out_dir, result.trajectory)
    grades_path = write_grades_artifact(out_dir, case, result, grades, passed)
    return trajectory_path, grades_path


def _error_payload(case: Case, error: str, trace_text: str) -> dict:
    return {
        "case": case.name,
        "target": case.target,
        "passed": False,
        "error": error,
        "traceback": trace_text,
        "grades": [],
    }


def write_case_error_artifact(out_dir: Path, case: Case, error: str, trace_text: str) -> Path:
    return _write_json_artifact(out_dir / "grades.json", _error_payload(case, error, trace_text))


def write_params_artifact(out_dir: Path, params: RunParams, mode: RunMode) -> Path:
    payload = {**params.model_dump(), "tier": mode.tier, "offline": mode.offline}
    return _write_json_artifact(out_dir / "params.json", payload)


def write_summary_artifact(out_dir: Path, markdown: str) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "summary.md"
    path.write_text(markdown)
    return path
