from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path

from rich.console import Console
from rich.table import Table

from evals.settings import EvalConfig

_STATUS_TEXT = {
    "passed": "PASS",
    "failed": "FAIL",
    "skipped": "SKIP",
    "error": "ERROR",
    "missing": "-",
}
_KNOWN_STATUSES = ("passed", "failed", "skipped", "error")


@dataclass(frozen=True)
class CaseOutcome:
    label: str
    status: str
    mean_score: float | None

    @property
    def passed(self) -> bool:
        return self.status == "passed"


@dataclass(frozen=True)
class CaseComparison:
    label: str
    baseline_status: str
    candidate_status: str
    change: str
    baseline_score: float | None
    candidate_score: float | None


def resolve_session_dir(name_or_path: str, runs_dir: Path) -> Path:
    direct = Path(name_or_path)
    named = runs_dir / name_or_path
    if direct.is_dir():
        return direct
    if named.is_dir():
        return named
    raise ValueError(f"run folder {name_or_path!r} not found (looked in {direct} and {named})")


def _as_score(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def _mean_score_of(entry: dict) -> float | None:
    direct = _as_score(entry.get("mean_score"))
    if direct is not None:
        return direct
    for key in ("mean_scores", "scores"):
        values = entry.get(key)
        if isinstance(values, dict):
            scores = [score for value in values.values() if (score := _as_score(value)) is not None]
            if scores:
                return sum(scores) / len(scores)
    graders = entry.get("graders")
    if isinstance(graders, dict):
        scores = [
            score
            for grader in graders.values()
            if isinstance(grader, dict)
            and (score := _as_score(grader.get("mean_score"))) is not None
        ]
        if scores:
            return sum(scores) / len(scores)
    if isinstance(graders, list):
        scores = [
            score
            for grader in graders
            if isinstance(grader, dict) and (score := _as_score(grader.get("score"))) is not None
        ]
        if scores:
            return sum(scores) / len(scores)
    return None


def _status_of(entry: dict) -> str:
    status = entry.get("status")
    if isinstance(status, str) and status in _KNOWN_STATUSES:
        return status
    if entry.get("passed") is True:
        return "passed"
    if entry.get("skipped") is True:
        return "skipped"
    if entry.get("error"):
        return "error"
    return "failed"


def _label_of(entry: dict) -> str:
    label = entry.get("label")
    if isinstance(label, str) and label:
        return label
    case = entry.get("case") or entry.get("name") or ""
    dataset = entry.get("dataset") or ""
    if dataset and case:
        return f"{dataset}/{case}"
    return str(case or dataset)


def _case_entries(payload: object) -> list[dict]:
    if isinstance(payload, list):
        entries = payload
    elif isinstance(payload, dict) and isinstance(payload.get("cases"), list):
        entries = payload["cases"]
    elif isinstance(payload, dict) and isinstance(payload.get("results"), list):
        entries = payload["results"]
    else:
        raise ValueError(  # noqa: TRY004
            "results.json must be a list of cases or an object with a 'cases' list"
        )
    if not all(isinstance(entry, dict) for entry in entries):
        raise ValueError("every entry in results.json must be a case object")
    return entries


def load_case_outcomes(name_or_path: str, runs_dir: Path) -> dict[str, CaseOutcome]:
    session_dir = resolve_session_dir(name_or_path, runs_dir)
    results_file = session_dir / "results.json"
    if not results_file.is_file():
        raise ValueError(f"{session_dir} has no results.json: not an eval run folder")
    try:
        payload = json.loads(results_file.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"{results_file} is not valid JSON: {exc}") from exc
    outcomes = {}
    for entry in _case_entries(payload):
        label = _label_of(entry)
        if not label:
            raise ValueError(f"{results_file}: a case entry has no dataset/case name")
        outcomes[label] = CaseOutcome(label, _status_of(entry), _mean_score_of(entry))
    return outcomes


def _classify_change(baseline: CaseOutcome | None, candidate: CaseOutcome | None) -> str:
    if baseline is None:
        return "ADDED"
    if candidate is None:
        return "REMOVED"
    if baseline.passed and not candidate.passed:
        return "REGRESSION"
    if not baseline.passed and candidate.passed:
        return "IMPROVED"
    return "UNCHANGED"


def compare_case_outcomes(
    baseline: dict[str, CaseOutcome], candidate: dict[str, CaseOutcome]
) -> list[CaseComparison]:
    comparisons = []
    for label in sorted(set(baseline) | set(candidate)):
        before = baseline.get(label)
        after = candidate.get(label)
        comparisons.append(
            CaseComparison(
                label=label,
                baseline_status=before.status if before else "missing",
                candidate_status=after.status if after else "missing",
                change=_classify_change(before, after),
                baseline_score=before.mean_score if before else None,
                candidate_score=after.mean_score if after else None,
            )
        )
    return comparisons


def _score_delta_text(comparison: CaseComparison) -> str:
    if comparison.baseline_score is None or comparison.candidate_score is None:
        return "n/a"
    delta = comparison.candidate_score - comparison.baseline_score
    return f"{comparison.baseline_score:.2f} -> {comparison.candidate_score:.2f} ({delta:+.2f})"


_COLUMNS = ("case", "baseline", "candidate", "change", "mean score delta")
_TABLE_PADDING_PER_COLUMN = 3


def _comparison_rows(comparisons: list[CaseComparison]) -> list[tuple[str, ...]]:
    return [
        (
            comparison.label,
            _STATUS_TEXT[comparison.baseline_status],
            _STATUS_TEXT[comparison.candidate_status],
            comparison.change,
            _score_delta_text(comparison),
        )
        for comparison in comparisons
    ]


def _table_width(rows: list[tuple[str, ...]]) -> int:
    widest = [
        max(len(column), *(len(row[index]) for row in rows))
        for index, column in enumerate(_COLUMNS)
    ]
    return sum(widest) + _TABLE_PADDING_PER_COLUMN * len(_COLUMNS) + 1


def print_comparison_table(
    comparisons: list[CaseComparison], baseline_name: str, candidate_name: str
) -> None:
    rows = _comparison_rows(comparisons)
    table = Table(title=f"run comparison: {baseline_name} -> {candidate_name}")
    for column in _COLUMNS:
        table.add_column(column, no_wrap=True)
    for row in rows:
        table.add_row(*row)
    Console(width=max(80, _table_width(rows))).print(table)
    counts = {"REGRESSION": 0, "IMPROVED": 0, "ADDED": 0, "REMOVED": 0, "UNCHANGED": 0}
    for comparison in comparisons:
        counts[comparison.change] += 1
    print(
        f"regressions: {counts['REGRESSION']}, improved: {counts['IMPROVED']}, "
        f"added: {counts['ADDED']}, removed: {counts['REMOVED']}, unchanged: {counts['UNCHANGED']}"
    )


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print("usage: python -m evals.reporting.compare <baseline> <candidate>", file=sys.stderr)
        return 2
    try:
        baseline = load_case_outcomes(argv[0], EvalConfig().runs_dir)
        candidate = load_case_outcomes(argv[1], EvalConfig().runs_dir)
    except (ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    comparisons = compare_case_outcomes(baseline, candidate)
    print_comparison_table(comparisons, argv[0], argv[1])
    return 1 if any(comparison.change == "REGRESSION" for comparison in comparisons) else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
