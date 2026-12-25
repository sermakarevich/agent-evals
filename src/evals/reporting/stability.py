from __future__ import annotations

import math
from dataclasses import dataclass

from evals.contracts import RunResult
from evals.reporting.rows import CaseRuns, runs_by_case
from evals.settings import PassRule


@dataclass(frozen=True)
class CaseStability:
    label: str
    repeats: int
    passed_repeats: int
    pass_rate: float
    pass_at_k: float
    pass_pow_k: float
    flaky: bool
    score_mean: float | None
    score_std: float | None
    tool_sequence_consistent: bool
    unique_tool_sequences: int

    def to_dict(self) -> dict:
        return {
            "repeats": self.repeats,
            "passed_repeats": self.passed_repeats,
            "pass_rate": round(self.pass_rate, 4),
            "pass_at_k": round(self.pass_at_k, 4),
            "pass_pow_k": round(self.pass_pow_k, 4),
            "flaky": self.flaky,
            "score_mean": None if self.score_mean is None else round(self.score_mean, 4),
            "score_std": None if self.score_std is None else round(self.score_std, 4),
            "tool_sequence_consistent": self.tool_sequence_consistent,
            "unique_tool_sequences": self.unique_tool_sequences,
        }


@dataclass(frozen=True)
class SuiteStability:
    cases: int
    repeats: int
    min_repeats: int
    mean_pass_rate: float
    pass_at_k: float
    pass_all_k: float
    pass_pow_k: float
    flaky_cases: tuple[str, ...]
    flaky_rate: float
    consistent_rate: float
    mean_score_std: float | None
    tool_consistency_rate: float
    per_case: tuple[CaseStability, ...]

    def to_dict(self) -> dict:
        return {
            "cases": self.cases,
            "repeats": self.repeats,
            "min_repeats": self.min_repeats,
            "mean_pass_rate": round(self.mean_pass_rate, 4),
            "pass_at_k": round(self.pass_at_k, 4),
            "pass_all_k": round(self.pass_all_k, 4),
            "pass_pow_k": round(self.pass_pow_k, 4),
            "flaky_cases": list(self.flaky_cases),
            "flaky_rate": round(self.flaky_rate, 4),
            "consistent_rate": round(self.consistent_rate, 4),
            "mean_score_std": (
                None if self.mean_score_std is None else round(self.mean_score_std, 4)
            ),
            "tool_consistency_rate": round(self.tool_consistency_rate, 4),
        }


def _per_run_scores(runs: list[RunResult]) -> list[float]:
    scores = []
    for run in runs:
        if run.scores:
            scores.append(sum(run.scores.values()) / len(run.scores))
    return scores


def _mean_and_std(values: list[float]) -> tuple[float | None, float | None]:
    if not values:
        return None, None
    mean = sum(values) / len(values)
    variance = sum((value - mean) ** 2 for value in values) / len(values)
    return mean, math.sqrt(variance)


def case_stability(case: CaseRuns) -> CaseStability | None:
    if case.skipped:
        return None
    total = len(case.runs)
    passed = case.passed_count
    pass_rate = passed / total if total else 0.0
    score_mean, score_std = _mean_and_std(_per_run_scores(case.runs))
    sequences = [tuple(run.tool_names) for run in case.runs if not run.error]
    unique_sequences = len(set(sequences))
    return CaseStability(
        label=case.label,
        repeats=total,
        passed_repeats=passed,
        pass_rate=pass_rate,
        pass_at_k=1.0 if passed >= 1 else 0.0,
        pass_pow_k=pass_rate**total if total else 0.0,
        flaky=0 < passed < total,
        score_mean=score_mean,
        score_std=score_std,
        tool_sequence_consistent=bool(sequences) and unique_sequences == 1,
        unique_tool_sequences=unique_sequences,
    )


def suite_stability(
    results: list[RunResult], pass_rule: PassRule = "every_repeat"
) -> SuiteStability:
    stats = tuple(
        stat for case in runs_by_case(results, pass_rule) if (stat := case_stability(case))
    )
    if not stats:
        return SuiteStability(
            cases=0,
            repeats=0,
            min_repeats=0,
            mean_pass_rate=0.0,
            pass_at_k=0.0,
            pass_all_k=0.0,
            pass_pow_k=0.0,
            flaky_cases=(),
            flaky_rate=0.0,
            consistent_rate=0.0,
            mean_score_std=None,
            tool_consistency_rate=0.0,
            per_case=(),
        )
    count = len(stats)
    flaky = tuple(stat.label for stat in stats if stat.flaky)
    stds = [stat.score_std for stat in stats if stat.score_std is not None]
    return SuiteStability(
        cases=count,
        repeats=max(stat.repeats for stat in stats),
        min_repeats=min(stat.repeats for stat in stats),
        mean_pass_rate=sum(stat.pass_rate for stat in stats) / count,
        pass_at_k=sum(stat.pass_at_k for stat in stats) / count,
        pass_all_k=sum(stat.passed_repeats == stat.repeats for stat in stats) / count,
        pass_pow_k=sum(stat.pass_pow_k for stat in stats) / count,
        flaky_cases=flaky,
        flaky_rate=len(flaky) / count,
        consistent_rate=1.0 - (len(flaky) / count),
        mean_score_std=(sum(stds) / len(stds)) if stds else None,
        tool_consistency_rate=sum(stat.tool_sequence_consistent for stat in stats) / count,
        per_case=stats,
    )


def stability_lines(
    results: list[RunResult], pass_rule: PassRule = "every_repeat"
) -> list[str]:
    summary = suite_stability(results, pass_rule)
    if summary.cases == 0 or summary.repeats <= 1:
        return []
    k = summary.repeats
    parts = [
        f"pass@{k} {summary.pass_at_k:.0%}",
        f"pass^{k} {summary.pass_pow_k:.0%}",
        f"all-pass {summary.pass_all_k:.0%}",
        f"consistent {summary.consistent_rate:.0%}",
        f"tool-consistent {summary.tool_consistency_rate:.0%}",
    ]
    if summary.mean_score_std is not None:
        parts.append(f"score std {summary.mean_score_std:.2f}")
    lines = [f"stability (k={k}): " + ", ".join(parts)]
    if summary.flaky_cases:
        by_label = {stat.label: stat for stat in summary.per_case}
        details = ", ".join(
            f"{label} ({by_label[label].passed_repeats}/{by_label[label].repeats})"
            for label in summary.flaky_cases
        )
        lines.append(f"flaky cases ({len(summary.flaky_cases)}): {details}")
    return lines
