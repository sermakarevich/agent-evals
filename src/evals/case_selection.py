from __future__ import annotations

from dataclasses import dataclass

from evals.contracts import Case
from evals.judge_client import JudgeUnavailable, missing_judge_prerequisite
from evals.registry import ALL_DATASETS, Registry

KNOWN_TIERS = ("auto", "fast", "full")


@dataclass(frozen=True)
class RunMode:
    tier: str
    offline: bool
    judge_model: str


def validate_tier(tier: str) -> None:
    if tier not in KNOWN_TIERS:
        raise ValueError(f"unknown tier {tier!r} (known: {KNOWN_TIERS})")


def _reject_unknown_dataset(dataset: str, registry: Registry) -> None:
    if dataset not in (ALL_DATASETS, *registry.datasets, *registry.broken_datasets):
        raise ValueError(f"unknown dataset {dataset!r} (see --list)")


def _reject_broken_datasets(dataset: str, registry: Registry) -> None:
    problems = [
        problem
        for name, problem in registry.broken_datasets.items()
        if dataset in (ALL_DATASETS, name)
    ]
    if problems:
        raise ValueError("\n".join(problems))


def _reject_unknown_target(target: str | None, registry: Registry) -> None:
    if target is not None and target not in registry.targets:
        raise ValueError(f"unknown target {target!r} (known: {sorted(registry.targets)})")


def _reject_unknown_cases(wanted: set[str], dataset: str, pool: list[Case]) -> None:
    unknown = sorted(wanted - {case.name for case in pool})
    if unknown:
        raise ValueError(f"unknown cases {unknown} in dataset {dataset!r} (see --list)")


def _reject_empty_selection(selected: list[Case], dataset: str, target: str | None) -> None:
    if not selected:
        raise ValueError(f"no cases to run in dataset {dataset!r} for target {target or 'any'!r}")


def _cases_in(dataset: str, registry: Registry) -> list[Case]:
    return registry.all_cases() if dataset == ALL_DATASETS else registry.datasets[dataset]


def _cases_named(cases: str | None, dataset: str, pool: list[Case]) -> list[Case]:
    if cases is None:
        return pool
    wanted = {name.strip() for name in cases.split(",")}
    _reject_unknown_cases(wanted, dataset, pool)
    return [case for case in pool if case.name in wanted]


def select_cases(
    dataset: str, cases: str | None, target: str | None, *, registry: Registry
) -> list[Case]:
    _reject_unknown_dataset(dataset, registry)
    _reject_broken_datasets(dataset, registry)
    _reject_unknown_target(target, registry)
    named = _cases_named(cases, dataset, _cases_in(dataset, registry))
    selected = [case for case in named if target in (None, case.target)]
    _reject_empty_selection(selected, dataset, target)
    return selected


def _needs_judge(case: Case, registry: Registry) -> bool:
    return any(registry.graders[name].uses_judge for name in case.graders)


def _why_judge_cannot_run(mode: RunMode) -> str:
    if mode.offline:
        return "offline runs never call the judge"
    return missing_judge_prerequisite(mode.judge_model)


def require_judge_for_full_tier(pool: list[Case], mode: RunMode, registry: Registry) -> None:
    judged = sorted(case.name for case in pool if _needs_judge(case, registry))
    why = _why_judge_cannot_run(mode)
    if mode.tier == "full" and judged and why:
        raise JudgeUnavailable(
            f"tier full cannot run judge-graded cases {judged}: {why}. It needs a live run, "
            "OPENCODE_API_KEY or OPENAI_API_KEY, and --set judge.model=<model>"
        )


def skip_reason(case: Case, mode: RunMode, registry: Registry) -> str:
    if case.live_only and mode.offline:
        return "live only"
    if not _needs_judge(case, registry):
        return ""
    if mode.tier == "fast":
        return "tier fast skips judge"
    return _why_judge_cannot_run(mode)
