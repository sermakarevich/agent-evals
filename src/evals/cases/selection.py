from __future__ import annotations

from evals.cases.validation import validate_cases
from evals.contracts import Case, RunOptions
from evals.judge_client import JudgeUnavailable, missing_judge_prerequisite
from evals.registry import ALL_DATASETS, Registry

KNOWN_TIERS = ("auto", "fast", "full")


def _reject_unknown_tier(tier: str) -> None:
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


def _qualified_name(dataset: str, case: Case) -> str:
    return f"{dataset}/{case.name}"


def _case_matches_wanted_name(wanted: str, dataset: str, case: Case) -> bool:
    return wanted in (case.name, _qualified_name(dataset, case))


def _reject_unknown_cases(
    wanted: tuple[str, ...], dataset: str, pool: list[tuple[str, Case]]
) -> None:
    unknown = sorted(
        name
        for name in wanted
        if not any(
            _case_matches_wanted_name(name, pool_dataset, case) for pool_dataset, case in pool
        )
    )
    if unknown:
        raise ValueError(f"unknown cases {unknown} in dataset {dataset!r} (see --list)")


def _reject_empty_selection(selected: list[Case], options: RunOptions) -> None:
    if not selected:
        target = options.target or "any"
        message = f"no cases to run in dataset {options.dataset!r} for target {target!r}"
        if options.tags:
            message += f" with tags {list(options.tags)}"
        raise ValueError(message)


def _cases_in(dataset: str, registry: Registry) -> list[tuple[str, Case]]:
    if dataset == ALL_DATASETS:
        return [
            (name, case) for name in sorted(registry.datasets) for case in registry.datasets[name]
        ]
    return [(dataset, case) for case in registry.datasets[dataset]]


def _cases_named(
    wanted: tuple[str, ...] | None, dataset: str, pool: list[tuple[str, Case]]
) -> list[tuple[str, Case]]:
    if wanted is None:
        return pool
    _reject_unknown_cases(wanted, dataset, pool)
    return [
        (pool_dataset, case)
        for pool_dataset, case in pool
        if any(_case_matches_wanted_name(name, pool_dataset, case) for name in wanted)
    ]


def _case_matches_any_tag(case: Case, tags: tuple[str, ...] | None) -> bool:
    return not tags or any(tag in case.tags for tag in tags)


def _cases_with_any_tag(
    pool: list[tuple[str, Case]], tags: tuple[str, ...] | None
) -> list[tuple[str, Case]]:
    return [(dataset, case) for dataset, case in pool if _case_matches_any_tag(case, tags)]


def select_cases(options: RunOptions, registry: Registry) -> list[Case]:
    _reject_unknown_tier(options.tier)
    _reject_unknown_dataset(options.dataset, registry)
    _reject_broken_datasets(options.dataset, registry)
    _reject_unknown_target(options.target, registry)
    pool = _cases_in(options.dataset, registry)
    named = _cases_named(options.cases, options.dataset, pool)
    tagged = _cases_with_any_tag(named, options.tags)
    selected = [case for _, case in tagged if options.target in (None, case.target)]
    _reject_empty_selection(selected, options)
    validate_cases(selected, registry)
    return selected


def any_case_uses_the_model(cases: list[Case], registry: Registry) -> bool:
    return any(registry.targets[case.target].uses_model for case in cases)


def _needs_judge(case: Case, registry: Registry) -> bool:
    return any(registry.graders[name].uses_judge for name in case.graders)


def _why_judge_cannot_run(options: RunOptions, judge_model: str) -> str:
    if options.offline:
        return "offline runs never call the judge"
    return missing_judge_prerequisite(judge_model)


def require_judge_for_full_tier(
    cases: list[Case], options: RunOptions, judge_model: str, registry: Registry
) -> None:
    judged = sorted(case.name for case in cases if _needs_judge(case, registry))
    why = _why_judge_cannot_run(options, judge_model)
    if options.tier == "full" and judged and why:
        raise JudgeUnavailable(
            f"tier full cannot run judge-graded cases {judged}: {why}. It needs a live run, "
            "OPENCODE_API_KEY or OPENAI_API_KEY, and --set judge.model=<model>"
        )


def skip_reason(case: Case, options: RunOptions, judge_model: str, registry: Registry) -> str:
    if case.live_only and options.offline:
        return "live only"
    if not _needs_judge(case, registry):
        return ""
    if options.tier == "fast":
        return "tier fast skips judge"
    return _why_judge_cannot_run(options, judge_model)
