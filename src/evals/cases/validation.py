from __future__ import annotations

from collections import Counter
from collections.abc import Callable

from pydantic import BaseModel, ValidationError

from agent.validation_errors import validation_error_lines
from evals.contracts import Case, GraderPlugin
from evals.params import AgentOverrides
from evals.registry import Registry

CaseCheck = Callable[[Case, Registry], list[str]]


def _problems_fitting(model: type[BaseModel], data: dict, where: str) -> list[str]:
    try:
        model.model_validate(data)
    except ValidationError as exc:
        return [f"{where}.{line}" for line in validation_error_lines(exc)]
    return []


def _known_graders_of(case: Case, registry: Registry) -> dict[str, GraderPlugin]:
    return {name: registry.graders[name] for name in case.graders if name in registry.graders}


def _check_target_exists(case: Case, registry: Registry) -> list[str]:
    if case.target in registry.targets:
        return []
    return [f"unknown target {case.target!r} (known: {sorted(registry.targets)})"]


def _check_input_fits_target(case: Case, registry: Registry) -> list[str]:
    if case.target not in registry.targets:
        return []
    return _problems_fitting(registry.targets[case.target].input, case.input, "input")


def _check_agent_overrides_are_valid(case: Case, registry: Registry) -> list[str]:
    return _problems_fitting(AgentOverrides, case.agent, "agent")


def _agent_overrides_are_ignored_by_target(case: Case, registry: Registry) -> bool:
    target = registry.targets.get(case.target)
    return bool(case.agent) and target is not None and not target.uses_agent_settings


def _check_target_reads_agent_overrides(case: Case, registry: Registry) -> list[str]:
    if not _agent_overrides_are_ignored_by_target(case, registry):
        return []
    return [f"target {case.target!r} does not run the agent, so `agent:` would be ignored"]


def _check_graders_exist(case: Case, registry: Registry) -> list[str]:
    unknown = [name for name in case.graders if name not in registry.graders]
    if not unknown:
        return []
    return [f"unknown graders {unknown} (known: {sorted(registry.graders)})"]


def _check_grader_settings_fit(case: Case, registry: Registry) -> list[str]:
    return [
        problem
        for name, grader in _known_graders_of(case, registry).items()
        for problem in _problems_fitting(grader.settings, case.graders[name], f"graders.{name}")
    ]


def _tools_named_in(settings: dict, grader: GraderPlugin) -> set[str]:
    try:
        return grader.settings.model_validate(settings).tool_names()
    except ValidationError:
        return set()


def _check_target_has_the_tools_graders_name(case: Case, registry: Registry) -> list[str]:
    if case.target not in registry.targets:
        return []
    tools = registry.targets[case.target].tools
    unknown = {
        name: sorted(_tools_named_in(case.graders[name], grader) - set(tools))
        for name, grader in _known_graders_of(case, registry).items()
    }
    return [
        f"graders.{name}: unknown tools {names} (target {case.target!r} has {list(tools)})"
        for name, names in unknown.items()
        if names
    ]


CASE_CHECKS: tuple[CaseCheck, ...] = (
    _check_target_exists,
    _check_input_fits_target,
    _check_agent_overrides_are_valid,
    _check_target_reads_agent_overrides,
    _check_graders_exist,
    _check_grader_settings_fit,
    _check_target_has_the_tools_graders_name,
)


def _problems_for_case(case: Case, registry: Registry) -> list[str]:
    return [
        f"case {case.name!r}: {problem}"
        for check in CASE_CHECKS
        for problem in check(case, registry)
    ]


def _duplicate_case_name_problems(cases: list[Case], registry: Registry) -> list[str]:
    counts = Counter((registry.dataset_of(case), case.name) for case in cases)
    return [
        f"case name {name!r} is used {n} times"
        for (_, name), n in counts.items()
        if n > 1
    ]


def case_problems(cases: list[Case], registry: Registry) -> list[str]:
    per_case = [problem for case in cases for problem in _problems_for_case(case, registry)]
    return _duplicate_case_name_problems(cases, registry) + per_case


def validate_cases(cases: list[Case], registry: Registry) -> None:
    problems = case_problems(cases, registry)
    if problems:
        raise ValueError("invalid eval cases:\n- " + "\n- ".join(problems))
