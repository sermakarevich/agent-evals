from __future__ import annotations

from collections import Counter
from collections.abc import Callable

from pydantic import BaseModel, ValidationError

from evals.contracts import Case, GraderPlugin
from evals.params import AgentOverrides, validate_agent_choices
from evals.registry import Registry
from evals.validation_errors import validation_error_lines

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


def _check_input_fixtures(case: Case, registry: Registry) -> list[str]:
    fixtures = case.input.get("fixtures")
    if not fixtures or not isinstance(fixtures, dict) or registry.spec is None:
        return []
    fixture_model = registry.spec.fixture_model
    if fixture_model is None:
        return [f"input.fixtures: agent {registry.spec.name!r} does not accept fixtures"]
    return _problems_fitting(fixture_model, fixtures, "input.fixtures")


def _input_tool_names(case: Case) -> list[tuple[str, str]]:
    found: list[tuple[str, str]] = []
    if isinstance(case.input.get("tool"), str):
        found.append(("input.tool", case.input["tool"]))
    called = case.input.get("tools_already_called")
    if isinstance(called, list):
        for index, item in enumerate(called):
            if isinstance(item, dict) and isinstance(item.get("tool"), str):
                found.append((f"input.tools_already_called.{index}.tool", item["tool"]))
    return found


def _check_input_tools_exist(case: Case, registry: Registry) -> list[str]:
    if case.target not in registry.targets:
        return []
    tools = registry.tools_for(case.target)
    return [
        f"{where}: unknown tool {name!r} (known: {list(tools)})"
        for where, name in _input_tool_names(case)
        if name not in tools
    ]


def _check_agent_overrides_are_valid(case: Case, registry: Registry) -> list[str]:
    problems = _problems_fitting(AgentOverrides, case.agent, "agent")
    if problems or not case.agent or registry.spec is None:
        return problems
    overrides = AgentOverrides.model_validate(case.agent)
    return [
        f"agent: {problem}"
        for problem in validate_agent_choices(
            system_version=overrides.system_version,
            toolset=overrides.toolset,
            spec=registry.spec,
        )
    ]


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


def _check_outcome_label_is_known(case: Case, registry: Registry) -> list[str]:
    if "outcome_label" not in case.graders or registry.spec is None:
        return []
    settings = case.graders["outcome_label"]
    outcome = settings.get("outcome") if isinstance(settings, dict) else None
    if isinstance(outcome, str) and outcome not in registry.spec.outcomes:
        known = list(registry.spec.outcomes)
        return [f"graders.outcome_label.outcome: unknown outcome {outcome!r} (known: {known})"]
    return []


def _tools_named_in(settings: dict, grader: GraderPlugin) -> set[str]:
    try:
        return grader.settings.model_validate(settings).tool_names()
    except ValidationError:
        return set()


def _check_target_has_the_tools_graders_name(case: Case, registry: Registry) -> list[str]:
    if case.target not in registry.targets:
        return []
    tools = registry.tools_for(case.target)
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
    _check_input_fixtures,
    _check_input_tools_exist,
    _check_agent_overrides_are_valid,
    _check_target_reads_agent_overrides,
    _check_graders_exist,
    _check_grader_settings_fit,
    _check_outcome_label_is_known,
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
