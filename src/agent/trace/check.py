from __future__ import annotations

from collections.abc import Callable

from pydantic import ValidationError

from agent.trace.schema import ObservationResult, Step, Trajectory
from agent.validation_errors import validation_error_lines

_AGENT_ONLY_FIELDS = (
    "model_name",
    "reasoning_effort",
    "reasoning_content",
    "tool_calls",
    "metrics",
)
_MODEL_ONLY_FIELDS = ("reasoning_content", "metrics")


def _tool_call_ids_of(step: Step) -> list[str]:
    return [call.tool_call_id for call in step.tool_calls or []]


def _observations_of(step: Step) -> list[ObservationResult]:
    return step.observation.results if step.observation else []


def _fields_set_on(step: Step, names: tuple[str, ...]) -> list[str]:
    return [name for name in names if getattr(step, name) is not None]


def _step_ids_are_sequential(trajectory: Trajectory) -> list[str]:
    step_ids = [step.step_id for step in trajectory.steps]
    if step_ids == list(range(1, len(step_ids) + 1)):
        return []
    return ["step_ids must start at 1 and stay sequential"]


def _only_agent_steps_have_agent_fields(trajectory: Trajectory) -> list[str]:
    return [
        f"step {step.step_id}: a {step.source} step cannot have {name!r}"
        for step in trajectory.steps
        if step.source != "agent"
        for name in _fields_set_on(step, _AGENT_ONLY_FIELDS)
    ]


def _steps_without_a_model_have_no_model_fields(trajectory: Trajectory) -> list[str]:
    return [
        f"step {step.step_id}: a step no model made cannot have {name!r}"
        for step in trajectory.steps
        if step.source == "agent" and step.llm_call_count == 0
        for name in _fields_set_on(step, _MODEL_ONLY_FIELDS)
    ]


def _observations_answer_a_tool_call(trajectory: Trajectory) -> list[str]:
    return [
        f"step {step.step_id}: orphan observation {observation.source_call_id!r}"
        for step in trajectory.steps
        for observation in _observations_of(step)
        if observation.source_call_id not in (None, *_tool_call_ids_of(step))
    ]


def _tool_calls_are_answered_before_the_last_step(trajectory: Trajectory) -> list[str]:
    return [
        f"step {step.step_id}: tool call {call_id!r} has no observation"
        for step in trajectory.steps[:-1]
        for call_id in _tool_call_ids_of(step)
        if call_id not in [observation.source_call_id for observation in _observations_of(step)]
    ]


TRAJECTORY_CHECKS: tuple[Callable[[Trajectory], list[str]], ...] = (
    _step_ids_are_sequential,
    _only_agent_steps_have_agent_fields,
    _steps_without_a_model_have_no_model_fields,
    _observations_answer_a_tool_call,
    _tool_calls_are_answered_before_the_last_step,
)


def validate_atif(document: object) -> list[str]:
    try:
        trajectory = Trajectory.model_validate(document)
    except ValidationError as exc:
        return validation_error_lines(exc)
    return [problem for check in TRAJECTORY_CHECKS for problem in check(trajectory)]
