from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from agent.message_reading import text_of

SCHEMA_VERSION = "ATIF-v1.8"
_VALID_STEP_SOURCES = ("user", "agent", "system")
_REQUIRED_AGENT_FIELDS = ("name", "version", "model_name")

# The official ATIF models reject unknown fields; custom data belongs under `extra`.
_ROOT_FIELDS = {
    "schema_version",
    "session_id",
    "trajectory_id",
    "agent",
    "steps",
    "notes",
    "final_metrics",
    "continued_trajectory_ref",
    "subagent_trajectories",
    "extra",
}
_AGENT_FIELDS = {"name", "version", "model_name", "tool_definitions", "extra"}
_STEP_FIELDS = {
    "step_id",
    "timestamp",
    "source",
    "model_name",
    "reasoning_effort",
    "message",
    "reasoning_content",
    "tool_calls",
    "observation",
    "metrics",
    "is_copied_context",
    "llm_call_count",
    "extra",
}
_FINAL_METRICS_FIELDS = {
    "total_prompt_tokens",
    "total_completion_tokens",
    "total_cached_tokens",
    "total_cost_usd",
    "total_steps",
    "extra",
}


def _tool_call_id(call: dict, step_id: int, index: int) -> str:
    return call.get("id") or f"call-{step_id}-{index}"


def _tool_call_entries(msg: AIMessage, step_id: int) -> list[dict]:
    return [
        {
            "tool_call_id": _tool_call_id(call, step_id, index),
            "function_name": call.get("name", ""),
            "arguments": call.get("args", {}),
        }
        for index, call in enumerate(msg.tool_calls or [])
    ]


def _malformed_tool_calls_as_extra(msg: AIMessage) -> dict:
    malformed = [dict(call) for call in msg.invalid_tool_calls]
    return {"extra": {"malformed_tool_calls": malformed}} if malformed else {}


def _text_agent_step(msg: AIMessage, step_id: int) -> dict:
    return {
        "step_id": step_id,
        "source": "agent",
        "message": text_of(msg),
        **_malformed_tool_calls_as_extra(msg),
    }


def _pending_agent_step(msg: AIMessage, step_id: int, calls: list[dict]) -> dict:
    return {
        **_text_agent_step(msg, step_id),
        "tool_calls": calls,
        "observation": {"results": []},
    }


@dataclass
class _TraceBuilder:
    steps: list[dict] = field(default_factory=list)
    pending: dict | None = None
    llm_calls: int = 0
    tool_calls_count: int = 0

    def next_step_id(self) -> int:
        return len(self.steps) + 1

    def flush_pending_step(self) -> None:
        if self.pending is None:
            return
        self.steps.append(self.pending)
        self.pending = None

    def append_user_step(self, msg: HumanMessage) -> None:
        self.flush_pending_step()
        self.steps.append(
            {"step_id": self.next_step_id(), "source": "user", "message": text_of(msg)}
        )

    def append_text_agent_step(self, msg: AIMessage) -> None:
        self.steps.append(_text_agent_step(msg, self.next_step_id()))

    def start_pending_agent_step(self, msg: AIMessage) -> None:
        step_id = self.next_step_id()
        calls = _tool_call_entries(msg, step_id)
        self.tool_calls_count += len(calls)
        self.pending = _pending_agent_step(msg, step_id, calls)

    def append_tool_observation(self, msg: ToolMessage) -> None:
        if self.pending is None:
            return
        self.pending["observation"]["results"].append(
            {"source_call_id": msg.tool_call_id, "content": text_of(msg)}
        )


def _append_user_message(builder: _TraceBuilder, msg: HumanMessage) -> None:
    builder.append_user_step(msg)


def _append_agent_message(builder: _TraceBuilder, msg: AIMessage) -> None:
    builder.llm_calls += 1
    builder.flush_pending_step()
    if msg.tool_calls:
        builder.start_pending_agent_step(msg)
        return
    builder.append_text_agent_step(msg)


def _append_tool_message(builder: _TraceBuilder, msg: ToolMessage) -> None:
    builder.append_tool_observation(msg)


_MESSAGE_STEP_HANDLERS: tuple[tuple[type, Callable[[_TraceBuilder, object], None]], ...] = (
    (HumanMessage, _append_user_message),
    (AIMessage, _append_agent_message),
    (ToolMessage, _append_tool_message),
)


def _append_message_step(builder: _TraceBuilder, msg: object) -> None:
    for message_type, handler in _MESSAGE_STEP_HANDLERS:
        if isinstance(msg, message_type):
            handler(builder, msg)
            return


def _elapsed_time_if_measured(elapsed_ms: int | None) -> dict:
    return {} if elapsed_ms is None else {"elapsed_ms": elapsed_ms}


def _atif_document(
    builder: _TraceBuilder,
    *,
    agent_name: str,
    agent_version: str,
    model_name: str,
    session_id: str,
    elapsed_ms: int | None,
) -> dict:
    return {
        "schema_version": SCHEMA_VERSION,
        "session_id": session_id,
        "agent": {"name": agent_name, "version": agent_version, "model_name": model_name},
        "steps": builder.steps,
        "final_metrics": {
            "total_steps": len(builder.steps),
            "extra": {
                "llm_call_count": builder.llm_calls,
                "tool_call_count": builder.tool_calls_count,
                **_elapsed_time_if_measured(elapsed_ms),
            },
        },
    }


def to_atif(
    messages: list,
    *,
    agent_name: str,
    agent_version: str,
    model_name: str,
    session_id: str,
    elapsed_ms: int | None = None,
) -> dict:
    builder = _TraceBuilder()
    for msg in messages:
        _append_message_step(builder, msg)
    builder.flush_pending_step()
    return _atif_document(
        builder,
        agent_name=agent_name,
        agent_version=agent_version,
        model_name=model_name,
        session_id=session_id,
        elapsed_ms=elapsed_ms,
    )


def _validate_schema_version(traj: dict) -> list[str]:
    if traj.get("schema_version") == SCHEMA_VERSION:
        return []
    return [f"bad schema_version: {traj.get('schema_version')!r}"]


def _is_non_empty_string(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _validate_session_id(traj: dict) -> list[str]:
    if _is_non_empty_string(traj.get("session_id")):
        return []
    return ["session_id must be a non-empty string"]


def _agent_of(traj: dict) -> dict:
    agent = traj.get("agent")
    if isinstance(agent, dict):
        return agent
    return {}


def _validate_agent_fields(traj: dict) -> list[str]:
    agent = _agent_of(traj)
    return [
        f"agent.{key} must be a non-empty string"
        for key in _REQUIRED_AGENT_FIELDS
        if not _is_non_empty_string(agent.get(key))
    ]


def _validate_steps_is_a_non_empty_list(traj: dict) -> list[str]:
    if isinstance(traj.get("steps"), list) and traj["steps"]:
        return []
    return ["steps must be a non-empty list"]


def _steps_of(traj: dict) -> list[dict]:
    steps = traj.get("steps")
    if isinstance(steps, list):
        return [step for step in steps if isinstance(step, dict)]
    return []


def _unknown_field_errors(where: str, data: dict, known: set[str]) -> list[str]:
    return [f"{where}: unknown field {key!r}" for key in sorted(data.keys() - known)]


def _validate_only_official_fields_are_used(traj: dict) -> list[str]:
    errors = _unknown_field_errors("trajectory", traj, _ROOT_FIELDS)
    errors += _unknown_field_errors("agent", _agent_of(traj), _AGENT_FIELDS)
    errors += _unknown_field_errors(
        "final_metrics", traj.get("final_metrics") or {}, _FINAL_METRICS_FIELDS
    )
    for step in _steps_of(traj):
        errors += _unknown_field_errors(f"step {step.get('step_id')}", step, _STEP_FIELDS)
    return errors


def _step_ids_of(traj: dict) -> list:
    return [step.get("step_id") for step in _steps_of(traj)]


def _expected_step_ids(traj: dict) -> list[int]:
    return list(range(1, len(_steps_of(traj)) + 1))


def _validate_step_ids_are_sequential(traj: dict) -> list[str]:
    if _step_ids_of(traj) == _expected_step_ids(traj):
        return []
    return ["step_ids must start at 1 and stay sequential"]


def _step_source_errors(step: dict) -> list[str]:
    if step.get("source") in _VALID_STEP_SOURCES:
        return []
    return [f"bad source in step {step.get('step_id')}"]


def _tool_call_ids_of(step: dict) -> set:
    return {call.get("tool_call_id") for call in step.get("tool_calls", [])}


def _observation_results_of(step: dict) -> list:
    return step.get("observation", {}).get("results", [])


def _observed_call_ids_of(step: dict) -> set:
    return {observation.get("source_call_id") for observation in _observation_results_of(step)}


def _orphan_observation_errors(step: dict) -> list[str]:
    call_ids = _tool_call_ids_of(step)
    return [
        f"step {step.get('step_id')}: orphan observation {observation.get('source_call_id')!r}"
        for observation in _observation_results_of(step)
        if observation.get("source_call_id") not in call_ids
    ]


def _unanswered_tool_call_errors(step: dict) -> list[str]:
    observed = _observed_call_ids_of(step)
    return [
        f"step {step.get('step_id')}: tool call {call_id!r} has no observation"
        for call_id in sorted(_tool_call_ids_of(step) - observed, key=str)
    ]


def _step_errors(step: dict) -> list[str]:
    return _step_source_errors(step) + _orphan_observation_errors(step)


def _validate_step_sources_and_observations(traj: dict) -> list[str]:
    errors: list[str] = []
    for step in _steps_of(traj):
        errors.extend(_step_errors(step))
    return errors


def _validate_tool_calls_are_answered_before_last_step(traj: dict) -> list[str]:
    errors: list[str] = []
    for step in _steps_of(traj)[:-1]:
        errors.extend(_unanswered_tool_call_errors(step))
    return errors


ATIF_VALIDATORS: tuple[Callable[[dict], list[str]], ...] = (
    _validate_schema_version,
    _validate_session_id,
    _validate_agent_fields,
    _validate_steps_is_a_non_empty_list,
    _validate_only_official_fields_are_used,
    _validate_step_ids_are_sequential,
    _validate_step_sources_and_observations,
    _validate_tool_calls_are_answered_before_last_step,
)


def validate_atif(traj: dict) -> list[str]:
    errors: list[str] = []
    for validate in ATIF_VALIDATORS:
        errors.extend(validate(traj))
    return errors
