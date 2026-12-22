from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

SCHEMA_VERSION = "ATIF-v1.8"

NonBlank = Annotated[str, Field(pattern=r"\S")]


class OfficialModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    extra: dict | None = None  # the only place the format allows custom data


class AgentInfo(OfficialModel):
    name: NonBlank
    version: NonBlank
    model_name: NonBlank
    tool_definitions: list[dict] | None = None


class ToolCall(OfficialModel):
    tool_call_id: str
    function_name: str
    arguments: dict


class ObservationResult(OfficialModel):
    source_call_id: str | None = None
    content: str | list[dict] | None = None
    subagent_trajectory_ref: list[dict] | None = None


class Observation(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    results: list[ObservationResult]


class TokenMetrics(OfficialModel):
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    cached_tokens: int | None = None
    cost_usd: float | None = None
    prompt_token_ids: list[int] | None = None
    completion_token_ids: list[int] | None = None
    logprobs: list[float] | None = None


class Step(OfficialModel):
    step_id: int
    source: Literal["system", "user", "agent"]
    message: str | list[dict]
    timestamp: str | None = None
    model_name: str | None = None
    reasoning_effort: str | float | None = None
    reasoning_content: str | None = None
    tool_calls: list[ToolCall] | None = None
    observation: Observation | None = None
    metrics: TokenMetrics | None = None
    is_copied_context: bool | None = None
    llm_call_count: int | None = Field(default=None, ge=0)  # 0: no model made this step


class FinalMetrics(OfficialModel):
    total_prompt_tokens: int | None = None
    total_completion_tokens: int | None = None
    total_cached_tokens: int | None = None
    total_cost_usd: float | None = None
    total_steps: int | None = Field(default=None, ge=0)


class Trajectory(OfficialModel):
    schema_version: Literal["ATIF-v1.8"]
    session_id: NonBlank
    agent: AgentInfo
    steps: list[Step] = Field(min_length=1)
    trajectory_id: str | None = None
    notes: str | None = None
    final_metrics: FinalMetrics | None = None
    continued_trajectory_ref: str | None = None
    subagent_trajectories: list[dict] | None = None
