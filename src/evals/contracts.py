from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

from pydantic import BaseModel, ConfigDict, Field, field_validator

from agent.settings import AgentConfig
from agent.shop_data import ShopData
from evals.settings import EvalConfig

NO_MODEL = "none"


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, validate_default=True)


class GraderSettings(StrictModel):
    def tool_names(self) -> set[str]:
        return set()


class CheckSettings(StrictModel):
    pass


class TargetInput(StrictModel):
    pass


class Case(StrictModel):
    name: str = Field(min_length=1, pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
    target: str = Field(min_length=1)
    input: dict = Field(default_factory=dict)
    agent: dict = Field(default_factory=dict)
    graders: dict[str, dict] = Field(min_length=1)
    live_only: bool = False
    tags: tuple[str, ...] = ()
    metadata: dict = Field(default_factory=dict)

    @field_validator("graders", mode="before")
    @classmethod
    def _empty_grader_settings_as_dicts(cls, graders: object) -> object:
        if not isinstance(graders, dict):
            return graders
        return {name: {} if settings is None else settings for name, settings in graders.items()}


@dataclass(frozen=True)
class RunOptions:
    dataset: str
    tier: str
    offline: bool
    cases: tuple[str, ...] | None = None
    target: str | None = None
    tags: tuple[str, ...] | None = None


@dataclass(frozen=True)
class RunContext:
    model: object
    model_name: str
    system_version: str
    toolset: str
    max_steps: int
    session_id: str
    judge_model: str
    judge_temperature: float
    agent_config: AgentConfig
    eval_config: EvalConfig
    shop: ShopData
    judge_client: object | None = None


@dataclass
class TargetResult:
    answer: str
    tool_calls: list[ToolCall]
    model_calls: int
    trajectory: dict
    outcome: str | None = None
    side_effects: dict = field(default_factory=dict)
    metadata: dict = field(default_factory=dict)
    elapsed_ms: int = 0


class ToolCall(StrictModel):
    name: str
    args: dict = Field(default_factory=dict)
    model_call: int = 0


@dataclass(frozen=True)
class Grade:
    grader: str
    passed: bool
    score: float
    reason: str
    details: dict = field(default_factory=dict)
    errored: bool = False


@dataclass
class RunResult:
    case: str
    target: str
    answer: str
    passed: bool
    dataset: str = ""
    repeat: int = 0
    grades: dict[str, bool] = field(default_factory=dict)
    scores: dict[str, float] = field(default_factory=dict)
    failures: dict[str, str] = field(default_factory=dict)
    tool_names: list[str] = field(default_factory=list)
    model_calls: int = 0
    seconds: float = 0.0
    skipped: bool = False
    skip_reason: str = ""
    error: str = ""
    errored_graders: tuple[str, ...] = ()


GradeFn = Callable[[GraderSettings, Case, TargetResult, RunContext], Grade]
CheckFn = Callable[[list[RunResult], CheckSettings], Grade]
InvokeFn = Callable[[TargetInput, RunContext], TargetResult]


@dataclass(frozen=True)
class GraderPlugin:
    name: str
    settings: type[GraderSettings]
    grade: GradeFn
    uses_judge: bool


@dataclass(frozen=True)
class CheckPlugin:
    name: str
    settings: type[CheckSettings]
    check: CheckFn


@dataclass(frozen=True)
class TargetPlugin:
    name: str
    input: type[TargetInput]
    uses_agent_settings: bool
    invoke: InvokeFn
    tools: tuple[str, ...]
    uses_model: bool
