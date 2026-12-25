from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, field_validator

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


class FixtureInput(TargetInput):
    fixtures: dict = Field(default_factory=dict)


class Case(StrictModel):
    name: str = Field(min_length=1, pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
    target: str = Field(min_length=1)
    input: dict = Field(default_factory=dict)
    agent: dict = Field(default_factory=dict)
    graders: dict[str, dict] = Field(min_length=1)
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
    cases: tuple[str, ...] | None = None
    target: str | None = None
    tags: tuple[str, ...] | None = None


class ToolCall(StrictModel):
    name: str
    args: dict = Field(default_factory=dict)
    model_call: int = 0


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


RunTurnsFn = Callable[[list[str], dict, "RunContext"], TargetResult]
RunNodeFn = Callable[[str, list[dict], dict, "RunContext"], TargetResult]
RunToolFn = Callable[[str, dict, dict, "RunContext"], TargetResult]


@dataclass(frozen=True)
class AgentSpec:
    name: str
    version: str
    root_dir: Path
    toolsets: dict[str, tuple[str, ...]]
    prompt_versions: tuple[str, ...]
    outcomes: tuple[str, ...]
    run_turns: RunTurnsFn
    run_node: RunNodeFn
    run_tool: RunToolFn
    default_prompt_version: str = "v1"
    default_toolset: str = "full"
    default_max_steps: int = 6
    default_temperature: float = 0.0
    default_dataset: str = "end_to_end"
    fixture_model: type[StrictModel] | None = None

    @property
    def all_tools(self) -> tuple[str, ...]:
        seen: dict[str, None] = {}
        for names in self.toolsets.values():
            for name in names:
                seen.setdefault(name, None)
        return tuple(seen)

    @property
    def datasets_dir(self) -> Path:
        return self.root_dir / "datasets"


@dataclass(frozen=True)
class RunContext:
    spec: AgentSpec
    model: object
    model_name: str
    system_version: str
    toolset: str
    max_steps: int
    session_id: str
    judge_model: str
    judge_temperature: float
    eval_config: EvalConfig
    judge_client: object | None = None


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
    tools: tuple[str, ...] | None
    uses_model: bool
