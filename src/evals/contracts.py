from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

from pydantic import BaseModel, ConfigDict, Field, field_validator

from agent.settings import AgentConfig
from agent.shop_data import ShopData
from evals.settings import EvalConfig

NO_MODEL = "none"  # model name recorded when nothing in the run calls a model


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, validate_default=True)


class GraderSettings(StrictModel):
    def tool_names(self) -> set[str]:  # tools these settings mention; the target must have them
        return set()


class TargetInput(StrictModel):
    pass


class Case(StrictModel):
    name: str = Field(min_length=1, pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]*$")  # names a run folder
    target: str = Field(min_length=1)
    input: dict = Field(default_factory=dict)
    agent: dict = Field(default_factory=dict)
    graders: dict[str, dict] = Field(min_length=1)
    live_only: bool = False  # True: skipped offline, where the fake model has no script for it

    @field_validator("graders", mode="before")
    @classmethod
    def _empty_grader_settings_as_dicts(cls, graders: object) -> object:
        if not isinstance(graders, dict):
            return graders
        return {name: {} if settings is None else settings for name, settings in graders.items()}


@dataclass(frozen=True)
class RunOptions:
    dataset: str  # dataset name, or "all"
    tier: str  # auto, fast or full: whether judge cases run
    offline: bool  # True: the scripted fake model answers, and the judge is never called
    cases: tuple[str, ...] | None = None  # only these cases; None: every case
    target: str | None = None  # only cases of this target; None: every target


@dataclass(frozen=True)
class RunContext:
    model: object  # chat model, or None when no selected case calls one
    model_name: str
    system_version: str
    toolset: str
    max_steps: int
    session_id: str
    judge_model: str
    judge_temperature: float
    agent_config: AgentConfig
    eval_config: EvalConfig
    shop: ShopData  # orders and policies the tools read


@dataclass
class TargetResult:
    answer: str
    tool_calls: list[dict]  # name, args, model_call (1 = made by the first model call)
    model_calls: int
    trajectory: dict
    outcome: str | None = None  # None: this target does not label outcomes
    side_effects: dict = field(default_factory=dict)  # no key: this target does not report it
    metadata: dict = field(default_factory=dict)
    elapsed_ms: int = 0  # filled in by the harness for every target


@dataclass(frozen=True)
class Grade:
    grader: str
    passed: bool
    score: float
    reason: str
    details: dict = field(default_factory=dict)


@dataclass
class RunResult:
    case: str
    target: str
    answer: str
    passed: bool
    repeat: int = 0
    grades: dict[str, bool] = field(default_factory=dict)
    failures: dict[str, str] = field(default_factory=dict)
    tool_names: list[str] = field(default_factory=list)
    model_calls: int = 0
    seconds: float = 0.0
    skipped: bool = False
    skip_reason: str = ""
    error: str = ""


GradeFn = Callable[[GraderSettings, Case, TargetResult, RunContext], Grade]
InvokeFn = Callable[[TargetInput, RunContext], TargetResult]


@dataclass(frozen=True)
class GraderPlugin:
    name: str
    settings: type[GraderSettings]  # pydantic model of this grader's per-case settings
    grade: GradeFn
    uses_judge: bool = False  # True when grading calls an LLM, so offline and fast runs skip it


@dataclass(frozen=True)
class TargetPlugin:
    name: str
    input: type[TargetInput]  # pydantic model of case.input for this target
    uses_agent_settings: bool  # True when case.agent (system_version, toolset, max_steps) applies
    invoke: InvokeFn
    tools: tuple[str, ...]  # tools a run of this target can call; graders may name only these
    uses_model: bool = True  # False when it never calls the model, so its cases need no API key
