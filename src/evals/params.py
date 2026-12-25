from __future__ import annotations

import json
import os
from dataclasses import replace
from pathlib import Path
from typing import Any

from pydantic import Field, PositiveInt

from evals.contracts import AgentSpec, RunContext, StrictModel
from evals.llm import LLMConfig
from evals.settings import EvalConfig, PassRule

PROMPT_VERSION_ENV = "PROMPT_VERSION"


def _default_judge_temperature() -> float:
    return EvalConfig().default_judge_temperature


def _default_repeats() -> int:
    return EvalConfig().default_repeats


def _default_pass_rule() -> PassRule:
    return EvalConfig().default_pass_rule


class AgentSettings(StrictModel):
    system_version: str = "v1"
    toolset: str = "full"
    max_steps: PositiveInt = 6
    temperature: float = Field(default=0.0, ge=0)


class AgentOverrides(StrictModel):
    system_version: str | None = None
    toolset: str | None = None
    max_steps: PositiveInt | None = None


class JudgeSettings(StrictModel):
    model: str = ""
    temperature: float = Field(default_factory=_default_judge_temperature, ge=0)


class RunParams(StrictModel):
    model: str = ""
    base_url: str = ""
    agent: AgentSettings = Field(default_factory=AgentSettings)
    judge: JudgeSettings = Field(default_factory=JudgeSettings)
    repeats: PositiveInt = Field(default_factory=_default_repeats)
    pass_rule: PassRule = Field(default_factory=_default_pass_rule)
    checks: dict[str, dict] = Field(default_factory=dict)


def deep_merge(base: dict, over: dict) -> dict:
    merged = dict(base)
    for key, value in over.items():
        both_are_dicts = isinstance(value, dict) and isinstance(merged.get(key), dict)
        merged[key] = deep_merge(merged[key], value) if both_are_dicts else value
    return merged


def _json_or_text(value: str) -> Any:
    try:
        return json.loads(value)
    except ValueError:
        return value


def parse_set_item(item: str) -> tuple[list[str], Any]:
    key, separator, value = item.partition("=")
    keys = [k for k in key.split(".") if k]
    if not separator or not keys:
        raise ValueError(f"--set expects key.path=value, got {item!r}")
    return keys, _json_or_text(value)


def _nested_dict_for_keys(keys: list[str], value: Any) -> dict:
    nested: Any = value
    for key in reversed(keys):
        nested = {key: nested}
    return nested


def _json_object_from_text(text: str, source: str) -> dict:
    loaded = json.loads(text)
    if isinstance(loaded, dict):
        return loaded
    raise ValueError(f"{source} must be a JSON object")


def _override_layers(
    params_json: str | None, params_file: str | None, sets: list[str]
) -> list[dict]:
    layers = []
    if params_file:
        layers.append(_json_object_from_text(Path(params_file).read_text(), "--params-file"))
    if params_json is not None:
        layers.append(_json_object_from_text(params_json, "--params"))
    layers.extend(_nested_dict_for_keys(*parse_set_item(item)) for item in sets)
    return layers


def _default_system_version(spec: AgentSpec) -> str:
    return os.environ.get(PROMPT_VERSION_ENV, "").strip() or spec.default_prompt_version


def validate_agent_choices(
    *, system_version: str | None, toolset: str | None, spec: AgentSpec
) -> list[str]:
    problems: list[str] = []
    if system_version is not None and system_version not in spec.prompt_versions:
        problems.append(
            f"unknown system_version {system_version!r} (known: {list(spec.prompt_versions)})"
        )
    if toolset is not None and toolset not in spec.toolsets:
        problems.append(f"unknown toolset {toolset!r} (known: {sorted(spec.toolsets)})")
    return problems


def default_run_params(*, spec: AgentSpec, eval_config: EvalConfig) -> RunParams:
    return RunParams(
        agent=AgentSettings(
            system_version=_default_system_version(spec),
            toolset=spec.default_toolset,
            max_steps=spec.default_max_steps,
            temperature=spec.default_temperature,
        ),
        judge=JudgeSettings(temperature=eval_config.default_judge_temperature),
        repeats=eval_config.default_repeats,
        pass_rule=eval_config.default_pass_rule,
    )


def resolve_params(
    params_json: str | None,
    params_file: str | None,
    sets: list[str],
    *,
    spec: AgentSpec,
    eval_config: EvalConfig,
) -> RunParams:
    merged = default_run_params(spec=spec, eval_config=eval_config).model_dump()
    for layer in _override_layers(params_json, params_file, sets):
        merged = deep_merge(merged, layer)
    params = RunParams.model_validate(merged)
    problems = validate_agent_choices(
        system_version=params.agent.system_version, toolset=params.agent.toolset, spec=spec
    )
    if problems:
        raise ValueError("; ".join(problems))
    return params


def llm_config_for(params: RunParams, spec: AgentSpec) -> LLMConfig:
    return LLMConfig(temperature=params.agent.temperature, client_version=spec.version)


def build_context(
    model: object,
    *,
    spec: AgentSpec,
    session_id: str,
    params: RunParams,
    eval_config: EvalConfig,
    judge_client: object | None,
) -> RunContext:
    return RunContext(
        spec=spec,
        model=model,
        model_name=params.model,
        system_version=params.agent.system_version,
        toolset=params.agent.toolset,
        max_steps=params.agent.max_steps,
        session_id=session_id,
        judge_model=params.judge.model,
        judge_temperature=params.judge.temperature,
        eval_config=eval_config,
        judge_client=judge_client,
    )


def context_with_case_overrides(ctx: RunContext, case_agent: dict) -> RunContext:
    overrides = AgentOverrides.model_validate(case_agent)
    return replace(ctx, **overrides.model_dump(exclude_none=True))
