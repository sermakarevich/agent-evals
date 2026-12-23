from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

from pydantic import Field, PositiveInt

from agent.prompts.loader import default_version
from agent.settings import AgentConfig
from agent.shop_data import load_shop_data
from evals.agent_names import SystemVersion, Toolset
from evals.contracts import RunContext, StrictModel
from evals.settings import EvalConfig, PassRule


def _default_system_version() -> str:
    return default_version(AgentConfig().default_prompt_version)


def _default_toolset() -> str:
    return AgentConfig().default_toolset


def _default_max_steps() -> int:
    return AgentConfig().max_steps


def _default_temperature() -> float:
    return AgentConfig().temperature


def _default_judge_temperature() -> float:
    return EvalConfig().default_judge_temperature


def _default_repeats() -> int:
    return EvalConfig().default_repeats


def _default_pass_rule() -> PassRule:
    return EvalConfig().default_pass_rule


class AgentSettings(StrictModel):
    system_version: SystemVersion = Field(default_factory=_default_system_version)
    toolset: Toolset = Field(default_factory=_default_toolset)
    max_steps: PositiveInt = Field(default_factory=_default_max_steps)
    temperature: float = Field(default_factory=_default_temperature, ge=0)


class AgentOverrides(StrictModel):
    system_version: SystemVersion | None = None
    toolset: Toolset | None = None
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


def default_run_params(*, eval_config: EvalConfig, agent_config: AgentConfig) -> RunParams:
    return RunParams(
        agent=AgentSettings(
            system_version=default_version(agent_config.default_prompt_version),
            toolset=agent_config.default_toolset,
            max_steps=agent_config.max_steps,
            temperature=agent_config.temperature,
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
    eval_config: EvalConfig,
    agent_config: AgentConfig,
) -> RunParams:
    merged = default_run_params(eval_config=eval_config, agent_config=agent_config).model_dump()
    for layer in _override_layers(params_json, params_file, sets):
        merged = deep_merge(merged, layer)
    return RunParams.model_validate(merged)


def agent_config_for(params: RunParams, agent_config: AgentConfig) -> AgentConfig:
    return replace(agent_config, temperature=params.agent.temperature)


def build_context(
    model: object,
    *,
    session_id: str,
    params: RunParams,
    eval_config: EvalConfig,
    agent_config: AgentConfig,
    judge_client: object | None,
) -> RunContext:
    resolved_agent_config = agent_config_for(params, agent_config)
    return RunContext(
        model=model,
        model_name=params.model,
        system_version=params.agent.system_version,
        toolset=params.agent.toolset,
        max_steps=params.agent.max_steps,
        session_id=session_id,
        judge_model=params.judge.model,
        judge_temperature=params.judge.temperature,
        agent_config=resolved_agent_config,
        eval_config=eval_config,
        shop=load_shop_data(resolved_agent_config.data_dir),
        judge_client=judge_client,
    )


def context_with_case_overrides(ctx: RunContext, case_agent: dict) -> RunContext:
    overrides = AgentOverrides.model_validate(case_agent)
    return replace(ctx, **overrides.model_dump(exclude_none=True))
