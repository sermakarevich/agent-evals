from __future__ import annotations

import json

from pydantic import BaseModel

from evals.params import AgentOverrides, default_run_params
from evals.registry import ALL_DATASETS, Registry
from evals.settings import EvalConfig


def _fields_text(model: type[BaseModel]) -> str:
    required = [name for name, info in model.model_fields.items() if info.is_required()]
    optional = [f"{name}?" for name in model.model_fields if name not in required]
    return ", ".join([*required, *optional]) or "(none)"


def print_components(registry: Registry) -> None:
    if registry.spec is not None:
        spec = registry.spec
        print(f"agent: {spec.name} ({spec.version})")
        print(f"tools: {', '.join(spec.all_tools)}")
        print(f"toolsets: {', '.join(sorted(spec.toolsets))}")
        print(f"prompts: {', '.join(spec.prompt_versions)}")
        print(f"outcomes: {', '.join(spec.outcomes)}")
    print(f"datasets: {', '.join([ALL_DATASETS, *sorted(registry.datasets)])}")
    print("targets (input fields; ? = optional):")
    for name, target in sorted(registry.targets.items()):
        agent = "  + agent: " + _fields_text(AgentOverrides) if target.uses_agent_settings else ""
        print(f"  {name}: {_fields_text(target.input)}{agent}")
    print("graders (settings; ? = optional):")
    for name, grader in sorted(registry.graders.items()):
        print(f"  {name}: {_fields_text(grader.settings)}")
    print("suite checks (settings; ? = optional):")
    for name, check in sorted(registry.checks.items()):
        print(f"  {name}: {_fields_text(check.settings)}")
    for dataset, cases in sorted(registry.datasets.items()):
        print(f"cases in {dataset}: {', '.join(case.name for case in cases)}")
    for problem in registry.broken_datasets.values():
        print(problem)
    if registry.spec is not None:
        params = default_run_params(spec=registry.spec, eval_config=EvalConfig())
        print(f"default params: {json.dumps(params.model_dump())}")
