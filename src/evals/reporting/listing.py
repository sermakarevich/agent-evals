from __future__ import annotations

import json

from pydantic import BaseModel

from evals.params import AgentOverrides, RunParams
from evals.registry import ALL_DATASETS, Registry


def _fields_text(model: type[BaseModel]) -> str:
    required = [name for name, info in model.model_fields.items() if info.is_required()]
    optional = [f"{name}?" for name in model.model_fields if name not in required]
    return ", ".join([*required, *optional]) or "(none)"


def print_components(registry: Registry) -> None:
    print(f"datasets: {', '.join([ALL_DATASETS, *sorted(registry.datasets)])}")
    print("targets (input fields; ? = optional):")
    for name, target in sorted(registry.targets.items()):
        agent = "  + agent: " + _fields_text(AgentOverrides) if target.uses_agent_settings else ""
        print(f"  {name}: {_fields_text(target.input)}{agent}")
    print("graders (settings; ? = optional):")
    for name, grader in sorted(registry.graders.items()):
        print(f"  {name}: {_fields_text(grader.settings)}")
    for dataset, cases in sorted(registry.datasets.items()):
        print(f"cases in {dataset}: {', '.join(case.name for case in cases)}")
    for problem in registry.broken_datasets.values():
        print(problem)
    print(f"default params: {json.dumps(RunParams().model_dump())}")
