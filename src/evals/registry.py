from __future__ import annotations

from types import ModuleType

from evals.contracts import (
    AgentSpec,
    Case,
    CheckPlugin,
    CheckSettings,
    GraderPlugin,
    GraderSettings,
    TargetInput,
    TargetPlugin,
)

ALL_DATASETS = "all"
_GRADER_ATTRIBUTES = ("NAME", "Settings", "grade", "USES_JUDGE")
_CHECK_ATTRIBUTES = ("NAME", "Settings", "check")
_TARGET_ATTRIBUTES = ("NAME", "Input", "USES_AGENT_SETTINGS", "TOOLS", "USES_MODEL", "invoke")


def _reject_duplicate(kind: str, name: str, registered: dict) -> None:
    if name in registered:
        raise ValueError(f"duplicate {kind} name {name!r}")


def _reject_reserved_dataset_name(name: str) -> None:
    if name == ALL_DATASETS:
        raise ValueError(f"dataset name {name!r} is reserved: it means every dataset")


def _reject_module_missing(module: ModuleType, attributes: tuple[str, ...]) -> None:
    missing = [name for name in attributes if not hasattr(module, name)]
    if missing:
        raise ValueError(f"{module.__name__} must define {missing}")


def _reject_wrong_model(owner: str, model: object, base: type) -> None:
    if not (isinstance(model, type) and issubclass(model, base)):
        raise ValueError(f"{owner} must subclass {base.__name__}")  # noqa: TRY004


def grader_from_module(module: ModuleType) -> GraderPlugin:
    _reject_module_missing(module, _GRADER_ATTRIBUTES)
    _reject_wrong_model(f"{module.__name__}.Settings", module.Settings, GraderSettings)
    return GraderPlugin(
        name=module.NAME,
        settings=module.Settings,
        grade=module.grade,
        uses_judge=module.USES_JUDGE,
    )


def check_from_module(module: ModuleType) -> CheckPlugin:
    _reject_module_missing(module, _CHECK_ATTRIBUTES)
    _reject_wrong_model(f"{module.__name__}.Settings", module.Settings, CheckSettings)
    return CheckPlugin(name=module.NAME, settings=module.Settings, check=module.check)


def target_from_module(module: ModuleType) -> TargetPlugin:
    _reject_module_missing(module, _TARGET_ATTRIBUTES)
    _reject_wrong_model(f"{module.__name__}.Input", module.Input, TargetInput)
    tools = None if module.TOOLS is None else tuple(module.TOOLS)
    return TargetPlugin(
        name=module.NAME,
        input=module.Input,
        uses_agent_settings=module.USES_AGENT_SETTINGS,
        invoke=module.invoke,
        tools=tools,
        uses_model=module.USES_MODEL,
    )


class Registry:
    def __init__(self, spec: AgentSpec | None = None) -> None:
        self.spec = spec
        self.targets: dict[str, TargetPlugin] = {}
        self.datasets: dict[str, list[Case]] = {}
        self.graders: dict[str, GraderPlugin] = {}
        self.checks: dict[str, CheckPlugin] = {}
        self.broken_datasets: dict[str, str] = {}

    def register_target(self, target: TargetPlugin) -> None:
        _reject_duplicate("target", target.name, self.targets)
        self.targets[target.name] = target

    def register_grader(self, grader: GraderPlugin) -> None:
        _reject_duplicate("grader", grader.name, self.graders)
        self.graders[grader.name] = grader

    def register_check(self, check: CheckPlugin) -> None:
        _reject_duplicate("check", check.name, self.checks)
        self.checks[check.name] = check

    def register_dataset(self, name: str, cases: list[Case]) -> None:
        _reject_reserved_dataset_name(name)
        _reject_duplicate("dataset", name, self.datasets)
        self.datasets[name] = list(cases)

    def tools_for(self, target_name: str) -> tuple[str, ...]:
        target = self.targets[target_name]
        if target.tools is not None:
            return target.tools
        return self.spec.all_tools if self.spec is not None else ()

    def all_cases(self) -> list[Case]:
        return [case for name in sorted(self.datasets) for case in self.datasets[name]]

    def dataset_of(self, case: Case) -> str:
        for name in sorted(self.datasets):
            if any(registered is case for registered in self.datasets[name]):
                return name
        return ""
