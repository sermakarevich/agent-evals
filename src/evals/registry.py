from __future__ import annotations

import importlib
import pkgutil
from functools import lru_cache
from pathlib import Path
from types import ModuleType

from evals.case_validation import validate_cases
from evals.contracts import Case, GraderPlugin, GraderSettings, TargetInput, TargetPlugin
from evals.dataset_loader import load_dataset

ALL_DATASETS = "all"
_DATASET_SUFFIXES = (".yaml", ".yml")
_GRADER_ATTRIBUTES = ("NAME", "Settings", "grade")
_TARGET_ATTRIBUTES = ("NAME", "Input", "USES_AGENT_SETTINGS", "invoke")


def _reject_duplicate(kind: str, name: str, registered: dict) -> None:
    if name in registered:
        raise ValueError(f"duplicate {kind} name {name!r}")


def _reject_module_missing(module: ModuleType, attributes: tuple[str, ...]) -> None:
    missing = [name for name in attributes if not hasattr(module, name)]
    if missing:
        raise ValueError(f"{module.__name__} must define {missing}")


def _reject_wrong_model(owner: str, model: object, base: type) -> None:
    if not (isinstance(model, type) and issubclass(model, base)):
        raise ValueError(f"{owner} must subclass {base.__name__}")  # noqa: TRY004 — shown to the user as a setup error


def grader_from_module(module: ModuleType) -> GraderPlugin:
    _reject_module_missing(module, _GRADER_ATTRIBUTES)
    _reject_wrong_model(f"{module.__name__}.Settings", module.Settings, GraderSettings)
    uses_judge = getattr(module, "USES_JUDGE", False)
    return GraderPlugin(module.NAME, module.Settings, module.grade, uses_judge)


def target_from_module(module: ModuleType) -> TargetPlugin:
    _reject_module_missing(module, _TARGET_ATTRIBUTES)
    _reject_wrong_model(f"{module.__name__}.Input", module.Input, TargetInput)
    return TargetPlugin(module.NAME, module.Input, module.USES_AGENT_SETTINGS, module.invoke)


def _reject_dataset_name_not_matching_file(name: str, path: Path) -> None:
    if name != path.stem:
        raise ValueError(f"{path}: dataset name {name!r} must match the file name {path.stem!r}")


def _reject_reserved_dataset_name(name: str) -> None:
    if name == ALL_DATASETS:
        raise ValueError(f"dataset name {name!r} is reserved: it means every dataset")


def _public_modules_of(package_name: str) -> list[ModuleType]:
    package = importlib.import_module(package_name)
    return [
        importlib.import_module(f"{package_name}.{info.name}")
        for info in pkgutil.iter_modules(package.__path__)
        if not info.name.startswith("_")
    ]


def _datasets_directory() -> Path:
    return Path(__file__).resolve().parent / "datasets"


def _dataset_files_in(directory: Path) -> list[Path]:
    return [
        path
        for path in sorted(directory.iterdir())
        if path.suffix in _DATASET_SUFFIXES and not path.name.startswith("_")
    ]


class Registry:
    def __init__(self) -> None:
        self.targets: dict[str, TargetPlugin] = {}
        self.datasets: dict[str, list[Case]] = {}
        self.graders: dict[str, GraderPlugin] = {}
        self.broken_datasets: dict[str, str] = {}  # file name -> why it could not be loaded

    def register_target(self, target: TargetPlugin) -> None:
        _reject_duplicate("target", target.name, self.targets)
        self.targets[target.name] = target

    def register_grader(self, grader: GraderPlugin) -> None:
        _reject_duplicate("grader", grader.name, self.graders)
        self.graders[grader.name] = grader

    def register_dataset(self, name: str, cases: list[Case]) -> None:
        _reject_reserved_dataset_name(name)
        _reject_duplicate("dataset", name, self.datasets)
        self.datasets[name] = list(cases)

    def all_cases(self) -> list[Case]:
        return [case for name in sorted(self.datasets) for case in self.datasets[name]]

    def _load_dataset_file(self, path: Path) -> None:
        name, cases = load_dataset(path)
        _reject_dataset_name_not_matching_file(name, path)
        validate_cases(cases, self)
        self.register_dataset(name, cases)

    def _load_dataset_file_or_record_why_not(self, path: Path) -> None:
        try:
            self._load_dataset_file(path)
        except ValueError as exc:
            self.broken_datasets[path.stem] = f"dataset {path.name} is broken: {exc}"

    def discover(self) -> None:
        for module in _public_modules_of("evals.targets"):
            self.register_target(target_from_module(module))
        for module in _public_modules_of("evals.graders"):
            self.register_grader(grader_from_module(module))
        for path in _dataset_files_in(_datasets_directory()):
            self._load_dataset_file_or_record_why_not(path)


@lru_cache(maxsize=1)
def get_registry() -> Registry:
    registry = Registry()
    registry.discover()
    return registry
