from __future__ import annotations

import importlib
import pkgutil
from functools import lru_cache
from pathlib import Path
from types import ModuleType

from evals.cases.loader import load_dataset
from evals.cases.validation import validate_cases
from evals.registry import Registry, grader_from_module, target_from_module

DATASETS_DIR = Path(__file__).resolve().parent / "datasets"
_DATASET_SUFFIXES = (".yaml", ".yml")


def _is_discovered(file_name: str) -> bool:
    return not file_name.startswith("_")


def _modules_in(package_name: str) -> list[ModuleType]:
    package = importlib.import_module(package_name)
    return [
        importlib.import_module(f"{package_name}.{info.name}")
        for info in pkgutil.iter_modules(package.__path__)
        if _is_discovered(info.name)
    ]


def _dataset_files_in(directory: Path) -> list[Path]:
    return [
        path
        for path in sorted(directory.iterdir())
        if path.suffix in _DATASET_SUFFIXES and _is_discovered(path.name)
    ]


def _reject_dataset_name_not_matching_file(name: str, path: Path) -> None:
    if name != path.stem:
        raise ValueError(f"{path}: dataset name {name!r} must match the file name {path.stem!r}")


def _register_dataset_file(path: Path, registry: Registry) -> None:
    name, cases = load_dataset(path)
    _reject_dataset_name_not_matching_file(name, path)
    validate_cases(cases, registry)
    registry.register_dataset(name, cases)


def _register_dataset_file_or_record_why_not(path: Path, registry: Registry) -> None:
    try:
        _register_dataset_file(path, registry)
    except ValueError as exc:
        registry.broken_datasets[path.stem] = f"dataset {path.name} is broken: {exc}"


def discover(datasets_dir: Path) -> Registry:
    registry = Registry()
    for module in _modules_in("evals.targets"):
        registry.register_target(target_from_module(module))
    for module in _modules_in("evals.graders"):
        registry.register_grader(grader_from_module(module))
    for path in _dataset_files_in(datasets_dir):
        _register_dataset_file_or_record_why_not(path, registry)
    return registry


@lru_cache(maxsize=1)
def get_registry() -> Registry:
    return discover(DATASETS_DIR)
