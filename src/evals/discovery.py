from __future__ import annotations

import importlib
import pkgutil
from functools import lru_cache
from pathlib import Path
from types import ModuleType

from evals.cases.loader import load_dataset
from evals.cases.validation import validate_cases
from evals.registry import Registry, check_from_module, grader_from_module, target_from_module
from evals.settings import EvalConfig

DATASETS_DIR = EvalConfig().datasets_dir
_DATASET_SUFFIXES = (".yaml", ".yml")


def _is_discovered_leaf(info: pkgutil.ModuleInfo, package_name: str) -> bool:
    segments = info.name[len(package_name) + 1 :].split(".")
    return not info.ispkg and not any(segment.startswith("_") for segment in segments)


def _modules_in(package_name: str) -> list[ModuleType]:
    package = importlib.import_module(package_name)
    return [
        importlib.import_module(info.name)
        for info in pkgutil.walk_packages(package.__path__, prefix=f"{package_name}.")
        if _is_discovered_leaf(info, package_name)
    ]


def _path_has_a_private_segment(path: Path, root: Path) -> bool:
    return any(part.startswith("_") for part in path.relative_to(root).parts)


def _dataset_files_in(directory: Path) -> list[Path]:
    return [
        path
        for path in sorted(directory.rglob("*"))
        if path.is_file()
        and path.suffix in _DATASET_SUFFIXES
        and not _path_has_a_private_segment(path, directory)
    ]


def _dataset_name_for(path: Path, datasets_dir: Path) -> str:
    return path.relative_to(datasets_dir).with_suffix("").as_posix()


def _reject_dataset_name_not_matching_file(name: str, expected_name: str, path: Path) -> None:
    if name != expected_name:
        raise ValueError(
            f"{path}: dataset name {name!r} must match the file name {expected_name!r}"
        )


def _register_dataset_file(path: Path, datasets_dir: Path, registry: Registry) -> None:
    name, cases = load_dataset(path)
    _reject_dataset_name_not_matching_file(name, _dataset_name_for(path, datasets_dir), path)
    validate_cases(cases, registry)
    registry.register_dataset(name, cases)


def _register_dataset_file_or_record_why_not(
    path: Path, datasets_dir: Path, registry: Registry
) -> None:
    try:
        _register_dataset_file(path, datasets_dir, registry)
    except ValueError as exc:
        registry.broken_datasets[_dataset_name_for(path, datasets_dir)] = (
            f"dataset {path.name} is broken: {exc}"
        )


def discover(datasets_dir: Path) -> Registry:
    registry = Registry()
    for module in _modules_in("evals.targets"):
        registry.register_target(target_from_module(module))
    for module in _modules_in("evals.graders"):
        registry.register_grader(grader_from_module(module))
    for module in _modules_in("evals.checks"):
        registry.register_check(check_from_module(module))
    for path in _dataset_files_in(datasets_dir):
        _register_dataset_file_or_record_why_not(path, datasets_dir, registry)
    return registry


@lru_cache(maxsize=1)
def get_registry() -> Registry:
    return discover(EvalConfig().datasets_dir)
