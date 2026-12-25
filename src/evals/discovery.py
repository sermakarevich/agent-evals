from __future__ import annotations

import importlib
import importlib.util
import pkgutil
from functools import lru_cache
from pathlib import Path
from types import ModuleType

from evals.agent_spec import default_example_name, load_example_spec
from evals.cases.loader import load_dataset
from evals.cases.validation import validate_cases
from evals.contracts import AgentSpec
from evals.registry import Registry, check_from_module, grader_from_module, target_from_module
from evals.settings import EvalConfig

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


def _modules_in_dir(directory: Path, prefix: str) -> list[ModuleType]:
    if not directory.is_dir():
        return []
    modules: list[ModuleType] = []
    for path in sorted(directory.rglob("*.py")):
        if _path_has_a_private_segment(path, directory):
            continue
        rel = ".".join(path.relative_to(directory).with_suffix("").parts)
        mod_name = f"{prefix}.{rel}"
        mod_spec = importlib.util.spec_from_file_location(mod_name, path)
        if mod_spec is None or mod_spec.loader is None:
            continue
        module = importlib.util.module_from_spec(mod_spec)
        mod_spec.loader.exec_module(module)
        modules.append(module)
    return modules


def _dataset_files_in(directory: Path) -> list[Path]:
    if not directory.is_dir():
        return []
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


def discover(spec: AgentSpec, datasets_dir: Path | None = None) -> Registry:
    registry = Registry(spec=spec)
    for module in (
        *_modules_in("evals.targets"),
        *_modules_in_dir(spec.root_dir / "targets", f"_example_{spec.name}_targets"),
    ):
        registry.register_target(target_from_module(module))
    for module in (
        *_modules_in("evals.graders"),
        *_modules_in_dir(spec.root_dir / "graders", f"_example_{spec.name}_graders"),
    ):
        registry.register_grader(grader_from_module(module))
    for module in (
        *_modules_in("evals.checks"),
        *_modules_in_dir(spec.root_dir / "checks", f"_example_{spec.name}_checks"),
    ):
        registry.register_check(check_from_module(module))
    resolved_datasets_dir = datasets_dir if datasets_dir is not None else spec.datasets_dir
    for path in _dataset_files_in(resolved_datasets_dir):
        _register_dataset_file_or_record_why_not(path, resolved_datasets_dir, registry)
    return registry


@lru_cache(maxsize=16)
def get_registry(example_name: str | None = None) -> Registry:
    config = EvalConfig()
    name = example_name or config.default_example or default_example_name(config.examples_dir)
    return discover(load_example_spec(name, config.examples_dir))
