"""`just new <kind> <name>` copies a template into a working, discoverable component."""

from __future__ import annotations

import importlib.util
import shutil
from pathlib import Path

import pytest
from conftest import fresh_registry

from evals.cases.loader import load_dataset
from evals.cases.validation import case_problems
from evals.registry import grader_from_module, target_from_module
from evals.scaffold import KINDS, scaffold

EVALS_DIR = Path(__file__).resolve().parent.parent.parent / "src" / "evals"
DATASETS_DIR = Path(__file__).resolve().parent.parent.parent / "datasets"


@pytest.fixture
def evals_copy(tmp_path) -> tuple[Path, Path]:
    for kind in KINDS.values():
        if kind.folder is None:
            folder = tmp_path / "datasets"
            folder.mkdir()
            shutil.copy(DATASETS_DIR / kind.template, folder / kind.template)
        else:
            folder = tmp_path / kind.folder
            folder.mkdir()
            shutil.copy(EVALS_DIR / kind.folder / kind.template, folder / kind.template)
    return tmp_path, tmp_path / "datasets"


def _module_from(path: Path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_new_grader_target_and_dataset_work_together(evals_copy):
    evals_dir, datasets_dir = evals_copy
    grader_path = scaffold("grader", "my_grader", evals_dir, datasets_dir)
    grader = grader_from_module(_module_from(grader_path))
    target_path = scaffold("target", "my_target", evals_dir, datasets_dir)
    target = target_from_module(_module_from(target_path))
    dataset_path = scaffold("dataset", "my_suite", evals_dir, datasets_dir)
    assert dataset_path == datasets_dir / "my_suite.yaml"
    name, cases = load_dataset(dataset_path)
    reg = fresh_registry()
    reg.register_grader(grader)
    reg.register_target(target)
    assert (grader.name, target.name, name) == ("my_grader", "my_target", "my_suite")
    assert all(case.name.startswith("my-suite-") for case in cases)
    assert case_problems(cases, reg) == []
    assert (
        '"""'
        not in dataset_path.with_name("x")
        .parent.joinpath("..", "graders", "my_grader.py")
        .resolve()
        .read_text()
    )


def test_existing_files_and_bad_names_are_refused(evals_copy):
    evals_dir, datasets_dir = evals_copy
    scaffold("grader", "taken", evals_dir, datasets_dir)
    with pytest.raises(ValueError, match="already exists"):
        scaffold("grader", "taken", evals_dir, datasets_dir)
    with pytest.raises(ValueError, match="snake_case"):
        scaffold("dataset", "Bad-Name", evals_dir, datasets_dir)
    with pytest.raises(ValueError, match="'all' is reserved"):
        scaffold("dataset", "all", evals_dir, datasets_dir)
