"""`just new <kind> <name>` copies a template into a working, discoverable component."""

from __future__ import annotations

import importlib.util
import shutil
from pathlib import Path

import pytest
from conftest import fresh_registry

from evals.case_validation import case_problems
from evals.dataset_loader import load_dataset
from evals.registry import grader_from_module, target_from_module
from evals.scaffold import KINDS, scaffold

EVALS_DIR = Path(__file__).resolve().parent.parent / "src" / "evals"


@pytest.fixture
def evals_copy(tmp_path) -> Path:
    for kind in KINDS.values():
        (tmp_path / kind.folder).mkdir()
        shutil.copy(EVALS_DIR / kind.folder / kind.template, tmp_path / kind.folder / kind.template)
    return tmp_path


def _module_from(path: Path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_new_grader_target_and_dataset_work_together(evals_copy):
    grader = grader_from_module(_module_from(scaffold("grader", "my_grader", evals_copy)))
    target = target_from_module(_module_from(scaffold("target", "my_target", evals_copy)))
    dataset_path = scaffold("dataset", "my_suite", evals_copy)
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
    scaffold("grader", "taken", evals_copy)
    with pytest.raises(ValueError, match="already exists"):
        scaffold("grader", "taken", evals_copy)
    with pytest.raises(ValueError, match="snake_case"):
        scaffold("dataset", "Bad-Name", evals_copy)
    with pytest.raises(ValueError, match="'all' is reserved"):
        scaffold("dataset", "all", evals_copy)
