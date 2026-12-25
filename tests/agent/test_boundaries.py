"""Boundary tests: generic evals stay domain-free, and agent code stays eval-free."""

from __future__ import annotations

import ast
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
SRC_EVALS_DIR = REPO_ROOT / "src" / "evals"
SRC_AGENT_DIR = REPO_ROOT / "src" / "agent"
EXAMPLES_DIR = REPO_ROOT / "examples"


def _imported_top_level_modules(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                modules.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            if node.level and node.level > 0:
                continue
            if node.module:
                modules.add(node.module.split(".")[0])
    return modules


def _product_agent_files() -> list[Path]:
    reference = sorted(SRC_AGENT_DIR.rglob("*.py"))
    examples = sorted(EXAMPLES_DIR.glob("*/agent/**/*.py"))
    assert reference, f"no reference agent Python files found under {SRC_AGENT_DIR}"
    assert examples, f"no example agent Python files found under {EXAMPLES_DIR}"
    return [*reference, *examples]


def _evals_python_files() -> list[Path]:
    files = sorted(SRC_EVALS_DIR.rglob("*.py"))
    assert files, f"no Python files found under {SRC_EVALS_DIR}"
    return files


def _violations(files: list[Path], forbidden: str) -> list[str]:
    return [
        f"{path.relative_to(REPO_ROOT)} imports {forbidden!r}"
        for path in files
        if forbidden in _imported_top_level_modules(path)
    ]


def test_generic_evals_do_not_import_examples_or_product_agents():
    """src/evals/ must stay completely agent-agnostic."""
    violations = _violations(_evals_python_files(), "examples") + _violations(
        _evals_python_files(), "agent"
    )
    assert violations == [], "src/evals/ must not import examples/agent:\n" + "\n".join(violations)


def test_product_agents_do_not_import_evals():
    """Product agent code in src/agent/ and examples/*/agent/ must never import evals."""
    violations = _violations(_product_agent_files(), "evals")
    assert violations == [], "agent code must not import evals:\n" + "\n".join(violations)


def test_product_agents_do_not_import_pytest():
    """Product agent code in src/agent/ and examples/*/agent/ must never import pytest."""
    violations = _violations(_product_agent_files(), "pytest")
    assert violations == [], "agent code must not import pytest:\n" + "\n".join(violations)


def _init_contains_only_module_docstring(path: Path) -> bool:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    if len(tree.body) != 1:
        return False
    statement = tree.body[0]
    return (
        isinstance(statement, ast.Expr)
        and isinstance(statement.value, ast.Constant)
        and isinstance(statement.value.value, str)
    )


def test_init_files_contain_only_module_docstring():
    inits = (
        sorted(SRC_EVALS_DIR.rglob("__init__.py"))
        + sorted(SRC_AGENT_DIR.rglob("__init__.py"))
        + sorted(EXAMPLES_DIR.rglob("__init__.py"))
    )
    violations = [
        str(path.relative_to(REPO_ROOT))
        for path in inits
        if not _init_contains_only_module_docstring(path)
    ]
    assert violations == [], (
        "every __init__.py under src/evals, src/agent, and examples must contain only a docstring:\n"
        + "\n".join(violations)
    )
