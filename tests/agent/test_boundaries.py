"""Boundary tests: product code in src/agent/ must stay free of eval/test imports.

The agent is the product and evals are the harness around it. If product code
imports the harness (or pytest), that separation is broken, so these tests
parse every file under src/agent/ with ast and fail on any such import.
"""

from __future__ import annotations

import ast
from pathlib import Path

AGENT_DIR = Path(__file__).resolve().parent.parent.parent / "src" / "agent"
SRC_DIR = AGENT_DIR.parent


def _imported_top_level_modules(path: Path) -> set[str]:
    """Return the top-level module name of every import in one file."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                modules.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            if node.level and node.level > 0:
                # Relative imports stay inside src/agent/, never reach evals/pytest.
                continue
            if node.module:
                modules.add(node.module.split(".")[0])
    return modules


def _agent_python_files() -> list[Path]:
    files = sorted(AGENT_DIR.rglob("*.py"))
    assert files, f"no Python files found under {AGENT_DIR}"
    return files


def _violations(forbidden: str) -> list[str]:
    bad: list[str] = []
    for path in _agent_python_files():
        if forbidden in _imported_top_level_modules(path):
            bad.append(f"{path.relative_to(AGENT_DIR.parent.parent)} imports {forbidden!r}")
    return bad


def test_agent_does_not_import_evals():
    """Zero files in src/agent/ may import evals (product/eval separation)."""
    violations = _violations("evals")
    assert violations == [], "src/agent/ must not import evals:\n" + "\n".join(violations)


def test_agent_does_not_import_pytest():
    """Zero files in src/agent/ may import pytest (product code is not test code)."""
    violations = _violations("pytest")
    assert violations == [], "src/agent/ must not import pytest:\n" + "\n".join(violations)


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


def _init_python_files() -> list[Path]:
    files = sorted(SRC_DIR.rglob("__init__.py"))
    assert files, f"no __init__.py files found under {SRC_DIR}"
    return files


def test_init_files_contain_only_module_docstring():
    violations = [
        str(path.relative_to(SRC_DIR.parent))
        for path in _init_python_files()
        if not _init_contains_only_module_docstring(path)
    ]
    assert violations == [], (
        "every __init__.py under src/ must contain only a module docstring:\n"
        + "\n".join(violations)
    )
