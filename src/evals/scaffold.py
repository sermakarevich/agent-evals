from __future__ import annotations

import re
import sys
from dataclasses import dataclass
from pathlib import Path

from evals.registry import ALL_DATASETS
from evals.settings import EvalConfig

_VALID_NAME = re.compile(r"^[a-z][a-z0-9_]*$")
_LEADING_DOCSTRING = re.compile(r'\A""".*?"""\n\n', re.DOTALL)
_LEADING_COMMENTS = re.compile(r"\A(#.*\n)+")


@dataclass(frozen=True)
class Kind:
    folder: str | None
    template: str
    suffix: str
    example_name: str


KINDS = {
    "grader": Kind("graders", "_template.py", ".py", "latency_budget_example"),
    "target": Kind("targets", "_template.py", ".py", "shouting_customer_example"),
    "check": Kind("checks", "_template.py", ".py", "no_errors_example"),
    "dataset": Kind(None, "_template.yaml", ".yaml", "example_regression_suite"),
}


def _evals_directory() -> Path:
    return Path(__file__).resolve().parent


def _validate_name(name: str) -> None:
    if not _VALID_NAME.match(name):
        raise ValueError(
            f"name {name!r} must be snake_case: lowercase letters, digits, underscores"
        )
    if name == ALL_DATASETS:
        raise ValueError(
            f"name {name!r} is reserved: `--dataset {ALL_DATASETS}` runs every dataset"
        )


def _without_template_header(text: str) -> str:
    return _LEADING_COMMENTS.sub("", _LEADING_DOCSTRING.sub("", text))


def _renamed(text: str, kind: Kind, name: str) -> str:
    text = text.replace(kind.example_name, name)
    return text.replace("name: example-", f"name: {name.replace('_', '-')}-")


def _folder_for(kind: Kind, evals_dir: Path, datasets_dir: Path) -> Path:
    return datasets_dir if kind.folder is None else evals_dir / kind.folder


def scaffold(kind_name: str, name: str, evals_dir: Path, datasets_dir: Path) -> Path:
    _validate_name(name)
    kind = KINDS[kind_name]
    folder = _folder_for(kind, evals_dir, datasets_dir)
    destination = folder / f"{name}{kind.suffix}"
    if destination.exists():
        raise ValueError(f"{destination} already exists")
    template = (folder / kind.template).read_text(encoding="utf-8")
    destination.write_text(
        _renamed(_without_template_header(template), kind, name), encoding="utf-8"
    )
    return destination


def main(argv: list[str]) -> int:
    if len(argv) != 2 or argv[0] not in KINDS:
        print(f"usage: python -m evals.scaffold {{{'|'.join(KINDS)}}} <name>", file=sys.stderr)
        return 2
    try:
        path = scaffold(argv[0], argv[1], _evals_directory(), EvalConfig().datasets_dir)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(
        f"created {path}\nedit it, then run `just list` to see it and `just eval-offline` to run it"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
