from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import Field, ValidationError

from evals.contracts import Case, StrictModel


class DatasetFile(StrictModel):
    dataset: str = Field(min_length=1)
    cases: list[Case]


def validation_error_lines(error: ValidationError) -> list[str]:
    return [f"{'.'.join(map(str, e['loc'])) or '<root>'}: {e['msg']}" for e in error.errors()]


def _document_from_yaml(path: Path) -> object:
    try:
        return yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ValueError(f"{path}: invalid YAML: {exc}") from exc


def load_dataset(path: Path) -> tuple[str, list[Case]]:
    try:
        dataset = DatasetFile.model_validate(_document_from_yaml(path))
    except ValidationError as exc:
        raise ValueError(f"{path}:\n- " + "\n- ".join(validation_error_lines(exc))) from exc
    return dataset.dataset, dataset.cases
