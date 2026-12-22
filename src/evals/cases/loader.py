from __future__ import annotations

from pathlib import Path

from pydantic import Field, ValidationError

from agent.validation_errors import validation_error_lines
from evals.cases.yaml_document import read_yaml
from evals.contracts import Case, StrictModel


class DatasetFile(StrictModel):
    dataset: str = Field(min_length=1)
    cases: list[Case]


def load_dataset(path: Path) -> tuple[str, list[Case]]:
    try:
        dataset = DatasetFile.model_validate(read_yaml(path))
    except ValidationError as exc:
        raise ValueError(f"{path}:\n- " + "\n- ".join(validation_error_lines(exc))) from exc
    return dataset.dataset, dataset.cases
