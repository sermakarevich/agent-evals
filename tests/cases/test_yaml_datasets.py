from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from evals.agent_spec import load_example_spec
from evals.cases.loader import load_dataset
from evals.contracts import Case
from evals.discovery import discover, get_registry

SHOPDESK_DATASETS_DIR = load_example_spec("shopdesk").datasets_dir
TEMPLATE_PATH = (
    Path(__file__).resolve().parent.parent.parent / "src" / "evals" / "cases" / "_template.yaml"
)
BUILTIN_DATASETS = {
    "end_to_end",
    "judge_demo",
    "multi_turn",
    "node_only",
    "policy_regression",
    "tool_only",
    "trajectory",
}


def _valid_document() -> dict:
    return {
        "dataset": "tiny",
        "cases": [
            {
                "name": "tiny-case",
                "target": "full_turn",
                "input": {"prompt": "hello"},
                "graders": {"answer_contains": {"phrases": ["hello"]}, "atif_valid": None},
            }
        ],
    }


def _load(tmp_path: Path, document: object) -> tuple[str, list[Case]]:
    path = tmp_path / "tiny.yaml"
    path.write_text(yaml.safe_dump(document), encoding="utf-8")
    return load_dataset(path)


def test_all_yaml_datasets_are_discovered_and_the_template_is_not():
    registry = get_registry("shopdesk")
    assert registry.broken_datasets == {}
    assert set(registry.datasets) >= BUILTIN_DATASETS
    assert all(registry.datasets.values()), "every dataset has at least one case"
    assert TEMPLATE_PATH.is_file()
    assert SHOPDESK_DATASETS_DIR.is_dir()
    assert "example_regression_suite" not in registry.datasets


def test_nested_datasets_are_discovered_by_their_relative_path(tmp_path):
    (tmp_path / "sub").mkdir()
    (tmp_path / "_private").mkdir()
    (tmp_path / "top.yaml").write_text(
        yaml.safe_dump(
            {
                "dataset": "top",
                "cases": [_valid_document()["cases"][0] | {"name": "top-case"}],
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "sub" / "nested.yaml").write_text(
        yaml.safe_dump(
            {
                "dataset": "sub/nested",
                "cases": [_valid_document()["cases"][0] | {"name": "nested-case"}],
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "_private" / "hidden.yaml").write_text(
        yaml.safe_dump(
            {
                "dataset": "_private/hidden",
                "cases": [_valid_document()["cases"][0] | {"name": "hidden-case"}],
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "_ignored.yaml").write_text(
        yaml.safe_dump(_valid_document() | {"dataset": "_ignored"}), encoding="utf-8"
    )
    registry = discover(load_example_spec("shopdesk"), tmp_path)
    assert set(registry.datasets) == {"top", "sub/nested"}
    assert registry.broken_datasets == {}
    assert [case.name for case in registry.datasets["sub/nested"]] == ["nested-case"]


def test_valid_document_loads_and_empty_grader_settings_become_dicts(tmp_path):
    document = _valid_document()
    document["cases"][0]["tags"] = ["smoke", "refunds"]
    document["cases"][0]["metadata"] = {"owner": "qa"}
    name, cases = _load(tmp_path, document)
    assert name == "tiny"
    assert cases[0].graders == {"answer_contains": {"phrases": ["hello"]}, "atif_valid": {}}
    assert cases[0].agent == {}
    assert cases[0].tags == ("smoke", "refunds")
    assert cases[0].metadata == {"owner": "qa"}


def _broken(change) -> dict:
    document = _valid_document()
    change(document)
    return document


@pytest.mark.parametrize(
    ("document", "message"),
    [
        (["not", "a", "mapping"], "valid dictionary"),
        (_broken(lambda d: d.pop("dataset")), r"dataset: Field required"),
        (_broken(lambda d: d.pop("cases")), r"cases: Field required"),
        (_broken(lambda d: d.update(surprise=True)), r"surprise: Extra inputs"),
        (_broken(lambda d: d.update(dataset="")), r"dataset: String should have at least 1"),
        (_broken(lambda d: d["cases"][0].pop("graders")), r"cases\.0\.graders: Field required"),
        (
            _broken(lambda d: d["cases"][0].update(graders={})),
            r"graders: Dictionary should have at least 1",
        ),
        (
            _broken(lambda d: d["cases"][0].update(graders=["atif_valid"])),
            r"graders: Input should be a valid dictionary",
        ),
        (_broken(lambda d: d["cases"][0].update(expected={})), r"cases\.0\.expected: Extra inputs"),
        (
            _broken(lambda d: d["cases"][0].update(name="")),
            r"cases\.0\.name: String should have at least 1",
        ),
        (
            _broken(lambda d: d["cases"][0].update(input="hello")),
            r"cases\.0\.input: Input should be a valid dictionary",
        ),
    ],
)
def test_badly_shaped_documents_are_rejected_with_the_failing_path(tmp_path, document, message):
    with pytest.raises(ValueError, match=message):
        _load(tmp_path, document)


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("dataset: a\ndataset: b\ncases: []\n", r"key 'dataset' is repeated"),
        (
            "dataset: a\ncases:\n- name: x\n  graders: {atif_valid: }\n  graders: {}\n",
            r"(?s)key 'graders' is repeated.*line 5",
        ),
    ],
)
def test_a_repeated_yaml_key_is_rejected_instead_of_dropping_the_first(tmp_path, text, message):
    path = tmp_path / "a.yaml"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        load_dataset(path)


def test_yaml_anchors_and_merges_still_load(tmp_path):
    path = tmp_path / "a.yaml"
    path.write_text(
        "dataset: a\n"
        "cases:\n"
        "- &first {name: x, target: t, input: {prompt: a}, graders: {g: {}}}\n"
        "- {<<: *first, name: y}\n",
        encoding="utf-8",
    )
    _, cases = load_dataset(path)
    assert [(case.name, case.target) for case in cases] == [("x", "t"), ("y", "t")]


def test_invalid_yaml_is_reported_with_the_file(tmp_path):
    path = tmp_path / "broken.yaml"
    path.write_text("cases: [unclosed", encoding="utf-8")
    with pytest.raises(ValueError, match="invalid YAML"):
        load_dataset(path)
