"""Cases are checked against the registered targets and graders before anything runs.

Each test is a mistake that used to pass silently or crash mid-run.
"""

from __future__ import annotations

from types import ModuleType

import pytest
import yaml
from conftest import fresh_registry

from evals.agent_spec import load_example_spec
from evals.contracts import (
    Case,
    GraderPlugin,
    GraderSettings,
    TargetInput,
    TargetResult,
    ToolCall,
)
from evals.discovery import discover, get_registry
from evals.registry import Registry, grader_from_module, target_from_module


def _case(**overrides) -> Case:
    fields = {
        "name": "probe",
        "target": "full_turn",
        "input": {"prompt": "Hi!"},
        "graders": {"tool_discipline": {"forbid_all_tools": True}},
    }
    return Case(**{**fields, **overrides})


def _run_cases(run_offline, *cases: Case):
    reg = fresh_registry()
    reg.register_dataset("probe_suite", list(cases))
    return run_offline("probe_suite", registry=reg)


def _rejected(run_offline, case: Case, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        _run_cases(run_offline, case)


def test_valid_case_runs(run_offline):
    results, _ = _run_cases(run_offline, _case())
    assert results[0].passed


def test_typo_in_a_grader_setting_is_rejected(run_offline):
    case = _case(graders={"tool_discipline": {"must_cal": ["issue_refund"]}})
    _rejected(run_offline, case, r"graders\.tool_discipline\.must_cal: Extra inputs")


def test_false_is_not_the_same_as_no_settings():
    with pytest.raises(ValueError, match=r"graders\.atif_valid"):
        _case(graders={"atif_valid": False})


@pytest.mark.parametrize("name", ["../escape", "a/b", ".hidden", "two words"])
def test_case_names_that_are_not_safe_folder_names_are_rejected(name):
    with pytest.raises(ValueError, match="should match pattern"):
        _case(name=name)


def test_typo_in_the_tool_of_a_one_tool_case_is_rejected(run_offline):
    case = _case(
        target="one_tool",
        input={"tool": "issue_refnd", "args": {}},
        graders={"tool_output": {"contains": ["ERROR:"]}},
    )
    _rejected(run_offline, case, r"input\.tool: unknown tool 'issue_refnd'")


def test_step_budget_without_a_limit_is_rejected(run_offline):
    case = _case(graders={"step_budget": {}})
    _rejected(run_offline, case, r"graders\.step_budget\.max_steps: Field required")


def test_typo_in_a_tool_name_is_rejected(run_offline):
    case = _case(graders={"tool_discipline": {"must_call": ["lookup_ordr"]}})
    _rejected(run_offline, case, r"graders\.tool_discipline: unknown tools \['lookup_ordr'\]")


def test_graders_may_name_the_tools_of_a_target_with_its_own_tools(run_offline):
    reg = fresh_registry()
    module = _module(
        "search_target",
        NAME="search_agent",
        Input=TargetInput,
        USES_AGENT_SETTINGS=False,
        TOOLS=("web_search",),
        USES_MODEL=True,
        invoke=_searches_the_web,
    )
    reg.register_target(target_from_module(module))
    searches = _case(
        target="search_agent",
        input={},
        graders={"tool_discipline": {"must_call": ["web_search"]}},
    )
    looks_up = searches.model_copy(
        update={"name": "p2", "graders": {"tool_discipline": {"must_call": ["lookup_order"]}}}
    )
    reg.register_dataset("searching", [searches])
    reg.register_dataset("looking_up", [looks_up])
    results, _ = run_offline("searching", registry=reg)
    assert results[0].passed
    with pytest.raises(ValueError, match=r"'search_agent' has \['web_search'\]"):
        run_offline("looking_up", registry=reg)


def _searches_the_web(case_input, ctx) -> TargetResult:
    call = ToolCall(name="web_search", args={}, model_call=1)
    return TargetResult(answer="found", tool_calls=[call], model_calls=1, trajectory={})


def test_unknown_outcome_label_is_rejected(run_offline):
    case = _case(graders={"outcome_label": {"outcome": "refundd"}})
    _rejected(run_offline, case, r"graders\.outcome_label\.outcome")


def test_grader_with_nothing_to_check_is_rejected(run_offline):
    _rejected(run_offline, _case(graders={"tool_discipline": {}}), r"set at least one of must_call")


def test_missing_required_grader_setting_is_rejected(run_offline):
    _rejected(
        run_offline, _case(graders={"llm_judge": {}}), r"graders\.llm_judge\.rubric: Field required"
    )


def test_unknown_target_is_rejected_before_running(run_offline):
    _rejected(run_offline, _case(target="full_trun"), r"unknown target 'full_trun'")


def test_unknown_grader_is_rejected_before_running(run_offline):
    _rejected(
        run_offline, _case(graders={"tool_disciplin": {}}), r"unknown graders \['tool_disciplin'\]"
    )


def test_unknown_input_key_is_rejected(run_offline):
    case = _case(input={"prompt": "Hi!", "toolset": "readonly"})
    _rejected(run_offline, case, r"input\.toolset: Extra inputs")


def test_missing_required_input_key_is_rejected(run_offline):
    _rejected(run_offline, _case(input={"question": "Hi!"}), r"input\.prompt: Field required")


def test_bad_agent_override_is_rejected(run_offline):
    _rejected(
        run_offline,
        _case(agent={"toolset": "nope"}),
        r"agent: unknown toolset 'nope'",
    )


def test_agent_override_on_a_target_that_does_not_run_the_agent_is_rejected(run_offline):
    case = _case(
        target="one_tool",
        input={"tool": "lookup_order", "args": {"order_id": "ORD-1001"}},
        agent={"max_steps": 2},
        graders={"atif_valid": {}},
    )
    _rejected(run_offline, case, r"target 'one_tool' does not run the agent")


def test_duplicate_case_names_are_rejected(run_offline):
    with pytest.raises(ValueError, match=r"case name 'probe' is used 2 times"):
        _run_cases(run_offline, _case(), _case())


def test_all_problems_are_reported_together(run_offline):
    case = _case(target="nope", graders={"nope_grader": {}, "tool_discipline": {"x": 1}})
    with pytest.raises(ValueError) as info:
        _run_cases(run_offline, case)
    message = str(info.value)
    assert "unknown target" in message
    assert "unknown graders" in message
    assert "graders.tool_discipline.x" in message


def test_duplicate_component_names_are_rejected():
    reg = get_registry()
    with pytest.raises(ValueError, match="duplicate target"):
        reg.register_target(reg.targets["full_turn"])
    with pytest.raises(ValueError, match="duplicate dataset"):
        reg.register_dataset("end_to_end", [])
    with pytest.raises(ValueError, match="duplicate grader"):
        reg.register_grader(reg.graders["exact_match"])


def _module(name: str, **attributes) -> ModuleType:
    module = ModuleType(name)
    vars(module).update(attributes)
    return module


def test_grader_module_must_define_name_settings_grade_and_uses_judge():
    module = _module("bare_module", NAME="bare")
    with pytest.raises(
        ValueError, match=r"bare_module must define \['Settings', 'grade', 'USES_JUDGE'\]"
    ):
        grader_from_module(module)


def test_target_module_must_define_tools_and_uses_model():
    module = _module(
        "bare_target",
        NAME="bare",
        Input=TargetInput,
        USES_AGENT_SETTINGS=False,
        invoke=lambda case_input, ctx: None,
    )
    with pytest.raises(
        ValueError, match=r"bare_target must define \['TOOLS', 'USES_MODEL'\]"
    ):
        target_from_module(module)


def test_grader_settings_must_be_a_grader_settings_model():
    module = _module("m", NAME="x", Settings=dict, grade=print, USES_JUDGE=False)
    with pytest.raises(ValueError, match="must subclass GraderSettings"):
        grader_from_module(module)
    assert GraderPlugin("ok", GraderSettings, print, uses_judge=False).settings is GraderSettings


def _registry_of_files(tmp_path, documents: dict[str, dict]) -> Registry:
    for file_name, document in documents.items():
        (tmp_path / file_name).write_text(yaml.safe_dump(document), encoding="utf-8")
    return discover(load_example_spec("shopdesk"), tmp_path)


def _document(dataset: str, **case_overrides) -> dict:
    return {"dataset": dataset, "cases": [_case(**case_overrides).model_dump()]}


def test_dataset_name_must_match_its_file_name(tmp_path):
    reg = _registry_of_files(tmp_path, {"my_suite.yaml": _document("other_name")})
    assert "must match the file name 'my_suite'" in reg.broken_datasets["my_suite"]


def test_the_name_all_is_reserved(tmp_path):
    reg = _registry_of_files(tmp_path, {"all.yaml": _document("all")})
    assert "'all' is reserved" in reg.broken_datasets["all"]


def test_both_yaml_file_endings_are_discovered(tmp_path):
    files = {"one.yaml": _document("one"), "two.yml": _document("two", name="other")}
    reg = _registry_of_files(tmp_path, files)
    assert set(reg.datasets) == {"one", "two"}


def test_a_broken_dataset_blocks_itself_and_all_but_not_the_others(tmp_path, run_offline):
    broken = _document("broken", graders={"tool_disciplin": {}})
    files = {"broken.yaml": broken, "healthy.yaml": _document("healthy")}
    reg = _registry_of_files(tmp_path, files)
    results, _ = run_offline("healthy", registry=reg)
    assert results[0].passed
    for dataset in ("broken", "all"):
        with pytest.raises(
            ValueError, match=r"(?s)dataset broken\.yaml is broken: .*tool_disciplin"
        ):
            run_offline(dataset, registry=reg)
