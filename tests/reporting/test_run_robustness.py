"""A run must survive broken cases, and the step budget must really cap the agent."""

from __future__ import annotations

import json
import time
from datetime import date

import pytest
from conftest import fresh_registry
from langchain_core.messages import AIMessage

from agent.message_reading import final_answer_in
from evals.contracts import (
    Case,
    GraderPlugin,
    GraderSettings,
    TargetInput,
    TargetPlugin,
    TargetResult,
)
from evals.fake_models.bad_agents import RunawayLoopModel
from evals.fake_models.shopdesk import ShopDeskFakeModel
from evals.graders import _template as latency
from evals.params import RunParams
from evals.reporting.artifacts import run_folder, trajectory_file
from evals.reporting.console import verify_atif_trajectories


def _crash(case_input, ctx):
    raise RuntimeError("boom")


def _broken_grade(settings, case, result, ctx):
    raise KeyError("oops")


def test_agent_stops_at_max_steps_without_crashing(run_offline):
    params = RunParams.model_validate({"repeats": 1, "agent": {"max_steps": 2}})
    results, _ = run_offline("end_to_end", cases=("eligible-refund",), params=params)
    assert results[0].model_calls == 2
    assert not results[0].error


def test_runaway_model_is_cut_off_at_the_budget_with_a_valid_trace(run_offline):
    results, _ = run_offline("end_to_end", model=RunawayLoopModel(), cases=("eligible-refund",))
    assert not results[0].error
    assert results[0].model_calls == 6
    assert results[0].grades["atif_valid"] is True
    assert results[0].failures["step_budget"] == "made 6 model calls (limit 5)"


def test_case_agent_block_sets_a_tighter_budget_for_that_case_only(run_offline):
    reg = fresh_registry()
    tight = Case(
        name="tight-budget",
        target="full_turn",
        input={"prompt": "Please refund my order ORD-1001"},
        agent={"max_steps": 1},
        graders={"step_budget": {"max_steps": 4}},
    )
    normal = tight.model_copy(update={"name": "normal-budget", "agent": {}})
    reg.register_dataset("tight", [tight, normal])
    results, _ = run_offline("tight", registry=reg)
    assert [r.model_calls for r in results] == [1, 4]
    assert all(r.passed for r in results)


def test_crashing_case_becomes_an_error_row_and_the_suite_continues(run_offline):
    reg = fresh_registry()
    reg.register_target(
        TargetPlugin("crashing", TargetInput, False, _crash, tools=(), uses_model=False)
    )
    crash = Case(name="crash", target="crashing", graders={"atif_valid": {}})
    reg.register_dataset("mixed", [crash, *reg.datasets["tool_only"]])
    results, session_dir = run_offline("mixed", registry=reg)
    assert results[0].error == "RuntimeError: boom"
    assert not results[0].passed
    assert all(r.passed for r in results[1:])
    error_file = json.loads((session_dir / "mixed" / "crash-0" / "grades.json").read_text())
    assert "RuntimeError: boom" in error_file["traceback"]
    assert "mixed/crash #0 crashed: RuntimeError: boom" in (session_dir / "summary.md").read_text()


def _returns_a_date(case_input, ctx):
    return TargetResult(
        answer="ok",
        tool_calls=[],
        model_calls=0,
        trajectory={},
        metadata={"day": date(2026, 1, 1)},
    )


def test_a_result_that_cannot_be_saved_fails_its_case_and_the_suite_continues(run_offline):
    reg = fresh_registry()
    reg.register_target(
        TargetPlugin("dated", TargetInput, False, _returns_a_date, tools=(), uses_model=False)
    )
    dated = Case(name="dated", target="dated", graders={"exact_match": {"answer": "ok"}})
    reg.register_dataset("mixed", [dated, *reg.datasets["tool_only"]])
    results, _ = run_offline("mixed", registry=reg)
    assert results[0].error == "TypeError: Object of type date is not JSON serializable"
    assert all(r.passed for r in results[1:])


def test_a_missing_or_broken_trace_file_is_counted_as_invalid(run_offline, capsys):
    results, session_dir = run_offline("tool_only")
    assert verify_atif_trajectories(session_dir, results) == 0
    trajectory_file(run_folder(session_dir, "tool_only", "lookup-valid-order", 0)).unlink()
    trajectory_file(run_folder(session_dir, "tool_only", "lookup-missing-order", 0)).write_text(
        "{oops"
    )
    assert verify_atif_trajectories(session_dir, results) == 2
    printed = capsys.readouterr().out
    assert "ATIF invalid in tool_only/lookup-valid-order-0" in printed and (
        "FileNotFoundError" in printed
    )
    assert f"ATIF trajectories: {len(results) - 2}/{len(results)} valid" in printed


def test_traces_left_by_another_run_are_not_counted(run_offline):
    results, session_dir = run_offline("tool_only")
    leftover = trajectory_file(run_folder(session_dir, "tool_only", "some-old-case", 0))
    leftover.parent.mkdir()
    leftover.write_text("{}")
    assert verify_atif_trajectories(session_dir, results) == 0


def test_crashing_grader_fails_only_its_own_grade(run_offline):
    reg = fresh_registry()
    reg.register_grader(GraderPlugin("broken", GraderSettings, _broken_grade, uses_judge=False))
    case = Case(
        name="graded",
        target="one_tool",
        input={"tool": "lookup_order", "args": {"order_id": "ORD-1001"}},
        graders={"broken": {}, "atif_valid": {}},
    )
    reg.register_dataset("graded", [case])
    results, _ = run_offline("graded", registry=reg)
    assert results[0].grades == {"broken": False, "atif_valid": True}
    assert results[0].failures == {"broken": "grader crashed: KeyError: 'oops'"}
    assert results[0].errored_graders == ("broken",)


def test_tool_argument_errors_are_reported_as_tool_output(run_offline):
    reg = fresh_registry()
    case = Case(
        name="missing-reason",
        target="one_tool",
        input={"tool": "issue_refund", "args": {"order_id": "ORD-1001"}},
        graders={
            "tool_output": {"contains": ["ERROR:", "reason"]},
            "refund_ledger": {"refunded_orders": []},
        },
    )
    reg.register_dataset("args", [case])
    results, _ = run_offline("args", registry=reg)
    assert results[0].passed, results[0]


def test_a_crash_inside_a_tool_is_a_crash_not_a_tool_error(run_offline, monkeypatch):
    def broken_lookup(self, args):
        raise RuntimeError("database is down")

    monkeypatch.setattr("langchain_core.tools.StructuredTool.invoke", broken_lookup)
    results, _ = run_offline("tool_only", cases=("lookup-missing-order",))
    assert results[0].error == "RuntimeError: database is down"


def test_checks_fail_when_the_target_does_not_report_what_they_need(run_offline):
    reg = fresh_registry()
    case = Case(
        name="node-knows-neither",
        target="one_node",
        input={"prompt": "Hello there!"},
        graders={
            "outcome_label": {"outcome": "resolved"},
            "refund_ledger": {"refunded_orders": []},
        },
    )
    reg.register_dataset("unreported", [case])
    results, _ = run_offline("unreported", registry=reg)
    assert results[0].failures == {
        "outcome_label": "target 'one_node' does not label outcomes",
        "refund_ledger": "target 'one_node' does not report refunds",
    }


class SlowModel(ShopDeskFakeModel):
    def _decide(self, messages):
        time.sleep(0.05)
        return super()._decide(messages)


@pytest.mark.parametrize("target", ["full_turn", "one_node"])
def test_every_target_reports_how_long_it_took(run_offline, target):
    reg = fresh_registry()
    reg.register_grader(
        GraderPlugin(latency.NAME, latency.Settings, latency.grade, uses_judge=latency.USES_JUDGE)
    )
    case = Case(
        name="slow",
        target=target,
        input={"prompt": "Hello there!"},
        graders={latency.NAME: {"max_ms": 20}},
    )
    reg.register_dataset("slow", [case])
    results, _ = run_offline("slow", registry=reg, model=SlowModel())
    assert results[0].failures[latency.NAME].endswith("budget 20ms")


def _offline_only_suite(**case_fields):
    reg = fresh_registry()
    fields = {
        "name": "unscripted",
        "target": "full_turn",
        "input": {"prompt": "Where is my parcel?"},
        "graders": {"atif_valid": {}},
    }
    reg.register_dataset("unscripted", [Case(**fields, **case_fields)])
    return reg


def test_a_prompt_the_fake_model_cannot_play_says_what_to_do(run_offline):
    results, _ = run_offline("unscripted", registry=_offline_only_suite())
    assert "no script for 'Where is my parcel?': set `live_only: true`" in results[0].error


def test_live_only_cases_are_skipped_offline(run_offline):
    results, _ = run_offline("unscripted", registry=_offline_only_suite(live_only=True))
    assert results[0].skip_reason == "live only"


def test_a_blank_last_reply_is_not_replaced_by_an_earlier_one():
    call = {"id": "c1", "name": "lookup_order", "args": {}}
    preamble = AIMessage("Let me check that for you.", tool_calls=[call])
    assert final_answer_in([preamble, AIMessage("")]) == ""


@pytest.mark.parametrize(
    ("selection", "message"),
    [
        ({"cases": ("eligible-refnd",)}, r"unknown cases \['eligible-refnd'\]"),
        ({"cases": ("eligible-refund", "nope")}, r"unknown cases \['nope'\]"),
        ({"target": "full_trun"}, "unknown target 'full_trun'"),
        ({"target": "one_tool"}, "no cases to run in dataset 'end_to_end' for target 'one_tool'"),
        ({"tags": ("no-such-tag",)}, r"no cases to run in dataset 'end_to_end'.*no-such-tag"),
    ],
)
def test_a_selection_that_runs_nothing_is_an_error(run_offline, selection, message):
    with pytest.raises(ValueError, match=message):
        run_offline("end_to_end", **selection)


def test_tag_filtering_matches_a_case_with_any_requested_tag(run_offline):
    results, _ = run_offline("end_to_end", tags=("shipping",))
    assert [result.case for result in results] == ["shipping-policy-faq"]
    assert all(result.passed for result in results)
    results, _ = run_offline("end_to_end", tags=("shipping", "refunds"), cases=("eligible-refund",))
    assert [result.case for result in results] == ["eligible-refund"]
    results, _ = run_offline("end_to_end", tags=("smoke",))
    assert "eligible-refund" in {result.case for result in results}
    assert "last-eligible-day-refund" not in {result.case for result in results}


def test_smoke_tagged_cases_pass_offline(run_offline):
    results, _ = run_offline("all", tier="fast", tags=("smoke",))
    assert results
    assert all(result.passed for result in results), [
        (result.dataset, result.case, result.failures) for result in results if not result.passed
    ]


def _shared_case() -> Case:
    return Case(
        name="shared-case",
        target="one_tool",
        input={"tool": "lookup_order", "args": {"order_id": "ORD-1001"}},
        graders={
            "tool_output": {"contains": ['"order_id": "ORD-1001"']},
            "atif_valid": {},
        },
        tags=("smoke",),
    )


def _two_dataset_registry():
    reg = fresh_registry()
    reg.datasets.clear()
    reg.register_dataset("one", [_shared_case()])
    reg.register_dataset("two", [_shared_case()])
    return reg


def test_two_datasets_may_share_a_case_name_under_all(run_offline):
    reg = _two_dataset_registry()
    results, session_dir = run_offline("all", registry=reg)
    assert [(result.dataset, result.case) for result in results] == [
        ("one", "shared-case"),
        ("two", "shared-case"),
    ]
    assert all(result.passed for result in results)
    assert (session_dir / "one" / "shared-case-0" / "grades.json").is_file()
    assert (session_dir / "two" / "shared-case-0" / "grades.json").is_file()
    assert (session_dir / "one" / "shared-case-0" / "trajectory.json").is_file()
    assert (session_dir / "two" / "shared-case-0" / "trajectory.json").is_file()


def test_cases_may_be_named_bare_or_dataset_qualified(run_offline):
    reg = _two_dataset_registry()
    qualified, _ = run_offline("all", registry=reg, cases=("two/shared-case",))
    assert [(result.dataset, result.case) for result in qualified] == [("two", "shared-case")]
    bare, _ = run_offline("all", registry=reg, cases=("shared-case",))
    assert [(result.dataset, result.case) for result in bare] == [
        ("one", "shared-case"),
        ("two", "shared-case"),
    ]
    single, _ = run_offline("one", registry=reg, cases=("one/shared-case",))
    assert [(result.dataset, result.case) for result in single] == [("one", "shared-case")]
    with pytest.raises(ValueError, match=r"unknown cases \['two/shared-case'\]"):
        run_offline("one", registry=reg, cases=("two/shared-case",))
