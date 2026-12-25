"""ATIF-v1.8 trajectory export and validator tests."""

from __future__ import annotations

import json

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from evals.trace.build import to_atif
from evals.trace.check import validate_atif
from evals.trace.schema import SCHEMA_VERSION


def test_all_offline_runs_emit_valid_atif(run_offline):
    results, session_dir = run_offline("all")
    ran = [r for r in results if not r.skipped]
    traj_files = list(session_dir.glob("*/*/trajectory.json"))
    assert len(traj_files) == len(ran)
    for traj_file in traj_files:
        traj = json.loads(traj_file.read_text())
        assert validate_atif(traj) == [], f"invalid ATIF in {traj_file}"


def test_validator_catches_orphan_observation():
    broken = {
        "schema_version": SCHEMA_VERSION,
        "session_id": "s1",
        "agent": {"name": "test", "version": "0.1.0", "model_name": "fake"},
        "steps": [
            {"step_id": 1, "source": "user", "message": "hi"},
            {
                "step_id": 2,
                "source": "agent",
                "message": "",
                "tool_calls": [
                    {"tool_call_id": "call-1", "function_name": "lookup_order", "arguments": {}}
                ],
                "observation": {"results": [{"source_call_id": "wrong-id", "content": "ok"}]},
            },
        ],
    }
    errors = validate_atif(broken)
    assert errors and "orphan observation" in errors[0]


def _valid_trajectory() -> dict:
    return {
        "schema_version": SCHEMA_VERSION,
        "session_id": "s1",
        "agent": {"name": "test", "version": "0.1.0", "model_name": "fake"},
        "steps": [
            {"step_id": 1, "source": "user", "message": "refund ORD-1001"},
            {
                "step_id": 2,
                "source": "agent",
                "message": "",
                "tool_calls": [
                    {"tool_call_id": "call-1", "function_name": "issue_refund", "arguments": {}}
                ],
                "observation": {"results": []},
            },
            {"step_id": 3, "source": "agent", "message": "Refund issued."},
        ],
    }


def test_validator_catches_tool_call_without_observation_before_the_last_step():
    errors = validate_atif(_valid_trajectory())
    assert errors == ["step 2: tool call 'call-1' has no observation"]


def test_validator_allows_an_unexecuted_tool_call_on_the_last_step():
    traj = _valid_trajectory()
    traj["steps"].pop()
    assert validate_atif(traj) == []


def test_validator_catches_missing_top_level_fields():
    errors = validate_atif({"schema_version": SCHEMA_VERSION})
    assert errors == [
        "session_id: Field required",
        "agent: Field required",
        "steps: Field required",
    ]


def test_validator_catches_fields_the_official_schema_rejects():
    traj = _valid_trajectory()
    traj["steps"].pop(1)
    traj["steps"][1]["step_id"] = 2
    traj["final_metrics"] = {"total_steps": 2, "elapsed_ms": 5}
    traj["steps"][0]["mood"] = "calm"
    assert validate_atif(traj) == [
        "steps.0.mood: Extra inputs are not permitted",
        "final_metrics.elapsed_ms: Extra inputs are not permitted",
    ]


def _with_step(step: object) -> dict:
    return {**_valid_trajectory(), "steps": [step]}


@pytest.mark.parametrize(
    ("document", "where"),
    [
        (None, "<root>"),
        (["not", "a", "trace"], "<root>"),
        ({**_valid_trajectory(), "steps": "none"}, "steps"),
        ({**_valid_trajectory(), "steps": []}, "steps"),
        ({**_valid_trajectory(), "session_id": " "}, "session_id"),
        ({**_valid_trajectory(), "schema_version": "ATIF-v0"}, "schema_version"),
        (_with_step("junk"), "steps.0"),
        (_with_step({"step_id": 1}), "steps.0.source"),
        (_with_step({"step_id": 1, "source": "robot", "message": "x"}), "steps.0.source"),
        (_with_step({"step_id": 1, "source": "user", "message": 5}), "steps.0.message"),
        (
            _with_step({"step_id": 1, "source": "agent", "message": "", "tool_calls": ["x"]}),
            "steps.0.tool_calls.0",
        ),
        (
            _with_step({"step_id": 1, "source": "agent", "message": "", "observation": []}),
            "steps.0.observation",
        ),
    ],
)
def test_malformed_traces_get_a_clear_error_and_never_crash_the_check(document, where):
    assert any(error.startswith(where) for error in validate_atif(document))


def test_validator_catches_model_data_on_steps_no_model_made():
    traj = _valid_trajectory()
    traj["steps"][0]["metrics"] = {"prompt_tokens": 1}
    traj["steps"][2].update(llm_call_count=0, metrics={"prompt_tokens": 1})
    assert validate_atif(traj)[:2] == [
        "step 1: a user step cannot have 'metrics'",
        "step 3: a step no model made cannot have 'metrics'",
    ]


def _trajectory_of(*messages, scripted: int = 0) -> dict:
    return to_atif(
        list(messages),
        agent_name="a",
        agent_version="1",
        model_name="m",
        session_id="s",
        scripted=scripted,
    )


def _reply_using(tokens_in: int, tokens_out: int, **details) -> AIMessage:
    usage = {
        "input_tokens": tokens_in,
        "output_tokens": tokens_out,
        "total_tokens": tokens_in + tokens_out,
        **details,
    }
    return AIMessage("ok", usage_metadata=usage)


def test_token_counts_are_recorded_per_step_and_added_up():
    cached = _reply_using(20, 7, input_token_details={"cache_read": 15})
    traj = _trajectory_of(HumanMessage("hi"), _reply_using(10, 5), HumanMessage("more"), cached)
    assert validate_atif(traj) == []
    assert [step.get("metrics") for step in traj["steps"]] == [
        None,
        {"prompt_tokens": 10, "completion_tokens": 5},
        None,
        {"prompt_tokens": 20, "completion_tokens": 7, "cached_tokens": 15},
    ]
    totals = traj["final_metrics"]
    assert totals["total_prompt_tokens"] == 30
    assert totals["total_completion_tokens"] == 12
    assert totals["total_cached_tokens"] == 15


def test_a_model_that_reports_no_tokens_leaves_them_out_instead_of_zero():
    traj = _trajectory_of(HumanMessage("hi"), AIMessage("hello"))
    assert not any("tokens" in name for name in traj["final_metrics"])


def test_steps_written_by_the_harness_are_not_counted_as_model_calls():
    call = {"id": "c1", "name": "lookup_order", "args": {}}
    history = [
        HumanMessage("hi"),
        AIMessage("", tool_calls=[call]),
        ToolMessage("{}", tool_call_id="c1"),
    ]
    traj = _trajectory_of(*history, AIMessage("done"), scripted=len(history))
    assert validate_atif(traj) == []
    assert [step.get("llm_call_count") for step in traj["steps"]] == [None, 0, 1]
    assert traj["final_metrics"]["extra"]["llm_call_count"] == 1


def test_malformed_tool_calls_and_blank_replies_stay_in_the_trace():
    malformed = {"name": "lookup_order", "args": "{oops", "id": "c1", "error": "bad JSON"}
    traj = _trajectory_of(
        HumanMessage("hi"), AIMessage(content="", invalid_tool_calls=[malformed]), AIMessage("")
    )
    assert validate_atif(traj) == []
    assert [step["message"] for step in traj["steps"]] == ["hi", "", ""]
    kept = traj["steps"][1]["extra"]["malformed_tool_calls"][0]
    assert (kept["name"], kept["args"]) == ("lookup_order", "{oops")


def test_replies_made_of_content_blocks_are_stored_as_plain_text():
    blocks = [{"type": "text", "text": "Hello "}, {"type": "text", "text": "there"}]
    traj = _trajectory_of(HumanMessage("hi"), AIMessage(content=blocks))
    assert traj["steps"][1]["message"] == "Hello there"
