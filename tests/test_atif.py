"""ATIF-v1.8 trajectory export and validator tests."""

from __future__ import annotations

import json

from langchain_core.messages import AIMessage, HumanMessage

from agent.trace import SCHEMA_VERSION, to_atif, validate_atif


def test_all_offline_runs_emit_valid_atif(run_offline):
    results, session_dir = run_offline("all")
    ran = [r for r in results if not r.skipped]
    traj_files = list(session_dir.glob("*/trajectory.json"))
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
    assert "session_id must be a non-empty string" in errors
    assert "agent.name must be a non-empty string" in errors
    assert "steps must be a non-empty list" in errors


def test_validator_catches_fields_the_official_schema_rejects():
    traj = _valid_trajectory()
    traj["steps"].pop(1)
    traj["steps"][1]["step_id"] = 2
    traj["final_metrics"] = {"total_steps": 2, "elapsed_ms": 5}
    traj["steps"][0]["mood"] = "calm"
    assert validate_atif(traj) == [
        "final_metrics: unknown field 'elapsed_ms'",
        "step 1: unknown field 'mood'",
    ]


def _trajectory_of(*messages) -> dict:
    return to_atif(
        list(messages), agent_name="a", agent_version="1", model_name="m", session_id="s"
    )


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
