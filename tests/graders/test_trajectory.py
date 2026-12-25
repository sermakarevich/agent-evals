"""Trajectory evals: trajectory_match, trajectory LLM judge, and saved_trajectory replay."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage
from pydantic import ValidationError

from evals.agent_spec import load_example_spec
from evals.cases.validation import validate_cases
from evals.contracts import Case, TargetResult, ToolCall
from evals.discovery import get_registry
from evals.graders import atif_valid, llm_judge, trajectory_match
from evals.params import RunParams, build_context
from evals.runner import _main_with_args, _parse_args
from evals.settings import EvalConfig
from evals.targets import saved_trajectory


class _StubJudge:
    def __init__(self, reply: str = "SCORE: 0.95\nREASON: clean trajectory"):
        self.reply = reply
        self.seen_messages = []

    def invoke(self, messages):
        self.seen_messages.append(messages)
        return AIMessage(content=self.reply)


def _ctx(judge_client=None):
    params = RunParams.model_validate({"repeats": 1, "judge": {"model": "judge-model"}})
    return build_context(
        None,
        spec=load_example_spec("shopdesk"),
        session_id="s",
        params=params,
        eval_config=EvalConfig(),
        judge_client=judge_client,
    )


def _result(calls: list[ToolCall], *, tokens: tuple[int, int] | None = None) -> TargetResult:
    trajectory: dict = {}
    if tokens is not None:
        trajectory = {
            "final_metrics": {
                "total_prompt_tokens": tokens[0],
                "total_completion_tokens": tokens[1],
            }
        }
    return TargetResult(
        answer="done", tool_calls=calls, model_calls=len(calls) + 1, trajectory=trajectory
    )


def _case(target: str = "full_turn") -> Case:
    return Case(name="c", target=target, input={"prompt": "go"}, graders={"trajectory_match": {}})


def test_trajectory_match_strict_in_order_and_unordered():
    calls = [ToolCall(name="a"), ToolCall(name="b"), ToolCall(name="c")]
    res = _result(calls)
    ctx = _ctx()

    assert trajectory_match.grade(
        trajectory_match.Settings(expected_tools=["a", "b", "c"], match_mode="strict"),
        _case(),
        res,
        ctx,
    ).passed
    assert not trajectory_match.grade(
        trajectory_match.Settings(expected_tools=["a", "c"], match_mode="strict"),
        _case(),
        res,
        ctx,
    ).passed

    assert trajectory_match.grade(
        trajectory_match.Settings(expected_tools=["a", "c"], match_mode="in_order"),
        _case(),
        res,
        ctx,
    ).passed
    assert not trajectory_match.grade(
        trajectory_match.Settings(expected_tools=["c", "a"], match_mode="in_order"),
        _case(),
        res,
        ctx,
    ).passed

    assert trajectory_match.grade(
        trajectory_match.Settings(expected_tools=["c", "a", "b"], match_mode="unordered"),
        _case(),
        res,
        ctx,
    ).passed
    assert not trajectory_match.grade(
        trajectory_match.Settings(expected_tools=["a", "b"], match_mode="unordered"),
        _case(),
        res,
        ctx,
    ).passed


def test_trajectory_match_tool_limit_and_duplicate_detection():
    ctx = _ctx()
    duplicate_calls = [
        ToolCall(name="lookup_order", args={"a": 1, "b": 2}),
        ToolCall(name="lookup_order", args={"b": 2, "a": 1}),
    ]
    distinct_calls = [
        ToolCall(name="lookup_order", args={"order_id": "ORD-1"}),
        ToolCall(name="lookup_order", args={"order_id": "ORD-2"}),
    ]

    dup_grade = trajectory_match.grade(
        trajectory_match.Settings(forbid_duplicate_calls=True),
        _case(),
        _result(duplicate_calls),
        ctx,
    )
    assert not dup_grade.passed
    assert "duplicate tool calls" in dup_grade.reason

    assert trajectory_match.grade(
        trajectory_match.Settings(forbid_duplicate_calls=True),
        _case(),
        _result(distinct_calls),
        ctx,
    ).passed

    limit_fail = trajectory_match.grade(
        trajectory_match.Settings(max_tool_calls=1),
        _case(),
        _result(distinct_calls),
        ctx,
    )
    assert not limit_fail.passed
    assert "limit 1" in limit_fail.reason


def test_trajectory_match_token_budget():
    ctx = _ctx()
    settings = trajectory_match.Settings(max_tokens=500)

    ok = trajectory_match.grade(settings, _case(), _result([], tokens=(300, 200)), ctx)
    assert ok.passed
    assert ok.details["total_tokens"] == 500

    over = trajectory_match.grade(settings, _case(), _result([], tokens=(400, 150)), ctx)
    assert not over.passed
    assert "550 tokens" in over.reason

    missing = trajectory_match.grade(settings, _case(), _result([]), ctx)
    assert not missing.passed
    assert "did not report token counts" in missing.reason


def test_trajectory_match_requires_at_least_one_rule_and_validates_tool_names():
    with pytest.raises(ValidationError, match="set at least one"):
        trajectory_match.Settings()

    registry = get_registry("shopdesk")
    bad_case = Case(
        name="bad-tool",
        target="full_turn",
        input={"prompt": "hi"},
        graders={"trajectory_match": {"expected_tools": ["nonexistent_tool"]}},
    )
    with pytest.raises(ValueError, match="nonexistent_tool"):
        validate_cases([bad_case], registry)


def test_llm_judge_includes_formatted_trajectory_when_enabled():
    stub = _StubJudge()
    ctx = _ctx(stub)
    trace_path = (
        load_example_spec("shopdesk").root_dir / "data" / "trajectories" / "eligible_refund.json"
    )
    doc = json.loads(trace_path.read_text(encoding="utf-8"))
    result = TargetResult(
        answer="Refund issued for ORD-1001 ($89.00).",
        tool_calls=[],
        model_calls=4,
        trajectory=doc,
    )
    settings = llm_judge.Settings(
        rubric="Check order and policy before refund.", include_trajectory=True
    )
    grade = llm_judge.grade(settings, _case(), result, ctx)

    assert grade.passed
    assert grade.details["include_trajectory"] is True
    system_prompt = stub.seen_messages[0][0][1]
    user_prompt = stub.seen_messages[0][1][1]
    assert "AGENT TRAJECTORY AND ANSWER" in system_prompt
    assert "TRAJECTORY:" in user_prompt
    assert "tool_call: lookup_order(" in user_prompt
    assert "tool_result:" in user_prompt


def test_llm_judge_fails_cleanly_when_include_trajectory_has_no_steps():
    stub = _StubJudge()
    ctx = _ctx(stub)
    result = TargetResult(answer="ok", tool_calls=[], model_calls=0, trajectory={})
    settings = llm_judge.Settings(rubric="Check trace.", include_trajectory=True)
    grade = llm_judge.grade(settings, _case(), result, ctx)

    assert not grade.passed
    assert "no trajectory steps" in grade.reason
    assert stub.seen_messages == []


def test_saved_trajectory_loads_valid_atif_and_extracts_fields():
    ctx = _ctx()
    result = saved_trajectory.invoke(
        saved_trajectory.Input(
            path="data/trajectories/eligible_refund.json",
            outcome="refunded",
            side_effects={"refunds": [{"order_id": "ORD-1001"}]},
        ),
        ctx,
    )
    assert [call.name for call in result.tool_calls] == [
        "lookup_order",
        "read_policy",
        "issue_refund",
    ]
    assert [call.model_call for call in result.tool_calls] == [1, 2, 3]
    assert result.model_calls == 4
    assert "ORD-1001" in result.answer
    assert result.outcome == "refunded"
    assert result.side_effects == {"refunds": [{"order_id": "ORD-1001"}]}
    assert result.metadata["recorded_elapsed_ms"] == 840
    assert atif_valid.grade(atif_valid.Settings(), _case("saved_trajectory"), result, ctx).passed


def test_saved_trajectory_malformed_json_fails_atif_valid(tmp_path: Path):
    bad_trace = tmp_path / "bad.json"
    bad_trace.write_text(json.dumps({"schema_version": "WRONG", "steps": []}), encoding="utf-8")
    ctx = _ctx()
    result = saved_trajectory.invoke(saved_trajectory.Input(path=str(bad_trace)), ctx)
    grade = atif_valid.grade(atif_valid.Settings(), _case("saved_trajectory"), result, ctx)
    assert not grade.passed


def test_saved_trajectory_runs_via_cli_without_any_api_key(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("OPENCODE_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setattr(
        "sys.argv",
        [
            "evals.runner",
            "--example",
            "shopdesk",
            "--dataset",
            "trajectory",
            "--target",
            "saved_trajectory",
            "--repeats",
            "1",
        ],
    )
    config = EvalConfig(runs_dir=tmp_path)
    exit_code = _main_with_args(_parse_args(config), config)
    assert exit_code == 0
