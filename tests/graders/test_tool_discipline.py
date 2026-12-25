"""tool_discipline checks the arguments of tool calls, not only their names."""

from __future__ import annotations

import pytest

from evals.agent_spec import load_example_spec
from evals.contracts import Case, TargetResult, ToolCall
from evals.graders import tool_discipline
from evals.params import RunParams, build_context
from evals.settings import EvalConfig

CASE = Case(name="c", target="full_turn", graders={"tool_discipline": {"must_call": ["x"]}})
CTX = build_context(
    None,
    spec=load_example_spec("shopdesk"),
    session_id="s",
    params=RunParams(),
    eval_config=EvalConfig(),
    judge_client=None,
)


def _grade(called_with: dict, expected: dict):
    call = ToolCall(name="issue_refund", args=called_with, model_call=1)
    result = TargetResult(answer="", tool_calls=[call], model_calls=1, trajectory={})
    settings = tool_discipline.Settings(expected_args={"issue_refund": expected})
    return tool_discipline.grade(settings, CASE, result, CTX)


@pytest.mark.parametrize(
    ("called_with", "expected", "passed"),
    [
        ({"order_id": "ord-1"}, {"order_id": "ORD-1"}, True),
        ({"order_id": "ORD-1", "reason": "x"}, {"order_id": "ORD-1"}, True),
        ({"order_id": "ORD-1", "reason": ""}, {"reason": ""}, True),
        ({"order_id": "ORD-1"}, {"reason": ""}, False),
        ({"order_id": "ORD-2"}, {"order_id": "ORD-1"}, False),
    ],
)
def test_expected_args_must_really_be_there(called_with, expected, passed):
    assert _grade(called_with, expected).passed is passed
