"""Conversations: several user messages in one run, and a single decision made mid-way."""

from __future__ import annotations

import json

import pytest
from conftest import fresh_registry
from langchain_core.messages import AIMessage

from evals.contracts import Case, RunResult
from examples.shopdesk.fake_models.bad_agents import RunawayLoopModel
from examples.shopdesk.fake_models.shopdesk import ShopDeskFakeModel

PASSES_ALWAYS = {"atif_valid": {}}


@pytest.fixture
def run_case(run_offline):
    def run(case: Case, model: object | None = None) -> tuple[RunResult, dict, dict]:
        reg = fresh_registry()
        reg.register_dataset("probe", [case])
        [result], session_dir = run_offline("probe", registry=reg, model=model)
        folder = session_dir / "probe" / f"{case.name}-0"
        grades = json.loads((folder / "grades.json").read_text())
        trace = json.loads((folder / "trajectory.json").read_text())
        return result, grades, trace

    return run


def _conversation(*turns: str, **fields) -> Case:
    return Case(
        name="talk",
        target="multi_turn",
        input={"turns": list(turns)},
        graders=PASSES_ALWAYS,
        **fields,
    )


def test_a_follow_up_is_answered_with_what_was_said_before(run_case):
    result, grades, trace = run_case(_conversation("Where is ORD-1001?", "Please refund it."))
    assert result.passed
    assert result.tool_names == ["lookup_order", "read_policy", "issue_refund"]
    assert [refund["order_id"] for refund in grades["side_effects"]["refunds"]] == ["ORD-1001"]
    first, second = grades["metadata"]["answers"]
    assert "currently delivered" in first
    assert second == result.answer
    assert [step["source"] for step in trace["steps"]].count("user") == 2


def test_the_model_is_asked_about_the_order_named_last(run_case):
    turns = ("Where is ORD-1001?", "And where is ORD-1003?")
    result, _, _ = run_case(_conversation(*turns))
    assert result.tool_names == ["lookup_order", "lookup_order"]
    assert "ORD-1003 (USB-C Hub) is currently in_transit" in result.answer


def test_each_user_message_gets_its_own_step_budget(run_case):
    turns = ("Where is ORD-1001?", "Where is ORD-1003?", "Where is ORD-1002?")
    result, grades, _ = run_case(_conversation(*turns, agent={"max_steps": 2}))
    assert result.model_calls == 6
    assert len(grades["metadata"]["answers"]) == 3


def test_a_turn_without_an_answer_ends_the_conversation(run_case):
    case = _conversation("Where is ORD-1001?", "Hello?", agent={"max_steps": 2})
    result, grades, _ = run_case(case, model=RunawayLoopModel())
    assert (result.answer, result.model_calls) == ("", 2)
    assert grades["outcome"] == "error"


class RemembersMessages(ShopDeskFakeModel):
    def _decide(self, messages) -> AIMessage:
        return AIMessage(" | ".join(message.type for message in messages))


def _one_decision(**overrides) -> Case:
    case_input = {
        "prompt": "I want a refund for ORD-1001",
        "tools_already_called": [{"tool": "lookup_order", "args": {"order_id": "ORD-1001"}}],
    }
    return Case(
        name="decide",
        target="one_node",
        input={**case_input, **overrides},
        graders=PASSES_ALWAYS,
    )


def test_one_node_can_start_after_some_tools_were_called(run_case):
    result, _, trace = run_case(_one_decision())
    assert result.tool_names == ["read_policy"], "graders see only the new decision"
    assert result.model_calls == 1
    earlier, decision = trace["steps"][1:]
    assert "Wireless Headphones" in earlier["observation"]["results"][0]["content"]
    assert (earlier["llm_call_count"], decision["llm_call_count"]) == (0, 1)


def test_one_node_shows_the_model_the_earlier_tool_results(run_case):
    result, _, _ = run_case(_one_decision(), model=RemembersMessages())
    assert result.answer == "system | human | ai | tool"


def test_a_case_can_bring_its_own_orders(run_case):
    order = {
        "order_id": "ORD-1001",
        "customer": "Dana Fox",
        "item": "Desk Lamp",
        "amount_usd": 40,
        "status": "in_transit",
    }
    result, _, trace = run_case(_one_decision(fixtures={"orders": [order]}))
    assert "Desk Lamp" in trace["steps"][1]["observation"]["results"][0]["content"]
    assert result.passed


def test_a_mistake_in_a_cases_own_order_is_reported(run_case):
    with pytest.raises(ValueError, match=r"input\.fixtures\.orders\.0\.item: Field required"):
        run_case(_one_decision(fixtures={"orders": [{"order_id": "ORD-7", "status": "delivered"}]}))
