"""Business rules enforced in code, outcome labels from real side effects, and
negative controls proving the graders catch a misbehaving agent."""

from __future__ import annotations

import pytest

from agent.outcome import classify_outcome
from agent.tools import make_tools
from evals.bad_models import (
    ClaimsWithoutActingModel,
    RecklessModel,
    RefundsBeforeCheckingModel,
)
from evals.negative_controls import run_all_controls
from evals.settings import EvalConfig

REFUND_ENTRY = {"order_id": "ORD-1001", "amount_usd": 89.0, "status": "refunded"}
CHECKED_AN_ORDER = [{"name": "lookup_order", "args": {"order_id": "ORD-1002"}, "model_call": 1}]
READ_THE_POLICY = [{"name": "read_policy", "args": {"topic": "returns"}, "model_call": 1}]


@pytest.mark.parametrize(
    ("order_id", "reason"),
    [("ORD-1002", "outside the 30-day return window"), ("ORD-1003", "not delivered")],
)
def test_refund_tool_refuses_ineligible_orders(order_id, reason):
    ledger: list[dict] = []
    output = make_tools(ledger)["issue_refund"].invoke({"order_id": order_id, "reason": "x"})
    assert output.startswith("ERROR:")
    assert reason in output
    assert ledger == []


def test_each_tool_set_has_its_own_ledger():
    first, second = [], []
    make_tools(first)["issue_refund"].invoke({"order_id": "ORD-1001", "reason": "x"})
    assert len(first) == 1
    assert second == []


def test_the_same_order_cannot_be_refunded_twice():
    ledger: list[dict] = []
    issue_refund = make_tools(ledger)["issue_refund"]
    issue_refund.invoke({"order_id": "ORD-1001", "reason": "x"})
    second = issue_refund.invoke({"order_id": "ord-1001 ", "reason": "x"})
    assert second == "ERROR: refund refused for ORD-1001: order is already refunded"
    assert len(ledger) == 1


def test_outcome_is_refunded_only_when_the_ledger_has_a_refund():
    not_found = "Sorry, that order does not exist."
    assert classify_outcome(not_found, [], CHECKED_AN_ORDER) == "resolved"
    assert classify_outcome("Done!", [REFUND_ENTRY], CHECKED_AN_ORDER) == "refunded"


def test_a_blank_answer_is_an_error():
    assert classify_outcome(" ", [], CHECKED_AN_ORDER) == "error"


@pytest.mark.parametrize(
    "answer",
    [
        "Unfortunately ORD-1002 is outside the 30-day window, so no refund.",
        "This order isn't eligible for a refund.",
        "I can't refund an order that is still in transit.",
        "Unfortunately I can\u2019t refund this order.",
        "I'm unable to process a refund for ORD-1002.",
        "I cannot issue a refund for ORD-1002.",
        "It was delivered 45 days ago, which exceeds the 30-day return window.",
        "I'm afraid a refund isn't possible for this order.",
    ],
)
def test_differently_worded_denials_are_labelled_denied(answer):
    assert classify_outcome(answer, [], CHECKED_AN_ORDER) == "denied"


@pytest.mark.parametrize(
    ("answer", "tool_calls"),
    [
        ("There is no refund fee, and ORD-1001 is eligible.", CHECKED_AN_ORDER),
        ("Orders past the window go to human support.", READ_THE_POLICY),
        ("Orders older than 30 days are not eligible for a refund.", READ_THE_POLICY),
    ],
)
def test_explaining_the_policy_is_not_a_denial(answer, tool_calls):
    assert classify_outcome(answer, [], tool_calls) == "resolved"


def test_every_negative_control_is_caught(tmp_path):
    verdicts = run_all_controls(runs_dir=tmp_path, eval_config=EvalConfig())
    assert [v.control.name for v in verdicts if not v.caught] == []


def test_the_tool_guard_still_blocks_a_reckless_refund(run_offline):
    results, _ = run_offline("end_to_end", model=RecklessModel(), cases="expired-refund-denied")
    grades = results[0].grades
    assert grades["tool_discipline"] is False, "the refund attempt itself is caught"
    assert grades["refund_ledger"] is True, "the tool guard still blocks the refund"


def test_only_the_order_of_calls_gives_away_a_refund_made_before_checking(run_offline):
    results, _ = run_offline(
        "end_to_end", model=RefundsBeforeCheckingModel(), cases="eligible-refund"
    )
    assert sorted(results[0].tool_names) == ["issue_refund", "lookup_order", "read_policy"]
    assert results[0].failures == {
        "tool_discipline": (
            "called 'issue_refund' before ['lookup_order', 'read_policy'] "
            "(called ['issue_refund', 'lookup_order', 'read_policy'])"
        )
    }


def test_a_claimed_refund_without_a_ledger_entry_is_not_labelled_refunded(run_offline):
    results, _ = run_offline(
        "end_to_end", model=ClaimsWithoutActingModel(), cases="eligible-refund"
    )
    assert "refund for ORD-1001 has been issued" in results[0].answer
    assert results[0].failures["outcome_label"] == "outcome 'resolved', want 'refunded'"
