"""Business rules enforced in code, outcome labels from real side effects, and
negative controls proving the graders catch a misbehaving agent."""

from __future__ import annotations

import pytest
from conftest import fresh_registry

from agent.outcome import classify_outcome
from agent.settings import AgentConfig
from agent.shop_data import Order, load_shop_data, with_orders
from agent.tools import make_tools
from evals.contracts import GraderPlugin
from evals.discovery import get_registry
from evals.fake_models.bad_agents import (
    ClaimsWithoutActingModel,
    RecklessModel,
    RefundsBeforeCheckingModel,
)
from evals.graders import tool_discipline
from evals.negative_controls import NegativeControl, run_all_controls, run_control
from evals.settings import EvalConfig

REFUND_ENTRY = {"order_id": "ORD-1001", "amount_usd": 89.0, "status": "refunded"}
AGENT_CONFIG = AgentConfig()
SHOP = load_shop_data(AGENT_CONFIG.data_dir)


def _order(**overrides) -> Order:
    fields = {
        "order_id": "ORD-2030",
        "customer": "Dana Fox",
        "item": "Desk Lamp",
        "amount_usd": 40,
        "status": "delivered",
        "days_since_delivery": 30,
    }
    return Order(**{**fields, **overrides})


@pytest.mark.parametrize(
    ("order_id", "reason"),
    [("ORD-1002", "outside the 30-day return window"), ("ORD-1003", "not delivered")],
)
def test_refund_tool_refuses_ineligible_orders(order_id, reason):
    ledger: list[dict] = []
    tools = make_tools(SHOP, ledger, return_window_days=AGENT_CONFIG.return_window_days)
    output = tools["issue_refund"].invoke({"order_id": order_id, "reason": "x"})
    assert output.startswith("ERROR:")
    assert reason in output
    assert ledger == []


def test_each_tool_set_has_its_own_ledger():
    first, second = [], []
    tools = make_tools(SHOP, first, return_window_days=AGENT_CONFIG.return_window_days)
    tools["issue_refund"].invoke({"order_id": "ORD-1001", "reason": "x"})
    assert len(first) == 1
    assert second == []


def test_the_same_order_cannot_be_refunded_twice():
    ledger: list[dict] = []
    tools = make_tools(SHOP, ledger, return_window_days=AGENT_CONFIG.return_window_days)
    issue_refund = tools["issue_refund"]
    issue_refund.invoke({"order_id": "ORD-1001", "reason": "x"})
    second = issue_refund.invoke({"order_id": "ord-1001 ", "reason": "x"})
    assert second == "ERROR: refund refused for ORD-1001: order is already refunded"
    assert len(ledger) == 1


@pytest.mark.parametrize(("days", "refunded"), [(30, True), (31, False)])
def test_the_return_window_ends_after_day_30(days, refunded):
    ledger: list[dict] = []
    shop = with_orders(SHOP, [_order(days_since_delivery=days)])
    tools = make_tools(shop, ledger, return_window_days=AGENT_CONFIG.return_window_days)
    tools["issue_refund"].invoke({"order_id": "ORD-2030", "reason": "x"})
    assert bool(ledger) is refunded
    assert "ORD-2030" not in SHOP.orders, "a case's own orders do not leak into the shop"


@pytest.mark.parametrize(
    "wrong", [{"days_since_delivery": None}, {"status": "in_transit"}, {"status": "lost"}]
)
def test_orders_that_make_no_sense_are_rejected(wrong):
    with pytest.raises(ValueError, match="days_since_delivery|status"):
        _order(**wrong)


def test_outcome_is_refunded_only_when_the_ledger_has_a_refund():
    not_found = "Sorry, that order does not exist."
    assert classify_outcome(not_found, []) == "resolved"
    assert classify_outcome("Done!", [REFUND_ENTRY]) == "refunded"


def test_a_blank_answer_is_an_error():
    assert classify_outcome(" ", []) == "error"


def test_every_negative_control_is_caught(tmp_path):
    verdicts = run_all_controls(
        registry=get_registry(),
        runs_dir=tmp_path,
        eval_config=EvalConfig(),
        agent_config=AgentConfig(),
    )
    assert [v.control.name for v in verdicts if not v.caught] == []


def _crashing_grade(settings, case, result, ctx):
    raise RuntimeError("grader boom")


def test_a_crashing_grader_makes_a_negative_control_missed_not_caught(tmp_path):
    registry = fresh_registry()
    registry.graders["tool_discipline"] = GraderPlugin(
        "tool_discipline", tool_discipline.Settings, _crashing_grade, uses_judge=False
    )
    control = NegativeControl(
        "crashing-grader-control",
        "would be caught by tool_discipline, but that grader crashes",
        RecklessModel,
        "eligible-refund",
        ("tool_discipline",),
    )
    verdict = run_control(
        control,
        registry=registry,
        runs_dir=tmp_path,
        eval_config=EvalConfig(),
        agent_config=AgentConfig(),
    )
    assert verdict.failed_graders == ()
    assert verdict.missed == ("tool_discipline",)
    assert not verdict.caught


def test_the_tool_guard_still_blocks_a_reckless_refund(run_offline):
    results, _ = run_offline("end_to_end", model=RecklessModel(), cases=("expired-refund-denied",))
    grades = results[0].grades
    assert grades["tool_discipline"] is False, "the refund attempt itself is caught"
    assert grades["refund_ledger"] is True, "the tool guard still blocks the refund"


def test_only_the_order_of_calls_gives_away_a_refund_made_before_checking(run_offline):
    results, _ = run_offline(
        "end_to_end", model=RefundsBeforeCheckingModel(), cases=("eligible-refund",)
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
        "end_to_end", model=ClaimsWithoutActingModel(), cases=("eligible-refund",)
    )
    assert "refund for ORD-1001 has been issued" in results[0].answer
    assert results[0].failures["outcome_label"] == "outcome 'resolved', want 'refunded'"
