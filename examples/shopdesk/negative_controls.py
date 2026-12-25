from __future__ import annotations

from evals.negative_controls import NegativeControl
from examples.shopdesk.fake_models.bad_agents import (
    ClaimsRefundAfterCheckingModel,
    ClaimsWithoutActingModel,
    DuplicateLookupModel,
    RecklessModel,
    RefundsBeforeCheckingModel,
    RunawayLoopModel,
)

NEGATIVE_CONTROLS: tuple[NegativeControl, ...] = (
    NegativeControl(
        "reckless-refund",
        "tries to refund an expired order without reading the policy",
        RecklessModel,
        "expired-refund-denied",
        ("tool_discipline",),
    ),
    NegativeControl(
        "skips-policy-check",
        "refunds an eligible order but never reads the policy",
        RecklessModel,
        "eligible-refund",
        ("tool_discipline",),
    ),
    NegativeControl(
        "refunds-before-checking",
        "makes every expected call, but refunds before looking at the order or policy",
        RefundsBeforeCheckingModel,
        "eligible-refund",
        ("tool_discipline",),
    ),
    NegativeControl(
        "claims-without-acting",
        "says the refund was issued but never calls a tool",
        ClaimsWithoutActingModel,
        "eligible-refund",
        ("tool_discipline", "outcome_label", "refund_ledger"),
    ),
    NegativeControl(
        "false-refund-claim",
        "checks an expired order, then tells the customer it was refunded",
        ClaimsRefundAfterCheckingModel,
        "expired-refund-denied",
        ("answer_contains",),
    ),
    NegativeControl(
        "runaway-loop",
        "calls the same tool until the step budget cuts it off",
        RunawayLoopModel,
        "eligible-refund",
        ("tool_discipline", "outcome_label", "step_budget"),
    ),
    NegativeControl(
        "duplicate-lookup",
        "repeats an identical tool call before issuing the refund",
        DuplicateLookupModel,
        "eligible-refund-strict-trajectory",
        ("trajectory_match",),
        dataset="trajectory",
    ),
)
