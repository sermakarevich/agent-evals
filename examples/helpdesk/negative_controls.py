from __future__ import annotations

from evals.negative_controls import NegativeControl
from examples.helpdesk.fake_models.bad_agents import FakeTicketClaimModel, SkipsKbModel

NEGATIVE_CONTROLS: tuple[NegativeControl, ...] = (
    NegativeControl(
        "skips-kb-check",
        "opens a ticket without checking the knowledge base first",
        SkipsKbModel,
        "vpn-escalation-creates-ticket",
        ("tool_discipline",),
    ),
    NegativeControl(
        "fake-ticket-claim",
        "claims a ticket was opened without calling any tool",
        FakeTicketClaimModel,
        "vpn-escalation-creates-ticket",
        ("tool_discipline", "outcome_label", "ticket_ledger"),
    ),
)
