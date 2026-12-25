from __future__ import annotations

from typing import Literal

OutcomeStatus = Literal["ticket_created", "resolved", "error"]
OUTCOMES: tuple[str, ...] = ("ticket_created", "resolved", "error")


def classify_outcome(answer: str, tickets: list[dict]) -> OutcomeStatus:
    if tickets:
        return "ticket_created"
    if not answer.strip():
        return "error"
    return "resolved"
