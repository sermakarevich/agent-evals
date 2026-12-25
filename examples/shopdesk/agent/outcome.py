from __future__ import annotations

from typing import Literal

OutcomeStatus = Literal["refunded", "resolved", "error"]
OUTCOMES: tuple[str, ...] = ("refunded", "resolved", "error")


def classify_outcome(answer: str, refunds: list[dict]) -> OutcomeStatus:
    if refunds:
        return "refunded"
    if not answer.strip():
        return "error"
    return "resolved"
