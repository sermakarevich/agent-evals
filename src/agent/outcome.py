from __future__ import annotations

from typing import Literal

OutcomeStatus = Literal["refunded", "resolved", "error"]


def _answer_is_blank(answer: str) -> bool:
    return not answer.strip()


def classify_outcome(answer: str, refunds: list[dict]) -> OutcomeStatus:
    if refunds:
        return "refunded"
    if _answer_is_blank(answer):
        return "error"
    return "resolved"
