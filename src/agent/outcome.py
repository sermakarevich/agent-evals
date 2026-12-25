from __future__ import annotations

from typing import Literal

OutcomeStatus = Literal["acted", "resolved", "error"]
OUTCOMES: tuple[str, ...] = ("acted", "resolved", "error")


def classify_outcome(answer: str, actions: list[dict]) -> OutcomeStatus:
    if actions:
        return "acted"
    if not answer.strip():
        return "error"
    return "resolved"
