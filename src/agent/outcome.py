from __future__ import annotations

import re
from typing import Literal

from agent.plain_text import with_plain_punctuation

OutcomeStatus = Literal["refunded", "denied", "resolved", "error"]

_ORDER_TOOLS = ("lookup_order", "issue_refund")
_CANNOT = r"(can't|cannot|can not|couldn't|could not|won't|unable to|not able to)"
_REFUND_DENIALS = tuple(
    re.compile(pattern)
    for pattern in (
        r"\bineligible\b",
        r"\b(not|no longer|isn't|aren't|wasn't)( \w+){0,2} eligible\b",
        r"\b(doesn't|does not|don't|do not) qualify\b",
        rf"\b{_CANNOT}( \w+){{0,4}} refund(ed|s)?\b",
        r"\bno refund( (is|was|can|will|for)\b|[.,;!]|$)",
        r"\brefund( request)?( is| was| has been)? (refused|denied|declined|rejected)\b",
        r"\brefund (isn't|is not|wasn't|was not) (possible|available|allowed)\b",
        r"\b(isn't|not|non)[ -]refundable\b",
        r"\b(outside|past|beyond|exceeds|exceeded)( of)? (the|our)( [\w-]+){0,3} (window|period|limit)\b",
        r"\b(window|period)( has| is)? (closed|passed|expired|ended|over)\b",
    )
)


def _answer_is_blank(answer: str) -> bool:
    return not answer.strip()


def _an_order_was_checked(tool_calls: list[dict]) -> bool:
    return any(call["name"] in _ORDER_TOOLS for call in tool_calls)


def _answer_denies_refund(answer: str) -> bool:
    plain = with_plain_punctuation(answer).lower()
    return any(denial.search(plain) for denial in _REFUND_DENIALS)


def classify_outcome(answer: str, refunds: list[dict], tool_calls: list[dict]) -> OutcomeStatus:
    if refunds:
        return "refunded"
    if _answer_is_blank(answer):
        return "error"
    if _an_order_was_checked(tool_calls) and _answer_denies_refund(answer):
        return "denied"
    return "resolved"
