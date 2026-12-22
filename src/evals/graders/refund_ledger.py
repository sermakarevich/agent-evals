from __future__ import annotations

from evals.contracts import Case, Grade, GraderSettings, RunContext, TargetResult
from evals.graders._grade import pass_or_fail

NAME = "refund_ledger"


class Settings(GraderSettings):
    refunded_orders: list[str]  # exactly these orders were refunded; [] means none


def _refunded_order_ids(result: TargetResult) -> list[str]:
    return sorted(entry["order_id"] for entry in result.side_effects["refunds"])


def grade(settings: Settings, case: Case, result: TargetResult, ctx: RunContext) -> Grade:
    if "refunds" not in result.side_effects:
        return pass_or_fail(NAME, f"target {case.target!r} does not report refunds")
    want = sorted(order_id.upper() for order_id in settings.refunded_orders)
    got = _refunded_order_ids(result)
    failure = "" if got == want else f"ledger refunded {got}, want {want}"
    return pass_or_fail(NAME, failure, {"refunded_orders": got})
