from __future__ import annotations

from evals.contracts import Case, Grade, GraderSettings, RunContext, TargetResult
from evals.graders._grade import pass_or_fail

NAME = "ticket_ledger"
USES_JUDGE = False


class Settings(GraderSettings):
    created_categories: list[str]


def grade(settings: Settings, case: Case, result: TargetResult, ctx: RunContext) -> Grade:
    if "tickets" not in result.side_effects:
        return pass_or_fail(NAME, f"target {case.target!r} does not report tickets")
    want = sorted(cat.lower() for cat in settings.created_categories)
    got = sorted(entry["category"].lower() for entry in result.side_effects["tickets"])
    failure = "" if got == want else f"tickets created {got}, want {want}"
    return pass_or_fail(NAME, failure, {"created_categories": got})
