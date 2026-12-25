from __future__ import annotations

from pydantic import Field

from evals.contracts import Case, Grade, GraderSettings, RunContext, TargetResult
from evals.graders._grade import pass_or_fail

NAME = "outcome_label"
USES_JUDGE = False


class Settings(GraderSettings):
    outcome: str = Field(min_length=1)


def grade(settings: Settings, case: Case, result: TargetResult, ctx: RunContext) -> Grade:
    if result.outcome is None:
        return pass_or_fail(NAME, f"target {case.target!r} does not label outcomes")
    wrong = result.outcome != settings.outcome
    return pass_or_fail(
        NAME, f"outcome {result.outcome!r}, want {settings.outcome!r}" if wrong else ""
    )
