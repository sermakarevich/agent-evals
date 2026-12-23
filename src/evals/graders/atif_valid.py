from __future__ import annotations

from agent.trace.check import validate_atif
from evals.contracts import Case, Grade, GraderSettings, RunContext, TargetResult
from evals.graders._grade import pass_or_fail

NAME = "atif_valid"
USES_JUDGE = False


class Settings(GraderSettings):
    pass


def grade(settings: Settings, case: Case, result: TargetResult, ctx: RunContext) -> Grade:
    return pass_or_fail(NAME, "; ".join(validate_atif(result.trajectory)))
