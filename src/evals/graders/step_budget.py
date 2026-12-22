from __future__ import annotations

from pydantic import PositiveInt

from evals.contracts import Case, Grade, GraderSettings, RunContext, TargetResult
from evals.graders._grade import pass_or_fail

NAME = "step_budget"


class Settings(GraderSettings):
    max_steps: PositiveInt  # most model calls a good run needs; keep it below the agent's own cap


def grade(settings: Settings, case: Case, result: TargetResult, ctx: RunContext) -> Grade:
    limit = settings.max_steps
    over = result.model_calls > limit
    failure = f"made {result.model_calls} model calls (limit {limit})" if over else ""
    return pass_or_fail(NAME, failure, {"model_calls": result.model_calls, "limit": limit})
