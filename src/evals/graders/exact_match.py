from __future__ import annotations

from evals.contracts import Case, Grade, GraderSettings, RunContext, TargetResult
from evals.graders._grade import pass_or_fail

NAME = "exact_match"
USES_JUDGE = False


class Settings(GraderSettings):
    answer: str


def _normalized(text: str) -> str:
    return text.strip().lower()


def grade(settings: Settings, case: Case, result: TargetResult, ctx: RunContext) -> Grade:
    same = _normalized(result.answer) == _normalized(settings.answer)
    return pass_or_fail(NAME, "" if same else f"got {result.answer!r}, want {settings.answer!r}")
