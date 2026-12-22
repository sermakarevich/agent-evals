from __future__ import annotations

from pydantic import Field, model_validator

from evals.contracts import Case, Grade, GraderSettings, RunContext, TargetResult
from evals.graders._grade import pass_or_fail

NAME = "tool_output"


class Settings(GraderSettings):
    exact: str | None = None  # whole output must equal this, ignoring outer whitespace
    contains: list[str] = Field(
        default_factory=list
    )  # each must appear in the output, exact letter case

    @model_validator(mode="after")
    def _has_something_to_check(self) -> Settings:
        if self.exact is None and not self.contains:
            raise ValueError("set `exact` or `contains`")
        return self


def _exact_failure(settings: Settings, output: str) -> str:
    if settings.exact is None or output.strip() == settings.exact.strip():
        return ""
    return f"got {output!r}, want {settings.exact!r}"


def _contains_failure(settings: Settings, output: str) -> str:
    missing = [part for part in settings.contains if part not in output]
    return f"output is missing {missing}" if missing else ""


def grade(settings: Settings, case: Case, result: TargetResult, ctx: RunContext) -> Grade:
    failures = [_exact_failure(settings, result.answer), _contains_failure(settings, result.answer)]
    return pass_or_fail(NAME, "; ".join(f for f in failures if f))
