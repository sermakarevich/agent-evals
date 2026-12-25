from __future__ import annotations

from pydantic import Field, PositiveInt, model_validator

from evals.contracts import CheckSettings, Grade, RunResult
from evals.reporting.stability import suite_stability

NAME = "min_stability"


class Settings(CheckSettings):
    min_pass_pow_k: float | None = Field(default=None, ge=0.0, le=1.0)
    max_flaky_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    min_tool_consistency: float | None = Field(default=None, ge=0.0, le=1.0)
    min_repeats: PositiveInt = 2

    @model_validator(mode="after")
    def _has_threshold(self) -> Settings:
        if (
            self.min_pass_pow_k is None
            and self.max_flaky_rate is None
            and self.min_tool_consistency is None
        ):
            raise ValueError(
                "set at least one of min_pass_pow_k, max_flaky_rate, min_tool_consistency"
            )
        return self


def check(results: list[RunResult], params: Settings) -> Grade:
    summary = suite_stability(results)
    details = {
        **summary.to_dict(),
        "min_pass_pow_k": params.min_pass_pow_k,
        "max_flaky_rate": params.max_flaky_rate,
        "min_tool_consistency": params.min_tool_consistency,
        "required_min_repeats": params.min_repeats,
    }
    if summary.cases == 0:
        return Grade(NAME, False, 0.0, "no cases ran: stability is undefined", details)
    failures: list[str] = []
    if summary.min_repeats < params.min_repeats:
        failures.append(
            f"ran only {summary.min_repeats} repeat(s) per case (need at least {params.min_repeats})"
        )
    if params.min_pass_pow_k is not None and summary.pass_pow_k < params.min_pass_pow_k:
        failures.append(
            f"pass^{summary.repeats} {summary.pass_pow_k:.0%} is below minimum "
            f"{params.min_pass_pow_k:.0%}"
        )
    if params.max_flaky_rate is not None and summary.flaky_rate > params.max_flaky_rate:
        failures.append(
            f"flaky rate {summary.flaky_rate:.0%} exceeds maximum {params.max_flaky_rate:.0%}"
        )
    if (
        params.min_tool_consistency is not None
        and summary.tool_consistency_rate < params.min_tool_consistency
    ):
        failures.append(
            f"tool consistency {summary.tool_consistency_rate:.0%} is below minimum "
            f"{params.min_tool_consistency:.0%}"
        )
    return Grade(NAME, not failures, summary.pass_pow_k, "; ".join(failures), details)
