from __future__ import annotations

from pydantic import Field

from evals.contracts import RunContext, TargetResult
from evals.targets._agent_run import run_agent
from evals.targets._shop import ShopInput

NAME = "multi_turn"
USES_AGENT_SETTINGS = True


class Input(ShopInput):
    turns: list[str] = Field(min_length=1)  # what the customer says, one message per turn


def invoke(case_input: Input, ctx: RunContext) -> TargetResult:
    return run_agent(case_input.turns, case_input, ctx)
