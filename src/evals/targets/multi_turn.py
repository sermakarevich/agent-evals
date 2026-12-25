from __future__ import annotations

from pydantic import Field

from evals.contracts import FixtureInput, RunContext, TargetResult

NAME = "multi_turn"
USES_AGENT_SETTINGS = True
TOOLS = None
USES_MODEL = True


class Input(FixtureInput):
    turns: list[str] = Field(min_length=1)


def invoke(case_input: Input, ctx: RunContext) -> TargetResult:
    return ctx.spec.run_turns(case_input.turns, case_input.fixtures, ctx)
