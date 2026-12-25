from __future__ import annotations

from evals.contracts import FixtureInput, RunContext, TargetResult

NAME = "full_turn"
USES_AGENT_SETTINGS = True
TOOLS = None
USES_MODEL = True


class Input(FixtureInput):
    prompt: str


def invoke(case_input: Input, ctx: RunContext) -> TargetResult:
    return ctx.spec.run_turns([case_input.prompt], case_input.fixtures, ctx)
