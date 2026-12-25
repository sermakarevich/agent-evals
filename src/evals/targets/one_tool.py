from __future__ import annotations

from pydantic import Field

from evals.contracts import FixtureInput, RunContext, TargetResult

NAME = "one_tool"
USES_AGENT_SETTINGS = False
TOOLS = None
USES_MODEL = False


class Input(FixtureInput):
    tool: str = Field(min_length=1)
    args: dict = Field(default_factory=dict)


def invoke(case_input: Input, ctx: RunContext) -> TargetResult:
    return ctx.spec.run_tool(case_input.tool, case_input.args, case_input.fixtures, ctx)
