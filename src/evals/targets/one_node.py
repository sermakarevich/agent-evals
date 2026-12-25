from __future__ import annotations

from pydantic import Field

from evals.contracts import FixtureInput, RunContext, StrictModel, TargetResult

NAME = "one_node"
USES_AGENT_SETTINGS = True
TOOLS = None
USES_MODEL = True


class ToolAlreadyCalled(StrictModel):
    tool: str = Field(min_length=1)
    args: dict = Field(default_factory=dict)


class Input(FixtureInput):
    prompt: str
    tools_already_called: list[ToolAlreadyCalled] = Field(default_factory=list)


def invoke(case_input: Input, ctx: RunContext) -> TargetResult:
    prior = [call.model_dump() for call in case_input.tools_already_called]
    return ctx.spec.run_node(case_input.prompt, prior, case_input.fixtures, ctx)
