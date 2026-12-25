"""Template target copied by `just new target <name>`.

Required attributes:
- NAME: value cases use in `target:`
- Input: pydantic subclass of TargetInput or FixtureInput
- USES_AGENT_SETTINGS: True if per-case `agent:` overrides apply
- TOOLS: tuple of allowed tool names, or None to use the active agent's tools
- USES_MODEL: True if the target calls a model (False runs without an API key)
- invoke(case_input, ctx) -> TargetResult
"""

from __future__ import annotations

from evals.contracts import FixtureInput, RunContext, TargetResult

NAME = "shouting_customer_example"
USES_AGENT_SETTINGS = True
TOOLS = None
USES_MODEL = True


class Input(FixtureInput):
    prompt: str


def invoke(case_input: Input, ctx: RunContext) -> TargetResult:
    return ctx.spec.run_turns([case_input.prompt.upper()], case_input.fixtures, ctx)
