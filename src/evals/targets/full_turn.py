from __future__ import annotations

from evals.contracts import RunContext, TargetResult
from evals.targets._agent_run import run_agent
from evals.targets._shop import ShopInput

NAME = "full_turn"
USES_AGENT_SETTINGS = True
TOOLS = ("lookup_order", "read_policy", "issue_refund")
USES_MODEL = True


class Input(ShopInput):
    prompt: str


def invoke(case_input: Input, ctx: RunContext) -> TargetResult:
    return run_agent([case_input.prompt], case_input, ctx)
