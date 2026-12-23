"""EXTENSION PLACEHOLDER: a working example target (eval level) to copy.

Create your own with `just new target <name>` (copies this file and renames it).
This one runs the whole agent for a customer who types in capital letters.

A target module defines six things:

- `NAME`: the value cases use in `target:`.
- `Input`: a pydantic model of `case.input`. Unknown or missing keys fail on load.
  Subclass `ShopInput` to let cases bring their own `orders:`, or `TargetInput`
  when your target does not read the shop's data.
- `USES_AGENT_SETTINGS`: True when the target runs the agent, so a case's
  `agent:` block (system_version, toolset, max_steps) applies. It reaches you
  already merged into `ctx`.
- `invoke(case_input, ctx) -> TargetResult`. `run_agent` builds the result for
  you when you run the agent. For anything else, build it yourself like
  one_tool.py does: a trace from `agent.trace.build.to_atif` (so `atif_valid`
  works), typed `tool_calls` converted from `agent.message_reading` dicts
  via `ToolCall.model_validate(...)`, and `side_effects` for
  anything the run changed in the outside world (records written, refunds
  issued), so graders can check it. Leave out what your target cannot know:
  `outcome_label` and `refund_ledger` then fail with a clear reason instead of
  passing on made-up data.
- `TOOLS`: the tools a run can call, e.g.
  `TOOLS = ("lookup_order", "read_policy", "issue_refund")`. Graders may name
  only these.
- `USES_MODEL`: `True` when the target calls the model; `False` when it never
  does, so its cases run without an API key.

Files starting with '_' are not discovered. `just list` shows every target and
its input fields.
"""

from __future__ import annotations

from evals.contracts import RunContext, TargetResult
from evals.targets._agent_run import run_agent
from evals.targets._shop import ShopInput

NAME = "shouting_customer_example"
USES_AGENT_SETTINGS = True
TOOLS = ("lookup_order", "read_policy", "issue_refund")
USES_MODEL = True


class Input(ShopInput):
    prompt: str


def invoke(case_input: Input, ctx: RunContext) -> TargetResult:
    return run_agent([case_input.prompt.upper()], case_input, ctx)
