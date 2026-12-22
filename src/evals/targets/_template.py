"""EXTENSION PLACEHOLDER: a working example target (eval level) to copy.

Create your own with `just new target <name>` (copies this file and renames it).
A target module defines exactly four things:

- `NAME`: the value cases use in `target:`.
- `Input`: a pydantic model of `case.input`. Unknown or missing keys fail on load.
- `USES_AGENT_SETTINGS`: True when the target runs the agent, so a case's
  `agent:` block (system_version, toolset, max_steps) applies. It reaches you
  already merged into `ctx`.
- `invoke(case_input, ctx) -> TargetResult`. Return a valid ATIF trajectory
  (build it with `agent.trace.to_atif`) so `atif_valid` and `step_budget` work
  unchanged. Get `tool_calls` and `model_calls` from `agent.message_reading`.
  Put anything the run changed in the outside world (records written, refunds
  issued) in `side_effects` so graders can check it. Leave out what your target
  cannot know: `outcome_label` and `refund_ledger` then fail with a clear
  reason instead of passing on made-up data.

Files starting with '_' are not discovered. `just list` shows every target and
its input fields.
"""

from __future__ import annotations

from langchain_core.messages import AIMessage, HumanMessage

from agent.trace import to_atif
from evals.contracts import RunContext, TargetInput, TargetResult

NAME = "multi_turn_example"
USES_AGENT_SETTINGS = False


class Input(TargetInput):
    turns: list[str]


def _echo_conversation(turns: list[str]) -> list:
    return [
        message for turn in turns for message in (HumanMessage(turn), AIMessage(f"echo: {turn}"))
    ]


def invoke(case_input: Input, ctx: RunContext) -> TargetResult:
    messages = _echo_conversation(case_input.turns)
    trajectory = to_atif(
        messages,
        agent_name=NAME,
        agent_version="0.1.0",
        model_name=ctx.model_name,
        session_id=ctx.session_id,
    )
    return TargetResult(
        answer=str(messages[-1].content) if messages else "",
        tool_calls=[],
        model_calls=0,
        trajectory=trajectory,
    )
