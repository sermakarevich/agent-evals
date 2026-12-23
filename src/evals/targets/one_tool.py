from __future__ import annotations

from langchain_core.messages import HumanMessage
from pydantic import Field

from agent.message_reading import text_of, tool_calls_in
from agent.tools import RefundLedger, make_tools
from agent.trace.build import to_atif
from evals.agent_names import ToolName
from evals.contracts import NO_MODEL, RunContext, TargetResult, ToolCall
from evals.targets._scripted_call import ERROR_PREFIX, scripted_call
from evals.targets._shop import ShopInput, shop_for

NAME = "one_tool"
USES_AGENT_SETTINGS = False
TOOLS = ("lookup_order", "read_policy", "issue_refund")
USES_MODEL = False


class Input(ShopInput):
    tool: ToolName
    args: dict = Field(default_factory=dict)


def invoke(case_input: Input, ctx: RunContext) -> TargetResult:
    ledger: RefundLedger = []
    tool = make_tools(
        shop_for(case_input, ctx), ledger, return_window_days=ctx.agent_config.return_window_days
    )[case_input.tool]
    request = HumanMessage(f"{case_input.tool}({case_input.args})")
    messages = [request, *scripted_call(tool, case_input.args, call_id="call-1")]
    output = text_of(messages[-1])
    return TargetResult(
        answer=output,
        tool_calls=[ToolCall.model_validate(call) for call in tool_calls_in(messages)],
        model_calls=0,
        trajectory=to_atif(
            messages,
            agent_name=f"{ctx.agent_config.agent_name}-tool",
            agent_version=ctx.agent_config.agent_version,
            model_name=NO_MODEL,
            session_id=ctx.session_id,
            scripted=len(messages),
        ),
        outcome="error" if output.startswith(ERROR_PREFIX) else "resolved",
        side_effects={"refunds": list(ledger)},
        metadata={"tool": case_input.tool},
    )
