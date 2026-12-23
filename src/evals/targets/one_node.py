from __future__ import annotations

from langchain_core.messages import BaseMessage, HumanMessage
from pydantic import Field

from agent.message_reading import text_of, tool_calls_in
from agent.nodes import call_model
from agent.prompts.loader import load_prompt
from agent.shop_data import ShopData
from agent.tools import make_tools, resolve_tools
from agent.trace.build import to_atif
from evals.agent_names import ToolName
from evals.contracts import RunContext, StrictModel, TargetResult, ToolCall
from evals.targets._scripted_call import scripted_call
from evals.targets._shop import ShopInput, shop_for

NAME = "one_node"
USES_AGENT_SETTINGS = True
TOOLS = ("lookup_order", "read_policy", "issue_refund")
USES_MODEL = True


class ToolAlreadyCalled(StrictModel):
    tool: ToolName
    args: dict = Field(default_factory=dict)


class Input(ShopInput):
    prompt: str
    tools_already_called: list[ToolAlreadyCalled] = Field(default_factory=list)


def _conversation_so_far(
    case_input: Input, shop: ShopData, return_window_days: int
) -> list[BaseMessage]:
    tools = make_tools(shop, ledger=[], return_window_days=return_window_days)
    calls = [
        message
        for number, call in enumerate(case_input.tools_already_called, start=1)
        for message in scripted_call(tools[call.tool], call.args, call_id=f"scripted-{number}")
    ]
    return [HumanMessage(case_input.prompt), *calls]


def invoke(case_input: Input, ctx: RunContext) -> TargetResult:
    shop = shop_for(case_input, ctx)
    so_far = _conversation_so_far(case_input, shop, ctx.agent_config.return_window_days)
    tools = resolve_tools(
        ctx.toolset, shop, ledger=[], return_window_days=ctx.agent_config.return_window_days
    )
    system_text = load_prompt("system", ctx.system_version)
    [reply] = call_model({"messages": so_far}, ctx.model, system_text, tools)["messages"]
    return TargetResult(
        answer=text_of(reply),
        tool_calls=[ToolCall.model_validate(call) for call in tool_calls_in([reply])],
        model_calls=1,
        trajectory=to_atif(
            [*so_far, reply],
            agent_name=f"{ctx.agent_config.agent_name}-node",
            agent_version=ctx.agent_config.agent_version,
            model_name=ctx.model_name,
            session_id=ctx.session_id,
            scripted=len(so_far),
        ),
        metadata={"system_version": ctx.system_version, "toolset": ctx.toolset},
    )
