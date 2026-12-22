from __future__ import annotations

from langchain_core.messages import HumanMessage

from agent import nodes as nodes_mod
from agent import state as state_mod
from agent import tools as tools_mod
from agent.message_reading import model_calls_in, text_of, tool_calls_in
from agent.trace import to_atif
from evals.contracts import RunContext, TargetInput, TargetResult

NAME = "one_node"
USES_AGENT_SETTINGS = True


class Input(TargetInput):
    prompt: str


def invoke(case_input: Input, ctx: RunContext) -> TargetResult:
    system_text = state_mod.make_system(ctx.system_version)
    tools = tools_mod.resolve_tools(ctx.toolset, ledger=[])
    user_msg = HumanMessage(content=case_input.prompt)
    reply = nodes_mod.call_model({"messages": [user_msg]}, ctx.model, system_text, tools)
    msg = reply["messages"][0]
    messages = [user_msg, msg]
    trajectory = to_atif(
        messages,
        agent_name=f"{ctx.agent_config.agent_name}-node",
        agent_version=ctx.agent_config.agent_version,
        model_name=ctx.model_name,
        session_id=ctx.session_id,
    )
    return TargetResult(
        answer=text_of(msg),
        tool_calls=tool_calls_in(messages),
        model_calls=model_calls_in(messages),
        trajectory=trajectory,
        metadata={"system_version": ctx.system_version, "toolset": ctx.toolset},
    )
