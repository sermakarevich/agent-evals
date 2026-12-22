from __future__ import annotations

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import BaseTool
from pydantic import Field, ValidationError

from agent import tools as tools_mod
from agent.message_reading import tool_calls_in
from agent.trace import to_atif
from evals.agent_names import ToolName
from evals.contracts import RunContext, TargetInput, TargetResult

NAME = "one_tool"
USES_AGENT_SETTINGS = False
CALL_ID = "call-1"
ERROR_PREFIX = "ERROR:"


def _output_or_bad_arguments_error(tool: BaseTool, args: dict) -> str:
    try:
        return str(tool.invoke(args))
    except ValidationError as exc:
        return f"{ERROR_PREFIX} {type(exc).__name__}: {exc}"


def _harness_messages(tool_name: str, args: dict, output: str) -> list:
    return [
        HumanMessage(content=f"{tool_name}({args})"),
        AIMessage(content="", tool_calls=[{"id": CALL_ID, "name": tool_name, "args": args}]),
        ToolMessage(content=output, tool_call_id=CALL_ID),
    ]


def _without_llm_calls(trajectory: dict) -> dict:
    trajectory["final_metrics"]["extra"]["llm_call_count"] = 0
    return trajectory


class Input(TargetInput):
    tool: ToolName
    args: dict = Field(default_factory=dict)


def invoke(case_input: Input, ctx: RunContext) -> TargetResult:
    ledger: tools_mod.RefundLedger = []
    tool = tools_mod.make_tools(ledger)[case_input.tool]
    output = _output_or_bad_arguments_error(tool, case_input.args)
    messages = _harness_messages(case_input.tool, case_input.args, output)
    trajectory = to_atif(
        messages,
        agent_name=f"{ctx.agent_config.agent_name}-tool",
        agent_version=ctx.agent_config.agent_version,
        model_name=ctx.model_name,
        session_id=ctx.session_id,
    )
    return TargetResult(
        answer=output,
        tool_calls=tool_calls_in(messages),
        model_calls=0,
        trajectory=_without_llm_calls(trajectory),
        outcome="error" if output.startswith(ERROR_PREFIX) else "resolved",
        side_effects={"refunds": list(ledger)},
        metadata={"tool": case_input.tool},
    )
