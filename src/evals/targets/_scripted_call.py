from __future__ import annotations

from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from langchain_core.tools import BaseTool
from pydantic import ValidationError

ERROR_PREFIX = "ERROR:"


def _output_or_bad_arguments_error(tool: BaseTool, args: dict) -> str:
    try:
        return str(tool.invoke(args))
    except ValidationError as exc:
        return f"{ERROR_PREFIX} {type(exc).__name__}: {exc}"


def scripted_call(tool: BaseTool, args: dict, *, call_id: str) -> list[BaseMessage]:
    output = _output_or_bad_arguments_error(tool, args)
    return [
        AIMessage(content="", tool_calls=[{"id": call_id, "name": tool.name, "args": args}]),
        ToolMessage(content=output, name=tool.name, tool_call_id=call_id),
    ]
