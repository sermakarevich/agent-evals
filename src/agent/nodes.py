from __future__ import annotations

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import SystemMessage


def call_model(state: dict, model: BaseChatModel, system_text: str, tools: list) -> dict:
    bound = model.bind_tools(tools) if tools else model
    reply = bound.invoke([SystemMessage(content=system_text), *state["messages"]])
    return {"messages": [reply]}
