from __future__ import annotations

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import SystemMessage


def _model_with_tools_bound(model: BaseChatModel, tools: list) -> BaseChatModel:
    return model.bind_tools(tools) if tools else model


def call_model(state: dict, model: BaseChatModel, system_text: str, tools: list) -> dict:
    bound_model = _model_with_tools_bound(model, tools)
    reply = bound_model.invoke([SystemMessage(content=system_text), *state["messages"]])
    return {"messages": [reply]}
