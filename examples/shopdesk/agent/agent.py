from __future__ import annotations

import time
from dataclasses import dataclass

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from examples.shopdesk.agent.nodes import call_model
from examples.shopdesk.agent.outcome import OutcomeStatus, classify_outcome
from examples.shopdesk.agent.prompts.loader import load_prompt
from examples.shopdesk.agent.shop_data import ShopData
from examples.shopdesk.agent.tools import DEFAULT_RETURN_WINDOW_DAYS, RefundLedger, resolve_tools

_MIN_RECURSION_LIMIT = 12
_RECURSION_STEPS_MULTIPLIER = 3
_RECURSION_STEPS_MARGIN = 4


@dataclass(frozen=True)
class ShopDeskRun:
    messages: list[BaseMessage]
    answer: str
    outcome: OutcomeStatus
    refunds: list[dict]
    elapsed_ms: int


def _calls_this_turn(messages: list[BaseMessage]) -> int:
    positions = [i for i, msg in enumerate(messages) if isinstance(msg, HumanMessage)]
    turn_messages = messages[positions[-1] :]
    return sum(isinstance(msg, AIMessage) for msg in turn_messages)


def _final_answer(messages: list[BaseMessage]) -> str:
    replies = [msg for msg in messages if isinstance(msg, AIMessage)]
    if not replies or replies[-1].tool_calls:
        return ""
    return str(replies[-1].text)


def build_graph(
    model: BaseChatModel, system_text: str, tools: list, max_steps: int
) -> CompiledStateGraph:
    def _call(state: MessagesState) -> dict:
        tools_now = [] if _calls_this_turn(state["messages"]) + 1 >= max_steps else tools
        return call_model(state, model, system_text, tools_now)

    def _route(state: MessagesState) -> str:
        if _calls_this_turn(state["messages"]) >= max_steps:
            return END
        return tools_condition(state)

    graph = StateGraph(MessagesState)
    graph.add_node("call_model", _call)
    graph.add_node("tools", ToolNode(tools))
    graph.add_edge(START, "call_model")
    graph.add_conditional_edges("call_model", _route, {"tools": "tools", END: END})
    graph.add_edge("tools", "call_model")
    return graph.compile()


def run(
    turns: list[str],
    model: BaseChatModel,
    *,
    shop: ShopData,
    system_version: str = "v1",
    toolset: str = "full",
    max_steps: int = 6,
    return_window_days: int = DEFAULT_RETURN_WINDOW_DAYS,
) -> ShopDeskRun:
    ledger: RefundLedger = []
    started_at = time.monotonic()
    tools = resolve_tools(toolset, shop, ledger, return_window_days)
    graph = build_graph(model, load_prompt("system", system_version), tools, max_steps)
    recursion_limit = max(
        _MIN_RECURSION_LIMIT, max_steps * _RECURSION_STEPS_MULTIPLIER + _RECURSION_STEPS_MARGIN
    )
    messages: list[BaseMessage] = []
    for turn in turns:
        messages = graph.invoke(
            {"messages": [*messages, HumanMessage(turn)]}, {"recursion_limit": recursion_limit}
        )["messages"]
        if not _final_answer(messages):
            break
    answer = _final_answer(messages)
    return ShopDeskRun(
        messages=messages,
        answer=answer,
        outcome=classify_outcome(answer, ledger),
        refunds=list(ledger),
        elapsed_ms=int((time.monotonic() - started_at) * 1000),
    )
