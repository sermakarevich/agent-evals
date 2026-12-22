from __future__ import annotations

import time

from langchain_core.language_models import BaseChatModel
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from agent.message_reading import final_answer_in, model_calls_in, tool_calls_in
from agent.nodes import call_model
from agent.outcome import classify_outcome
from agent.run_result import AgentRun
from agent.settings import AgentConfig
from agent.state import initial_messages, make_system
from agent.tools import RefundLedger, resolve_tools
from agent.trace import to_atif


def _is_last_allowed_call(calls_made: int, max_steps: int) -> bool:
    return calls_made + 1 >= max_steps


def _tools_for_next_call(messages: list, tools: list, max_steps: int) -> list:
    if _is_last_allowed_call(model_calls_in(messages), max_steps):
        return []
    return tools


def _budget_is_spent(messages: list, max_steps: int) -> bool:
    return model_calls_in(messages) >= max_steps


def build_graph(model: BaseChatModel, system_text: str, tools: list, max_steps: int):
    def _call(state: MessagesState) -> dict:
        tools_now = _tools_for_next_call(state["messages"], tools, max_steps)
        return call_model(state, model, system_text, tools_now)

    def _route_after_model(state: MessagesState) -> str:
        if _budget_is_spent(state["messages"], max_steps):
            return END
        return tools_condition(state)

    graph = StateGraph(MessagesState)
    graph.add_node("call_model", _call)
    graph.add_node("tools", ToolNode(tools))
    graph.add_edge(START, "call_model")
    graph.add_conditional_edges("call_model", _route_after_model, {"tools": "tools", END: END})
    graph.add_edge("tools", "call_model")
    return graph.compile()


def _recursion_limit_for_max_steps(max_steps: int, config: AgentConfig) -> int:
    scaled_limit = max_steps * config.recursion_steps_multiplier + config.recursion_steps_margin
    return max(config.min_recursion_limit, scaled_limit)


def _invoke_graph(
    model: BaseChatModel,
    system_text: str,
    tools: list,
    prompt: str,
    max_steps: int,
    recursion_limit: int,
) -> list:
    graph = build_graph(model, system_text, tools, max_steps)
    result = graph.invoke(
        {"messages": initial_messages(prompt)},
        {"recursion_limit": recursion_limit},
    )
    return result["messages"]


def _elapsed_ms_since(started_at: float) -> int:
    return int((time.monotonic() - started_at) * 1000)


def _trajectory_for_run(
    messages: list,
    *,
    config: AgentConfig,
    model_name: str,
    session_id: str,
    elapsed_ms: int,
) -> dict:
    return to_atif(
        messages,
        agent_name=config.agent_name,
        agent_version=config.agent_version,
        model_name=model_name,
        session_id=session_id,
        elapsed_ms=elapsed_ms,
    )


def run(
    prompt: str,
    model: BaseChatModel,
    *,
    config: AgentConfig,
    model_name: str,
    session_id: str,
    system_version: str,
    toolset: str,
    max_steps: int,
) -> AgentRun:
    ledger: RefundLedger = []
    started_at = time.monotonic()
    system_text = make_system(system_version)
    tools = resolve_tools(toolset, ledger)
    recursion_limit = _recursion_limit_for_max_steps(max_steps, config)
    messages = _invoke_graph(model, system_text, tools, prompt, max_steps, recursion_limit)
    elapsed_ms = _elapsed_ms_since(started_at)
    answer = final_answer_in(messages)
    tool_calls = tool_calls_in(messages)
    return AgentRun(
        answer=answer,
        tool_calls=tool_calls,
        model_calls=model_calls_in(messages),
        outcome=classify_outcome(answer, ledger, tool_calls),
        refunds=list(ledger),
        trajectory=_trajectory_for_run(
            messages,
            config=config,
            model_name=model_name,
            session_id=session_id,
            elapsed_ms=elapsed_ms,
        ),
        system_version=system_version,
        toolset=toolset,
        max_steps=max_steps,
    )
