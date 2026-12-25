"""Verify the generic reference agent in src/agent/ exposes all four eval seams."""

from __future__ import annotations

from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import Field

from agent import agent as ref_agent
from agent.nodes import call_model
from agent.prompts.loader import available_versions, load_prompt
from agent.tools import TOOLSETS, make_tools, resolve_tools


class _ScriptedModel(BaseChatModel):
    bound_tool_names: list[str] = Field(default_factory=list)
    loop_forever: bool = False

    @property
    def _llm_type(self) -> str:
        return "scripted-reference"

    def bind_tools(self, tools: Any, **kwargs: Any) -> _ScriptedModel:
        names = [getattr(tool, "name", str(tool)) for tool in tools]
        return self.model_copy(update={"bound_tool_names": names})

    def _generate(self, messages: list[BaseMessage], stop=None, run_manager=None, **kwargs):
        seen = [str(m.name) for m in messages if isinstance(m, ToolMessage)]
        if self.loop_forever and "read_record" in self.bound_tool_names:
            reply = AIMessage(
                content="",
                tool_calls=[
                    {"id": f"call-{len(seen)}", "name": "read_record", "args": {"key": "item-1"}}
                ],
            )
        elif "read_record" not in seen and "read_record" in self.bound_tool_names:
            reply = AIMessage(
                content="",
                tool_calls=[{"id": "call-1", "name": "read_record", "args": {"key": "item-1"}}],
            )
        elif "write_action" not in seen and "write_action" in self.bound_tool_names:
            reply = AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "call-2",
                        "name": "write_action",
                        "args": {"key": "item-1", "detail": "approved"},
                    }
                ],
            )
        else:
            reply = AIMessage(content="Action applied to item-1.")
        return ChatResult(generations=[ChatGeneration(message=reply)])


def test_reference_agent_runs_full_turn_and_records_isolated_ledger():
    records = {"item-1": "ready"}
    run = ref_agent.run(["Update item-1"], _ScriptedModel(), records=records)

    assert run.outcome == "acted"
    assert run.actions == [{"key": "item-1", "detail": "approved", "status": "applied"}]
    assert "item-1" in run.answer


def test_reference_agent_respects_toolsets_and_single_node_seam():
    records = {"item-1": "ready"}
    readonly = ref_agent.run(
        ["Update item-1"], _ScriptedModel(), records=records, toolset="readonly"
    )
    assert readonly.outcome == "resolved"
    assert readonly.actions == []

    assert "v1" in available_versions()
    system_text = load_prompt("system", "v1")
    tools = resolve_tools("full", records, ledger=[])
    [reply] = call_model({"messages": []}, _ScriptedModel(), system_text, tools)["messages"]
    assert reply.tool_calls[0]["name"] == "read_record"

    all_tools = make_tools(records, ledger=[])
    assert set(all_tools) == set(TOOLSETS["full"])
    assert "ERROR:" in all_tools["read_record"].invoke({"key": "missing"})


def test_reference_agent_enforces_max_steps_cap():
    run = ref_agent.run(
        ["Loop on item-1"],
        _ScriptedModel(loop_forever=True),
        records={"item-1": "ready"},
        max_steps=3,
    )
    ai_calls = [msg for msg in run.messages if isinstance(msg, AIMessage)]
    assert len(ai_calls) == 3
    assert ai_calls[-1].tool_calls == []
    assert run.outcome == "resolved"
