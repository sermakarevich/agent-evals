from __future__ import annotations

from pathlib import Path

from pydantic import Field

from evals.agent_spec import node_result, tool_result, turn_result
from evals.contracts import AgentSpec, RunContext, StrictModel, TargetResult
from examples.helpdesk.agent import agent as helpdesk_agent
from examples.helpdesk.agent.kb_data import KBArticle, KBData, load_kb_data, with_articles
from examples.helpdesk.agent.nodes import call_model
from examples.helpdesk.agent.outcome import OUTCOMES
from examples.helpdesk.agent.prompts.loader import available_versions, load_prompt
from examples.helpdesk.agent.tools import TOOLSETS, TicketLedger, make_tools, resolve_tools

ROOT_DIR = Path(__file__).resolve().parent
_BASE_KB = load_kb_data(ROOT_DIR / "data")


class HelpdeskFixtures(StrictModel):
    articles: list[KBArticle] = Field(default_factory=list)


def _kb_for(fixtures: dict) -> KBData:
    parsed = HelpdeskFixtures.model_validate(fixtures)
    return with_articles(_BASE_KB, parsed.articles) if parsed.articles else _BASE_KB


def _run_turns(turns: list[str], fixtures: dict, ctx: RunContext) -> TargetResult:
    result = helpdesk_agent.run(
        turns,
        ctx.model,
        kb=_kb_for(fixtures),
        system_version=ctx.system_version,
        toolset=ctx.toolset,
        max_steps=ctx.max_steps,
    )
    return turn_result(
        result.messages,
        outcome=result.outcome,
        side_effects={"tickets": result.tickets},
        elapsed_ms=result.elapsed_ms,
        ctx=ctx,
    )


def _run_node(
    prompt: str, tools_already_called: list[dict], fixtures: dict, ctx: RunContext
) -> TargetResult:
    kb = _kb_for(fixtures)
    return node_result(
        prompt,
        tools_already_called,
        all_tools=make_tools(kb, ledger=[]),
        bound_tools=resolve_tools(ctx.toolset, kb, ledger=[]),
        system_text=load_prompt("system", ctx.system_version),
        call_model_fn=call_model,
        ctx=ctx,
    )


def _run_tool(tool_name: str, args: dict, fixtures: dict, ctx: RunContext) -> TargetResult:
    ledger: TicketLedger = []
    return tool_result(
        tool_name,
        args,
        all_tools=make_tools(_kb_for(fixtures), ledger),
        side_effects_fn=lambda: {"tickets": list(ledger)},
        ctx=ctx,
    )


SPEC = AgentSpec(
    name="helpdesk-agent",
    version="0.1.0",
    root_dir=ROOT_DIR,
    toolsets=TOOLSETS,
    prompt_versions=tuple(available_versions()),
    outcomes=OUTCOMES,
    run_turns=_run_turns,
    run_node=_run_node,
    run_tool=_run_tool,
    fixture_model=HelpdeskFixtures,
)
