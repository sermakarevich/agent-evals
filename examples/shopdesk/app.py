from __future__ import annotations

from pathlib import Path

from pydantic import Field

from evals.agent_spec import node_result, tool_result, turn_result
from evals.contracts import AgentSpec, RunContext, StrictModel, TargetResult
from examples.shopdesk.agent import agent as shopdesk_agent
from examples.shopdesk.agent.nodes import call_model
from examples.shopdesk.agent.outcome import OUTCOMES
from examples.shopdesk.agent.prompts.loader import available_versions, load_prompt
from examples.shopdesk.agent.shop_data import Order, ShopData, load_shop_data, with_orders
from examples.shopdesk.agent.tools import TOOLSETS, RefundLedger, make_tools, resolve_tools

ROOT_DIR = Path(__file__).resolve().parent
_BASE_SHOP = load_shop_data(ROOT_DIR / "data")


class ShopDeskFixtures(StrictModel):
    orders: list[Order] = Field(default_factory=list)


def _shop_for(fixtures: dict) -> ShopData:
    parsed = ShopDeskFixtures.model_validate(fixtures)
    return with_orders(_BASE_SHOP, parsed.orders) if parsed.orders else _BASE_SHOP


def _run_turns(turns: list[str], fixtures: dict, ctx: RunContext) -> TargetResult:
    result = shopdesk_agent.run(
        turns,
        ctx.model,
        shop=_shop_for(fixtures),
        system_version=ctx.system_version,
        toolset=ctx.toolset,
        max_steps=ctx.max_steps,
    )
    return turn_result(
        result.messages,
        outcome=result.outcome,
        side_effects={"refunds": result.refunds},
        elapsed_ms=result.elapsed_ms,
        ctx=ctx,
    )


def _run_node(
    prompt: str, tools_already_called: list[dict], fixtures: dict, ctx: RunContext
) -> TargetResult:
    shop = _shop_for(fixtures)
    return node_result(
        prompt,
        tools_already_called,
        all_tools=make_tools(shop, ledger=[]),
        bound_tools=resolve_tools(ctx.toolset, shop, ledger=[]),
        system_text=load_prompt("system", ctx.system_version),
        call_model_fn=call_model,
        ctx=ctx,
    )


def _run_tool(tool_name: str, args: dict, fixtures: dict, ctx: RunContext) -> TargetResult:
    ledger: RefundLedger = []
    return tool_result(
        tool_name,
        args,
        all_tools=make_tools(_shop_for(fixtures), ledger),
        side_effects_fn=lambda: {"refunds": list(ledger)},
        ctx=ctx,
    )


SPEC = AgentSpec(
    name="shopdesk-agent",
    version="0.1.0",
    root_dir=ROOT_DIR,
    toolsets=TOOLSETS,
    prompt_versions=tuple(available_versions()),
    outcomes=OUTCOMES,
    run_turns=_run_turns,
    run_node=_run_node,
    run_tool=_run_tool,
    fixture_model=ShopDeskFixtures,
)
