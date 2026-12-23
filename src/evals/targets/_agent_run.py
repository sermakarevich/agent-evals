from __future__ import annotations

from agent import agent as agent_mod
from evals.contracts import RunContext, TargetResult, ToolCall
from evals.targets._shop import ShopInput, shop_for


def run_agent(turns: list[str], case_input: ShopInput, ctx: RunContext) -> TargetResult:
    run = agent_mod.run(
        turns,
        ctx.model,
        config=ctx.agent_config,
        shop=shop_for(case_input, ctx),
        model_name=ctx.model_name,
        session_id=ctx.session_id,
        system_version=ctx.system_version,
        toolset=ctx.toolset,
        max_steps=ctx.max_steps,
    )
    return TargetResult(
        answer=run.answer,
        tool_calls=[ToolCall.model_validate(call) for call in run.tool_calls],
        model_calls=run.model_calls,
        trajectory=run.trajectory,
        outcome=run.outcome,
        side_effects={"refunds": run.refunds},
        metadata={
            "system_version": run.system_version,
            "toolset": run.toolset,
            "max_steps": run.max_steps,
            "answers": run.answers,
        },
    )
