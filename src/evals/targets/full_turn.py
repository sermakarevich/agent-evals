from __future__ import annotations

from agent import agent as agent_mod
from evals.contracts import RunContext, TargetInput, TargetResult

NAME = "full_turn"
USES_AGENT_SETTINGS = True


class Input(TargetInput):
    prompt: str


def invoke(case_input: Input, ctx: RunContext) -> TargetResult:
    run = agent_mod.run(
        case_input.prompt,
        ctx.model,
        config=ctx.agent_config,
        model_name=ctx.model_name,
        session_id=ctx.session_id,
        system_version=ctx.system_version,
        toolset=ctx.toolset,
        max_steps=ctx.max_steps,
    )
    return TargetResult(
        answer=run.answer,
        tool_calls=run.tool_calls,
        model_calls=run.model_calls,
        trajectory=run.trajectory,
        outcome=run.outcome,
        side_effects={"refunds": run.refunds},
        metadata={
            "system_version": run.system_version,
            "toolset": run.toolset,
            "max_steps": run.max_steps,
        },
    )
