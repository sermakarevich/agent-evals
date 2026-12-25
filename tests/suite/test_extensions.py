"""Extension-seam proof: a new target, dataset and grader run with zero edits to the harness."""

from __future__ import annotations

from conftest import fresh_registry
from langchain_core.messages import AIMessage, HumanMessage

from evals.contracts import (
    Case,
    Grade,
    GraderPlugin,
    GraderSettings,
    RunContext,
    TargetInput,
    TargetPlugin,
    TargetResult,
)
from evals.trace.build import to_atif


class EchoInput(TargetInput):
    prompt: str


def echo_invoke(case_input: EchoInput, ctx: RunContext) -> TargetResult:
    reply = f"echo: {case_input.prompt}"
    messages = [HumanMessage(case_input.prompt), AIMessage(reply)]
    trajectory = to_atif(
        messages,
        agent_name="echo",
        agent_version="0.1.0",
        model_name=ctx.model_name,
        session_id=ctx.session_id,
    )
    return TargetResult(answer=reply, tool_calls=[], model_calls=0, trajectory=trajectory)


class PrefixSettings(GraderSettings):
    prefix: str


def prefix_grade(
    settings: PrefixSettings, case: Case, result: TargetResult, ctx: RunContext
) -> Grade:
    ok = result.answer.startswith(settings.prefix)
    return Grade(
        "custom_prefix", ok, float(ok), "" if ok else f"missing prefix {settings.prefix!r}"
    )


def test_custom_target_dataset_and_grader_run_without_harness_edits(run_offline):
    reg = fresh_registry()
    reg.register_target(
        TargetPlugin(
            "custom_echo", EchoInput, False, echo_invoke, tools=(), uses_model=False
        )
    )
    reg.register_grader(
        GraderPlugin("custom_prefix", PrefixSettings, prefix_grade, uses_judge=False)
    )
    case = Case(
        name="echo-check",
        target="custom_echo",
        input={"prompt": "hello evals"},
        graders={"custom_prefix": {"prefix": "echo: hello"}, "atif_valid": {}},
    )
    reg.register_dataset("custom_suite", [case])
    results, _ = run_offline("custom_suite", registry=reg)
    assert results[0].grades == {"custom_prefix": True, "atif_valid": True}
