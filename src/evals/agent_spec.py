from __future__ import annotations

import importlib
import sys
from collections.abc import Callable
from pathlib import Path

from langchain_core.messages import BaseMessage, HumanMessage
from langchain_core.tools import BaseTool

from evals.contracts import NO_MODEL, AgentSpec, RunContext, TargetResult, ToolCall
from evals.messages import answers_in, final_answer_in, model_calls_in, text_of, tool_calls_in
from evals.settings import EvalConfig
from evals.targets._scripted_call import ERROR_PREFIX, scripted_call
from evals.trace.build import to_atif


def turn_result(
    messages: list[BaseMessage],
    *,
    outcome: str,
    side_effects: dict,
    elapsed_ms: int,
    ctx: RunContext,
) -> TargetResult:
    return TargetResult(
        answer=final_answer_in(messages),
        tool_calls=[ToolCall.model_validate(call) for call in tool_calls_in(messages)],
        model_calls=model_calls_in(messages),
        trajectory=to_atif(
            messages,
            agent_name=ctx.spec.name,
            agent_version=ctx.spec.version,
            model_name=ctx.model_name,
            session_id=ctx.session_id,
            elapsed_ms=elapsed_ms,
        ),
        outcome=outcome,
        side_effects=side_effects,
        metadata={
            "system_version": ctx.system_version,
            "toolset": ctx.toolset,
            "max_steps": ctx.max_steps,
            "answers": answers_in(messages),
        },
    )


def node_result(
    prompt: str,
    tools_already_called: list[dict],
    *,
    all_tools: dict[str, BaseTool],
    bound_tools: list[BaseTool],
    system_text: str,
    call_model_fn: Callable[[dict, object, str, list[BaseTool]], dict],
    ctx: RunContext,
) -> TargetResult:
    scripted = [
        message
        for number, call in enumerate(tools_already_called, start=1)
        for message in scripted_call(
            all_tools[call["tool"]], call.get("args", {}), call_id=f"scripted-{number}"
        )
    ]
    so_far: list[BaseMessage] = [HumanMessage(prompt), *scripted]
    [reply] = call_model_fn({"messages": so_far}, ctx.model, system_text, bound_tools)["messages"]
    return TargetResult(
        answer=text_of(reply),
        tool_calls=[ToolCall.model_validate(call) for call in tool_calls_in([reply])],
        model_calls=1,
        trajectory=to_atif(
            [*so_far, reply],
            agent_name=f"{ctx.spec.name}-node",
            agent_version=ctx.spec.version,
            model_name=ctx.model_name,
            session_id=ctx.session_id,
            scripted=len(so_far),
        ),
        metadata={"system_version": ctx.system_version, "toolset": ctx.toolset},
    )


def tool_result(
    tool_name: str,
    args: dict,
    *,
    all_tools: dict[str, BaseTool],
    side_effects_fn: Callable[[], dict],
    ctx: RunContext,
) -> TargetResult:
    tool = all_tools[tool_name]
    request = HumanMessage(f"{tool_name}({args})")
    messages = [request, *scripted_call(tool, args, call_id="call-1")]
    output = text_of(messages[-1])
    return TargetResult(
        answer=output,
        tool_calls=[ToolCall.model_validate(call) for call in tool_calls_in(messages)],
        model_calls=0,
        trajectory=to_atif(
            messages,
            agent_name=f"{ctx.spec.name}-tool",
            agent_version=ctx.spec.version,
            model_name=NO_MODEL,
            session_id=ctx.session_id,
            scripted=len(messages),
        ),
        outcome="error" if output.startswith(ERROR_PREFIX) else "resolved",
        side_effects=side_effects_fn(),
        metadata={"tool": tool_name},
    )


def _ensure_repo_on_path(examples_dir: Path) -> None:
    parent = str(examples_dir.resolve().parent)
    if parent not in sys.path:
        sys.path.insert(0, parent)


def available_examples(examples_dir: Path | None = None) -> list[str]:
    root = examples_dir if examples_dir is not None else EvalConfig().examples_dir
    if not root.is_dir():
        return []
    return sorted(
        path.name
        for path in root.iterdir()
        if path.is_dir() and not path.name.startswith("_") and (path / "app.py").is_file()
    )


def default_example_name(examples_dir: Path | None = None) -> str:
    examples = available_examples(examples_dir)
    if not examples:
        raise ValueError("no examples found under examples/")
    return examples[0]


def load_example_spec(name: str, examples_dir: Path | None = None) -> AgentSpec:
    root = examples_dir if examples_dir is not None else EvalConfig().examples_dir
    known = available_examples(root)
    if name not in known:
        raise ValueError(f"unknown example {name!r} (known: {known})")
    _ensure_repo_on_path(root)
    module = importlib.import_module(f"{root.name}.{name}.app")
    spec = getattr(module, "SPEC", None)
    if not isinstance(spec, AgentSpec):
        raise ValueError(f"{module.__name__} must define SPEC as an AgentSpec")  # noqa: TRY004
    return spec
