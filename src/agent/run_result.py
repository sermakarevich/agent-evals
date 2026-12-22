from __future__ import annotations

from dataclasses import dataclass

from agent.outcome import OutcomeStatus


@dataclass(frozen=True)
class AgentRun:
    answer: str  # the last one
    answers: list[str]  # one per answered user message
    tool_calls: list[dict]
    model_calls: int
    outcome: OutcomeStatus
    refunds: list[dict]
    trajectory: dict
    system_version: str
    toolset: str
    max_steps: int
