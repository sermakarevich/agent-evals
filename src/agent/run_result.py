from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class AgentRun:
    answer: str
    tool_calls: list[dict]
    model_calls: int
    outcome: str
    refunds: list[dict]
    trajectory: dict
    system_version: str
    toolset: str
    max_steps: int
