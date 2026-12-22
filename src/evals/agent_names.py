from __future__ import annotations

from collections.abc import Callable
from typing import Annotated

from pydantic import AfterValidator

from agent.prompts.loader import available_versions
from agent.tools import TOOLSETS


def _one_of(kind: str, known_names: Callable[[], list[str]]) -> AfterValidator:
    def _known(name: str) -> str:
        if name in known_names():
            return name
        raise ValueError(f"unknown {kind} {name!r} (known: {known_names()})")

    return AfterValidator(_known)


SystemVersion = Annotated[str, _one_of("system_version", available_versions)]
Toolset = Annotated[str, _one_of("toolset", lambda: sorted(TOOLSETS))]
ToolName = Annotated[str, _one_of("tool", lambda: TOOLSETS["full"])]
