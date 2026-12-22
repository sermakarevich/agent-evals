from __future__ import annotations

from typing import Annotated

from pydantic import AfterValidator

from agent.prompts.loader import available_versions
from agent.tools import TOOLSETS


def _known_system_version(version: str) -> str:
    if version in available_versions():
        return version
    raise ValueError(f"unknown system_version {version!r} (known: {available_versions()})")


def _known_toolset(toolset: str) -> str:
    if toolset in TOOLSETS:
        return toolset
    raise ValueError(f"unknown toolset {toolset!r} (known: {sorted(TOOLSETS)})")


def _known_tool(name: str) -> str:
    if name in TOOLSETS["full"]:
        return name
    raise ValueError(f"unknown tool {name!r} (known: {TOOLSETS['full']})")


SystemVersion = Annotated[str, AfterValidator(_known_system_version)]
Toolset = Annotated[str, AfterValidator(_known_toolset)]
ToolName = Annotated[str, AfterValidator(_known_tool)]
