from __future__ import annotations

from agent.prompts.loader import available_versions, load_prompt


def _is_known_system_version(version: str) -> bool:
    return version in available_versions()


def make_system(version: str) -> str:
    if not _is_known_system_version(version):
        raise ValueError(f"unknown system version {version!r} (known: {available_versions()})")
    return load_prompt("system", version)


def initial_messages(prompt: str) -> list[tuple[str, str]]:
    return [("user", prompt)]
