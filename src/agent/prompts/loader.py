from __future__ import annotations

import os
from pathlib import Path

PROMPTS_DIR = Path(__file__).resolve().parent
ENV_VAR = "PROMPT_VERSION"
SYSTEM_PROMPT_FILE = "system.md"


def _is_available_version_dir(path: Path) -> bool:
    return path.is_dir() and (path / SYSTEM_PROMPT_FILE).is_file()


def available_versions() -> list[str]:
    return sorted(p.name for p in PROMPTS_DIR.iterdir() if _is_available_version_dir(p))


def default_version(fallback_version: str) -> str:
    return os.environ.get(ENV_VAR, "").strip() or fallback_version


def _prompt_path(name: str, version: str) -> Path:
    return PROMPTS_DIR / version / f"{name}.md"


def load_prompt(name: str, version: str) -> str:
    path = _prompt_path(name, version)
    if not path.is_file():
        raise ValueError(
            f"unknown prompt {name!r} version {version!r} "
            f"(known: {available_versions()}; set {ENV_VAR} or --set agent.system_version=<v>)"
        )
    return path.read_text().strip()
