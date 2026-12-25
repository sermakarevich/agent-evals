from __future__ import annotations

from pathlib import Path

PROMPTS_DIR = Path(__file__).resolve().parent
SYSTEM_PROMPT_FILE = "system.md"


def available_versions() -> list[str]:
    return sorted(
        p.name for p in PROMPTS_DIR.iterdir() if p.is_dir() and (p / SYSTEM_PROMPT_FILE).is_file()
    )


def load_prompt(name: str, version: str) -> str:
    path = PROMPTS_DIR / version / f"{name}.md"
    if not path.is_file():
        raise ValueError(
            f"unknown prompt {name!r} version {version!r} (known: {available_versions()})"
        )
    return path.read_text(encoding="utf-8").strip()
