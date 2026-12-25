from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

PassRule = Literal["every_repeat", "majority"]


def _repo_root() -> Path:
    return Path(__file__).resolve().parent.parent.parent


def _default_runs_dir() -> Path:
    return _repo_root() / "runs"


def _default_examples_dir() -> Path:
    return _repo_root() / "examples"


@dataclass(frozen=True)
class EvalConfig:
    default_repeats: int = 3
    default_pass_rule: PassRule = "every_repeat"
    default_judge_temperature: float = 0.0
    default_judge_threshold: float = 0.7
    judge_timeout_sec: int = 120
    judge_max_retries: int = 0
    answer_preview_chars: int = 55
    summary_preview_chars: int = 80
    failure_reason_chars: int = 300
    judge_error_preview_chars: int = 120
    default_tier: str = "auto"
    default_example: str = ""
    runs_dir: Path = field(default_factory=_default_runs_dir)
    examples_dir: Path = field(default_factory=_default_examples_dir)
