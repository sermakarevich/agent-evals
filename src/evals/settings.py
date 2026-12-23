from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

PassRule = Literal["every_repeat", "majority"]


def _default_runs_dir() -> Path:
    return Path(__file__).resolve().parent.parent.parent / "runs"


def _default_datasets_dir() -> Path:
    return Path(__file__).resolve().parent.parent.parent / "datasets"


@dataclass(frozen=True)
class EvalConfig:
    default_repeats: int = 3  # repeat count when a run does not name one
    default_pass_rule: PassRule = "every_repeat"  # how many repeats must pass for a case to pass
    default_judge_temperature: float = 0.0  # judge sampling temperature when params do not set one
    default_judge_threshold: float = 0.7  # judge pass threshold when a case does not set one
    judge_timeout_sec: int = 120  # judge request timeout in seconds
    judge_max_retries: int = 0  # judge retries after a failed request
    answer_preview_chars: int = 55  # answer characters shown in the results table
    summary_preview_chars: int = 80  # answer characters shown in each run's summary.md table
    failure_reason_chars: int = 300  # failure-reason characters printed per line in the console
    judge_error_preview_chars: int = 120  # judge reply characters shown in an unparseable error
    default_tier: str = "auto"  # judge tier when the CLI does not name one
    default_dataset: str = "end_to_end"  # dataset when the CLI does not name one
    runs_dir: Path = field(default_factory=_default_runs_dir)  # run session folders
    datasets_dir: Path = field(default_factory=_default_datasets_dir)  # YAML case folders at the repo root
