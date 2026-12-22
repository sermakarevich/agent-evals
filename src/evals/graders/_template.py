"""EXTENSION PLACEHOLDER: a working example grader to copy.

Create your own with `just new grader <name>` (copies this file and renames it).
A grader module defines exactly three things:

- `NAME`: the key cases use under `graders:`.
- `Settings`: a pydantic model of the per-case settings, e.g.
  `graders: {latency_budget: {max_ms: 2000}}`. Unknown or mistyped keys fail
  on load, so a typo can never pass silently. Use no fields for a grader that
  needs no settings.
- `grade(settings, case, result, ctx) -> Grade`.

If your check needs something a target may not report (an outcome, a side
effect), fail when it is missing: a check with no data must never pass.

A grader that calls an LLM also sets `USES_JUDGE = True`, so offline and fast
runs skip its cases, and asks through `evals.judge_client.ask_judge`.

Files starting with '_' are not discovered. `just list` shows every grader and
its settings.
"""

from __future__ import annotations

from pydantic import PositiveInt

from evals.contracts import Case, Grade, GraderSettings, RunContext, TargetResult
from evals.graders._grade import pass_or_fail

NAME = "latency_budget_example"


class Settings(GraderSettings):
    max_ms: PositiveInt = 5000  # the run must finish within this many milliseconds


def grade(settings: Settings, case: Case, result: TargetResult, ctx: RunContext) -> Grade:
    over = result.elapsed_ms > settings.max_ms
    failure = f"took {result.elapsed_ms}ms, budget {settings.max_ms}ms" if over else ""
    return pass_or_fail(NAME, failure, {"elapsed_ms": result.elapsed_ms})
