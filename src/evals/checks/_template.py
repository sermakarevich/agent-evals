"""EXTENSION PLACEHOLDER: a working example suite check to copy.

Create your own with `just new check <name>` (copies this file and renames it).
A suite check module defines exactly three things:

- `NAME`: the key to use under the run params `checks:` mapping, e.g.
  `--set checks.min_pass_rate.min_rate=0.9` selects that built-in check.
- `Settings`: a pydantic model of this check's settings. Unknown or mistyped
  keys fail validation, so a typo can never pass silently. Use no fields for
  a check that needs no settings (configure it as `checks: {<NAME>: {}}`).
- `check(results, params) -> Grade`: `results` is every `RunResult` of the
  finished suite (including skipped and errored runs, each carrying its
  per-grader `grades` pass flags and numeric `scores`); `params` is this
  check's validated `Settings`. Return a `Grade` named `NAME`; its score is
  kept in `results.json`, its reason lands in `summary.md`, and a failing
  check fails the whole run's exit code.

Files starting with '_' are not discovered. `just list` shows every check and
its settings.
"""

from __future__ import annotations

from evals.contracts import CheckSettings, Grade, RunResult

NAME = "no_errors_example"


class Settings(CheckSettings):
    pass


def check(results: list[RunResult], params: Settings) -> Grade:
    errored = [f"{run.dataset}/{run.case} #{run.repeat}" for run in results if run.error]
    reason = f"{len(errored)} run(s) crashed: {', '.join(errored)}" if errored else ""
    return Grade(NAME, not errored, 0.0 if errored else 1.0, reason, {"errored_runs": errored})
