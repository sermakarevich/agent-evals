from __future__ import annotations

from evals.contracts import Grade


def pass_or_fail(name: str, failure: str, details: dict | None = None) -> Grade:
    return Grade(name, not failure, 0.0 if failure else 1.0, failure, details or {})
