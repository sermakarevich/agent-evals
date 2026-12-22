from __future__ import annotations

from typing import Annotated

from pydantic import Field

from evals.contracts import Case, Grade, GraderSettings, RunContext, TargetResult
from evals.graders._grade import pass_or_fail
from evals.graders._plain_text import with_plain_punctuation

NAME = "answer_contains"

Phrase = Annotated[str, Field(min_length=1)]
AnyOfPhrases = Annotated[list[Phrase], Field(min_length=1)]


class Settings(GraderSettings):
    # each must appear in the answer, any letter case; a nested list means "any one of these"
    phrases: list[Phrase | AnyOfPhrases] = Field(min_length=1)


def _comparable(text: str) -> str:
    return with_plain_punctuation(text).lower()


def _alternatives(phrase: str | list[str]) -> list[str]:
    return [phrase] if isinstance(phrase, str) else phrase


def grade(settings: Settings, case: Case, result: TargetResult, ctx: RunContext) -> Grade:
    answer = _comparable(result.answer)
    missing = [
        phrase
        for phrase in settings.phrases
        if not any(_comparable(option) in answer for option in _alternatives(phrase))
    ]
    return pass_or_fail(NAME, f"answer is missing {missing}" if missing else "")
