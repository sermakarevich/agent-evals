from __future__ import annotations

from pydantic import Field, model_validator

from evals.contracts import Case, Grade, GraderSettings, RunContext, TargetResult
from evals.graders._grade import pass_or_fail

NAME = "tool_discipline"


class Settings(GraderSettings):
    must_call: list[str] = Field(default_factory=list)
    must_not_call: list[str] = Field(default_factory=list)
    expected_args: dict[str, dict] = Field(
        default_factory=dict
    )  # some call of the tool has these args (any case)
    required_before: dict[str, list[str]] = Field(
        default_factory=dict
    )  # tool -> tools that must be called in an earlier model call than its first use
    forbid_all_tools: bool = False

    @model_validator(mode="after")
    def _has_something_to_check(self) -> Settings:
        if not any(getattr(self, name) for name in type(self).model_fields):
            raise ValueError(f"set at least one of {', '.join(type(self).model_fields)}")
        return self

    def tool_names(self) -> set[str]:
        earlier_tools = [name for names in self.required_before.values() for name in names]
        return {
            *self.must_call,
            *self.must_not_call,
            *self.expected_args,
            *self.required_before,
            *earlier_tools,
        }


def _missing_calls(settings: Settings, called: list[str]) -> str:
    missing = [tool for tool in settings.must_call if tool not in called]
    return f"missing required tools {missing}" if missing else ""


def _forbidden_calls(settings: Settings, called: list[str]) -> str:
    forbidden = [tool for tool in settings.must_not_call if tool in called]
    return f"called forbidden tools {forbidden}" if forbidden else ""


def _any_calls_when_forbidden(settings: Settings, called: list[str]) -> str:
    return "expected zero tool calls" if settings.forbid_all_tools and called else ""


def _arg_matches(key: str, value: object, args: dict) -> bool:
    return key in args and str(args[key]).lower() == str(value).lower()


def _args_match(args: dict, want: dict) -> bool:
    return all(_arg_matches(key, value, args) for key, value in want.items())


def _arg_mismatches(settings: Settings, calls: list[dict]) -> str:
    mismatched = [
        tool
        for tool, want in settings.expected_args.items()
        if not any(_args_match(c.get("args", {}), want) for c in calls if c.get("name") == tool)
    ]
    return f"no call of {mismatched} had the expected args" if mismatched else ""


def _first_model_call_using(tool: str, calls: list[dict]) -> int | None:
    return min((call["model_call"] for call in calls if call["name"] == tool), default=None)


def _was_called_before(earlier_tool: str, model_call: int, calls: list[dict]) -> bool:
    earlier_call = _first_model_call_using(earlier_tool, calls)
    return earlier_call is not None and earlier_call < model_call


def _calls_made_too_early(settings: Settings, calls: list[dict]) -> str:
    too_early = []
    for tool, required in settings.required_before.items():
        first_use = _first_model_call_using(tool, calls)
        if first_use is None:
            continue
        skipped = [name for name in required if not _was_called_before(name, first_use, calls)]
        if skipped:
            too_early.append(f"called {tool!r} before {skipped}")
    return "; ".join(too_early)


def grade(settings: Settings, case: Case, result: TargetResult, ctx: RunContext) -> Grade:
    called = [call.get("name", "") for call in result.tool_calls]
    failures = [
        _missing_calls(settings, called),
        _forbidden_calls(settings, called),
        _any_calls_when_forbidden(settings, called),
        _arg_mismatches(settings, result.tool_calls),
        _calls_made_too_early(settings, result.tool_calls),
    ]
    failure = "; ".join(f for f in failures if f)
    return pass_or_fail(NAME, f"{failure} (called {called})" if failure else "", {"called": called})
