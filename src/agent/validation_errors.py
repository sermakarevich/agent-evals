from __future__ import annotations

from pydantic import ValidationError


def validation_error_lines(error: ValidationError) -> list[str]:
    return [f"{'.'.join(map(str, e['loc'])) or '<root>'}: {e['msg']}" for e in error.errors()]
