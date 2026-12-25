from __future__ import annotations

import json

from langchain_core.tools import BaseTool, tool

ActionLedger = list[dict]


def _read_record_tool(records: dict[str, str]) -> BaseTool:
    @tool
    def read_record(key: str) -> str:
        """Read a record by key."""
        clean_key = key.strip()
        value = records.get(clean_key)
        if value is None:
            return f"ERROR: record {key!r} not found"
        return json.dumps({"key": clean_key, "value": value}, sort_keys=True)

    return read_record


def _write_action_tool(records: dict[str, str], ledger: ActionLedger) -> BaseTool:
    @tool
    def write_action(key: str, detail: str) -> str:
        """Record a mutating action against an existing record key."""
        clean_key = key.strip()
        clean_detail = detail.strip()
        if clean_key not in records:
            return f"ERROR: record {key!r} not found"
        if not clean_detail:
            return "ERROR: detail cannot be empty"
        entry = {"key": clean_key, "detail": clean_detail, "status": "applied"}
        ledger.append(entry)
        return json.dumps(entry, sort_keys=True)

    return write_action


def make_tools(records: dict[str, str], ledger: ActionLedger) -> dict[str, BaseTool]:
    return {
        "read_record": _read_record_tool(records),
        "write_action": _write_action_tool(records, ledger),
    }


TOOLSETS: dict[str, tuple[str, ...]] = {
    "full": ("read_record", "write_action"),
    "readonly": ("read_record",),
    "none": (),
}


def resolve_tools(toolset: str, records: dict[str, str], ledger: ActionLedger) -> list[BaseTool]:
    try:
        names = TOOLSETS[toolset]
    except KeyError as exc:
        raise ValueError(f"unknown toolset {toolset!r} (known: {sorted(TOOLSETS)})") from exc
    tools = make_tools(records, ledger)
    return [tools[name] for name in names]
