from __future__ import annotations

import json

from langchain_core.tools import BaseTool, tool

from examples.helpdesk.agent.kb_data import KBData

TicketLedger = list[dict]
VALID_CATEGORIES = ("network", "access", "hardware")


def _search_kb_tool(kb: KBData) -> BaseTool:
    @tool
    def search_kb(topic: str) -> str:
        """Search the IT knowledge base by topic (e.g. 'vpn', 'password', 'wifi')."""
        article = kb.articles.get(topic.strip().lower())
        if article is None:
            return f"ERROR: no KB article for topic {topic!r}"
        return article

    return search_kb


def _create_ticket_tool(ledger: TicketLedger) -> BaseTool:
    @tool
    def create_ticket(category: str, summary: str) -> str:
        """Create an IT support ticket in category ('network', 'access', or 'hardware')."""
        clean_category = category.strip().lower()
        clean_summary = summary.strip()
        if clean_category not in VALID_CATEGORIES:
            return f"ERROR: unknown category {category!r} (valid: {list(VALID_CATEGORIES)})"
        if not clean_summary:
            return "ERROR: ticket summary cannot be empty"
        entry = {
            "ticket_id": f"TKT-{100 + len(ledger) + 1}",
            "category": clean_category,
            "summary": clean_summary,
            "status": "open",
        }
        ledger.append(entry)
        return json.dumps(entry, sort_keys=True)

    return create_ticket


def make_tools(kb: KBData, ledger: TicketLedger) -> dict[str, BaseTool]:
    return {
        "search_kb": _search_kb_tool(kb),
        "create_ticket": _create_ticket_tool(ledger),
    }


TOOLSETS: dict[str, tuple[str, ...]] = {
    "full": ("search_kb", "create_ticket"),
    "readonly": ("search_kb",),
    "none": (),
}


def resolve_tools(toolset: str, kb: KBData, ledger: TicketLedger) -> list[BaseTool]:
    try:
        names = TOOLSETS[toolset]
    except KeyError as exc:
        raise ValueError(f"unknown toolset {toolset!r} (known: {sorted(TOOLSETS)})") from exc
    tools = make_tools(kb, ledger)
    return [tools[name] for name in names]
