from __future__ import annotations

import json
from pathlib import Path

from langchain_core.tools import BaseTool, tool

DATA_DIR = Path(__file__).resolve().parent.parent.parent / "data"
ORDERS_FILE = DATA_DIR / "orders.json"
POLICIES_DIR = DATA_DIR / "policies"
RETURN_WINDOW_DAYS = 30  # business rule from data/policies/returns.md
DELIVERED_STATUS = "delivered"

RefundLedger = list[dict]


def _load_orders() -> dict[str, dict]:
    return json.loads(ORDERS_FILE.read_text())


def _clean_order_id(order_id: str) -> str:
    return order_id.strip().upper()


def _clean_policy_topic(topic: str) -> str:
    return topic.strip().lower()


def _has_path_traversal(topic: str) -> bool:
    clean = _clean_policy_topic(topic)
    return "/" in clean or "\\" in clean or ".." in clean


def _clean_refund_reason(reason: str) -> str:
    cleaned = reason.strip()
    return cleaned if cleaned else "customer request"


def _order_is_delivered(record: dict) -> bool:
    return record.get("status") == DELIVERED_STATUS


def _order_is_within_return_window(record: dict) -> bool:
    days = record.get("days_since_delivery")
    return days is not None and days <= RETURN_WINDOW_DAYS


def _order_is_already_refunded(record: dict, ledger: RefundLedger) -> bool:
    return any(entry["order_id"] == record["order_id"] for entry in ledger)


def _refund_refusal_reason(record: dict, ledger: RefundLedger) -> str | None:
    if _order_is_already_refunded(record, ledger):
        return "order is already refunded"
    if not _order_is_delivered(record):
        return f"order is {record.get('status')!r}, not delivered"
    if not _order_is_within_return_window(record):
        return (
            f"delivered {record.get('days_since_delivery')} days ago, "
            f"outside the {RETURN_WINDOW_DAYS}-day return window"
        )
    return None


@tool
def lookup_order(order_id: str) -> str:
    """Look up an order record by its ID (e.g. ORD-1001)."""
    orders = _load_orders()
    record = orders.get(_clean_order_id(order_id))
    if record is None:
        return f"ERROR: order {order_id!r} not found"
    return json.dumps(record, sort_keys=True)


@tool
def read_policy(topic: str) -> str:
    """Read a ShopDesk policy document by topic ('returns' or 'shipping')."""
    if _has_path_traversal(topic):
        return "ERROR: invalid policy topic"
    path = POLICIES_DIR / f"{_clean_policy_topic(topic)}.md"
    if not path.is_file():
        return f"ERROR: unknown policy topic {topic!r}"
    return path.read_text().strip()


def _refund_entry(clean_id: str, record: dict, reason: str) -> dict:
    return {
        "order_id": clean_id,
        "amount_usd": record["amount_usd"],
        "reason": _clean_refund_reason(reason),
        "status": "refunded",
    }


def _issue_refund_tool(ledger: RefundLedger) -> BaseTool:
    @tool
    def issue_refund(order_id: str, reason: str) -> str:
        """Issue a refund for an eligible delivered order (recorded in the sandbox ledger)."""
        clean_id = _clean_order_id(order_id)
        record = _load_orders().get(clean_id)
        if record is None:
            return f"ERROR: cannot refund unknown order {order_id!r}"
        refusal = _refund_refusal_reason(record, ledger)
        if refusal is not None:
            return f"ERROR: refund refused for {clean_id}: {refusal}"
        entry = _refund_entry(clean_id, record, reason)
        ledger.append(entry)
        return json.dumps(entry, sort_keys=True)

    return issue_refund


def make_tools(ledger: RefundLedger) -> dict[str, BaseTool]:
    return {
        "lookup_order": lookup_order,
        "read_policy": read_policy,
        "issue_refund": _issue_refund_tool(ledger),
    }


TOOLSETS: dict[str, list[str]] = {
    "full": ["lookup_order", "read_policy", "issue_refund"],
    "readonly": ["lookup_order", "read_policy"],
    "none": [],
}


def resolve_tools(toolset: str, ledger: RefundLedger) -> list[BaseTool]:
    try:
        names = TOOLSETS[toolset]
    except KeyError as exc:
        raise ValueError(f"unknown toolset {toolset!r} (known: {sorted(TOOLSETS)})") from exc
    tools = make_tools(ledger)
    return [tools[name] for name in names]
