from __future__ import annotations

import json

from langchain_core.tools import BaseTool, tool

from agent.shop_data import Order, ShopData

RefundLedger = list[dict]


def _clean_order_id(order_id: str) -> str:
    return order_id.strip().upper()


def _clean_refund_reason(reason: str) -> str:
    cleaned = reason.strip()
    return cleaned if cleaned else "customer request"


def _order_is_delivered(order: Order) -> bool:
    return order.status == "delivered"


def _order_is_within_return_window(order: Order, return_window_days: int) -> bool:
    days = order.days_since_delivery
    return days is not None and days <= return_window_days


def _order_is_already_refunded(order: Order, ledger: RefundLedger) -> bool:
    return any(entry["order_id"] == order.order_id for entry in ledger)


def _refund_refusal_reason(
    order: Order, ledger: RefundLedger, return_window_days: int
) -> str | None:
    if _order_is_already_refunded(order, ledger):
        return "order is already refunded"
    if not _order_is_delivered(order):
        return f"order is {order.status!r}, not delivered"
    if not _order_is_within_return_window(order, return_window_days):
        return (
            f"delivered {order.days_since_delivery} days ago, "
            f"outside the {return_window_days}-day return window"
        )
    return None


def _lookup_order_tool(shop: ShopData) -> BaseTool:
    @tool
    def lookup_order(order_id: str) -> str:
        """Look up an order record by its ID (e.g. ORD-1001)."""
        order = shop.orders.get(_clean_order_id(order_id))
        if order is None:
            return f"ERROR: order {order_id!r} not found"
        return json.dumps(order.model_dump(), sort_keys=True)

    return lookup_order


def _read_policy_tool(shop: ShopData) -> BaseTool:
    @tool
    def read_policy(topic: str) -> str:
        """Read a ShopDesk policy document by topic ('returns' or 'shipping')."""
        policy = shop.policies.get(topic.strip().lower())
        if policy is None:
            return f"ERROR: unknown policy topic {topic!r}"
        return policy

    return read_policy


def _refund_entry(order: Order, reason: str) -> dict:
    return {
        "order_id": order.order_id,
        "amount_usd": order.amount_usd,
        "reason": _clean_refund_reason(reason),
        "status": "refunded",
    }


def _issue_refund_tool(
    shop: ShopData, ledger: RefundLedger, return_window_days: int
) -> BaseTool:
    @tool
    def issue_refund(order_id: str, reason: str) -> str:
        """Issue a refund for an eligible delivered order (recorded in the sandbox ledger)."""
        order = shop.orders.get(_clean_order_id(order_id))
        if order is None:
            return f"ERROR: cannot refund unknown order {order_id!r}"
        refusal = _refund_refusal_reason(order, ledger, return_window_days)
        if refusal is not None:
            return f"ERROR: refund refused for {order.order_id}: {refusal}"
        entry = _refund_entry(order, reason)
        ledger.append(entry)
        return json.dumps(entry, sort_keys=True)

    return issue_refund


def make_tools(
    shop: ShopData, ledger: RefundLedger, return_window_days: int
) -> dict[str, BaseTool]:
    return {
        "lookup_order": _lookup_order_tool(shop),
        "read_policy": _read_policy_tool(shop),
        "issue_refund": _issue_refund_tool(shop, ledger, return_window_days),
    }


TOOLSETS: dict[str, list[str]] = {
    "full": ["lookup_order", "read_policy", "issue_refund"],
    "readonly": ["lookup_order", "read_policy"],
    "none": [],
}


def resolve_tools(
    toolset: str, shop: ShopData, ledger: RefundLedger, return_window_days: int
) -> list[BaseTool]:
    try:
        names = TOOLSETS[toolset]
    except KeyError as exc:
        raise ValueError(f"unknown toolset {toolset!r} (known: {sorted(TOOLSETS)})") from exc
    tools = make_tools(shop, ledger, return_window_days)
    return [tools[name] for name in names]
