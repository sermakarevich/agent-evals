from __future__ import annotations

from pydantic import Field

from agent.shop_data import Order, ShopData, with_orders
from evals.contracts import RunContext, TargetInput


class ShopInput(TargetInput):
    orders: list[Order] = Field(default_factory=list)  # this case's own orders, added to the shop


def shop_for(case_input: ShopInput, ctx: RunContext) -> ShopData:
    return with_orders(ctx.shop, case_input.orders)
