from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    NonNegativeInt,
    TypeAdapter,
    model_validator,
)

DEFAULT_DATA_DIR = Path(__file__).resolve().parent.parent / "data"


class Order(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    order_id: str = Field(pattern=r"^ORD-\d+$")
    customer: str
    item: str
    amount_usd: float = Field(gt=0)
    status: Literal["delivered", "in_transit"]
    days_since_delivery: NonNegativeInt | None = None

    @model_validator(mode="after")
    def _only_delivered_orders_have_delivery_days(self) -> Order:
        if (self.status == "delivered") != (self.days_since_delivery is not None):
            raise ValueError("set days_since_delivery for a delivered order, and only for one")
        return self


@dataclass(frozen=True)
class ShopData:
    orders: dict[str, Order]
    policies: dict[str, str]


def _orders_by_id(orders: list[Order]) -> dict[str, Order]:
    return {order.order_id: order for order in orders}


def load_shop_data(data_dir: Path = DEFAULT_DATA_DIR) -> ShopData:
    records = json.loads((data_dir / "orders.json").read_text(encoding="utf-8"))
    policy_files = sorted((data_dir / "policies").glob("*.md"))
    return ShopData(
        orders=_orders_by_id(TypeAdapter(list[Order]).validate_python(records)),
        policies={path.stem: path.read_text(encoding="utf-8").strip() for path in policy_files},
    )


def with_orders(shop: ShopData, orders: list[Order]) -> ShopData:
    return replace(shop, orders={**shop.orders, **_orders_by_id(orders)})
