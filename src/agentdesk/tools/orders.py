"""Order-status tools over a small in-memory order book (made-up data)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from agentdesk.tools.base import Tool

ORDER_ID_PATTERN = r"^ORD-\d{4,}$"

_ORDERS: dict[str, dict[str, object]] = {
    "ORD-1001": {
        "status": "Delivered",
        "eta": "2026-12-02",
        "events": [
            "2026-11-28 Packed at Columbus warehouse",
            "2026-11-29 Departed carrier facility",
            "2026-12-02 Delivered, left at front door",
        ],
    },
    "ORD-1002": {
        "status": "Shipped",
        "eta": "2026-12-31",
        "events": [
            "2026-12-27 Packed at Columbus warehouse",
            "2026-12-28 In transit, Indianapolis hub",
        ],
    },
    "ORD-1003": {"status": "Processing", "eta": None, "events": []},
    "ORD-1004": {
        "status": "Packed",
        "eta": "2027-01-03",
        "events": [
            "2026-12-29 Packed at Columbus warehouse",
        ],
    },
    "ORD-1005": {"status": "Cancelled", "eta": None, "events": []},
    "ORD-1006": {
        "status": "Delayed",
        "eta": "2027-01-06",
        "events": [
            "2026-12-20 Packed at Columbus warehouse",
            "2026-12-26 Weather delay at carrier hub",
        ],
    },
}


class OrderArgs(BaseModel):
    order_id: str = Field(pattern=ORDER_ID_PATTERN, description="Order number such as ORD-1002")


class OrderStatus(BaseModel):
    order_id: str
    status: Literal["Processing", "Packed", "Shipped", "Delivered", "Cancelled", "Delayed"]
    eta: str | None


class Tracking(BaseModel):
    order_id: str
    events: list[str]


def get_order_status(args: OrderArgs) -> OrderStatus | dict[str, str]:
    row = _ORDERS.get(args.order_id)
    if row is None:
        return {"error": "order not found"}
    return OrderStatus.model_validate({"order_id": args.order_id, **row})


def get_shipment_tracking(args: OrderArgs) -> Tracking | dict[str, str]:
    row = _ORDERS.get(args.order_id)
    if row is None:
        return {"error": "order not found"}
    events = row["events"]
    assert isinstance(events, list)
    return Tracking(order_id=args.order_id, events=[str(e) for e in events])


def order_tools() -> list[Tool]:
    return [
        Tool(
            "get_order_status", "Get the status and ETA of an order.", OrderArgs, get_order_status
        ),
        Tool(
            "get_shipment_tracking",
            "Get carrier scan events for an order.",
            OrderArgs,
            get_shipment_tracking,
        ),
    ]
