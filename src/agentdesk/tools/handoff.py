"""Escalation tool: opens a human-handoff ticket."""

from __future__ import annotations

import itertools
from typing import Literal

from pydantic import BaseModel, Field

from agentdesk.tools.base import Tool

_counter = itertools.count(5001)


class HandoffArgs(BaseModel):
    summary: str = Field(min_length=1, max_length=500, description="What the customer needs")
    priority: Literal["normal", "high"] = "normal"


class HandoffTicket(BaseModel):
    ticket_id: str
    priority: str
    expected_response: str


def create_handoff_ticket(args: HandoffArgs) -> HandoffTicket:
    return HandoffTicket(
        ticket_id=f"TCK-{next(_counter)}",
        priority=args.priority,
        expected_response="4 business hours" if args.priority == "high" else "1 business day",
    )


def handoff_tools() -> list[Tool]:
    return [
        Tool(
            "create_handoff_ticket",
            "Open a ticket for a human support agent.",
            HandoffArgs,
            create_handoff_ticket,
        )
    ]
