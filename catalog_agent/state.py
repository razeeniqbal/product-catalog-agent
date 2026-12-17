"""Agent state and its reducers."""

from __future__ import annotations

from typing import Annotated, Any, Dict, List, Optional

from langchain.agents import AgentState as BaseAgentState

REPLACE = "__replace__"


def replace_shortlist(items: list[dict] | None = None) -> list[dict]:
    """Build an update that discards the current shortlist and starts from `items`."""
    return [{REPLACE: True}, *(items or [])]


def add_shortlist_items(current: list[dict] | None, new: list[dict] | None) -> list[dict]:
    """Append new items, summing quantities when the id is already present."""
    new = new or []
    if new and new[0].get(REPLACE):
        current, new = [], new[1:]
    merged = {item["id"]: item for item in current or []}
    for item in new:
        previous = merged.get(item["id"])
        quantity = item["quantity"] + (previous["quantity"] if previous else 0)
        merged[item["id"]] = {**item, "quantity": quantity}
    return list(merged.values())


def keep_last(_: Any, new: Any) -> Any:
    """Parallel tool calls may both select a product; without this LangGraph raises."""
    return new


def union(current: list[str] | None, new: list[str] | None) -> list[str]:
    return list(dict.fromkeys([*(current or []), *(new or [])]))


class AgentState(BaseAgentState):  # supplies `messages` with add_messages
    selected_product: Annotated[Optional[Dict[str, Any]], keep_last]
    shortlist: Annotated[Optional[List[Dict]], add_shortlist_items]
    # Ids auto-selected or looked up, not mere candidates; add_to_shortlist accepts nothing else.
    known_ids: Annotated[Optional[List[str]], union]
