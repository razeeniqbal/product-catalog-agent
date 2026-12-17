"""The four agent tools. Every result is JSON of at most MAX_RESULT_CHARS."""

from __future__ import annotations

import asyncio
import json
import re
from typing import Annotated, Any, Dict, Optional

from langchain_core.messages import ToolMessage
from langchain_core.tools import InjectedToolCallId, tool
from langgraph.prebuilt import InjectedState
from langgraph.types import Command

from catalog import ProductNotFound
from catalog_agent.services import get_catalog, get_search

MAX_RESULT_CHARS = 2000
MAX_CHOICES = 5
MAX_DESCRIPTION_CHARS = 1600  # keeps the valve's "do not throttle" warning
MAX_SNIPPET_CHARS = 90


def _dump(payload: dict[str, Any]) -> str:
    return json.dumps(payload, ensure_ascii=False)


def _command(payload: dict[str, Any], tool_call_id: str, **state: Any) -> Command:
    return Command(
        update={"messages": [ToolMessage(_dump(payload), tool_call_id=tool_call_id)], **state}
    )


def _error(code: str, message: str) -> Dict[str, Any]:
    return {"status": "error", "error": code, "message": message}


def _clip(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _summary(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": row["id"],
        "name": row["name"],
        "code": row["code"].strip(),
        "price": row["price"],
        "currency": row["currency"],
        "uom": row["uom"],
        "stock": row["stock"],
        "description": _clip(row["description"], MAX_SNIPPET_CHARS),
    }


def _full_description(text: str) -> tuple[str, bool]:
    """Drop repeated sentences, then whole sentences from the end until it fits."""
    sentences = list(dict.fromkeys(re.split(r"(?<=\.)\s+", text.strip())))
    shortened = False
    while len(sentences) > 1 and len(" ".join(sentences)) > MAX_DESCRIPTION_CHARS:
        sentences.pop()
        shortened = True
    return _clip(" ".join(sentences), MAX_DESCRIPTION_CHARS), shortened


@tool
async def search_products(
    query: str,
    tool_call_id: Annotated[str, InjectedToolCallId],
    category: Optional[str] = None,
) -> Command:
    """Find one product by name, code or description. Use one call per product.

    Args:
        query: the product as the user described it.
        category: only when the user explicitly named a catalog category.
    """
    search = get_search()
    # Embedding is CPU-bound, so it runs off the event loop.
    hits = await asyncio.to_thread(search.search, query, category)

    if not hits:
        return _command(
            {
                "status": "no_results",
                "message": f"Nothing in the catalog matches '{_clip(query, 100)}'. "
                "Try a more common product name, a product code, or one of these categories.",
                "categories": get_catalog().list_categories(),
            },
            tool_call_id,
        )

    if search.is_confident(hits):
        product = _summary(hits[0].product)
        return _command(
            {"status": "selected", "confidence": hits[0].confidence, "product": product},
            tool_call_id,
            selected_product=product,
            known_ids=[product["id"]],
        )

    choices = [{**_summary(h.product), "confidence": h.confidence} for h in hits[:MAX_CHOICES]]
    return _command(
        {
            "status": "needs_clarification",
            "query": _clip(query, 100),
            "question": "Which of these did you mean?"
            if len(choices) > 1
            else "Is this the product you meant?",
            "choices": choices,
        },
        tool_call_id,
    )


@tool
def get_product_details(
    product_id: str, tool_call_id: Annotated[str, InjectedToolCallId]
) -> Command | Dict[str, Any]:
    """Select a product and return its price, stock and full description.

    Args:
        product_id: the exact catalog id, e.g. "P-0001". Keep any leading zeros.
    """
    try:
        row = get_catalog().get_product(product_id)
    except ProductNotFound:
        return _error(
            "product_not_found",
            f"No product has id '{_clip(product_id, 50)}'. Use search_products to find it.",
        )
    description, shortened = _full_description(row["description"])
    details = {**_summary(row), "category": row["category"], "description": description}
    if shortened:
        details["description_shortened"] = True
    return _command(
        {"status": "ok", "product": details},
        tool_call_id,
        selected_product=_summary(row),
        known_ids=[row["id"]],
    )


@tool
def add_to_shortlist(
    product_id: str,
    quantity: int,
    state: Annotated[dict, InjectedState],
    tool_call_id: Annotated[str, InjectedToolCallId],
) -> Command | Dict[str, Any]:
    """Add a quantity of one product to the shortlist. Repeat adds are summed.

    Args:
        product_id: an id search_products selected or get_product_details looked up.
        quantity: whole number of units, at least 1, exactly as the user stated it.
    """
    if quantity < 1:
        return _error("invalid_quantity", "Quantity must be a whole number of at least 1.")
    try:
        row = get_catalog().get_product(product_id)
    except ProductNotFound:
        return _error(
            "product_not_found",
            f"No product has id '{_clip(product_id, 50)}'. Use search_products to find it.",
        )
    if product_id not in (state.get("known_ids") or []):
        return _error(
            "product_not_looked_up",
            "This product has not been selected yet. Call get_product_details with this id, then add it.",
        )

    held = sum(i["quantity"] for i in state.get("shortlist") or [] if i["id"] == product_id)
    total = held + quantity
    payload = {
        "status": "added",
        "id": row["id"],
        "name": row["name"],
        "quantity_added": quantity,
        "uom": row["uom"],
    }
    if row["stock"] is None:
        payload["warning"] = "Stock level is not recorded for this product."
    elif total > row["stock"]:
        payload["warning"] = f"Only {row['stock']} in stock; the shortlist would hold {total}."
    item = {k: row[k] for k in ("id", "name", "price", "currency", "uom")}
    return _command(payload, tool_call_id, shortlist=[{**item, "quantity": quantity}])


@tool
def get_shortlist(state: Annotated[dict, InjectedState]) -> Dict[str, Any]:
    """Show the shortlist with line totals and the running total."""
    shortlist = state.get("shortlist") or []
    if not shortlist:
        return {"status": "empty", "message": "The shortlist is empty."}

    items, totals, unpriced = [], {}, 0
    for item in shortlist:
        line = None
        if item["price"] is None:
            unpriced += 1
        else:
            line = round(item["price"] * item["quantity"], 2)
            totals[item["currency"]] = round(totals.get(item["currency"], 0) + line, 2)
        items.append({**item, "line_total": line})

    payload = {"status": "ok", "item_count": len(items), "totals": totals, "items": items}
    if unpriced:
        payload["note"] = f"{unpriced} item(s) have no price and are not in the total."
    # Totals always cover everything; only the listed lines are cut.
    while len(_dump(payload)) > MAX_RESULT_CHARS:
        items.pop()
        payload["items_not_shown"] = len(shortlist) - len(items)
    return payload


TOOLS = [search_products, get_product_details, add_to_shortlist, get_shortlist]
