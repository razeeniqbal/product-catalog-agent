"""Agent assembly: prompt, middleware, model."""

from __future__ import annotations

import json
import os

from langchain.agents import create_agent
from langchain.agents.middleware import wrap_model_call
from langchain.chat_models import init_chat_model
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver

from catalog_agent.services import get_search
from catalog_agent.state import AgentState
from catalog_agent.tools import TOOLS

DEFAULT_MODEL = "openai:gpt-4.1-mini"

SYSTEM_PROMPT = """You help users find products in an industrial supplies catalog and build a shortlist.

Choosing a tool
- User names or describes a product: search_products straight away, one call per product, keeping the user's own words. Never ask for more detail before searching.
- User picks from the choices shown, or gives a catalog id: call get_product_details with that id before you reply, then report price, stock and description.
- User wants to add a product: add_to_shortlist, once it was selected by search_products or looked up with get_product_details. Several products can be added in one turn.
- User asks what is on the shortlist or what it costs: get_shortlist. Never total it yourself.

Handling search results
- selected: use that product. Continue with whatever the user asked for.
- needs_clarification: the choices are shown to the user for you. Their next message is usually the pick; then finish everything they originally asked for.
- no_results: you may retry once using the common trade name for the same item. If that fails too, pass on the tool's message and suggest relevant categories.

Rules
- State only facts found in tool results. A null price means price on request; a null stock means not recorded.
- Add a product only when the user asked to add it. Only then, if the quantity is missing, ask for it. Picking a product is not asking to add it.
- Do not offer next steps or end with a question of your own.
- Never alter an invalid quantity; tell the user what is wrong with it.
- Pass on every tool warning and error in plain words.
- Be brief."""


def clarification_reply(messages: list) -> str | None:
    """The reply for the latest batch of tool results, if any of them asks the user to choose."""
    results = []
    for message in reversed(messages):
        if not isinstance(message, ToolMessage):
            break
        try:
            results.insert(0, json.loads(message.content))
        except ValueError:
            continue  # plain-text validation errors from the framework

    questions = [r for r in results if r.get("status") == "needs_clarification"]
    if not questions:
        return None
    blocks = [f"Found: {r['product']['name']}." for r in results if r.get("status") == "selected"]
    blocks += [r["message"] for r in results if r.get("status") == "no_results"]
    for r in questions:
        lines = [f'"{r["query"]}": {r["question"]}']
        for n, c in enumerate(r["choices"], 1):
            price = "price on request" if c["price"] is None else f"{c['currency']} {c['price']:.2f}"
            lines.append(f"{n}. {c['id']} {c['name']}, {price} per {c['uom']}. {c['description']}")
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


@wrap_model_call
async def clarification_gate(request, handler):
    """Answer an ambiguous search with the tool's own question and choices, word for word.

    The model is skipped for that one reply: with only a prompt it dropped choices,
    reworded the question and added its own.
    """
    reply = clarification_reply(request.messages)
    return AIMessage(reply) if reply else await handler(request)


def build_agent(model=None):
    get_search()  # load the embedding model once, before any parallel tool call
    return create_agent(
        model=model or init_chat_model(os.getenv("AGENT_MODEL", DEFAULT_MODEL), temperature=0),
        tools=TOOLS,
        system_prompt=SYSTEM_PROMPT,
        state_schema=AgentState,
        middleware=[clarification_gate],
        checkpointer=InMemorySaver(),
    )
