"""Chat with the agent in the terminal. /clear empties the shortlist, /quit exits."""

from __future__ import annotations

import asyncio

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from catalog_agent.agent import build_agent
from catalog_agent.state import replace_shortlist


async def run_turn(agent, config: dict, text: str, **state) -> list:
    """Send one user message and return the messages it produced."""
    before = (await agent.aget_state(config)).values.get("messages", [])
    result = await agent.ainvoke({"messages": [HumanMessage(text)], **state}, config)
    return result["messages"][len(before) + 1 :]


def format_messages(messages: list) -> str:
    lines = []
    for m in messages:
        if isinstance(m, AIMessage):
            lines += [f"  [call] {c['name']}({c['args']})" for c in m.tool_calls]
            if m.text:
                lines.append(f"Agent: {m.text}")
        elif isinstance(m, ToolMessage):
            lines.append(f"  [result] {m.content}")
    return "\n".join(lines)


async def main() -> None:
    agent = build_agent()
    config = {"configurable": {"thread_id": "cli"}}
    print(__doc__)
    pending: dict = {}
    while True:
        try:
            text = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if text == "/quit":
            break
        if text == "/clear":
            pending = {"shortlist": replace_shortlist()}
            print("Shortlist cleared.")
        elif text:
            print(format_messages(await run_turn(agent, config, text, **pending)))
            pending = {}


if __name__ == "__main__":
    asyncio.run(main())
