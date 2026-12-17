"""Record the demo transcripts with the live model: python -m demo.run_demo"""

from __future__ import annotations

import asyncio
import os
from pathlib import Path

from catalog_agent.agent import DEFAULT_MODEL, build_agent
from main import format_messages, run_turn

DEMOS = {
    "1_ambiguous_search": ["I need a hex bolt M12", "The galvanised one please"],
    "2_state_across_turns": [
        "Add 5 cans of WD40 to my shortlist",
        "Also add 100 metres of CBL-PVC-25 and 2 of the 18 watt LED panels",
        "Add 3 more WD40",
        "Show me my shortlist",
    ],
    "3_error_handling": [
        "Show me product P-9999",
        "Add -4 measuring tapes 5m to my shortlist",
        "Do you sell pizza ovens?",
        "What's on my shortlist?",
    ],
}


async def main() -> None:
    agent = build_agent()
    for name, turns in DEMOS.items():
        config = {"configurable": {"thread_id": name}}
        blocks = []
        for text in turns:
            blocks.append(f"You: {text}\n{format_messages(await run_turn(agent, config, text))}")
        header = f"Unedited run of demo/run_demo.py, model {os.getenv('AGENT_MODEL', DEFAULT_MODEL)}\n\n"
        transcript = header + "\n\n".join(blocks) + "\n"
        Path(__file__).with_name(f"{name}.txt").write_text(transcript, encoding="utf-8")
        print(f"=== {name}\n{transcript}")


if __name__ == "__main__":
    asyncio.run(main())
