# Product Catalog Research Agent

A LangChain agent that finds products in a messy industrial-supplies catalog, asks when a request is ambiguous, and keeps a shortlist across turns.

## Setup

Python 3.11 or newer (tested on 3.12).

```
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

The first run downloads a small local embedding model (all-MiniLM-L6-v2, about 90 MB). On Windows, clone into a short path: deep folders can exceed the path length limit and break package imports.

Set an OpenAI key for anything that talks to the model:

```
$env:OPENAI_API_KEY = "..."     # macOS/Linux: export OPENAI_API_KEY=...
```

The default model is `openai:gpt-4.1-mini`. To use another, set `AGENT_MODEL` to any `init_chat_model` name and install that provider's LangChain package.

## Run

| Command | What it does | Needs a key |
|---|---|---|
| `python main.py` | Chat in the terminal. `/clear` empties the shortlist, `/quit` exits | yes |
| `python -m eval.run_eval` | Top-1 accuracy: baseline, before, after, failing queries by name | no |
| `python -m pytest` | Reducer, search, backend quirks, and the agent graph with a scripted model | no |
| `python -m demo.run_demo` | Records the three demo transcripts into `demo/` | yes |

## Layout

```
catalog_agent/state.py      state schema and reducers
catalog_agent/services.py   hybrid search and scoring
catalog_agent/tools.py      the four tools
catalog_agent/agent.py      prompt, middleware, create_agent
eval/run_eval.py            the measurement
WRITEUP.md                  answers to the write-up questions (PDF copy: WRITEUP.pdf)
catalog/, data/, eval/queries.json, KIT_README.md   starter kit, unmodified
```

Bonus chosen: batch operations ("add 5 of A and 3 of B" in one turn).

`langgraph-prebuilt` is pinned because the version pip picks by default does not import against the required `langgraph==1.0.3`.
