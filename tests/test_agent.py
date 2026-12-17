import asyncio
import json

import pytest
from langchain_core.language_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from catalog_agent.agent import build_agent
from catalog_agent.services import get_catalog, get_search
from catalog_agent.state import add_shortlist_items, replace_shortlist

CONFIG = {"configurable": {"thread_id": "t"}}


class ScriptedModel(GenericFakeChatModel):
    """Replays fixed replies and records which tools it was offered each time."""

    offered: list = []

    def bind_tools(self, tools, **kwargs):
        self.offered.append([t.name for t in tools])
        return self


def calls(*pairs):
    return AIMessage(
        "", tool_calls=[{"name": n, "args": a, "id": f"{n}-{i}"} for i, (n, a) in enumerate(pairs)]
    )


def run(*replies, state=None):
    model = ScriptedModel(messages=iter([*replies, AIMessage("done")]), offered=[])
    agent = build_agent(model)
    result = asyncio.run(
        agent.ainvoke({"messages": [HumanMessage("hi")], **(state or {})}, CONFIG)
    )
    tool_messages = [m for m in result["messages"] if isinstance(m, ToolMessage)]
    assert all(len(m.content) <= 2000 for m in tool_messages)
    return result, tool_messages, model


def payloads(messages):
    return [json.loads(m.content) for m in messages]


# -- reducer -----------------------------------------------------------------

def test_reducer_appends_merges_and_does_not_mutate():
    current = [{"id": "a", "quantity": 2}]
    merged = add_shortlist_items(current, [{"id": "a", "quantity": 3}, {"id": "b", "quantity": 1}])
    assert merged == [{"id": "a", "quantity": 5}, {"id": "b", "quantity": 1}]
    assert current == [{"id": "a", "quantity": 2}]


def test_reducer_replace_signal():
    current = [{"id": "a", "quantity": 2}]
    assert add_shortlist_items(current, replace_shortlist()) == []
    assert add_shortlist_items(current, replace_shortlist([{"id": "b", "quantity": 1}])) == [
        {"id": "b", "quantity": 1}
    ]
    assert add_shortlist_items(None, None) == []


# -- search ------------------------------------------------------------------

@pytest.mark.parametrize(
    "query, expected",
    [("FST-HB-M12X50", "P-0001"), ("cbl-pvc-25", "P-0011"), ("wd40", "P-0055"),
     ("armoured cable 6mm", "P-0022")],
)
def test_auto_select(query, expected):
    hits = get_search().search(query)
    assert hits[0].product["id"] == expected
    assert get_search().is_confident(hits)


@pytest.mark.parametrize(
    "query, both",
    [("hex bolt m12", {"P-0001", "P-0002"}), ("cable gland pg16", {"P-0017", "P-0018"}),
     ("SW-2G-13A", {"P-0030", "P-0031"}), ("TORQMAX", {"P-0042", "P-0043"}),
     ("MCB-63A-C", {"P-0023", "P-0024"})],
)
def test_lookalikes_are_never_auto_selected(query, both):
    hits = get_search().search(query)
    assert {h.product["id"] for h in hits[:2]} == both
    assert not get_search().is_confident(hits)


@pytest.mark.parametrize(
    "query", ["safety boots size 9", "hrc fuse 63a", "pvc pipe 50mm", "copper busbar 200a"]
)
def test_a_size_we_do_not_sell_is_never_auto_selected(query):
    hits = get_search().search(query)
    assert hits and not get_search().is_confident(hits)


def test_category_filter_works_and_merges_the_misspelt_one():
    assert {h.product["category"] for h in get_search().search("pvc", "Plumbing")} == {"Plumbing"}
    assert get_search().search("ceiling fan", "Electrical")[0].product["id"] == "P-0034"


def test_empty_and_off_catalog_queries_find_nothing():
    assert get_search().search("  ") == [] == get_search().search("pizza")


# -- through the real agent graph ----------------------------------------------

def test_auto_select_updates_state():
    result, messages, _ = run(calls(("search_products", {"query": "wd40"})))
    assert payloads(messages)[0]["status"] == "selected"
    assert result["selected_product"]["id"] == "P-0055"


def test_clarification_is_shown_word_for_word_without_the_model():
    result, messages, model = run(
        calls(("search_products", {"query": "wd40"}), ("search_products", {"query": "hex bolt m12"}))
    )
    payload = payloads(messages)[1]
    reply = result["messages"][-1].text
    assert payload["status"] == "needs_clarification" and len(payload["choices"]) == 5
    assert payload["question"] in reply and all(c["id"] in reply for c in payload["choices"])
    assert "Found: WD-40/400ML" in reply
    assert len(model.offered) == 1  # the model was not called again


def test_a_candidate_cannot_be_added_until_it_is_looked_up():
    add = calls(("add_to_shortlist", {"product_id": "P-0002", "quantity": 1}))
    search = calls(("search_products", {"query": "hex bolt m12"}))
    result, _, _ = run(search)
    assert not result.get("known_ids")
    result, messages, _ = run(calls(("get_product_details", {"product_id": "P-0002"})), add)
    assert payloads(messages)[1]["status"] == "added"


def test_batch_add_merges_quantities():
    result, messages, _ = run(
        calls(("search_products", {"query": "wd40"}), ("search_products", {"query": "CBL-PVC-25"})),
        calls(
            ("add_to_shortlist", {"product_id": "P-0055", "quantity": 5}),
            ("add_to_shortlist", {"product_id": "P-0011", "quantity": 3}),
            ("add_to_shortlist", {"product_id": "P-0055", "quantity": 2}),
        ),
        calls(("get_shortlist", {})),
    )
    assert {i["id"]: i["quantity"] for i in result["shortlist"]} == {"P-0055": 7, "P-0011": 3}
    assert payloads(messages)[-1]["totals"] == {"MYR": 173.25}


@pytest.mark.parametrize(
    "args, error",
    [({"product_id": "P-9999", "quantity": 1}, "product_not_found"),
     ({"product_id": "P-0001", "quantity": 1}, "product_not_looked_up"),
     ({"product_id": "P-0001", "quantity": 0}, "invalid_quantity"),
     ({"product_id": "P-0001", "quantity": -5}, "invalid_quantity")],
)
def test_rejected_adds_leave_the_shortlist_alone(args, error):
    result, messages, _ = run(calls(("add_to_shortlist", args)))
    assert payloads(messages)[0]["error"] == error
    assert not result.get("shortlist")


def test_fractional_quantity_is_reported_not_raised():
    result, messages, _ = run(
        calls(("add_to_shortlist", {"product_id": "P-0001", "quantity": 2.5}))
    )
    assert "quantity" in messages[0].content and not result.get("shortlist")


def test_every_product_fits_the_limit():
    ids = [p["id"] for p in get_catalog().all_products()]
    _, messages, _ = run(calls(*[("get_product_details", {"product_id": i}) for i in ids]))
    assert [p["product"]["id"] for p in payloads(messages)] == ids
    valve = payloads(messages)[ids.index("P-0061")]["product"]
    assert valve["description_shortened"] and "throttling" in valve["description"]


def test_long_shortlist_is_cut_but_totalled_in_full():
    rows = get_catalog().all_products()
    shortlist = [{k: r[k] for k in ("id", "name", "price", "currency", "uom")} | {"quantity": 1} for r in rows]
    _, messages, _ = run(calls(("get_shortlist", {})), state={"shortlist": shortlist})
    payload = payloads(messages)[0]
    assert len(payload["items"]) + payload["items_not_shown"] == len(rows)
    assert payload["totals"]["MYR"] == round(sum(r["price"] or 0 for r in rows), 2)
    assert payload["note"].startswith("2 item")
