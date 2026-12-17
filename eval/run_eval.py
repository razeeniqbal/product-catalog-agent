"""Top-1 accuracy of the hybrid search: baseline, before and after one tuning change.

Run from the repo root: python -m eval.run_eval
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

from catalog_agent.services import Scoring, get_catalog, get_search

QUERIES = json.loads(Path(__file__).with_name("queries.json").read_text(encoding="utf-8"))
BEFORE = Scoring()
AFTER = replace(BEFORE, min_semantic=0.15)
# Not from the kit: things this catalog does not sell, where the right answer is "no results".
OFF_CATALOG = [
    "pizza", "office chair", "laptop", "coffee", "birthday cake", "dog food",
    "paracetamol", "bicycle", "mobile phone", "running shoes",
]


def report(label: str, top1: dict[str, str | None]) -> set[str]:
    failed = [q for q in QUERIES if top1[q["query"]] != q["expected_id"]]
    print(f"\n{label}: {len(QUERIES) - len(failed)}/{len(QUERIES)}")
    for q in failed:
        print(f"  FAIL {q['query']!r}: expected {q['expected_id']}, got {top1[q['query']]}")
    return {q["query"] for q in failed}


def run(label: str, scoring: Scoring) -> set[str]:
    search = get_search()
    search.scoring = scoring
    results = {q["query"]: search.search(q["query"]) for q in QUERIES}
    failed = report(label, {q: h[0].product["id"] if h else None for q, h in results.items()})
    auto = [q for q, h in results.items() if search.is_confident(h)]
    print(f"  auto-selected {len(auto)}, of which wrong: {[q for q in auto if q in failed]}")
    leaked = [q for q in OFF_CATALOG if search.search(q)]
    print(f"  off-catalog queries that returned products: {len(leaked)}/{len(OFF_CATALOG)} {leaked}")
    return failed


if __name__ == "__main__":
    catalog = get_catalog()
    rows = {q["query"]: catalog.search(q["query"], limit=1) for q in QUERIES}
    report("CatalogService keyword baseline", {q: r[0]["id"] if r else None for q, r in rows.items()})
    before = run(f"Before (min_semantic={BEFORE.min_semantic})", BEFORE)
    after = run(f"After  (min_semantic={AFTER.min_semantic})", AFTER)
    print(f"\nFixed by the change:  {sorted(before - after)}")
    print(f"Broken by the change: {sorted(after - before)}")
