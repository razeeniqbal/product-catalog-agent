"""What CatalogService really does. These pin its quirks; a failure means the backend changed."""

import asyncio
from collections import Counter

from catalog import CatalogService


def test_category_argument_is_ignored():
    svc = CatalogService()
    everything = svc.search("pvc", limit=50)
    assert svc.search("pvc", category="Plumbing", limit=50) == everything
    assert svc.search("pvc", category="no such category", limit=50) == everything


def test_returned_rows_are_live_references():
    svc = CatalogService()
    svc.get_product("P-0001")["price"] = 999
    assert svc.all_products()[0]["price"] == 999


def test_strict_paging_is_complete_but_legacy_paging_never_ends():
    svc, legacy = CatalogService(), CatalogService(page_mode="legacy")
    pages = [row for o in range(0, 50, 5) for row in svc.search("cable", limit=5, offset=o)]
    assert pages == svc.search("cable", limit=50)
    assert svc.search("cable", limit=5, offset=500) == []
    assert legacy.search("cable", limit=5, offset=500) != []


def test_async_matches_sync():
    svc = CatalogService()
    assert asyncio.run(svc.search_async("cable")) == svc.search("cable")


def test_codes_are_not_unique_but_ids_are():
    rows = CatalogService().all_products()
    assert max(Counter(r["id"] for r in rows).values()) == 1
    assert max(Counter(r["code"].lower() for r in rows).values()) == 2
