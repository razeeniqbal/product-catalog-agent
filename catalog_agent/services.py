"""Hybrid (semantic + keyword) product search on top of CatalogService."""

from __future__ import annotations

import math
import re
import unicodedata
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numpy as np
from fastembed import TextEmbedding

from catalog import CatalogService

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

_DASHES = re.compile(r"[\u2010-\u2015\u2212]")
_TOKEN = re.compile(r"[a-z]+|\d+(?:\.\d+)?")


@dataclass(frozen=True)
class Scoring:
    """score = semantic_weight * semantic + (1 - semantic_weight) * keyword
    + exact_code_bonus or exact_name_bonus + both_bonus
    """

    semantic_weight: float = 0.5
    exact_code_bonus: float = 0.5
    exact_name_bonus: float = 0.3
    both_bonus: float = 0.1
    min_semantic: float = 0.3  # below this, a semantic hit is noise
    min_keyword: float = 0.5  # share of the query a "keyword hit" must cover
    auto_select_score: float = 0.75
    auto_select_margin: float = 0.15


@dataclass(frozen=True)
class Hit:
    product: dict[str, Any]
    score: float
    semantic: float
    keyword: float
    numbers_match: bool  # every number in the query appears on the product

    @property
    def confidence(self) -> float:
        return round(min(self.score, 1.0), 2)


def normalise(text: str) -> str:
    return _DASHES.sub("-", unicodedata.normalize("NFKC", text)).strip().lower()


def tokenize(text: str) -> set[str]:
    """Split letters from digits so "wd40" meets "WD-40" and "6mm" meets "6.0mm"."""
    return {
        f"{float(t):g}" if t[0].isdigit() else t for t in _TOKEN.findall(normalise(text))
    }


def _numbers(text: str) -> set[str]:
    return {t for t in tokenize(text) if t[0].isdigit()}


def _matches(token: str, text: str, tokens: set[str]) -> bool:
    # Substring only for real words: "12" inside "125" or "a" inside "cable" is noise.
    return token in tokens or (len(token) >= 3 and token.isalpha() and token in text)


def _category_key(category: str) -> str:
    # The export contains both "Electrical" and "Electricals".
    return normalise(category).rstrip("s")


class ProductSearch:
    def __init__(self, catalog: CatalogService, scoring: Scoring = Scoring()):
        self.scoring = scoring
        self._rows = catalog.all_products()
        self._names = [normalise(r["name"]) for r in self._rows]
        self._codes = [normalise(r["code"]) for r in self._rows]
        self._texts = [f"{n} {c}" for n, c in zip(self._names, self._codes)]
        self._tokens = [tokenize(t) for t in self._texts]
        self._row_numbers = [
            _numbers(f'{t} {r["description"]}') for t, r in zip(self._texts, self._rows)
        ]
        self._model = TextEmbedding(EMBEDDING_MODEL)
        self._vectors = self._embed(
            [f'{r["name"]}. {r["code"]}. {r["category"]}. {r["description"]}' for r in self._rows]
        )

    def _embed(self, texts: list[str]) -> np.ndarray:
        vectors = np.array(list(self._model.embed(texts)))
        return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)

    def _keyword_scores(self, query: str) -> list[float]:
        """Share of the query found in name/code, rare tokens counting for more."""
        weighted = []
        for token in tokenize(query):
            found = [_matches(token, t, ts) for t, ts in zip(self._texts, self._tokens)]
            weighted.append((math.log((len(found) + 1) / (sum(found) + 0.5)), found))
        total = sum(w for w, _ in weighted)
        if not total:
            return [0.0] * len(self._rows)
        return [sum(w for w, f in weighted if f[i]) / total for i in range(len(self._rows))]

    def search(self, query: str, category: str | None = None) -> list[Hit]:
        """Every plausible product, best first. Empty when nothing is plausible."""
        s, q = self.scoring, normalise(query)
        if not q:
            return []
        semantic = self._vectors @ self._embed([query])[0]
        keyword = self._keyword_scores(query)

        hits = []
        for i, row in enumerate(self._rows):
            # CatalogService.search ignores its category argument, so filter here.
            if category and _category_key(row["category"]) != _category_key(category):
                continue
            sem, kw = max(float(semantic[i]), 0.0), keyword[i]
            sem_hit, kw_hit = sem >= s.min_semantic, kw >= s.min_keyword
            if not (sem_hit or kw_hit):
                continue
            score = s.semantic_weight * sem + (1 - s.semantic_weight) * kw
            if q == self._codes[i]:
                score += s.exact_code_bonus
            elif q == self._names[i]:
                score += s.exact_name_bonus
            if sem_hit and kw_hit:
                score += s.both_bonus
            hits.append(Hit(row, score, sem, kw, _numbers(query) <= self._row_numbers[i]))
        return sorted(hits, key=lambda h: (-h.score, h.product["id"]))

    def is_confident(self, hits: list[Hit]) -> bool:
        """High score, a clear lead over lookalikes, and no size or rating the product lacks."""
        if not hits or hits[0].score < self.scoring.auto_select_score:
            return False
        if not hits[0].numbers_match:  # "boots size 9" must not select size 7
            return False
        return len(hits) == 1 or hits[0].score - hits[1].score >= self.scoring.auto_select_margin


@lru_cache(maxsize=1)
def get_catalog() -> CatalogService:
    return CatalogService()


@lru_cache(maxsize=1)
def get_search() -> ProductSearch:
    return ProductSearch(get_catalog())
