"""Exercise 11: BM25, reciprocal rank fusion and retrieval metrics. See README.md."""

from __future__ import annotations

import math  # noqa: F401
import re  # noqa: F401
from collections import Counter  # noqa: F401


def bm25_scores(query: str, documents: list[str], k1: float = 1.5, b: float = 0.75) -> list[float]:
    # TODO
    raise NotImplementedError


def rrf(rankings: list[list], k: int = 60) -> list:
    # TODO
    raise NotImplementedError


def hit_rate_and_mrr(ranked_ids_per_query: list[list], relevant_per_query: list, k: int = 5) -> tuple[float, float]:
    # TODO
    raise NotImplementedError
