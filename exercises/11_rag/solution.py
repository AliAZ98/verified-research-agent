"""Exercise 11, reference solution."""

from __future__ import annotations

import math
import re
from collections import Counter


def _tokens(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def bm25_scores(query: str, documents: list[str], k1: float = 1.5, b: float = 0.75) -> list[float]:
    docs = [Counter(_tokens(d)) for d in documents]
    lengths = [sum(d.values()) for d in docs]
    avg = sum(lengths) / len(lengths) if lengths else 0
    n = len(docs)
    terms = _tokens(query)
    scores = []
    for doc, length in zip(docs, lengths):
        score = 0.0
        for t in terms:
            f = doc.get(t, 0)
            if not f:
                continue
            n_t = sum(1 for d in docs if t in d)
            idf = math.log(1 + (n - n_t + 0.5) / (n_t + 0.5))
            score += idf * f * (k1 + 1) / (f + k1 * (1 - b + b * length / (avg or 1)))
        scores.append(score)
    return scores


def rrf(rankings: list[list], k: int = 60) -> list:
    scores, first_seen = {}, {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1 / (k + rank)
            first_seen.setdefault(item, len(first_seen))
    return sorted(scores, key=lambda item: (-scores[item], first_seen[item]))


def hit_rate_and_mrr(ranked_ids_per_query: list[list], relevant_per_query: list, k: int = 5) -> tuple[float, float]:
    hits, reciprocal = 0, 0.0
    for ranked, relevant in zip(ranked_ids_per_query, relevant_per_query):
        top = list(ranked)[:k]
        if relevant in top:
            hits += 1
            reciprocal += 1 / (top.index(relevant) + 1)
    n = len(relevant_per_query) or 1
    return hits / n, reciprocal / n
