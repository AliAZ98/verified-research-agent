"""Measure retrieval quality on your own questions, for each retrieval configuration.

A question set is a JSON list of {"question": ..., "expect": "text that a correct passage contains"} (or "source":
"file name" to accept any passage of that document). Metrics, averaged over questions:

    hit@1, hit@k   share of questions with a correct passage first / in the top k
    MRR            mean of 1 / rank of the first correct passage (0 if none)
    nDCG@k         rank-discounted gain, one relevant passage assumed
    seconds        mean search time

    python -m rag.evaluation --collection demo --questions workspace/demo/rag_eval.json
"""

from __future__ import annotations

import argparse
import json
import math
import time
import unicodedata
from pathlib import Path

CONFIGS = {  # name -> (mode, rerank)
    "bm25": ("bm25", False),
    "dense": ("dense", False),
    "hybrid": ("hybrid", False),
    "hybrid+rerank": ("hybrid", True),
}


def _norm(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).lower().split())


def is_relevant(hit, item: dict) -> bool:
    if item.get("source"):
        return item["source"].lower() in hit.chunk["source"].lower()
    return _norm(item["expect"]) in _norm(hit.chunk["text"])


def evaluate(kb, collection: str, questions: list[dict], k: int = 5, configs: list[str] | None = None) -> dict:
    results = {}
    for name in configs or list(CONFIGS):
        mode, rerank = CONFIGS[name]
        ranks, seconds, notes = [], [], set()
        for item in questions:
            start = time.time()
            result = kb.search(item["question"], collection, k=k, mode=mode, rerank=rerank)
            seconds.append(time.time() - start)
            notes.update(result.notes)
            rank = next((i + 1 for i, h in enumerate(result.hits) if is_relevant(h, item)), None)
            ranks.append(rank)
        n = len(questions) or 1
        results[name] = {
            "hit@1": round(sum(r == 1 for r in ranks) / n, 3),
            f"hit@{k}": round(sum(r is not None for r in ranks) / n, 3),
            "MRR": round(sum(1 / r for r in ranks if r) / n, 3),
            f"nDCG@{k}": round(sum(1 / math.log2(r + 1) for r in ranks if r) / n, 3),
            "seconds": round(sum(seconds) / n, 2),
            "missed": [q["question"] for q, r in zip(questions, ranks) if r is None],
            "notes": sorted(notes),
        }
    return results


def to_markdown(results: dict, k: int = 5) -> str:
    lines = [f"| Configuration | hit@1 | hit@{k} | MRR | nDCG@{k} | s/query |", "|---|---|---|---|---|---|"]
    for name, r in results.items():
        lines.append(f"| {name} | {r['hit@1']:.2f} | {r[f'hit@{k}']:.2f} | {r['MRR']:.2f} | {r[f'nDCG@{k}']:.2f} | "
                     f"{r['seconds']:.2f} |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    from rag.retriever import get_knowledge_base

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--collection", default="default")
    parser.add_argument("--questions", required=True)
    parser.add_argument("-k", type=int, default=5)
    parser.add_argument("--configs", nargs="*", choices=list(CONFIGS))
    args = parser.parse_args(argv)
    questions = json.loads(Path(args.questions).read_text(encoding="utf-8"))
    results = evaluate(get_knowledge_base(), args.collection, questions, args.k, args.configs)
    print(to_markdown(results, args.k))
    for name, r in results.items():
        for q in r["missed"]:
            print(f"  [{name}] missed: {q}")
        for note in r["notes"]:
            print(f"  [{name}] note: {note}")


if __name__ == "__main__":
    main()
