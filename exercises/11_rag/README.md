# 11 · Retrieval-augmented generation (RAG)

## Learning objectives
- Understand the stages of a modern RAG retriever: chunking, keyword and dense retrieval, fusion, reranking.
- Implement Okapi BM25 and reciprocal rank fusion (RRF) from scratch.
- Measure retrieval with hit@k and MRR instead of judging by eye.

## Concept
An LLM answers well about your documents only if the right passages reach its prompt. Production systems in 2026
combine two first-stage retrievers: **BM25**, which matches exact terms such as model names, numbers and acronyms, and
**dense embeddings**, which match meaning ("objective" ≈ "loss"). The two score scales are not comparable, so
**reciprocal rank fusion** combines *ranks* instead: `score(d) = Σ 1 / (k + rank(d))` with k = 60. A **reranker** (a
cross-encoder or an LLM) then reads query and passage together to order the top 10–20. Measure every change. On the
nnU-Net demo paper, `python -m rag.evaluation` gave these results here:

| Configuration | hit@1 | hit@5 | MRR |
|---|---|---|---|
| BM25 | 0.71 | 0.93 | 0.80 |
| dense | 0.50 | 0.86 | 0.66 |
| hybrid | 0.71 | 0.93 | 0.81 |
| hybrid + rerank | 0.79 | 1.00 | 0.88 |

The project's implementation is in `rag/`; the agent uses it through `kb_search`.

## Task
In `starter.py`:
1. `bm25_scores(query, documents, k1=1.5, b=0.75)`: tokenise as lowercase `\w+` words. For each document return
   `Σ idf(t) · f·(k1+1) / (f + k1·(1 − b + b·len/avg_len))` over query terms `t`, where `f` is the term's count in the
   document and `idf(t) = ln(1 + (N − n_t + 0.5) / (n_t + 0.5))`.
2. `rrf(rankings, k=60)`: `rankings` is a list of ranked lists of document ids. Return the ids sorted by fused score,
   highest first. Break ties by first appearance.
3. `hit_rate_and_mrr(ranked_ids_per_query, relevant_per_query, k)`: return `(hit@k, MRR)`; MRR counts only ranks ≤ k.

## Hints
- `collections.Counter` gives term counts; `math.log` is the natural log.
- A term that is in no document adds nothing; an empty query gives all zeros.
- Compare your BM25 with `rag/bm25.py`, which also removes stopwords and plural endings.
