"""Retrieval-augmented generation over your own documents.

Pipeline (each step is a small module you can read on its own):

    loaders.py     file / URL  ->  sections with page numbers and heading paths (pypdf, MarkItDown)
    chunking.py    sections    ->  structure-aware chunks with a contextual header ("doc > section, p. 4")
    embeddings.py  chunks      ->  vectors (Ollama qwen3-embedding, sentence-transformers, or none)
    store.py       SQLite index: collections, documents (sha256 for change detection), chunks, vectors
    bm25.py        keyword retrieval (Okapi BM25), no dependencies
    retriever.py   hybrid search: BM25 + dense, reciprocal rank fusion, reranking, near-duplicate removal,
                   neighbour-chunk context, [S#] citations down to the page
    rerank.py      LLM listwise reranker (your Ollama model) or a cross-encoder
    evaluation.py  hit@k / MRR / nDCG for bm25, dense, hybrid and hybrid+rerank on your own questions

The agent uses it through the knowledge-base tools in tools/local/knowledge_base.py.
"""

from rag.retriever import KnowledgeBase, get_knowledge_base  # noqa: F401
