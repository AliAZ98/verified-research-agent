# RAG: the knowledge base

The agent can answer from your own documents with page-level citations. Everything runs locally: an SQLite index,
Ollama embeddings and your Ollama model as the reranker.

```mermaid
flowchart LR
    A[Files / folder / URL] --> B[Loaders<br/>pypdf per page, MarkItDown]
    B --> C[Structure-aware chunks<br/>headings, paragraphs, sentences<br/>+ contextual header]
    C --> D[(SQLite index<br/>chunks + vectors)]
    Q[Question] --> E[BM25]
    Q --> F[Dense<br/>qwen3-embedding]
    D --> E & F
    E --> G[Reciprocal rank fusion]
    F --> G
    G --> H[Rerank top 15<br/>local LLM or cross-encoder]
    H --> I[Drop near-duplicates<br/>add neighbour chunks]
    I --> J["Passages with [S#] + page"] --> K[CodeAgent answer<br/>checked by the verifier]
```

## Why these choices

| Stage | Choice | Reason |
|---|---|---|
| Chunking | Split at headings and pages, then paragraphs and sentences. 1 100 characters with 150 characters of overlap. | Chunks stay on one topic and carry a citable page number. |
| Context | Each chunk is indexed with a header such as `Paper > Methods > Training (p. 7)`. Optional LLM context per chunk (`contextualize: true`). | A cheap form of Anthropic's *contextual retrieval*. A chunk that never names its subject can still be found. |
| Keyword | Okapi BM25, written in plain Python | Exact terms such as model names, numbers and acronyms are where embeddings are weakest. |
| Dense | Ollama `qwen3-embedding:0.6b` with its query instruction | A strong open retrieval embedder in late-2026 comparisons; 639 MB, runs on the GPU next to the 9B model. |
| Fusion | Reciprocal rank fusion, k = 60 | Combines ranks, not scores, so no calibration is needed. |
| Rerank | Your Ollama model grades the top 15 passages 0–10. Thinking is off and the output is JSON. A cross-encoder (`BAAI/bge-reranker-v2-m3`) is optional. | Reranking reads the question and the passage together. It gave the biggest quality gain here. |
| Safety | Indexed text is labelled untrusted. Ingesting from a local path only works inside the allowed folders. `kb_remove_document` needs confirmation. | This follows the same rules as web content. |

## Measured on the demo paper

The test set has 14 questions about the nnU-Net paper (`workspace/demo/rag_eval.json`), most of them paraphrased. It was
run on an RTX 4060 Ti:

```powershell
.venv\Scripts\python -m rag.evaluation --collection demo --questions workspace\demo\rag_eval.json
```

| Configuration | hit@1 | hit@5 | MRR | nDCG@5 | s/query |
|---|---|---|---|---|---|
| BM25 | 0.71 | 0.93 | 0.80 | 0.83 | 0.00 |
| dense | 0.50 | 0.86 | 0.66 | 0.71 | 0.02 |
| hybrid | 0.71 | 0.93 | 0.81 | 0.84 | 0.02 |
| hybrid + rerank | **0.79** | **1.00** | **0.88** | **0.91** | 2.11 |

This is one paper and 14 questions, so treat it as a smoke test. Before relying on the system, write a question set for
your own documents. The evaluator reports misses for each configuration.

## Use it

**Tools**

- `kb_add_documents(path_or_url, collection)` indexes a file, a folder or a URL. Unchanged files are skipped and changed ones are re-indexed.
- `kb_search(query, collection, top_k)` returns cited passages.
- `kb_list_collections()` lists what is indexed.
- `kb_remove_document(source, collection)` removes a document from the index. It needs confirmation.

**Chat**

Pick the **knowledge** profile, or simply ask about "my documents" or "my notes".

**UI**

In the **Knowledge base** tab you can:
- upload files;
- add a folder or URL;
- see the collections and their embedding status;
- try queries with each retrieval mode.

**CLI**

```powershell
.venv\Scripts\python main.py --test-tool kb_add_documents --args "{\"path_or_url\": \"workspace/papers\", \"collection\": \"papers\"}"
.venv\Scripts\python main.py --profile knowledge -q "What loss does the nnU-Net paper use? Use my 'demo' collection."
```

## Configuration (`config/tools.yaml`, section `rag`)

| Setting | Options |
|---|---|
| `embedding.provider` | `ollama`, `sentence_transformers` or `none` |
| `embedding.model` | Any Ollama embedding model. Query and document prefixes are set for qwen3-embedding, nomic-embed, embeddinggemma, e5 and bge. |
| `retrieval.rerank` | `llm`, `cross_encoder` or `none` |
| `retrieval.rerank_model` | Any model from `models.yaml` |
| `retrieval.candidates`, `rerank_candidates`, `neighbours`, `rrf_k` | Retrieval tuning |
| `chunk_chars`, `overlap_chars`, `contextualize` | Chunking |

If the embedding model is missing, search falls back to BM25 and says so. The missing vectors are computed on the
first search after the model becomes available. If you switch embedding models, the vectors are rebuilt the same way.

## Limits and next steps

- **Scanned PDFs** have no text layer. Run OCR first; `ocr_image` needs Tesseract.
- **Tables** come out as flattened text from pypdf. For table-heavy PDFs, Docling, as used in your original agent, gives better structure.
- **Scale.** Vectors are searched in memory with NumPy. This is fine up to a few hundred thousand chunks; beyond that, use an ANN index such as LanceDB or FAISS.
- **Ideas not implemented yet:**
  - query rewriting or HyDE for vague questions;
  - GraphRAG-style entity graphs for questions that span many documents;
  - late-interaction retrievers such as ColBERT and ColPali, the latter for figures.
