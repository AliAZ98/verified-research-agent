"""Hybrid retrieval over the knowledge base.

    query ─┬─ BM25 (keywords) ──────┐
           └─ dense (embeddings) ───┴─ reciprocal rank fusion ─ rerank (LLM / cross-encoder)
                                     ─ drop near-duplicates ─ add neighbouring chunks ─ cite as [S#] with page

Reciprocal rank fusion (Cormack et al., 2009) needs no score calibration between the two retrievers: each result gets
sum(1 / (k + rank)). Reranking then reads query and passage together, which is where most of the precision comes from.
"""

from __future__ import annotations

import logging
import re
import threading
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from config.settings import PROJECT_ROOT, get_settings
from core import http
from core.exceptions import ToolError
from core.permissions import safe_path
from rag.bm25 import BM25, tokenize
from rag.chunking import chunk_document
from rag.embeddings import make_embedder
from rag.loaders import SUPPORTED, load_bytes
from rag.rerank import make_reranker
from rag.store import Store

log = logging.getLogger(__name__)
MODES = ("hybrid", "bm25", "dense")


@dataclass
class Hit:
    chunk: dict
    score: float
    signals: dict = field(default_factory=dict)
    context_before: str = ""
    context_after: str = ""

    @property
    def location(self) -> str:
        return self.chunk["header"]  # "Title > Section > Subsection (p. 4)"

    @property
    def citation_url(self) -> str:
        url = self.chunk["source"]
        return url + (f"#page={self.chunk['page']}" if self.chunk.get("page") else f"#chunk={self.chunk['position']}")


@dataclass
class SearchResult:
    hits: list[Hit]
    notes: list[str]
    mode: str
    reranked: bool


class KnowledgeBase:
    def __init__(self, config: dict | None = None, index_path: str | Path | None = None):
        self.config = config if config is not None else get_settings().tools.get("rag", {})
        path = Path(index_path or self.config.get("index_path", "cache/rag.sqlite"))
        self.store = Store(path if path.is_absolute() else PROJECT_ROOT / path)
        self.embedder = make_embedder(self.config.get("embedding", {}))
        self._cache: dict[str, tuple[tuple, dict]] = {}
        self._lock = threading.RLock()
        self._reranker = None
        self._reranker_ready = False

    # ---- ingestion ---------------------------------------------------------------------------------------
    def _files(self, path_or_url: str) -> list[tuple[bytes, str, str]]:
        value = path_or_url.strip()
        if value.startswith(("http://", "https://")):
            response = http.request("GET", value, timeout=60, cache_ttl=86400)
            name = value.rstrip("/").rsplit("/", 1)[-1]
            if "pdf" in response.headers.get("Content-Type", "") and not name.endswith(".pdf"):
                name += ".pdf"
            elif "." not in name:
                name += ".html"
            return [(response.content, name, value)]
        root = safe_path(value)
        if root.is_file():
            return [(root.read_bytes(), root.name, root.as_uri())]
        if not root.is_dir():
            raise ToolError(f"{root} does not exist.")
        limit = int(self.config.get("max_files_per_call", 300))
        files = sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED
                       and not any(part.startswith(".") for part in p.relative_to(root).parts))
        if len(files) > limit:
            raise ToolError(f"{root} has {len(files)} supported files; the limit per call is {limit}. "
                            "Add a sub-folder at a time.")
        return [(p.read_bytes(), p.name, p.as_uri()) for p in files]

    def add(self, path_or_url: str, collection: str = "default", contextualize: bool | None = None,
            force: bool = False) -> dict:
        collection = _collection_name(collection)
        contextualize = self.config.get("contextualize", False) if contextualize is None else contextualize
        report = {"collection": collection, "added": [], "unchanged": [], "failed": [], "chunks": 0,
                  "embedded": False, "notes": []}
        ok, why = self.embedder.available()
        if not ok:
            report["notes"].append(f"Keyword search only for now: {why}. Vectors are added later automatically.")
        for data, name, source in self._files(path_or_url):
            try:
                doc = load_bytes(data, name, source)
                if not force and self.store.document_hash(collection, source) == doc.sha256:
                    report["unchanged"].append(name)
                    continue
                chunks = chunk_document(doc, int(self.config.get("chunk_chars", 1100)),
                                        int(self.config.get("overlap_chars", 150)))
                if not chunks:
                    raise ToolError("no text found")
                if contextualize:
                    self._contextualize(doc, chunks)
                vectors = self.embedder.embed_documents([_indexed(c) for c in chunks]) if ok else None
                self.store.replace_document(collection, source, doc.title, doc.sha256, doc.kind, chunks, vectors,
                                            self.embedder.name if ok else None)
                report["added"].append(f"{name} ({len(chunks)} chunks)")
                report["chunks"] += len(chunks)
                report["embedded"] = report["embedded"] or ok
            except Exception as e:  # one bad file must not stop a folder
                report["failed"].append(f"{name}: {type(e).__name__}: {e}")
        return report

    def _contextualize(self, doc, chunks) -> None:
        """Anthropic-style contextual retrieval: one LLM sentence that situates each chunk in its document."""
        reranker = self.reranker()
        if reranker is None or not getattr(reranker, "native", False):
            return
        import requests

        opening = "\n".join(s.text for s in doc.sections)[:4000]
        for c in chunks:
            prompt = (f"<document>\n{opening}\n</document>\nHere is a chunk from this document:\n<chunk>\n{c.text}\n"
                      "</chunk>\nIn one short sentence, say what this chunk is about within the document, to improve "
                      "search retrieval. Answer with the sentence only.")
            try:
                r = requests.post(reranker.url, timeout=120, json={
                    "model": reranker.model, "messages": [{"role": "user", "content": prompt}], "stream": False,
                    "think": False, "options": {"temperature": 0, "num_predict": 80}})
                c.context = r.json()["message"]["content"].strip()
            except Exception as e:
                log.warning("contextualize failed: %s", e)
                return

    # ---- index -------------------------------------------------------------------------------------------
    def _index(self, collection: str) -> dict:
        with self._lock:
            version = (self.store.version(collection), self.embedder.name, self.embedder.available()[0])
            cached = self._cache.get(collection)
            if cached and cached[0] == version:
                return cached[1]
            data = self.store.load(collection)
            chunks = data["chunks"]
            if self._fill_missing_vectors(collection, chunks):
                version = (self.store.version(collection),) + version[1:]
            index = {"chunks": chunks, "bm25": BM25([_indexed_row(c) for c in chunks]),
                     "matrix": None, "rows": []}
            rows = [i for i, c in enumerate(chunks) if c["embedding"] is not None
                    and c["embedding_model"] == self.embedder.name]
            if rows:
                index["matrix"] = np.vstack([np.frombuffer(chunks[i]["embedding"], dtype=np.float32) for i in rows])
                index["rows"] = rows
            self._cache[collection] = (version, index)
            return index

    def _fill_missing_vectors(self, collection: str, chunks: list[dict], limit: int = 5000) -> bool:
        ok, _ = self.embedder.available()
        todo = [c for c in chunks if c["embedding"] is None or c["embedding_model"] != self.embedder.name]
        if not ok or not todo:
            return False
        todo = todo[:limit]
        vectors = self.embedder.embed_documents([_indexed_row(c) for c in todo])
        self.store.set_embeddings(collection, [c["id"] for c in todo], vectors, self.embedder.name)
        for c, v in zip(todo, vectors):
            c["embedding"], c["embedding_model"] = v.tobytes(), self.embedder.name
        return True

    def reranker(self):
        if not self._reranker_ready:
            retrieval = self.config.get("retrieval", {})
            kind = retrieval.get("rerank", "llm")
            model_config = None
            if kind == "llm":
                try:
                    model_config = get_settings().model_config(retrieval.get("rerank_model"))
                except KeyError:
                    model_config = None
            self._reranker = make_reranker(kind, model_config, retrieval.get("cross_encoder_model", ""))
            self._reranker_ready = True
        return self._reranker

    # ---- search ------------------------------------------------------------------------------------------
    def search(self, query: str, collection: str = "default", k: int = 5, mode: str = "hybrid",
               rerank: bool | None = None) -> SearchResult:
        collection = _collection_name(collection)
        if mode not in MODES:
            raise ToolError(f"mode must be one of {MODES}")
        index = self._index(collection)
        chunks, notes = index["chunks"], []
        if not chunks:
            known = ", ".join(c["name"] for c in self.store.collections()) or "none yet"
            raise ToolError(f"The collection '{collection}' is empty. Collections: {known}. "
                            "Add documents with kb_add_documents.")
        retrieval = self.config.get("retrieval", {})
        n_candidates = int(retrieval.get("candidates", 40))
        rankings: dict[str, list[int]] = {}
        if mode in ("hybrid", "bm25"):
            rankings["bm25"] = [i for i, _ in index["bm25"].top(query, n_candidates)]
        if mode in ("hybrid", "dense"):
            ok, why = self.embedder.available()
            if ok and index["matrix"] is not None:
                sims = index["matrix"] @ self.embedder.embed_query(query)
                order = np.argsort(-sims)[:n_candidates]
                rankings["dense"] = [index["rows"][j] for j in order]
            else:
                notes.append(f"dense search unavailable ({why or 'no vectors in this collection yet'}); "
                             "used keyword search")
                if mode == "dense":
                    rankings["bm25"] = [i for i, _ in index["bm25"].top(query, n_candidates)]
        fused = rrf(rankings, int(retrieval.get("rrf_k", 60)))
        if not fused:
            return SearchResult([], notes + ["no passage matched the query"], mode, False)
        signals = {i: {name: ranking.index(i) + 1 for name, ranking in rankings.items() if i in ranking}
                   for i, _ in fused}
        hits = [Hit(chunks[i], s, signals[i]) for i, s in fused]

        reranked = False
        use_rerank = rerank if rerank is not None else retrieval.get("rerank", "llm") != "none"
        if use_rerank and len(hits) > 1:
            reranker = self.reranker()
            top = hits[: int(retrieval.get("rerank_candidates", 15))]
            if reranker is None:
                notes.append("reranker unavailable; results are in fused order")
            else:
                try:
                    scores = reranker.scores(query, [_indexed_row(h.chunk) for h in top])
                    for h, s in zip(top, scores):
                        h.signals["rerank"] = s
                        h.score = s
                    top.sort(key=lambda h: -h.signals["rerank"])
                    hits = top + hits[len(top):]
                    reranked = True
                except Exception as e:
                    notes.append(f"reranking failed ({type(e).__name__}); results are in fused order")
        hits = _dedupe(hits)[:k]
        self._add_neighbours(hits, chunks, int(retrieval.get("neighbours", 1)))
        return SearchResult(hits, notes, mode, reranked)

    def _add_neighbours(self, hits: list[Hit], chunks: list[dict], n: int) -> None:
        if n <= 0:
            return
        by_pos = {(c["document_id"], c["position"]): c for c in chunks}
        for h in hits:
            doc, pos = h.chunk["document_id"], h.chunk["position"]
            before = [by_pos[(doc, p)]["text"] for p in range(pos - n, pos) if (doc, p) in by_pos]
            after = [by_pos[(doc, p)]["text"] for p in range(pos + 1, pos + n + 1) if (doc, p) in by_pos]
            h.context_before, h.context_after = "\n".join(before)[-400:], "\n".join(after)[:400]

    # ---- admin -------------------------------------------------------------------------------------------
    def collections(self) -> list[dict]:
        return self.store.collections()

    def documents(self, collection: str) -> list[dict]:
        return self.store.documents(_collection_name(collection))

    def remove(self, source: str, collection: str) -> int:
        collection = _collection_name(collection)
        matches = [d["source"] for d in self.store.documents(collection)
                   if d["source"] == source or d["source"].endswith("/" + source) or d["title"] == source]
        return sum(self.store.delete_document(collection, s) for s in matches)


def rrf(rankings: dict[str, list[int]], k: int = 60) -> list[tuple[int, float]]:
    scores: dict[int, float] = {}
    for ranking in rankings.values():
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda x: -x[1])


def _dedupe(hits: list[Hit], threshold: float = 0.8) -> list[Hit]:
    kept, seen = [], []
    for h in hits:
        words = set(tokenize(h.chunk["text"]))
        if any(len(words & s) / max(1, len(words | s)) > threshold for s in seen):
            continue
        kept.append(h)
        seen.append(words)
    return kept


def _indexed(chunk) -> str:
    context = getattr(chunk, "context", "")
    return f"{chunk.header}\n{context + chr(10) if context else ''}{chunk.text}"


def _indexed_row(row: dict) -> str:
    return f"{row['header']}\n{row['context'] + chr(10) if row.get('context') else ''}{row['text']}"


def _collection_name(name: str) -> str:
    name = (name or "default").strip().lower()
    if not re.fullmatch(r"[a-z0-9][a-z0-9_\-]{0,63}", name):
        raise ToolError("A collection name uses letters, digits, '-' and '_' (e.g. 'papers', 'thesis-notes').")
    return name


_KB: KnowledgeBase | None = None
_KB_LOCK = threading.Lock()


def get_knowledge_base() -> KnowledgeBase:
    global _KB
    with _KB_LOCK:
        if _KB is None:
            _KB = KnowledgeBase()
        return _KB


def reset_knowledge_base(kb: KnowledgeBase | None = None) -> None:
    """For tests and after config changes."""
    global _KB
    with _KB_LOCK:
        _KB = kb
