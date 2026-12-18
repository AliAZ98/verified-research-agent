"""SQLite index for the knowledge base: collections, documents and chunks (with their vectors).

One file (cache/rag.sqlite by default), no server. Vectors are float32 blobs; search loads a collection's matrix into
memory once and reuses it until the collection changes, which is fast up to a few hundred thousand chunks.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path

import numpy as np

from core.db import connect

SCHEMA = """
CREATE TABLE IF NOT EXISTS collections (name TEXT PRIMARY KEY, created REAL, version INTEGER DEFAULT 0);
CREATE TABLE IF NOT EXISTS documents (
    id INTEGER PRIMARY KEY, collection TEXT, source TEXT, title TEXT, sha256 TEXT, kind TEXT, added REAL,
    chunks INTEGER, UNIQUE(collection, source));
CREATE TABLE IF NOT EXISTS chunks (
    id INTEGER PRIMARY KEY, document_id INTEGER REFERENCES documents(id) ON DELETE CASCADE, collection TEXT,
    position INTEGER, text TEXT, header TEXT, page INTEGER, section TEXT, context TEXT DEFAULT '',
    embedding BLOB, embedding_model TEXT);
CREATE INDEX IF NOT EXISTS chunks_by_collection ON chunks(collection, document_id, position);
"""


class Store:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        with self._db() as db:
            db.executescript(SCHEMA)

    def _db(self):
        db = connect(self.path, timeout=30)
        db.execute("PRAGMA foreign_keys = ON")
        return db

    # ---- writes ------------------------------------------------------------------------------------------
    def _bump(self, db, collection: str) -> None:
        db.execute("INSERT INTO collections(name, created, version) VALUES (?, ?, 1) "
                   "ON CONFLICT(name) DO UPDATE SET version = version + 1", (collection, time.time()))

    def document_hash(self, collection: str, source: str) -> str | None:
        with self._db() as db:
            row = db.execute("SELECT sha256 FROM documents WHERE collection=? AND source=?",
                             (collection, source)).fetchone()
        return row[0] if row else None

    def replace_document(self, collection: str, source: str, title: str, digest: str, kind: str, chunks: list,
                         vectors: np.ndarray | None, model: str | None) -> int:
        with self._lock, self._db() as db:
            db.execute("DELETE FROM documents WHERE collection=? AND source=?", (collection, source))
            cur = db.execute("INSERT INTO documents(collection, source, title, sha256, kind, added, chunks) "
                             "VALUES (?,?,?,?,?,?,?)", (collection, source, title, digest, kind, time.time(),
                                                        len(chunks)))
            doc_id = cur.lastrowid
            db.executemany(
                "INSERT INTO chunks(document_id, collection, position, text, header, page, section, context, "
                "embedding, embedding_model) VALUES (?,?,?,?,?,?,?,?,?,?)",
                [(doc_id, collection, c.index, c.text, c.header, c.page, c.section, getattr(c, "context", ""),
                  None if vectors is None else vectors[i].tobytes(), None if vectors is None else model)
                 for i, c in enumerate(chunks)])
            self._bump(db, collection)
            return doc_id

    def set_embeddings(self, collection: str, ids: list[int], vectors: np.ndarray, model: str) -> None:
        with self._lock, self._db() as db:
            db.executemany("UPDATE chunks SET embedding=?, embedding_model=? WHERE id=?",
                           [(vectors[i].tobytes(), model, cid) for i, cid in enumerate(ids)])
            self._bump(db, collection)

    def delete_document(self, collection: str, source: str) -> int:
        with self._lock, self._db() as db:
            n = db.execute("DELETE FROM documents WHERE collection=? AND source=?", (collection, source)).rowcount
            if n:
                self._bump(db, collection)
            return n

    def delete_collection(self, collection: str) -> int:
        with self._lock, self._db() as db:
            n = db.execute("DELETE FROM documents WHERE collection=?", (collection,)).rowcount
            db.execute("DELETE FROM collections WHERE name=?", (collection,))
            return n

    # ---- reads -------------------------------------------------------------------------------------------
    def version(self, collection: str) -> int:
        with self._db() as db:
            row = db.execute("SELECT version FROM collections WHERE name=?", (collection,)).fetchone()
        return row[0] if row else 0

    def collections(self) -> list[dict]:
        with self._db() as db:
            rows = db.execute(
                "SELECT c.name, COUNT(DISTINCT d.id), COALESCE(SUM(d.chunks), 0) FROM collections c "
                "LEFT JOIN documents d ON d.collection = c.name GROUP BY c.name ORDER BY c.name").fetchall()
            out = []
            for name, docs, chunks in rows:
                models = [r[0] for r in db.execute("SELECT DISTINCT embedding_model FROM chunks WHERE collection=? "
                                                   "AND embedding_model IS NOT NULL", (name,))]
                missing = db.execute("SELECT COUNT(*) FROM chunks WHERE collection=? AND embedding IS NULL",
                                     (name,)).fetchone()[0]
                out.append({"name": name, "documents": docs, "chunks": chunks, "embedding_models": models,
                            "chunks_without_vectors": missing})
        return out

    def documents(self, collection: str) -> list[dict]:
        with self._db() as db:
            rows = db.execute("SELECT source, title, kind, chunks, added FROM documents WHERE collection=? "
                              "ORDER BY added DESC", (collection,)).fetchall()
        return [{"source": s, "title": t, "kind": k, "chunks": c, "added": a} for s, t, k, c, a in rows]

    def load(self, collection: str) -> dict:
        """All chunks of a collection with their vectors (None where missing)."""
        with self._db() as db:
            rows = db.execute(
                "SELECT ch.id, ch.document_id, ch.position, ch.text, ch.header, ch.page, ch.section, ch.context, "
                "ch.embedding, ch.embedding_model, d.source, d.title FROM chunks ch JOIN documents d "
                "ON d.id = ch.document_id WHERE ch.collection=? ORDER BY ch.document_id, ch.position",
                (collection,)).fetchall()
        keys = ("id", "document_id", "position", "text", "header", "page", "section", "context", "embedding",
                "embedding_model", "source", "title")
        return {"chunks": [dict(zip(keys, r)) for r in rows]}
