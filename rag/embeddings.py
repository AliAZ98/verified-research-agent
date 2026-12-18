"""Embedding back-ends: Ollama (default), sentence-transformers, or none.

Many retrieval embedding models are trained with different prefixes for queries and documents; using the wrong one
costs several points of recall. The prefixes below follow each model's card.
"""

from __future__ import annotations

import time

import numpy as np
import requests

from core.exceptions import ProviderUnavailableError

PREFIXES = {  # model name fragment -> (query prefix, document prefix)
    "qwen3-embedding": ("Instruct: Given a question, retrieve passages that answer it\nQuery: ", ""),
    "nomic-embed": ("search_query: ", "search_document: "),
    "embeddinggemma": ("task: search result | query: ", "title: none | text: "),
    "e5": ("query: ", "passage: "),
    "bge": ("Represent this sentence for searching relevant passages: ", ""),
}


def prefixes(model: str) -> tuple[str, str]:
    for fragment, pair in PREFIXES.items():
        if fragment in model.lower():
            return pair
    return "", ""


def _normalize(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return (vectors / np.where(norms == 0, 1, norms)).astype(np.float32)


class Embedder:
    name = "none"

    def available(self) -> tuple[bool, str]:
        return False, "no embedding model configured"

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        raise NotImplementedError

    def embed_query(self, text: str) -> np.ndarray:
        raise NotImplementedError


class OllamaEmbedder(Embedder):
    def __init__(self, model: str, base_url: str = "http://127.0.0.1:11434", batch_size: int = 32):
        self.model, self.base_url, self.batch_size = model, base_url.rstrip("/"), batch_size
        self.name = f"ollama:{model}"
        self.query_prefix, self.doc_prefix = prefixes(model)
        self._checked: tuple[float, tuple[bool, str]] | None = None

    def available(self) -> tuple[bool, str]:
        if self._checked and time.time() - self._checked[0] < 60:
            return self._checked[1]
        try:
            tags = requests.get(f"{self.base_url}/api/tags", timeout=5).json().get("models", [])
            names = {m["name"] for m in tags} | {m["name"].removesuffix(":latest") for m in tags}
            result = (True, "") if self.model in names else (
                False, f"Ollama model '{self.model}' is not pulled (ollama pull {self.model})")
        except requests.RequestException:
            result = (False, f"Ollama is not reachable at {self.base_url}")
        self._checked = (time.time(), result)
        return result

    def _embed(self, texts: list[str]) -> np.ndarray:
        out = []
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i:i + self.batch_size]
            try:
                response = requests.post(f"{self.base_url}/api/embed",
                                         json={"model": self.model, "input": batch, "truncate": True}, timeout=300)
                response.raise_for_status()
            except requests.RequestException as e:
                raise ProviderUnavailableError(f"Ollama embedding failed: {e}") from e
            out.extend(response.json()["embeddings"])
        return _normalize(np.asarray(out, dtype=np.float32))

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return self._embed([self.doc_prefix + t for t in texts])

    def embed_query(self, text: str) -> np.ndarray:
        return self._embed([self.query_prefix + text])[0]


class SentenceTransformerEmbedder(Embedder):
    def __init__(self, model: str):
        self.model_name, self.name = model, f"st:{model}"
        self.query_prefix, self.doc_prefix = prefixes(model)
        self._model = None

    def available(self) -> tuple[bool, str]:
        try:
            import sentence_transformers  # noqa: F401
            return True, ""
        except ImportError:
            return False, "pip install sentence-transformers"

    def _get(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name)
        return self._model

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return _normalize(np.asarray(self._get().encode([self.doc_prefix + t for t in texts])))

    def embed_query(self, text: str) -> np.ndarray:
        return _normalize(np.asarray(self._get().encode([self.query_prefix + text])))[0]


def make_embedder(config: dict) -> Embedder:
    provider = (config or {}).get("provider", "ollama")
    if provider == "ollama":
        return OllamaEmbedder(config.get("model", "qwen3-embedding:0.6b"),
                              config.get("base_url", "http://127.0.0.1:11434"), int(config.get("batch_size", 32)))
    if provider == "sentence_transformers":
        return SentenceTransformerEmbedder(config["model"])
    return Embedder()
