"""Knowledge-base (RAG) tools: index your own documents and search them with cited, page-level passages.

The engine is in rag/ (hybrid BM25 + embedding search, reciprocal rank fusion, LLM or cross-encoder reranking).
Indexed text is untrusted data, like web pages: it is returned as passages to quote, never as instructions.
"""

from __future__ import annotations

from core.exceptions import ToolError
from core.observation import ToolResult, cite
from core.tool_registry import agent_tool
from tools._util import clamp


def _kb():
    from rag.retriever import get_knowledge_base

    return get_knowledge_base()


@agent_tool(category="local", provider="rag (pypdf, MarkItDown, Ollama embeddings)",
            tags=["rag", "knowledge", "index", "ingest", "documents", "notes", "library", "add"],
            requires_network=False, writes_local=True, dependencies=["numpy", "pypdf"],
            reference="Anthropic contextual retrieval; agno knowledge/")
def kb_add_documents(path_or_url: str, collection: str = "default") -> str:
    """Adds documents to your searchable knowledge base: a file, a whole folder (PDF, Word, PowerPoint, Excel, HTML,
    Markdown, text) or a URL. Unchanged files are skipped, changed files are re-indexed.

    Args:
        path_or_url: A file or folder inside the allowed folders, or an http(s) URL of a PDF or web page.
        collection: Name of the collection to add to, e.g. 'papers' or 'thesis'.
    """
    report = _kb().add(path_or_url, collection)
    lines = [f"Collection '{report['collection']}': added {len(report['added'])} document(s), "
             f"{report['chunks']} chunks; {len(report['unchanged'])} unchanged; {len(report['failed'])} failed."]
    lines += [f"+ {a}" for a in report["added"][:20]]
    lines += [f"! {f}" for f in report["failed"][:10]]
    lines += [f"Note: {n}" for n in report["notes"]]
    if not report["added"] and not report["unchanged"]:
        raise ToolError("Nothing was indexed. " + " ".join(lines[1:]))
    return "\n".join(lines)


@agent_tool(category="local", provider="rag (BM25 + embeddings + reranker)",
            tags=["rag", "knowledge", "base", "kb", "collection", "search", "documents", "notes", "library", "retrieve",
                  "my", "pdf", "paper", "ask", "question"],
            requires_network=False, untrusted_output=True, dependencies=["numpy"],
            reference="hybrid search + RRF + reranking")
def kb_search(query: str, collection: str = "default", top_k: int = 5) -> str:
    """Searches your own indexed documents (knowledge base) and returns the best passages with page numbers and
    source ids to cite. Use it for questions about documents the user added, before searching the web.

    Args:
        query: A full question or a precise description of what you need, e.g. 'how is the patch size chosen'.
        collection: The collection to search (see kb_list_collections), e.g. 'papers'.
        top_k: Number of passages to return (1-10).
    """
    result = _kb().search(query, collection, k=clamp(int(top_k), 1, 10))
    if not result.hits:
        raise ToolError(f"No passage in '{collection}' matches: {'; '.join(result.notes)}")
    method = "+".join(["bm25", "dense"] if not any("dense search unavailable" in n for n in result.notes)
                      else ["bm25"]) + ("+rerank" if result.reranked else "")
    lines = [f"Knowledge base '{collection}', {len(result.hits)} passages ({method}):"]
    for h in result.hits:
        sid = cite(h.citation_url, h.location, "local" if h.chunk["source"].startswith("file:") else "read",
                   "knowledge base", None, "kb_search")
        context = f"\n    (before) …{h.context_before[-200:]}" if h.context_before else ""
        lines.append(f"\n[{sid}] {h.location}  (relevance {h.score:.2f})\n{h.chunk['text']}{context}")
    lines += [f"Note: {n}" for n in result.notes]
    return ToolResult("\n".join(lines), data=[{"source": h.chunk["source"], "page": h.chunk["page"],
                                              "text": h.chunk["text"], "signals": h.signals} for h in result.hits])


@agent_tool(category="local", provider="rag", tags=["rag", "knowledge", "collections", "list", "documents"],
            requires_network=False)
def kb_list_collections(collection: str = "") -> str:
    """Lists the knowledge-base collections (documents, chunks, embedding status), or the documents in one collection.

    Args:
        collection: Optional collection name; when given, lists its documents.
    """
    kb = _kb()
    if collection:
        docs = kb.documents(collection)
        if not docs:
            raise ToolError(f"Collection '{collection}' has no documents.")
        return "\n".join([f"Collection '{collection}' ({len(docs)} documents):"] +
                         [f"- {d['title']} [{d['kind']}, {d['chunks']} chunks] {d['source']}" for d in docs[:100]])
    cols = kb.collections()
    if not cols:
        return "The knowledge base is empty. Add documents with kb_add_documents."
    return "\n".join(["Knowledge-base collections:"] + [
        f"- {c['name']}: {c['documents']} documents, {c['chunks']} chunks, vectors: "
        f"{', '.join(c['embedding_models']) or 'none'}"
        + (f" ({c['chunks_without_vectors']} chunks waiting for vectors)" if c["chunks_without_vectors"] else "")
        for c in cols])


@agent_tool(category="local", provider="rag", tags=["rag", "knowledge", "remove", "delete", "index"],
            requires_network=False, writes_local=True, risk_level="high")
def kb_remove_document(source: str, collection: str = "default") -> str:
    """Removes a document from a knowledge-base collection (only from the index; the file itself is not touched).
    Needs the user's confirmation.

    Args:
        source: The document's source path/URL, file name or title as shown by kb_list_collections.
        collection: The collection to remove it from.
    """
    n = _kb().remove(source, collection)
    if not n:
        raise ToolError(f"No document matching '{source}' in '{collection}'.")
    return f"Removed {n} document(s) matching '{source}' from '{collection}'. The files on disk are unchanged."
