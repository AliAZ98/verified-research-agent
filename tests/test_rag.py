"""RAG: loaders, chunking, BM25, fusion, the index, hybrid search, reranking fallbacks, the tools and evaluation.

Embeddings and the reranker are replaced by small deterministic fakes, so these tests need neither Ollama nor a model.
The real models are exercised in tests/test_live.py (marked llm).
"""

import zlib

import numpy as np
import pytest

from rag.bm25 import BM25, tokenize
from rag.chunking import chunk_document, split_text
from rag.embeddings import Embedder, prefixes
from rag.evaluation import evaluate
from rag.loaders import Section, load_bytes, markdown_sections
from rag.retriever import KnowledgeBase, reset_knowledge_base, rrf

NOTES = """# Thesis notes

## Loss function

We train with a compound loss: Dice loss plus cross-entropy, weighted equally.

## Optimizer

AdamW with a cosine learning-rate schedule and 1000 warm-up steps.

## Data

The dataset is BraTS 2021 with 1251 MRI cases, split 80/10/10 by patient.
"""

SYNONYMS = {"objective": "loss", "criterion": "loss", "optimiser": "optimizer", "scans": "mri", "patients": "cases"}


class FakeEmbedder(Embedder):
    """Hashing bag-of-words with a few synonyms, so 'objective' lands near 'loss' like a real embedding would."""
    name = "fake:bow"

    def available(self):
        return True, ""

    def _vec(self, text):
        v = np.zeros(256, dtype=np.float32)
        for t in tokenize(text):
            v[zlib.crc32(SYNONYMS.get(t, t).encode()) % 256] += 1
        n = np.linalg.norm(v)
        return v / n if n else v

    def embed_documents(self, texts):
        return np.vstack([self._vec(t) for t in texts])

    def embed_query(self, text):
        return self._vec(text)


class ReverseReranker:
    native = False

    def scores(self, query, passages):
        return list(range(len(passages)))  # prefers the last candidate: proves the reranker's order wins


class BrokenReranker:
    def scores(self, query, passages):
        raise RuntimeError("model down")


CONFIG = {"chunk_chars": 300, "overlap_chars": 40, "embedding": {"provider": "none"},
          "retrieval": {"candidates": 20, "rerank": "none", "neighbours": 1}}


@pytest.fixture()
def kb(tmp_path, test_dir):
    base = KnowledgeBase(dict(CONFIG), index_path=tmp_path / "rag.sqlite")
    base.embedder = FakeEmbedder()
    (test_dir / "notes.md").write_text(NOTES, encoding="utf-8")
    (test_dir / "other.txt").write_text("Unrelated text about cooking pasta with tomato sauce and basil.",
                                        encoding="utf-8")
    yield base
    reset_knowledge_base(None)


def test_markdown_sections_keep_heading_paths():
    sections = markdown_sections(NOTES)
    assert [s.headings for s in sections] == [["Thesis notes", "Loss function"], ["Thesis notes", "Optimizer"],
                                              ["Thesis notes", "Data"]]


def test_markdown_headings_inside_code_blocks_are_ignored():
    sections = markdown_sections("# A\ntext\n```\n# not a heading\n```\nmore")
    assert len(sections) == 1 and "# not a heading" in sections[0].text


def test_pdf_loader_pages_and_ligatures():
    from pathlib import Path

    pdf = Path(__file__).resolve().parents[1] / "workspace" / "demo" / "paper.pdf"
    if not pdf.exists():
        pytest.skip("demo PDF not downloaded")
    doc = load_bytes(pdf.read_bytes(), "paper.pdf", pdf.as_uri())
    assert doc.kind == "pdf" and doc.sections[0].page == 1
    assert "ﬁ" not in "".join(s.text for s in doc.sections)


def test_split_text_respects_size_and_overlap():
    text = " ".join(f"Sentence number {i} is here." for i in range(80))
    chunks = split_text(text, 200, 50)
    assert all(len(c) <= 260 for c in chunks) and len(chunks) > 5
    assert chunks[1].split()[0] != "Sentence" or chunks[0][-30:].split()[-1] in chunks[1]  # some overlap


def test_chunks_carry_contextual_header_and_page():
    doc = load_bytes(NOTES.encode(), "notes.md", "file:///notes.md")
    chunks = chunk_document(doc, 300, 40)
    assert chunks[0].header == "Thesis notes > Loss function"
    pdf_like = type(doc)("file:///x.pdf", "Paper", "h", [Section("Some words on page three here.", page=3)], "pdf")
    assert chunk_document(pdf_like)[0].header == "Paper (p. 3)"


def test_bm25_ranks_exact_terms():
    bm = BM25(["dice loss and cross entropy", "adamw optimizer cosine schedule", "brats mri cases"])
    assert bm.top("which optimizer", 1)[0][0] == 1
    assert bm.top("zebra", 3) == []


def test_rrf_rewards_agreement():
    fused = rrf({"bm25": [1, 2, 3], "dense": [2, 4, 1]})
    assert [i for i, _ in fused][:2] == [2, 1]


def test_query_prefixes_follow_model_cards():
    assert prefixes("qwen3-embedding:0.6b")[0].startswith("Instruct:")
    assert prefixes("nomic-embed-text") == ("search_query: ", "search_document: ")


def test_add_search_and_skip_unchanged(kb, test_dir):
    report = kb.add(str(test_dir), "thesis")
    assert len(report["added"]) == 2 and report["embedded"] and not report["failed"]
    assert kb.add(str(test_dir), "thesis")["unchanged"] == ["notes.md", "other.txt"]
    result = kb.search("Which optimizer and schedule?", "thesis", k=2)
    assert result.hits[0].chunk["section"] == "Thesis notes > Optimizer"
    assert set(result.hits[0].signals) == {"bm25", "dense"}


def test_dense_search_finds_paraphrases_keyword_search_misses(kb, test_dir):
    kb.add(str(test_dir), "thesis")
    query = "what objective is minimised"
    assert not kb.search(query, "thesis", mode="bm25").hits
    assert "Dice loss" in kb.search(query, "thesis", mode="dense").hits[0].chunk["text"]
    assert "Dice loss" in kb.search(query, "thesis", mode="hybrid").hits[0].chunk["text"]


def test_changed_file_is_reindexed(kb, test_dir):
    kb.add(str(test_dir), "thesis")
    (test_dir / "notes.md").write_text(NOTES.replace("AdamW", "SGD with momentum"), encoding="utf-8")
    assert kb.add(str(test_dir / "notes.md"), "thesis")["added"]
    assert "SGD" in kb.search("optimizer", "thesis", k=1).hits[0].chunk["text"]
    assert kb.collections()[0]["documents"] == 2


def test_keyword_only_until_vectors_exist_then_backfilled(kb, test_dir):
    kb.embedder = Embedder()  # no embedding model yet
    report = kb.add(str(test_dir), "thesis")
    assert not report["embedded"] and "Keyword search only" in report["notes"][0]
    result = kb.search("optimizer", "thesis")
    assert result.hits and any("dense search unavailable" in n for n in result.notes)
    assert kb.collections()[0]["chunks_without_vectors"] > 0
    kb.embedder = FakeEmbedder()  # model pulled later: the next search embeds the missing chunks
    assert "dense" in kb.search("optimizer", "thesis").hits[0].signals
    assert kb.collections()[0]["chunks_without_vectors"] == 0


def test_reranker_order_wins_and_failures_fall_back(kb, test_dir):
    kb.add(str(test_dir), "thesis")
    kb._reranker, kb._reranker_ready = ReverseReranker(), True
    plain = kb.search("loss optimizer data", "thesis", k=3, rerank=False)
    reranked = kb.search("loss optimizer data", "thesis", k=3, rerank=True)
    assert reranked.reranked and reranked.hits[0].chunk["id"] != plain.hits[0].chunk["id"]
    kb._reranker = BrokenReranker()
    fallback = kb.search("loss optimizer data", "thesis", k=3, rerank=True)
    assert not fallback.reranked and "reranking failed" in fallback.notes[0]


def test_neighbours_and_dedupe(kb, test_dir):
    kb.add(str(test_dir), "thesis")
    hit = next(h for h in kb.search("AdamW cosine", "thesis", k=3).hits if "AdamW" in h.chunk["text"])
    assert "Dice" in hit.context_before and "BraTS" in hit.context_after


def test_errors_are_actionable(kb, test_dir):
    from core.exceptions import ToolError

    with pytest.raises(ToolError, match="empty"):
        kb.search("x", "nothing")
    with pytest.raises(ToolError, match="collection name"):
        kb.search("x", "../etc")
    with pytest.raises(Exception):
        kb.add("C:/Windows/system.ini", "thesis")  # outside the allowed folders


def test_remove_document(kb, test_dir):
    kb.add(str(test_dir), "thesis")
    assert kb.remove("other.txt", "thesis") == 1
    assert [d["title"] for d in kb.documents("thesis")] == ["Thesis notes"]
    assert (test_dir / "other.txt").exists()  # only the index entry is removed


def test_tools_cite_pages_and_remove_needs_confirmation(kb, test_dir, run_ctx, registry):
    from tools.local import knowledge_base as kbt

    reset_knowledge_base(kb)
    assert "added 2 document(s)" in str(kbt.kb_add_documents(path_or_url=str(test_dir), collection="thesis"))
    out = str(kbt.kb_search(query="Which dataset and how many cases?", collection="thesis", top_k=2))
    assert "\n[S1] Thesis notes > Data" in out and "BraTS" in out
    assert run_ctx.sources["S1"].kind == "local" and "#chunk=" in run_ctx.sources["S1"].url
    assert "thesis: 2 documents" in str(kbt.kb_list_collections())
    from core.permissions import needs_confirmation

    assert needs_confirmation(registry.get("kb_remove_document"))
    assert not needs_confirmation(registry.get("kb_search"))


def test_kb_search_is_selected_for_questions_about_my_documents(registry, settings):
    from core.tool_selector import ToolSelector

    chosen = ToolSelector(registry).select("What do my thesis notes say about the loss?", settings.profile("knowledge"))
    assert chosen.names[:2] == ["kb_search", "kb_list_collections"]


def test_evaluation_metrics(kb, test_dir):
    kb.add(str(test_dir), "thesis")
    questions = [{"question": "which optimizer", "expect": "AdamW"},
                 {"question": "what objective is minimised", "expect": "Dice loss"},
                 {"question": "pasta", "source": "other.txt"}]
    results = evaluate(kb, "thesis", questions, k=3, configs=["bm25", "hybrid"])
    assert results["bm25"]["hit@3"] == pytest.approx(2 / 3, abs=0.01)
    assert results["hybrid"]["hit@3"] == 1.0 and results["hybrid"]["MRR"] == 1.0


def test_kb_search_is_selected_in_the_general_profile_too(registry, settings):
    from core.tool_selector import ToolSelector

    task = "In my knowledge base collection 'demo': which data augmentations does the nnU-Net paper use?"
    assert "kb_search" in ToolSelector(registry).select(task, settings.profile("general")).names
