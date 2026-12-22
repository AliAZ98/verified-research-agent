"""Live checks against real public APIs (`pytest -m network`) and a real local model (`pytest -m llm`).

They are skipped by default because they depend on the internet, on third-party services and on Ollama.
"""

import pytest

from core.execution_manager import AgentSession, RunOptions

KEYLESS_CALLS = [
    ("get_current_weather", {"city": "Istanbul"}, "Istanbul"),
    ("get_weather_forecast", {"city": "Ankara", "days": 2}, "forecast"),
    ("get_exchange_rate", {"base": "USD", "targets": "EUR,TRY"}, "TRY"),
    ("get_current_datetime", {"timezone": "Europe/Istanbul"}, "Istanbul"),
    ("search_wikipedia", {"query": "conformal prediction", "max_results": 1}, "onformal"),
    ("get_public_holidays", {"country_code": "TR", "year": 2026}, "2026"),
    ("web_search", {"query": "smolagents CodeAgent", "max_results": 3}, "http"),
    ("search_news", {"query": "NVIDIA GPU", "max_results": 3}, "http"),
    ("visit_webpage", {"url": "https://huggingface.co/docs/smolagents/index"}, "smolagents"),
    ("search_arxiv", {"query": "conformal prediction segmentation", "max_results": 2}, "arxiv.org"),
    ("search_openalex", {"query": "nnU-Net self-configuring", "max_results": 2}, "nnU-Net"),
    ("search_crossref", {"query": "nnU-Net self-configuring segmentation", "max_results": 2}, "10."),
    ("lookup_doi", {"doi": "10.1038/s41592-020-01008-z"}, "nnU-Net"),
    ("generate_bibtex", {"identifier": "10.1038/s41592-020-01008-z"}, "@article"),
    ("search_pubmed", {"query": "\"conformal prediction\" segmentation", "max_results": 2}, "pubmed"),
    ("search_github_repositories", {"query": "MedNeXt", "max_results": 2}, "github.com"),
    ("get_github_readme", {"repository": "MIC-DKFZ/nnUNet"}, "nnU-Net"),
    ("search_huggingface_models", {"task": "image-segmentation", "library": "transformers", "max_results": 3}, "huggingface.co"),
    ("estimate_model_memory", {"model_id": "nvidia/segformer-b0-finetuned-ade-512-512"}, "GB"),
    ("get_paper_details", {"paper_id": "arXiv:1809.10486"}, "nnU-Net"),
    ("get_citations", {"paper_id": "arXiv:1809.10486", "max_results": 3}, "S1"),
    ("get_references", {"paper_id": "arXiv:1809.10486", "max_results": 3}, "S1"),
    ("find_researcher", {"name": "Fabian Isensee"}, "Isensee"),
    ("get_github_repository", {"repository": "MIC-DKFZ/MedNeXt"}, "MedNeXt"),
    ("find_paper_code", {"arxiv_id_or_title": "2105.15203"}, "github.com"),
    ("search_huggingface_datasets", {"query": "brain tumor segmentation", "max_results": 3}, "huggingface.co"),
    ("search_huggingface_spaces", {"query": "segment anything", "max_results": 3}, "huggingface.co"),
    ("find_open_access_pdf", {"identifier": "arXiv:1809.10486"}, "pdf"),
    ("search_semantic_scholar", {"query": "nnU-Net", "max_results": 2}, "nnU-Net"),
    ("extract_webpage_content", {"url": "https://huggingface.co/docs/smolagents/index", "looking_for": "CodeAgent"},
     "CodeAgent"),
    ("read_rss_feed", {"url": "https://rss.arxiv.org/rss/cs.CV", "max_items": 3}, "arxiv"),
    ("search_images", {"query": "U-Net architecture diagram", "max_results": 3}, "http"),
    ("search_videos", {"query": "smolagents tutorial", "max_results": 3}, "http"),
    ("get_geolocation", {"place": "Istanbul Technical University"}, "41."),
    ("convert_timezone", {"time": "2026-12-18 09:00", "from_timezone": "Europe/Istanbul",
                          "to_timezone": "Asia/Tokyo"}, "15:00"),
    ("read_pdf", {"path_or_url": "https://arxiv.org/pdf/1809.10486", "looking_for": "method", "last_page": 3},
     "nnU-Net"),
]


@pytest.mark.network
@pytest.mark.parametrize("name,args,expect", KEYLESS_CALLS, ids=[c[0] for c in KEYLESS_CALLS])
def test_keyless_tool_live(registry, run_ctx, name, args, expect):
    out = str(registry.get(name).tool(**args))
    if "HTTP 429" in out:
        pytest.skip(f"{name}: the provider is rate-limiting keyless requests right now")
    assert not out.startswith("TOOL ERROR"), out[:500]
    assert expect.lower() in out.lower(), out[:500]


@pytest.mark.llm
@pytest.mark.parametrize("task,profile,tool", [
    ("What is the current weather in Istanbul?", "general", "get_current_weather"),
    ("Retrieve the current USD to EUR exchange rate using a public API.", "general", "get_exchange_rate"),
    ("Inspect my available GPU memory.", "computer_vision", "inspect_gpu"),
])
def test_agent_with_local_model(registry, task, profile, tool):
    from agents.model_factory import check_model
    from config.settings import get_settings

    ok, why = check_model(get_settings().models["default"])
    if not ok:
        pytest.skip(why)
    final = AgentSession(registry=registry).run_sync(task, RunOptions(profile=profile, max_steps=6))
    used = [o["tool_name"] for o in final["observations"]]
    assert tool in used, (used, final["answer"])
    assert final["error"] is None


@pytest.mark.llm
def test_rag_with_real_embeddings_and_reranker(test_dir):
    """Real qwen3-embedding vectors and the Ollama reranker on the demo paper (index in a scratch file)."""
    from pathlib import Path

    from rag.evaluation import evaluate
    from rag.retriever import KnowledgeBase

    pdf = Path(__file__).resolve().parents[1] / "workspace" / "demo" / "paper.pdf"
    kb = KnowledgeBase(index_path=test_dir / "rag.sqlite")
    ok, why = kb.embedder.available()
    if not ok or not pdf.exists():
        pytest.skip(why or "demo PDF missing")
    assert kb.add(str(pdf), "live")["embedded"]
    questions = [{"question": "How does the method avoid overfitting when training data is limited?",
                  "expect": "prevent overfitting"},
                 {"question": "Which interpolation is used for the segmentation masks?",
                  "expect": "nearest neighbor interpolation"}]
    results = evaluate(kb, "live", questions, k=5, configs=["dense", "hybrid+rerank"])
    assert results["dense"]["hit@5"] == 1.0 and results["hybrid+rerank"]["hit@5"] == 1.0
    assert not results["hybrid+rerank"]["notes"]  # the reranker really ran


@pytest.mark.llm
def test_agent_answers_from_the_knowledge_base(registry):
    from agents.model_factory import check_model
    from config.settings import get_settings
    from rag.retriever import get_knowledge_base

    ok, why = check_model(get_settings().models["default"])
    if not ok or not any(c["name"] == "demo" for c in get_knowledge_base().collections()):
        pytest.skip(why or "index the demo first: kb_add_documents workspace/demo demo")
    final = AgentSession(registry=registry).run_sync(
        "In my knowledge base collection 'demo', which optimizer and learning rate does the nnU-Net paper use?",
        RunOptions(profile="knowledge", max_steps=6))
    assert "kb_search" in [o["tool_name"] for o in final["observations"]]
    assert "adam" in final["answer"].lower() and "[S" in final["answer"]
