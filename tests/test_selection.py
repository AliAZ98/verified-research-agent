"""Dynamic tool selection, including the 12 example tasks from the project brief."""

import pytest

from core.tool_selector import ToolSelector, find_tools, set_active_registry, tokenize

# Example task -> (profile, tools that must be among the selected ones)
EXAMPLE_TASKS = [
    ("What is the current weather in Istanbul?", "general", {"get_current_weather"}),
    ("Find the latest news about NVIDIA GPUs and provide source URLs.", "internet", {"search_news"}),
    ("Find five recent papers about conformal prediction in medical image segmentation.", "research",
     {"search_arxiv"}),
    ("Search GitHub for implementations of MedNeXt, SwinUNETR, and nnU-Net.", "coding",
     {"search_github_repositories"}),
    ("Read a local PDF and summarize its methodology.", "general", {"read_pdf"}),
    ("Load a CSV file and visualize its statistics.", "data_analysis", {"read_csv", "create_chart"}),
    ("Inspect my available GPU memory and PyTorch environment.", "computer_vision",
     {"inspect_gpu", "inspect_pytorch_environment"}),
    ("Find a research paper, retrieve its available implementation, and compare the paper with the README.",
     "research", {"find_paper_code", "get_github_readme"}),
    ("Retrieve current exchange rates using a public API.", "general", {"get_exchange_rate"}),
    ("Search for Hugging Face computer vision models suitable for a 16 GB GPU.", "computer_vision",
     {"search_huggingface_models", "estimate_model_memory"}),
    ("Perform a multi-tool research task on vision transformers and generate a Markdown report with references.",
     "research", {"generate_markdown_report", "search_arxiv"}),
    ("Search the web for the smolagents documentation.", "internet", {"web_search"}),
]


@pytest.fixture()
def selector(registry):
    set_active_registry(registry)
    return ToolSelector(registry)


@pytest.mark.parametrize("task,profile,expected", EXAMPLE_TASKS, ids=[f"task{i + 1}" for i in range(12)])
def test_example_tasks_get_the_right_tools(selector, settings, task, profile, expected):
    selection = selector.select(task, settings.profile(profile))
    missing = expected - set(selection.names)
    assert not missing, f"{task!r}: missing {missing}, got {selection.names}"
    assert 3 <= len(selection.tools) <= 12


def test_everyday_words_reach_technical_tools(selector, settings):
    names = selector.select("What is 1 US dollar in Turkish lira right now?", settings.profile("general")).names
    assert "get_exchange_rate" in names


def test_manual_mode_uses_exactly_the_given_tools(selector, settings):
    selection = selector.select("anything", settings.profile("general"), mode="manual",
                                manual=["calculate", "get_current_datetime"])
    assert selection.names == ["calculate", "get_current_datetime"] or set(selection.names) == {
        "calculate", "get_current_datetime"}


def test_custom_profile_is_manual(selector, settings):
    selection = selector.select("weather in Paris", settings.profile("custom"))
    assert set(selection.names) == {"get_current_datetime", "calculate", "example_word_stats"}


def test_category_mode_and_limits(selector, settings):
    selection = selector.select("anything", settings.profile("general"), mode="category", categories=["research"],
                                max_tools=5)
    assert len(selection.tools) <= 5 + len(settings.profile("general")["always"])
    assert all(t.category in ("research", "internet", "local") for t in selection.tools)


def test_unavailable_tools_are_never_selected(selector, settings, monkeypatch):
    monkeypatch.delenv("SLACK_BOT_TOKEN", raising=False)
    names = selector.select("post a message to slack", settings.profile("productivity")).names
    assert "slack_post_message" not in names


def test_semantic_mode_falls_back_to_keywords(selector, settings):
    selection = selector.select("weather in Istanbul", settings.profile("general"), mode="semantic")
    assert "get_current_weather" in selection.names


def test_llm_mode_falls_back_when_no_model(selector, settings):
    selection = selector.select("weather in Istanbul", settings.profile("general"), mode="llm")
    assert "get_current_weather" in selection.names


def test_find_tools_meta_tool_lists_matches(registry):
    set_active_registry(registry)
    text = str(find_tools(query="pdf"))
    assert "read_pdf" in text


def test_tokenize_drops_stop_words_and_plurals():
    assert tokenize("Find the papers about datasets") == ["paper", "dataset"]


def test_research_can_read_web_pages(selector, settings):
    assert "extract_webpage_content" in selector.select("Compare two trials", settings.profile("research")).names
