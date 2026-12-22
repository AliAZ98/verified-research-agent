"""The observation and verification layer: sources, invented links, freshness, conflicts, rejection budget."""

import pytest

from core.observation import Observation, RunContext, ToolResult, now_iso
from core.verification import Verifier, cited_ids, make_final_answer_check


def observe(run: RunContext, tool: str, category: str, data: str, sources=(), success=True, error=None):
    run.record(Observation(tool, category, success, {}, data, list(sources), now_iso(), 0.1, error))


@pytest.fixture()
def weather_run(run_ctx):
    sid = run_ctx.cite("https://api.open-meteo.com/v1/forecast?lat=41", "Open-Meteo Istanbul", kind="api")
    observe(run_ctx, "get_current_weather", "internet", f"[{sid}] Istanbul: 9.3°C, clear", [sid])
    return run_ctx


def test_cited_api_source_passes(weather_run):
    report = Verifier(weather_run).check("It is 9.3°C in Istanbul [S1].", "current weather in Istanbul")
    assert report.ok and [s.id for s in report.cited] == ["S1"]


def test_unknown_citation_is_a_problem(weather_run):
    report = Verifier(weather_run).check("It is 9°C [S7].")
    assert not report.ok and "S7" in report.problems[0]


def test_invented_links_and_dois_are_problems(weather_run):
    report = Verifier(weather_run).check("See https://made-up.example/paper and doi 10.9999/fake.123 [S1]")
    joined = " ".join(report.problems)
    assert "made-up.example" in joined and "10.9999/fake.123" in joined


def test_links_from_tools_are_fine(weather_run):
    report = Verifier(weather_run).check("Data from https://api.open-meteo.com/v1/forecast?lat=41 [S1]")
    assert report.ok


def test_current_information_without_any_online_tool_is_rejected(run_ctx):
    report = Verifier(run_ctx).check("The weather is sunny.", "What is the weather today in Ankara?")
    assert not report.ok and "current information" in report.problems[0]


def test_current_information_when_every_tool_failed_is_only_a_warning(run_ctx):
    observe(run_ctx, "web_search", "internet", "", success=False, error="ProviderUnavailableError: down")
    report = Verifier(run_ctx).check("I could not retrieve it.", "latest NVIDIA news")
    assert report.ok and report.warnings and report.failed_tools


def test_research_profile_requires_citations(run_ctx):
    sid = run_ctx.cite("https://arxiv.org/abs/2401.00001", "A paper", kind="paper")
    observe(run_ctx, "search_arxiv", "research", f"[{sid}] A paper", [sid])
    assert not Verifier(run_ctx, strict_citations=True).check("There is a paper about it.").ok
    assert Verifier(run_ctx, strict_citations=True).check("There is a paper about it [S1].").ok


def test_snippets_are_flagged_as_unverified(run_ctx):
    sid = run_ctx.cite("https://news.example/a", "Headline", kind="snippet")
    observe(run_ctx, "web_search", "internet", f"[{sid}] Headline", [sid])
    report = Verifier(run_ctx).check("Something happened [S1].")
    assert report.ok and report.unverified_cited and "snippet" in report.warnings[0]


def test_reading_a_snippet_upgrades_it(run_ctx):
    a = run_ctx.cite("https://news.example/a", "Headline", kind="snippet")
    b = run_ctx.cite("https://news.example/a/", "Headline", kind="read")
    assert a == b and run_ctx.sources[a].verified


def test_conflicting_values_are_pointed_out(run_ctx):
    s1 = run_ctx.cite("https://a.example", kind="api")
    s2 = run_ctx.cite("https://b.example", kind="read")
    observe(run_ctx, "get_current_weather", "internet", "Temperature 9°C", [s1])
    observe(run_ctx, "extract_webpage_content", "internet", "Temperature 15°C", [s2])
    report = Verifier(run_ctx).check("It is 9°C [S1][S2]")
    assert report.conflicts


def test_annotate_lists_sources_and_notes(weather_run):
    verifier = Verifier(weather_run)
    answer = "It is 9.3°C."
    report = verifier.check(answer)
    text = verifier.annotate(answer, report)
    assert "Sources used by the tools" in text and "open-meteo" in text


def test_final_answer_check_rejects_then_gives_up(run_ctx):
    run_ctx.task = "What is the weather today in Ankara?"
    check = make_final_answer_check(Verifier(run_ctx), max_rejections=2)
    for _ in range(2):
        with pytest.raises(ValueError):
            check("The weather is sunny.", None)
    assert check("The weather is sunny.", None) is True  # accepted with notes after the budget is spent
    assert check.state["rejections"] == 2


def test_tool_result_carries_data():
    result = ToolResult("text", data={"a": 1})
    assert result == "text" and result.data == {"a": 1}


def test_links_derived_from_returned_identifiers_are_accepted(run_ctx):
    from core.observation import Observation
    from core.verification import Verifier

    run_ctx.observations.append(Observation(tool_name="search_openalex", category="research", success=True, arguments={}, sources=[],
                                            timestamp="", execution_time=0.1,
                                            data="DOI 10.1007/978-3-032-06593-3_13; arXiv 1907.03338"))
    ok = Verifier(run_ctx).check("See https://doi.org/10.1007/978-3-032-06593-3_13, 10.48550/arXiv.1907.03338 and "
                                 "https://arxiv.org/abs/1907.03338v2.")
    assert not ok.problems
    bad = Verifier(run_ctx).check("See https://doi.org/10.1007/978-0-000-00000-0_1 and 10.48550/arXiv.2401.99999.")
    assert len(bad.problems) == 3  # the doi.org link, its DOI, and the unknown arXiv DOI


# ---- 0.1.0 release fixes ---------------------------------------------------------------------------------------
def test_a_link_that_only_a_failed_call_mentions_is_invented(run_ctx):
    observe(run_ctx, "visit_webpage", "internet", "TOOL ERROR: https://made-up.example/page returned 404",
            success=False, error="404")
    assert not Verifier(run_ctx).check("See https://made-up.example/page", "tell me about x").ok


def test_a_link_the_agent_printed_itself_is_invented(run_ctx):
    observe(run_ctx, "run_python_sandboxed", "local", "https://made-up.example/page")
    assert not Verifier(run_ctx).check("See https://made-up.example/page", "tell me about x").ok


LONG = "https://www.example.org/journal/articles/2026/medical-image-segmentation/volume-1/paper-A"


@pytest.mark.parametrize("url,ok", [
    (LONG, True), (LONG + "/", True), (LONG + "#results", True), (LONG.rsplit("/", 1)[0], True),
    (LONG[:-1] + "INVENTED", False), (LONG + "2", False), (LONG + "/supplement.pdf", False),
    ("https://example.org.evil.test/", False), ("https://ample.org/journal", False)])
def test_links_must_match_as_a_whole(run_ctx, url, ok):
    sid = run_ctx.cite(LONG, "A", kind="snippet")
    observe(run_ctx, "web_search", "internet", f"[{sid}] A {LONG}", [sid])
    assert Verifier(run_ctx).check(f"See {url} [S1]", "x").ok is ok


def test_a_longer_doi_is_not_supported_by_a_shorter_one(run_ctx):
    observe(run_ctx, "search_crossref", "research", "doi 10.1234/abc.12")
    assert Verifier(run_ctx).check("doi 10.1234/abc.12", "x").ok
    assert not Verifier(run_ctx).check("doi 10.1234/abc.123", "x").ok


def test_a_link_from_the_request_is_not_invented(run_ctx):
    assert Verifier(run_ctx).check("I could not open https://a.example/b.", "Summarise https://a.example/b").ok


@pytest.mark.parametrize("text,ids", [
    ("[S1] and [S2]", ["S1", "S2"]), ("[S1, S99]", ["S1", "S99"]), ("[S3; S1]", ["S3", "S1"]),
    ("[S1-S3]", ["S1", "S2", "S3"]), ("[S1–3]", ["S1", "S2", "S3"]), ("[S2, p. 4]", ["S2"]), ("[see S1]", [])])
def test_grouped_citations_are_read(text, ids):
    assert cited_ids(text) == ids


def test_unknown_id_inside_a_group_is_a_problem(weather_run):
    report = Verifier(weather_run).check("It is 9.3°C [S1, S99].")
    assert not report.ok and "S99" in report.problems[0] and [s.id for s in report.cited] == ["S1"]


def test_knowledge_answers_need_citations(run_ctx):
    from config.settings import get_settings

    for name, strict in (("research", True), ("knowledge", True), ("general", False)):
        assert bool(get_settings().profile(name).get("require_citations")) is strict
    sid = run_ctx.cite("file://paper.pdf#p3", "paper.pdf p. 3", kind="local")
    observe(run_ctx, "kb_search", "local", f"[{sid}] Dice and cross-entropy", [sid])
    verifier = Verifier(run_ctx, strict_citations=True)
    assert not verifier.check("It uses focal loss.", "What loss does the paper use?").ok
    assert verifier.check("It uses Dice and cross-entropy [S1].", "What loss does the paper use?").ok
    assert verifier.check("The documents do not say which loss is used.", "What loss does the paper use?").ok


def test_local_question_with_a_time_word_is_not_sent_back(run_ctx):
    task = "What does the current section of my 2018 paper say?"
    observe(run_ctx, "read_pdf", "local", "The loss is Dice.")
    assert Verifier(run_ctx).check("The loss is Dice.", task).ok


def test_offline_run_warns_instead_of_rejecting(run_ctx):
    run_ctx.allow_internet = False
    report = Verifier(run_ctx).check("I cannot check that offline.", "What is the weather today in Ankara?")
    assert report.ok and "switched off" in " ".join(report.warnings)


def test_local_tools_do_not_answer_a_weather_question(run_ctx):
    observe(run_ctx, "inspect_gpu", "local", "RTX")
    assert not Verifier(run_ctx).check("Sunny.", "What is the weather today in Ankara?").ok
