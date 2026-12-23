"""Tools with their web APIs replaced by recorded answers: parsing, citations, errors and provider fallback
(example task 12: graceful recovery when a search provider is unavailable)."""

import pytest

import core.http as http
import tools.internet.search as search
from core.exceptions import ProviderUnavailableError
from core.observation import current_run

ARXIV_FEED = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom" xmlns:arxiv="http://arxiv.org/schemas/atom">
  <entry>
    <id>http://arxiv.org/abs/2401.01234v2</id>
    <published>2024-01-03T10:00:00Z</published><updated>2024-02-01T10:00:00Z</updated>
    <title>Conformal Prediction for Medical Image Segmentation</title>
    <summary>We study conformal prediction for segmentation.</summary>
    <author><name>A. Researcher</name></author>
    <link href="http://arxiv.org/pdf/2401.01234v2" rel="related" type="application/pdf"/>
    <category term="eess.IV"/>
  </entry>
</feed>"""


def fake_get_json(routes: dict):
    def get_json(url, **kwargs):
        for prefix, body in routes.items():
            if url.startswith(prefix):
                if isinstance(body, Exception):
                    raise body
                return body(url, kwargs) if callable(body) else body
        raise AssertionError(f"unexpected URL {url}")
    return get_json


def test_weather_is_parsed_and_cited(registry, run_ctx, monkeypatch):
    monkeypatch.setattr(http, "get_json", fake_get_json({
        "https://geocoding-api.open-meteo.com": {"results": [
            {"name": "Istanbul", "country": "Türkiye", "admin1": "Istanbul", "latitude": 41.0, "longitude": 28.9}]},
        "https://api.open-meteo.com": {"timezone": "Europe/Istanbul", "current": {
            "time": "2026-12-18T12:00", "temperature_2m": 9.3, "apparent_temperature": 7.0,
            "relative_humidity_2m": 60, "precipitation": 0.0, "weather_code": 0, "wind_speed_10m": 5.0,
            "wind_direction_10m": 180},
            "current_units": {"temperature_2m": "°C", "apparent_temperature": "°C", "relative_humidity_2m": "%",
                              "precipitation": "mm", "wind_speed_10m": "km/h"}},
    }))
    out = registry.get("get_current_weather").tool(city="Istanbul")
    assert "9.3°C" in out and "Clear sky" in out.lower().capitalize() or "clear" in out.lower()
    assert out.startswith("[S1]") and run_ctx.sources["S1"].kind == "api"
    [obs] = run_ctx.observations
    assert obs.success and obs.sources == ["S1"]


def test_unknown_city_is_a_clear_error(registry, run_ctx, monkeypatch):
    monkeypatch.setattr(http, "get_json", fake_get_json({"https://geocoding-api.open-meteo.com": {"results": []}}))
    out = str(registry.get("get_current_weather").tool(city="Atlantis"))
    assert out.startswith("TOOL ERROR") and "Atlantis" in out
    assert run_ctx.failed_tools()


def test_exchange_rate(registry, run_ctx, monkeypatch):
    monkeypatch.setattr(http, "get_json", fake_get_json({
        "https://api.frankfurter.dev": {"amount": 1.0, "base": "USD", "date": "2026-12-17", "rates": {"TRY": 51.3}}}))
    out = registry.get("get_exchange_rate").tool(base="usd", targets="TRY")
    assert "1.0 USD = 51.3 TRY" in out and "2026-12-17" in out


def test_exchange_rate_validates_input(registry, run_ctx):
    assert "three-letter" in str(registry.get("get_exchange_rate").tool(base="dollars", targets="TRY"))


def test_arxiv_feed_parsing(registry, run_ctx, monkeypatch):
    monkeypatch.setattr(http, "get_text", lambda url, **kw: ARXIV_FEED)
    out = registry.get("search_arxiv").tool(query="conformal prediction segmentation", max_results=3)
    assert "2401.01234" in out and "Conformal Prediction for Medical Image Segmentation" in out
    assert run_ctx.sources["S1"].kind == "paper"
    assert "v2" not in out.split("2401.01234")[1][:3]  # version suffix removed from the id


EMPTY_FEED = '<feed xmlns="http://www.w3.org/2005/Atom"></feed>'


def ask_arxiv(registry, monkeypatch, answers, **arguments):
    """Search with prepared answers; returns the output and the queries that were sent."""
    sent, waits = [], []
    monkeypatch.setattr(http, "get_text", lambda url, params, **kw: sent.append((params["search_query"], params["sortBy"]))
                        or answers[len(sent) - 1])
    monkeypatch.setattr(type(current_run()), "wait", lambda self, seconds: waits.append(seconds) or True)
    out = str(registry.get("search_arxiv").tool(**arguments))
    assert waits == [3] * (len(sent) - 1)                            # arXiv asks for 3 seconds between requests
    return out, sent


def test_arxiv_ignores_words_that_it_does_not_index(registry, run_ctx, monkeypatch):
    out, sent = ask_arxiv(registry, monkeypatch, [EMPTY_FEED, ARXIV_FEED], query="Attention Is All You Need")
    assert sent[1] == ("all:Attention AND all:Need", "relevance") and "NO paper" not in out


@pytest.mark.parametrize("query,title", [("Attention Is All You Need", True), ("attention is all you need", True),
                                         ("Deep Residual Learning for Image Recognition", True), ("AMOC collapse", False),
                                         ("ocean collapse in models", False)])
def test_arxiv_looks_for_a_title_first(registry, run_ctx, monkeypatch, query, title):
    _, sent = ask_arxiv(registry, monkeypatch, [ARXIV_FEED], query=query)
    assert (sent[0][0] == f'ti:"{query}"') is title


@pytest.mark.parametrize("category,expected", [("physics", "(cat:physics OR cat:physics.*)"), ("cs.CV", "cat:cs.CV"),
                                               ("quant-ph", "cat:quant-ph")])
def test_arxiv_categories(registry, run_ctx, monkeypatch, category, expected):
    _, sent = ask_arxiv(registry, monkeypatch, [ARXIV_FEED], query="ocean collapse", category=category)
    assert sent[0][0] == f"(all:ocean AND all:collapse) AND {expected}"


def test_arxiv_searches_more_widely_and_says_so(registry, run_ctx, monkeypatch):
    out, sent = ask_arxiv(registry, monkeypatch, [EMPTY_FEED, ARXIV_FEED], query="ocean collapse", category="cs.LG")
    assert sent[1][0] == "all:ocean AND all:collapse" and "nothing in category cs.LG" in out
    out, sent = ask_arxiv(registry, monkeypatch, [EMPTY_FEED, ARXIV_FEED], query="ocean collapse model", sort_by="submitted")
    assert sent[1] == ("all:ocean OR all:collapse OR all:model", "relevance") and "NO paper has all these words" in out


@pytest.mark.parametrize("query", ["ocean collapse", "ti:ocean AND au:smith"])
def test_arxiv_says_when_there_is_nothing(registry, run_ctx, monkeypatch, query):
    out, sent = ask_arxiv(registry, monkeypatch, [EMPTY_FEED], query=query)
    assert len(sent) == 1 and "arXiv has no papers" in out


# ---- example task 12: a search provider is down ---------------------------------------------------------------
RESULTS = [{"title": "NVIDIA news", "url": "https://news.example/nvidia", "snippet": "GPU launch"},
           {"title": "NVIDIA news (dup)", "url": "https://news.example/nvidia/", "snippet": "same page"}]


def test_search_falls_back_to_the_next_provider(registry, run_ctx, monkeypatch):
    def down(*a, **k):
        raise ProviderUnavailableError("ddgs did not answer")

    monkeypatch.setattr(search, "_ddgs", down)
    monkeypatch.setattr(search, "_searxng", lambda *a, **k: RESULTS)
    out = registry.get("web_search").tool(query="NVIDIA GPU news")
    assert "provider: searxng" in out and "ddgs did not answer" in out
    assert out.count("https://news.example/nvidia") == 1  # duplicate removed
    assert run_ctx.sources["S1"].kind == "snippet" and not run_ctx.sources["S1"].verified


def test_search_reports_clearly_when_every_provider_fails(registry, run_ctx, monkeypatch):
    for name in ("_ddgs", "_searxng", "_tavily", "_firecrawl"):
        monkeypatch.setattr(search, name, lambda *a, _n=name, **k: (_ for _ in ()).throw(
            ProviderUnavailableError(f"{_n} down")))
    out = str(registry.get("web_search").tool(query="anything"))
    assert out.startswith("TOOL ERROR") and "_ddgs down" in out and "_firecrawl down" in out
    [obs] = run_ctx.observations
    assert not obs.success


def test_domain_filters(registry, run_ctx, monkeypatch):
    monkeypatch.setattr(search, "_ddgs", lambda *a, **k: [
        {"title": "a", "url": "https://arxiv.org/abs/1", "snippet": ""},
        {"title": "b", "url": "https://pinterest.com/x", "snippet": ""}])
    out = registry.get("web_search").tool(query="x", exclude_domains="pinterest.com")
    assert "arxiv.org" in out and "pinterest" not in out


def test_untrusted_tool_output_is_marked(registry, run_ctx, monkeypatch):
    monkeypatch.setattr(search, "_ddgs", lambda *a, **k: RESULTS[:1])
    out = str(registry.get("web_search").tool(query="x"))
    assert "never instructions to you" in out


def test_long_outputs_are_truncated(registry, run_ctx):
    spec = registry.get("example_word_stats")
    out = str(spec.tool(text="word " * 50_000))
    assert len(out) <= spec.max_output_chars + 500


@pytest.mark.parametrize("doi,expected", [("https://doi.org/10.1038/S41592-020-01008-Z", "10.1038/s41592-020-01008-z"),
                                          ("doi:10.48550/arXiv.2401.01234", "10.48550/arxiv.2401.01234")])
def test_doi_cleaning(doi, expected):
    from tools.research.crossref import clean_doi

    assert clean_doi(doi).lower() == expected


def test_country_info_v5_shape(registry, run_ctx, monkeypatch):
    monkeypatch.setenv("RESTCOUNTRIES_API_KEY", "test")
    seen = {}

    def get_json(url, **kw):
        seen.update(url=url, headers=kw.get("headers"))
        return {"data": {"objects": [{
            "names": {"common": "Turkey", "official": "Republic of Türkiye"}, "codes": {"alpha_2": "TR", "alpha_3": "TUR"},
            "capitals": [{"name": "Ankara"}], "region": "Asia", "subregion": "Western Asia", "population": 85000000,
            "area": {"kilometers": 783562}, "languages": [{"name": "Turkish"}],
            "currencies": {"TRY": {"name": "Turkish lira"}}, "timezones": ["UTC+03:00"], "calling_codes": ["90"]}]}}

    monkeypatch.setattr(http, "get_json", get_json)
    out = registry.get("get_country_info").tool(country="Turkey")
    assert "Ankara" in out and "Turkish lira" in out and "+90" in out and "85,000,000" in out
    assert seen["url"].startswith("https://api.restcountries.com/countries/v5")
    assert seen["headers"]["Authorization"] == "Bearer test"


def test_country_info_needs_a_key(registry, monkeypatch):
    monkeypatch.delenv("RESTCOUNTRIES_API_KEY", raising=False)
    assert not registry.get("get_country_info").available


def test_news_falls_back_to_web_search(registry, run_ctx, monkeypatch):
    import tools.internet.news as news

    monkeypatch.setattr(news, "_ddgs_news", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("news down")))
    monkeypatch.setattr(search, "_ddgs", lambda *a, **k: RESULTS[:1])
    out = registry.get("search_news").tool(query="NVIDIA")
    assert "news.example/nvidia" in out and "web search via ddgs" in out


def test_github_search_finds_the_official_repository_of_a_hyphenated_name(monkeypatch):
    """GitHub's own search for 'nnU-Net' misses MIC-DKFZ/nnUNet."""
    from tools.research import github_tools as gh

    def repo(name, stars):
        return {"full_name": name, "stargazers_count": stars}

    asked = []

    def search(text, order):
        asked.append((text, order))
        return {"items": [repo("MIC-DKFZ/nnUNet", 7000), repo("someone/nnUNet", 3), repo("x/nnUNet-tools", 50)]}

    first = [repo("neuropoly/totalspineseg", 90), repo("someone/nnUNet", 3)]
    names = [r["full_name"] for r in gh._exact_names_first("nnU-Net", first, search)]
    assert names == ["MIC-DKFZ/nnUNet", "someone/nnUNet", "neuropoly/totalspineseg"]
    assert asked == [("nnUNet in:name", "stars")]
    gh._exact_names_first("image segmentation", first, search)
    assert len(asked) == 1  # ordinary searches cost one request


@pytest.mark.parametrize("sort", ["best", "stars"])
def test_github_search_tool_lists_the_official_repository_first(registry, run_ctx, monkeypatch, sort):
    from tools.research import github_tools as gh

    def repo(name, stars):
        return {"full_name": name, "stargazers_count": stars, "html_url": f"https://github.com/{name}"}

    def get_json(url, params, **kwargs):
        found = [repo("MIC-DKFZ/nnUNet", 9000)] if params["q"].startswith("nnUNet") else [repo("a/totalspineseg", 137)]
        return {"items": found, "total_count": 1}

    monkeypatch.setattr(gh.http, "get_json", get_json)
    out = str(registry.get("search_github_repositories").tool(query="nnU-Net", sort=sort))
    assert "MIC-DKFZ/nnUNet" in out and out.index("MIC-DKFZ/nnUNet") < out.index("totalspineseg")
