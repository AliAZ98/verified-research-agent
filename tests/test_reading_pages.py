"""Reading pages and papers: checks for robots, official APIs instead of such pages, and abstracts that keep their results.
Everything is mocked."""

import json

import pytest

import core.http as http
import tools.internet.search as search
from core.exceptions import ProviderUnavailableError
from fakes import FakeResponse
from tools._open_records import open_record
from tools._util import is_block_page, is_block_title
from tools.research._papers import format_papers, key_sentences

ROBOT = b"""<!DOCTYPE html><html><head><title>Checking your browser</title></head><body><p>Checking your browser before
accessing the site. Click here if you are not redirected. reCAPTCHA</p></body></html>"""
ARTICLE = ("<html><head><title>How CAPTCHAs work</title></head><body><article><p>" + "A reCAPTCHA tells people and programs "
           "apart. " * 60 + "</p></article></body></html>").encode()
FULL_TEXT = """<article><front><article-meta><title-group><article-title>A trial</article-title></title-group>
<abstract><p>We studied sleep.</p></abstract></article-meta></front><body><sec><title>Results</title><p>Sleep rose by 41
minutes in the group that walked, and by 12 minutes in the other group of the trial, which lasted for ten weeks.
Both groups kept a diary, wore a watch at night and answered the same questions about their sleep every week.</p>
<table-wrap><table><tr><td>63</td><td>12</td></tr></table></table-wrap></sec></body></article>"""
PUBMED = """<PubmedArticleSet><PubmedArticle><MedlineCitation><PMID>123456</PMID><Article><Journal><Title>J</Title>
</Journal><ArticleTitle>Sleep and walking</ArticleTitle><Abstract><AbstractText>""" + "Walking helped 41 people. " * 10 + """
</AbstractText></Abstract></Article></MedlineCitation></PubmedArticle></PubmedArticleSet>"""
TRIAL = {"protocolSection": {"identificationModule": {"briefTitle": "Walking and sleep"},
                             "designModule": {"phases": ["PHASE2"], "enrollmentInfo": {"count": 63, "type": "ACTUAL"}},
                             "descriptionModule": {"briefSummary": "A study of walking. " * 12}}, "hasResults": False}


@pytest.fixture()
def web(monkeypatch):
    """Answer every request from `web.pages` (start of the URL -> body); records the URLs."""
    class Web(list):
        pages: dict = {}

    made = Web()

    def request(method, url, **kwargs):
        made.append((url, kwargs))
        for prefix, body in made.pages.items():
            if url.startswith(prefix):
                if isinstance(body, Exception):
                    raise body
                kind = "text/html" if isinstance(body, bytes) else "application/xml"
                body = body if isinstance(body, bytes) else body.encode() if isinstance(body, str) else json.dumps(body).encode()
                return FakeResponse(200, body, {"Content-Type": kind}, url)
        raise AssertionError(f"unexpected URL {url}")

    monkeypatch.setattr(http, "request", request)
    return made


@pytest.mark.parametrize("tool,name", [("extract_webpage_content", "url"), ("visit_webpage", "url"), ("read_pdf", "path_or_url"),
                                       ("read_document", "path_or_url")])
def test_a_check_for_robots_is_not_a_source(registry, run_ctx, web, tool, name):
    web.pages = {"https://a.example": ROBOT}
    sid = run_ctx.cite("https://a.example/paper", "A paper", "snippet")
    out = str(registry.get(tool).tool(**{name: sid}))
    assert out.startswith("TOOL ERROR") and "check for robots" in out and "Do not try a.example again" in out
    assert not run_ctx.sources[sid].verified and len(run_ctx.sources) == 1


def test_an_article_about_captchas_is_read(registry, run_ctx, web):
    web.pages = {"https://a.example": ARTICLE}
    assert "tells people and programs" in registry.get("extract_webpage_content").tool(url="https://a.example/x")
    assert is_block_page("Just a moment...", "") and not is_block_page("Weather", "Sunny, 20 degrees.")


def test_block_pages_are_dropped_from_search_results(registry, run_ctx, monkeypatch):
    titles = ["Checking your browser - reCAPTCHA", "How reCAPTCHA works", "Access denied for user root - Q&A", "Just a moment..."]
    monkeypatch.setattr(search, "_ddgs", lambda *a: [
        {"title": t, "url": f"https://a.example/{i}", "snippet": "s"} for i, t in enumerate(titles)])
    out = registry.get("web_search").tool(query="captcha")
    assert [t in out for t in titles] == [False, True, True, False]
    assert not is_block_title("Security checks in Python")


# ---- official APIs ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize("url,api,expect", [
    ("https://pmc.ncbi.nlm.nih.gov/articles/PMC123456/", "https://www.ebi.ac.uk/europepmc/webservices/rest/PMC123456/", "41 minutes"),
    ("https://www.ncbi.nlm.nih.gov/pmc/articles/PMC123456/pdf/x.pdf", "https://www.ebi.ac.uk/europepmc/", "63 | 12"),
    ("https://europepmc.org/article/PMC/PMC123456", "https://www.ebi.ac.uk/europepmc/", "41 minutes"),
    ("https://pubmed.ncbi.nlm.nih.gov/123456/", "https://eutils.ncbi.nlm.nih.gov/", "Walking helped 41"),
    ("https://clinicaltrials.gov/study/NCT01234567?tab=results", "https://clinicaltrials.gov/api/v2/studies/NCT01234567", "count 63"),
    ("https://clinicaltrials.gov/ct2/show/nct01234567", "https://clinicaltrials.gov/api/v2/", "No results are posted")])
def test_records_come_from_the_official_api(web, url, api, expect):
    web.pages = {"https://www.ebi.ac.uk": FULL_TEXT, "https://eutils": PUBMED, "https://clinicaltrials.gov/api": TRIAL}
    title, text, _ = open_record(url)
    assert title and expect in " ".join(text.split())
    assert len(web) == 1 and web[0][0].startswith(api)
    assert not {"email", "tool", "api_key"} & set(web[0][1].get("params") or {})


@pytest.mark.parametrize("url", ["https://a.example/x", "https://evil.example/?u=https://pubmed.ncbi.nlm.nih.gov/123456/",
                                 "https://pubmed.ncbi.nlm.nih.gov/?term=sleep", "C:/data/PMC123456.pdf"])
def test_other_addresses_have_no_official_api(web, url):
    assert open_record(url) is None and not web


@pytest.mark.parametrize("answer", [ProviderUnavailableError("down"), "<broken", "<article/>"])
def test_without_the_api_the_page_itself_is_tried(registry, run_ctx, web, answer):
    web.pages = {"https://www.ebi.ac.uk": answer, "https://pmc": b"<html><body><p>The page itself.</p></body></html>"}
    assert "The page itself." in registry.get("extract_webpage_content").tool(url="https://pmc.ncbi.nlm.nih.gov/articles/PMC123456/")


@pytest.mark.parametrize("tool,name", [("extract_webpage_content", "url"), ("read_pdf", "path_or_url"), ("read_document", "path_or_url")])
def test_a_record_is_cited_under_its_own_link(registry, run_ctx, web, tool, name):
    web.pages = {"https://www.ebi.ac.uk": FULL_TEXT}
    link = "https://pmc.ncbi.nlm.nih.gov/articles/PMC123456/"
    out = str(registry.get(tool).tool(**{name: link}))
    assert out.startswith("[S1] A trial") and "41" in out
    assert run_ctx.sources["S1"].url == link and run_ctx.sources["S1"].verified


# ---- abstracts -------------------------------------------------------------------------------------------------
ABSTRACT = ("Sleep matters to many people. " + "The background of this question is long and has been told many times before. " * 14
            + "We found that sleep rose by 41 minutes (hazard ratio 0.96). Walking helps.")


def test_an_abstract_keeps_its_results():
    short = key_sentences(ABSTRACT, 500)
    assert len(short) <= 500 and short.startswith("Sleep matters") and "[...]" in short
    assert "0.96" in short and short.endswith("Walking helps.")
    assert key_sentences("Short. One.", 500) == "Short. One."
    assert key_sentences("x" * 900, 500) == "x" * 500 + "..."


def test_the_room_for_abstracts_depends_on_the_number_of_papers(run_ctx):
    def papers(n):
        return [{"title": f"Paper {i}", "url": f"https://a.example/{i}", "authors": ["A. Author"] * 5, "year": 2020,
                 "doi": f"10.1234/{i}", "abstract": "One sentence with the number 41 in it. " * 100} for i in range(n)]
    assert 2000 < len(format_papers("One:", papers(1), "t")) < 3000
    assert len(format_papers("Ten:", papers(10), "t")) < 12_000
    assert format_papers("None:", [], "t") == "None:"


@pytest.mark.parametrize("title,text,blocked", [
    ("Client Challenge", "JavaScript is disabled in your browser. Please enable JavaScript to proceed.", True),
    ("PubMed", "Please wait while we verify your request", True), ("Making sure you're not a bot!", "Loading...", True),
    ("ScienceDirect", "There was a problem providing the content you requested", True),
    ("Radware Captcha Page", "Please solve this CAPTCHA to request unblock", True),
    ("CAPTCHA solvers: a survey", "Some CAPTCHA pages are hard for people.", False),
    ("Peer review", "The editor asked the authors to verify your request for data.", False),
    ("Trial", "Access denied to full text for non-subscribers. We enrolled 62 patients.", False)])
def test_more_block_pages(title, text, blocked):
    assert is_block_page(title, text) == blocked
