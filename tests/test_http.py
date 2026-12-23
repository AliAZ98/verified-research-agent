"""Retries, rate limits, error mapping and caching in core/http.py (no network: the session is mocked)."""

import pytest
import requests

import core.http as http
from core.exceptions import ProviderUnavailableError, RateLimitError, ToolError
from core.observation import RunContext
from fakes import FakeResponse


@pytest.fixture()
def calls(monkeypatch):
    """Replace the HTTP session with a queue of prepared responses; returns the list of calls made."""
    class Calls(list):
        queue: list

    made = Calls()
    queue = []

    def fake_request(method, url, **kwargs):
        made.append((method, url, kwargs))
        item = queue.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    monkeypatch.setattr(http._session, "request", fake_request)
    monkeypatch.setattr(RunContext, "wait", lambda self, seconds: True)
    made.queue = queue
    return made


def test_server_errors_are_retried(calls):
    calls.queue += [FakeResponse(503), FakeResponse(200, {"ok": 1})]
    assert http.get_json("https://api.test/a") == {"ok": 1}
    assert len(calls) == 2


def test_timeouts_become_provider_unavailable_after_all_retries(calls):
    calls.queue += [requests.Timeout(), requests.Timeout(), requests.Timeout()]
    with pytest.raises(ProviderUnavailableError):
        http.get_json("https://api.test/b", retries=3)
    assert len(calls) == 3


def test_rate_limit_is_reported_clearly(calls):
    calls.queue += [FakeResponse(429, headers={"Retry-After": "1"})] * 2
    with pytest.raises(RateLimitError):
        http.get_json("https://api.test/c", retries=2)


def test_client_errors_are_not_retried(calls):
    calls.queue += [FakeResponse(404)]
    with pytest.raises(ToolError, match="404"):
        http.get_json("https://api.test/d")
    assert len(calls) == 1


def test_non_json_is_an_invalid_response(calls):
    from core.exceptions import InvalidResponseError

    calls.queue += [FakeResponse(200, b"<html>")]
    with pytest.raises(InvalidResponseError):
        http.get_json("https://api.test/e")


def test_get_responses_are_cached(calls):
    calls.queue += [FakeResponse(200, {"n": 1})]
    assert http.get_json("https://api.test/f", params={"q": 1}) == {"n": 1}
    assert http.get_json("https://api.test/f", params={"q": 1}) == {"n": 1}
    assert len(calls) == 1


def test_requests_with_secrets_are_never_cached(calls):
    calls.queue += [FakeResponse(200, {"n": 1}), FakeResponse(200, {"n": 2})]
    http.get_json("https://api.test/g", headers={"Authorization": "Bearer abc"})
    assert http.get_json("https://api.test/g", headers={"Authorization": "Bearer abc"}) == {"n": 2}


def test_posts_are_never_cached(calls):
    calls.queue += [FakeResponse(200, {"n": 1}), FakeResponse(200, {"n": 2})]
    http.post_json("https://api.test/h", {"q": 1})
    assert http.post_json("https://api.test/h", {"q": 1}) == {"n": 2}


def test_generic_user_agent_is_sent(calls):
    calls.queue += [FakeResponse(200, {})]
    http.get_json("https://api.test/i", cache_ttl=0)
    agent = calls[0][2]["headers"]["User-Agent"]
    assert agent and "@" not in agent  # no personal contact details


def test_github_style_rate_limit_is_recognised(calls):
    calls.queue += [FakeResponse(403, headers={"X-RateLimit-Remaining": "0"})]
    with pytest.raises(RateLimitError, match="GITHUB_TOKEN"):
        http.get_json("https://api.test/j")


# ---- private addresses -------------------------------------------------------------------------------------------
@pytest.fixture()
def local_server():
    """A real server on 127.0.0.1; /redirect points back to itself, as a hostile public page could."""
    import http.server
    import threading

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"internal page")

        def log_message(self, *args):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}/"
    server.shutdown()
    server.server_close()


@pytest.mark.parametrize("url", ["http://127.0.0.1:9/", "http://localhost:9/", "http://[::1]:9/", "http://10.0.0.1/",
                                 "http://192.168.1.1/", "http://169.254.169.254/latest/meta-data/", "http://0.0.0.0:9/",
                                 "http://[::ffff:127.0.0.1]:9/"])
def test_private_addresses_are_refused(url):
    with pytest.raises(http.PrivateAddressError):
        http.request("GET", url)


def test_configured_services_may_be_local(local_server, settings, monkeypatch):
    assert http.request("GET", local_server, allow_private=True).text == "internal page"
    monkeypatch.setitem(settings.permissions, "network", {"allow_private_addresses": True})
    assert http.request("GET", local_server).text == "internal page"
    monkeypatch.setitem(settings.permissions, "public_mode", True)  # public mode never allows it
    with pytest.raises(http.PrivateAddressError):
        http.request("GET", local_server + "again")


def test_redirects_to_private_addresses_are_refused(local_server, monkeypatch):
    real_send = requests.adapters.HTTPAdapter.send

    def send(self, request, **kwargs):  # the first hop is a public site that answers with a redirect
        if "93.184.215.14" not in request.url:
            return real_send(self, request, **kwargs)
        response = requests.Response()
        response.status_code, response.url, response.request = 302, request.url, request
        response.headers["Location"] = local_server
        response.raw = __import__("io").BytesIO(b"")
        return response

    monkeypatch.setattr(requests.adapters.HTTPAdapter, "send", send)
    with pytest.raises(http.PrivateAddressError):
        http.request("GET", "http://93.184.215.14/")


def test_a_refused_page_is_not_worth_a_retry(calls):
    calls.queue += [FakeResponse(403, url="https://publisher.test/paper"), FakeResponse(401)]
    with pytest.raises(ToolError, match="refused the request.*403.*Do not try publisher.test again.*open-access"):
        http.get_text("https://doi.test/k")
    with pytest.raises(ToolError, match="refused the request.*401.*key"):
        http.get_text("https://api.test/l")
    assert len(calls) == 2


def test_an_html_error_page_is_reported_by_its_title(calls):
    page = "<!DOCTYPE html><html><head><title>Bad\n request</title></head><body><script>x()</script></body></html>"
    calls.queue += [FakeResponse(400, page.encode()), FakeResponse(400, b"missing parameter q")]
    with pytest.raises(ToolError, match="HTTP 400.: Bad request$"):
        http.get_json("https://api.test/html")
    with pytest.raises(ToolError, match="missing parameter q"):
        http.get_json("https://api.test/text")


# ---- rate limits, Stop and the time budget --------------------------------------------------------------------------
def test_a_provider_that_asks_for_a_long_wait_is_left_alone(calls):
    calls.queue += [FakeResponse(429, headers={"Retry-After": "3600"}, url="https://busy.test/m"), FakeResponse(200, {"ok": 1})]
    for _ in range(2):
        with pytest.raises(RateLimitError):
            http.get_json("https://busy.test/m", provider="rss")
    assert len(calls) == 1                                           # the second call was not sent
    assert http.get_json("https://other.test/n", provider="rss") == {"ok": 1}


@pytest.mark.parametrize("wait,left,tries", [(45, 500, 2), (45, 100, 1), (90, 5000, 1), (20, 40, 2), (45, None, 2)])
def test_a_wait_of_up_to_a_minute_needs_plenty_of_time(calls, monkeypatch, wait, left, tries):
    waited, run = [], http.current_run()
    monkeypatch.setattr(run, "wait", lambda seconds: waited.append(seconds) or True)
    monkeypatch.setattr(run, "deadline", None if left is None else http.time.time() + left)
    calls.queue += [FakeResponse(429, headers={"Retry-After": str(wait)}, url="https://slow.test/a"), FakeResponse(200, {"ok": 1})]
    if tries == 2:
        assert http.get_json("https://slow.test/a") == {"ok": 1} and waited == [wait]
    else:
        with pytest.raises(RateLimitError):
            http.get_json("https://slow.test/a")
        assert waited == []
    assert len(calls) == tries


def test_the_pause_belongs_to_the_site_that_refused_and_ends(calls, monkeypatch):
    calls.queue += [FakeResponse(429, headers={"Retry-After": "90"}, url="https://publisher.test/a")] + [FakeResponse(200, {"ok": 1})] * 2
    with pytest.raises(RateLimitError):
        http.get_json("https://doi.test/1")                          # a link that leads to the publisher
    assert http.get_json("https://doi.test/2") == {"ok": 1}
    with pytest.raises(RateLimitError):
        http.get_json("https://publisher.test/b")
    later = http.time.time() + 91
    monkeypatch.setattr(http.time, "time", lambda: later)
    assert http.get_json("https://publisher.test/b") == {"ok": 1}


@pytest.mark.parametrize("answer,tries", [(requests.Timeout(), 1), (requests.ConnectionError(), 1), (FakeResponse(503), 1),
                                          (requests.ConnectTimeout(), 2), (FakeResponse(429), 2)])
def test_a_write_that_may_have_worked_is_not_repeated(calls, answer, tries):
    calls.queue += [answer, FakeResponse(200, {"ok": 1})]
    if tries == 1:
        with pytest.raises(ProviderUnavailableError):
            http.post_json("https://api.test/issues", {"title": "x"})
    else:
        assert http.post_json("https://api.test/issues", {"title": "x"}) == {"ok": 1}
    assert len(calls) == tries


def test_an_approved_write_is_sent_after_the_run_has_ended(calls, run_ctx):
    run_ctx.stop_requested.set()
    run_ctx.deadline = 1.0
    calls.queue += [FakeResponse(200, {"ok": 1})]
    assert http.post_json("https://api.test/issues", {"title": "x"}) == {"ok": 1} and calls[0][2]["timeout"] == 20


def test_a_provider_that_keeps_refusing_is_left_alone(calls):
    calls.queue += [FakeResponse(429, url="https://api.test/o")] * 2
    with pytest.raises(RateLimitError):
        http.get_json("https://api.test/o", retries=2)
    with pytest.raises(RateLimitError, match="not asked again"):
        http.get_json("https://api.test/p")
    assert len(calls) == 2


def test_retry_after_may_be_a_date(calls):
    calls.queue += [FakeResponse(429, headers={"Retry-After": "Wed, 21 Oct 2015 07:28:00 GMT"}), FakeResponse(200, {"ok": 1})]
    assert http.get_json("https://api.test/q") == {"ok": 1}


@pytest.mark.parametrize("answer", [FakeResponse(429, headers={"Retry-After": "20"}), FakeResponse(503), requests.Timeout()])
def test_stop_ends_a_wait(monkeypatch, run_ctx, answer):
    import threading
    import time

    sent = []

    def fake(*args, **kwargs):
        sent.append(kwargs["timeout"])
        threading.Timer(0.2, run_ctx.stop_requested.set).start()   # only now, so that a slow computer cannot stop it earlier
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(http._session, "request", fake)
    monkeypatch.setitem(http._http_settings(), "backoff", 20)
    start = time.time()
    with pytest.raises(ToolError):
        http.get_json("https://api.test/r")
    assert time.time() - start < 3 and len(sent) == 1
    with pytest.raises(ToolError):                                   # nothing new is sent after Stop
        http.get_json("https://api.test/s")
    assert len(sent) == 1


def test_the_time_budget_limits_waits_and_requests(monkeypatch, run_ctx):
    import time

    sent = []
    monkeypatch.setattr(http._session, "request", lambda *a, **k: sent.append(k["timeout"]) or FakeResponse(429, headers={"Retry-After": "20"}))
    run_ctx.deadline = time.time() + 5
    start = time.time()
    with pytest.raises(RateLimitError):
        http.get_json("https://api.test/t")
    assert time.time() - start < 2 and len(sent) == 1 and sent[0] <= 5
