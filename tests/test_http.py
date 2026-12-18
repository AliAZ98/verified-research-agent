"""Retries, rate limits, error mapping and caching in core/http.py (no network: the session is mocked)."""

import pytest
import requests

import core.http as http
from core.exceptions import ProviderUnavailableError, RateLimitError, ToolError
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
    monkeypatch.setattr(http.time, "sleep", lambda s: None)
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
