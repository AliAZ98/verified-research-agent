def broken(query):
    raise TimeoutError("timeout")


def test_normalize(target):
    n = target.normalize_url
    assert n("https://WWW.Example.com/a/") == n("https://example.com/a#intro") == "https://example.com/a"
    assert n("https://example.com/a?x=1") != n("https://example.com/a?x=2")


def test_filter(target):
    results = [{"url": "https://a.com/x"}, {"url": "https://www.a.com/x/"}, {"url": "https://img.pinterest.com/1"},
               {"url": "https://b.org"}]
    assert [r["url"] for r in target.filter_results(results, ["pinterest.com"])] == ["https://a.com/x", "https://b.org"]


def test_fallback(target):
    ok = lambda q: [{"url": "https://a.com", "title": "A"}]  # noqa: E731
    empty = lambda q: []  # noqa: E731
    name, results, errors = target.search_with_fallback("q", [("down", broken), ("empty", empty), ("ok", ok)])
    assert name == "ok" and results[0]["title"] == "A"
    assert errors == ["down: timeout", "empty: no results"]


def test_everything_down(target):
    assert target.search_with_fallback("q", [("a", broken), ("b", broken)]) == ("", [], ["a: timeout", "b: timeout"])
