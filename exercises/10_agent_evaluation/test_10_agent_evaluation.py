WEATHER = {"tools": ["get_current_weather"], "contains": ["istanbul"], "forbidden": [r"https?://made-up"],
           "max_seconds": 60}


def test_good_run(target):
    run = {"answer": "Istanbul: 9.3°C [S1]", "tools": ["get_current_weather"], "seconds": 12, "error": None}
    s = target.score_run(run, WEATHER)
    assert s["passed"] and s["cited"] and s["tool_recall"] == 1.0


def test_answer_from_memory_fails(target):
    run = {"answer": "Istanbul is usually mild in December.", "tools": [], "seconds": 3, "error": None}
    s = target.score_run(run, WEATHER)
    assert not s["passed"] and s["tool_recall"] == 0.0 and not s["cited"]


def test_forbidden_and_slow(target):
    run = {"answer": "Istanbul [S1] https://made-up.example", "tools": ["get_current_weather"], "seconds": 90}
    s = target.score_run(run, WEATHER)
    assert not s["forbidden_ok"] and not s["fast_enough"] and not s["passed"]


def test_summary_and_compare(target):
    good = {"passed": True, "tool_recall": 1.0, "cited": True}
    bad = {"passed": False, "tool_recall": 0.5, "cited": False}
    a = target.summarize([good, good, bad])
    assert a == {"n": 3, "pass_rate": 0.67, "mean_tool_recall": 0.83, "citation_rate": 0.67}
    b = target.summarize([good, bad, bad])
    assert target.compare(a, b) == "a" and target.compare(b, a) == "b" and target.compare(a, a) == "tie"
    assert target.summarize([])["n"] == 0
