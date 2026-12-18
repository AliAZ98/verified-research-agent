import core.http as http

RECORDED = [{"date": "2026-01-01", "name": "New Year's Day"}, {"date": "2026-04-23", "name": "Children's Day"},
            {"date": "2026-10-29", "name": "Republic Day"}]


def test_counts_and_cites(target, run_ctx, monkeypatch):
    seen = []
    monkeypatch.setattr(http, "get_json", lambda url, **kw: seen.append(url) or RECORDED)
    out = target.count_public_holidays(country_code="tr", year=2026)
    assert out.startswith("[S1]") and "TR has 3 public holidays in 2026" in out
    assert "2026-10-29 Republic Day" in out
    assert seen == ["https://date.nager.at/api/v3/PublicHolidays/2026/TR"]
    assert run_ctx.sources["S1"].kind == "api"


def test_validation_happens_before_any_request(target, run_ctx, monkeypatch):
    monkeypatch.setattr(http, "get_json", lambda *a, **k: (_ for _ in ()).throw(AssertionError("no request")))
    assert "two-letter" in target.count_public_holidays(country_code="TUR", year=2026)
    assert "1975" in target.count_public_holidays(country_code="TR", year=1800)


def test_empty_answer(target, run_ctx, monkeypatch):
    monkeypatch.setattr(http, "get_json", lambda *a, **k: [])
    out = target.count_public_holidays(country_code="XX", year=2026)
    assert out.startswith("TOOL ERROR") and run_ctx.failed_tools()
