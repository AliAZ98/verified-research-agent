# 02 · API tools

## Learning objectives
- Call a public REST API from a tool, with a timeout, retries and caching handled for you.
- Turn API errors into messages the agent can act on.
- Record where the data came from (`cite`) so the final answer can reference it as `[S1]`.

## Concept
Real APIs time out, rate-limit you (HTTP 429) and change. `core/http.py` gives every tool the same behaviour:
retries with backoff, `Retry-After` for 429, clear exceptions (`ProviderUnavailableError`, `RateLimitError`,
`ToolError`) and a GET cache. A tool should validate its input *before* spending a request, return compact text, and
call `cite(url, title, kind="api")`. The verifier later checks that every `[S#]` in the answer was really returned.

The API for this exercise is **Nager.Date** (found through public-apis; no key):
`GET https://date.nager.at/api/v3/PublicHolidays/{year}/{countryCode}` returns a list of
`{"date": "2026-01-01", "localName": "...", "name": "New Year's Day", ...}`.

## Task
In `starter.py`, finish `count_public_holidays(country_code: str, year: int) -> str`, declared with
`@agent_tool(category="internet", ...)`:
1. Reject a country code that is not two letters, and a year outside 1975–2100, with `ToolError`.
2. Fetch the list with `http.get_json(url, provider="nager.date")`.
3. Raise `EmptyResultError` if the list is empty.
4. `cite()` the API URL with kind `"api"` and return one sentence that starts with the source id, as below.

## Expected behaviour
```text
[S1] TR has 3 public holidays in 2026. First: 2026-01-01 New Year's Day; last: 2026-10-29 Republic Day.
```

## Hints
- Copy the shape of `get_public_holidays` in `tools/internet/currency.py`, but write it yourself.
- `@agent_tool` registers the tool globally by name, so the exercise uses the name `count_public_holidays`.
- The tests replace the API with a recorded answer (`monkeypatch.setattr(http, "get_json", ...)`), so they run
  offline. Errors you raise come back as `TOOL ERROR in count_public_holidays: ...` because `@agent_tool` wraps the
  function, exactly as the agent would see them.
