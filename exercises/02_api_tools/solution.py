"""Exercise 02, reference solution."""

from core import http
from core.exceptions import EmptyResultError, ToolError
from core.observation import cite
from core.tool_registry import agent_tool

API = "https://date.nager.at/api/v3/PublicHolidays"


@agent_tool(category="internet", provider="nager.date", tags=["holiday"], reference="exercise 02")
def count_public_holidays(country_code: str, year: int) -> str:
    """Counts a country's public holidays in a year and names the first and the last one.

    Args:
        country_code: Two-letter ISO country code, e.g. 'TR'.
        year: The year, e.g. 2026.
    """
    code = country_code.strip().upper()
    if len(code) != 2 or not code.isalpha():
        raise ToolError("country_code must be a two-letter ISO code such as 'TR' or 'DE'.")
    if not 1975 <= int(year) <= 2100:
        raise ToolError("year must be between 1975 and 2100.")
    url = f"{API}/{int(year)}/{code}"
    holidays = http.get_json(url, provider="nager.date")
    if not holidays:
        raise EmptyResultError(f"Nager.Date has no holidays for {code} in {year}.")
    sid = cite(url, f"Nager.Date public holidays {code} {year}", "api", "nager.date", None, "count_public_holidays")
    first, last = holidays[0], holidays[-1]
    return (f"[{sid}] {code} has {len(holidays)} public holidays in {year}. First: {first['date']} {first['name']}; "
            f"last: {last['date']} {last['name']}.")
