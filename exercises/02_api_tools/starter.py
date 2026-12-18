"""Exercise 02: an API tool with validation, errors and citations. See README.md."""

from core import http  # noqa: F401
from core.exceptions import EmptyResultError, ToolError  # noqa: F401
from core.observation import cite  # noqa: F401
from core.tool_registry import agent_tool

API = "https://date.nager.at/api/v3/PublicHolidays"


@agent_tool(category="internet", provider="nager.date", tags=["holiday"], reference="exercise 02")
def count_public_holidays(country_code: str, year: int) -> str:
    """Counts a country's public holidays in a year and names the first and the last one.

    Args:
        country_code: Two-letter ISO country code, e.g. 'TR'.
        year: The year, e.g. 2026.
    """
    # TODO 1: validate country_code (2 letters) and year (1975-2100); raise ToolError otherwise
    # TODO 2: fetch f"{API}/{year}/{code}" with http.get_json
    # TODO 3: raise EmptyResultError for an empty list
    # TODO 4: cite the URL (kind "api") and return the sentence from the README
    raise NotImplementedError
