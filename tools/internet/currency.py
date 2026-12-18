"""Exchange rates (Frankfurter: European Central Bank reference rates, keyless), public holidays (Nager.Date,
keyless) and country facts (REST Countries v5, free key). All three come from the public-apis list."""

from __future__ import annotations

import os

from core import http
from core.exceptions import EmptyResultError, ToolError
from core.observation import ToolResult, cite
from core.tool_registry import agent_tool

FRANKFURTER = "https://api.frankfurter.dev/v1"


@agent_tool(category="internet", provider="frankfurter (ECB)", tags=["currency", "exchange", "rate", "money",
            "convert"], reference="public-apis: Frankfurter")
def get_exchange_rate(base: str, targets: str = "USD,EUR,TRY", amount: float = 1.0, date: str = "latest") -> str:
    """Gets currency exchange rates (European Central Bank reference rates, updated on working days around 16:00
    CET) and converts an amount.

    Args:
        base: Three-letter currency code to convert from, e.g. 'USD'.
        targets: Comma-separated currency codes to convert to, e.g. 'EUR,TRY'.
        amount: Amount of the base currency.
        date: 'latest' or a past date 'YYYY-MM-DD'.
    """
    base = base.strip().upper()
    symbols = ",".join(t.strip().upper() for t in targets.split(",") if t.strip() and t.strip().upper() != base)
    if len(base) != 3:
        raise ToolError("base must be a three-letter currency code such as USD.")
    data = http.get_json(f"{FRANKFURTER}/{date or 'latest'}", params={"base": base, "symbols": symbols or None,
                                                                    "amount": amount},
                         provider="frankfurter", cache_ttl=1800)
    url = f"{FRANKFURTER}/{date or 'latest'}?base={base}&symbols={symbols}"
    sid = cite(url, f"ECB reference rates via Frankfurter ({data.get('date')})", "api", "frankfurter",
               data.get("date"), "get_exchange_rate")
    lines = [f"[{sid}] Exchange rates on {data.get('date')} (ECB reference, not live market prices):"]
    for code, value in sorted(data.get("rates", {}).items()):
        lines.append(f"- {data.get('amount', amount)} {base} = {value} {code}")
    return ToolResult("\n".join(lines), data=data)


def _names(items) -> str:
    """REST Countries v5 lists languages, currencies and capitals as objects; show their readable names."""
    if isinstance(items, dict):
        return ", ".join(f"{k} ({v.get('name', v) if isinstance(v, dict) else v})" for k, v in items.items())
    out = []
    for item in items or []:
        if isinstance(item, dict):
            out.append(str(item.get("name") or item.get("english_name") or item.get("names", {}).get("english")
                           or next(iter(item.values()), "")))
        else:
            out.append(str(item))
    return ", ".join(out)


@agent_tool(category="internet", provider="restcountries v5", tags=["country", "capital", "population", "currency",
            "language"], api_key_env=["RESTCOUNTRIES_API_KEY"], reference="public-apis: REST Countries")
def get_country_info(country: str) -> str:
    """Gets basic facts about a country: official name, capital, region, population, area, languages, currencies,
    time zones and calling codes.

    Args:
        country: Country name in English, e.g. 'Turkey' or 'Germany', or a two/three-letter code such as 'TR'.
    """
    # REST Countries retired its keyless v3.1 API in 2026; v5 needs a (free) key from https://restcountries.com.
    key = os.environ.get("RESTCOUNTRIES_API_KEY", "")
    base = "https://api.restcountries.com/countries/v5"
    c = country.strip()
    if len(c) in (2, 3) and c.isalpha() and c.isupper():
        url = f"{base}/codes.alpha_{len(c)}/{c}"
        params = {}
    else:
        url, params = f"{base}/name", {"q": c, "limit": 3}
    data = http.get_json(url, params=params, headers={"Authorization": f"Bearer {key}"}, provider="restcountries")
    objects = ((data or {}).get("data") or {}).get("objects") or []
    if not objects:
        raise EmptyResultError(f"REST Countries found no country matching '{country}'.")
    lines = []
    for o in objects[:2]:
        names, codes = o.get("names") or {}, o.get("codes") or {}
        sid = cite(f"{base}/codes.alpha_3/{codes.get('alpha_3')}", f"REST Countries: {names.get('common')}", "api",
                   "restcountries", None, "get_country_info")
        area = (o.get("area") or {}).get("kilometers")
        population = o.get("population")
        pop = f"{population:,}" if isinstance(population, int) else population
        lines.append(f"[{sid}] {names.get('official') or names.get('common')} ({codes.get('alpha_2')})\n"
                     f"- Capital: {_names(o.get('capitals'))}; region: {o.get('region')} / {o.get('subregion')}\n"
                     f"- Population: {pop}; area: {area} km²\n- Languages: {_names(o.get('languages'))}\n"
                     f"- Currencies: {_names(o.get('currencies'))}\n"
                     f"- Time zones: {', '.join(o.get('timezones') or [])}; calling codes: "
                     f"{', '.join('+' + x for x in o.get('calling_codes') or [])}")
    return ToolResult("\n".join(lines), data=objects)


@agent_tool(category="internet", provider="nager.date", tags=["holiday", "calendar", "public holiday", "date"],
            reference="public-apis: Nager.Date")
def get_public_holidays(country_code: str, year: int = 0) -> str:
    """Lists the public holidays of a country in a year.

    Args:
        country_code: Two-letter ISO country code, e.g. 'TR', 'US', 'DE'.
        year: The year, e.g. 2027. 0 means the current year.
    """
    from datetime import date

    year = year or date.today().year
    code = country_code.strip().upper()
    data = http.get_json(f"https://date.nager.at/api/v3/PublicHolidays/{year}/{code}", provider="nager.date",
                         cache_ttl=86400 * 7)
    url = f"https://date.nager.at/api/v3/PublicHolidays/{year}/{code}"
    sid = cite(url, f"Nager.Date public holidays {code} {year}", "api", "nager.date", None, "get_public_holidays")
    lines = [f"[{sid}] Public holidays in {code}, {year}:"]
    lines += [f"- {h['date']}: {h['name']} ({h['localName']})" for h in data]
    return ToolResult("\n".join(lines), data=data)
