"""Weather and places from Open-Meteo (keyless, free for non-commercial use) and OpenStreetMap Nominatim.

Found through public-apis (Weather -> Open-Meteo; Geocoding -> Nominatim). agno's openweather.py needs a paid key,
so Open-Meteo replaces it here. Docs: https://open-meteo.com/en/docs and https://nominatim.org/release-docs/latest/api/
"""

from __future__ import annotations

from core import http
from core.exceptions import EmptyResultError
from core.observation import ToolResult, cite
from core.tool_registry import agent_tool
from tools._util import clamp

WMO = {0: "clear sky", 1: "mainly clear", 2: "partly cloudy", 3: "overcast", 45: "fog", 48: "rime fog",
       51: "light drizzle", 53: "drizzle", 55: "dense drizzle", 56: "freezing drizzle", 57: "freezing drizzle",
       61: "light rain", 63: "rain", 65: "heavy rain", 66: "freezing rain", 67: "freezing rain", 71: "light snow",
       73: "snow", 75: "heavy snow", 77: "snow grains", 80: "rain showers", 81: "rain showers",
       82: "violent rain showers", 85: "snow showers", 86: "heavy snow showers", 95: "thunderstorm",
       96: "thunderstorm with hail", 99: "thunderstorm with heavy hail"}


def geocode(place: str, count: int = 1) -> list[dict]:
    """Place name -> list of {name, country, admin1, latitude, longitude, timezone, population}."""
    data = http.get_json("https://geocoding-api.open-meteo.com/v1/search",
                         params={"name": place, "count": count, "language": "en", "format": "json"},
                         provider="open-meteo geocoding", cache_ttl=86400 * 30)
    results = data.get("results") or []
    if not results and "," in place:  # "Istanbul, Turkey" -> try the city alone
        return geocode(place.split(",")[0], count)
    if not results:
        raise EmptyResultError(f"Open-Meteo does not know a place called '{place}'. Try the city name in English.")
    return results


def _place_label(p: dict) -> str:
    return ", ".join(x for x in (p.get("name"), p.get("admin1"), p.get("country")) if x)


@agent_tool(category="internet", provider="open-meteo", tags=["weather", "temperature", "current", "wind", "rain"],
            reference="public-apis: Open-Meteo")
def get_current_weather(city: str) -> str:
    """Gets the current weather for a city: temperature, feels-like, humidity, precipitation, wind and conditions.

    Args:
        city: City name in English, optionally with country, e.g. 'Istanbul' or 'Paris, France'.
    """
    place = geocode(city)[0]
    params = {"latitude": place["latitude"], "longitude": place["longitude"], "timezone": "auto",
              "current": "temperature_2m,apparent_temperature,relative_humidity_2m,precipitation,weather_code,"
                         "wind_speed_10m,wind_direction_10m,is_day"}
    data = http.get_json("https://api.open-meteo.com/v1/forecast", params=params, provider="open-meteo",
                         cache_ttl=600)
    c, u = data["current"], data["current_units"]
    url = (f"https://open-meteo.com/en/docs#latitude={place['latitude']}&longitude={place['longitude']}")
    sid = cite(url, f"Open-Meteo current weather, {_place_label(place)}", "api", "open-meteo", c["time"],
               "get_current_weather")
    text = (f"[{sid}] Current weather in {_place_label(place)} (local time {c['time']}, {data.get('timezone')}):\n"
            f"- Conditions: {WMO.get(c['weather_code'], c['weather_code'])}\n"
            f"- Temperature: {c['temperature_2m']}{u['temperature_2m']} "
            f"(feels like {c['apparent_temperature']}{u['apparent_temperature']})\n"
            f"- Humidity: {c['relative_humidity_2m']}{u['relative_humidity_2m']}\n"
            f"- Precipitation: {c['precipitation']}{u['precipitation']}\n"
            f"- Wind: {c['wind_speed_10m']}{u['wind_speed_10m']} from {c['wind_direction_10m']}°")
    return ToolResult(text, data={"place": place, "current": c, "units": u})


@agent_tool(category="internet", provider="open-meteo", tags=["weather", "forecast", "rain", "temperature"],
            reference="public-apis: Open-Meteo")
def get_weather_forecast(city: str, days: int = 5) -> str:
    """Gets a daily weather forecast: min/max temperature, precipitation, chance of rain, wind and conditions.

    Args:
        city: City name in English, e.g. 'Ankara'.
        days: Number of days, 1 to 16.
    """
    place = geocode(city)[0]
    params = {"latitude": place["latitude"], "longitude": place["longitude"], "timezone": "auto",
              "forecast_days": clamp(days, 1, 16),
              "daily": "weather_code,temperature_2m_max,temperature_2m_min,precipitation_sum,"
                       "precipitation_probability_max,wind_speed_10m_max"}
    data = http.get_json("https://api.open-meteo.com/v1/forecast", params=params, provider="open-meteo",
                         cache_ttl=1800)
    d, u = data["daily"], data["daily_units"]
    url = f"https://open-meteo.com/en/docs#latitude={place['latitude']}&longitude={place['longitude']}&daily"
    sid = cite(url, f"Open-Meteo forecast, {_place_label(place)}", "api", "open-meteo", d["time"][0],
               "get_weather_forecast")
    lines = [f"[{sid}] {len(d['time'])}-day forecast for {_place_label(place)}:"]
    for i, day in enumerate(d["time"]):
        lines.append(f"- {day}: {WMO.get(d['weather_code'][i], d['weather_code'][i])}, "
                     f"{d['temperature_2m_min'][i]}–{d['temperature_2m_max'][i]}{u['temperature_2m_max']}, "
                     f"rain {d['precipitation_sum'][i]}{u['precipitation_sum']} "
                     f"({d['precipitation_probability_max'][i]}%), wind up to {d['wind_speed_10m_max'][i]}"
                     f"{u['wind_speed_10m_max']}")
    return ToolResult("\n".join(lines), data={"place": place, "daily": d})


@agent_tool(category="internet", provider="nominatim | open-meteo", tags=["location", "geocoding", "map",
            "coordinates", "address"], reference="public-apis: Nominatim, Open-Meteo geocoding")
def get_geolocation(place: str) -> str:
    """Finds coordinates and details of a place or address (city, landmark, street): latitude, longitude, country,
    time zone and an OpenStreetMap link.

    Args:
        place: A place name or address, e.g. 'Istanbul Technical University' or 'Eiffel Tower'.
    """
    try:
        found = http.get_json("https://nominatim.openstreetmap.org/search",
                              params={"q": place, "format": "jsonv2", "limit": 3, "addressdetails": 1},
                              provider="nominatim", cache_ttl=86400 * 30)
    except Exception:
        found = []
    lines = []
    if found:
        for r in found:
            osm = f"https://www.openstreetmap.org/{r.get('osm_type')}/{r.get('osm_id')}"
            sid = cite(osm, r.get("display_name", place), "api", "nominatim", None, "get_geolocation")
            lines.append(f"[{sid}] {r.get('display_name')}\n    lat {r['lat']}, lon {r['lon']} "
                         f"(type: {r.get('type')})\n    {osm}")
        return ToolResult("\n".join(lines), data=found)
    places = geocode(place, 3)
    for p in places:
        url = f"https://www.openstreetmap.org/?mlat={p['latitude']}&mlon={p['longitude']}"
        sid = cite(url, _place_label(p), "api", "open-meteo geocoding", None, "get_geolocation")
        lines.append(f"[{sid}] {_place_label(p)}: lat {p['latitude']}, lon {p['longitude']}, "
                     f"time zone {p.get('timezone')}, population {p.get('population', 'unknown')}\n    {url}")
    return ToolResult("\n".join(lines), data=places)
