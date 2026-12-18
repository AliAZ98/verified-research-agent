"""Date and time tools (no network). `get_current_datetime` continues `get_current_time_in_timezone` from your HF
Space template, using the standard library's zoneinfo (plus the tzdata package on Windows) instead of pytz."""

from __future__ import annotations

from datetime import datetime
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError, available_timezones

from core.exceptions import ToolError
from core.tool_registry import agent_tool

ALIASES = {"istanbul": "Europe/Istanbul", "turkey": "Europe/Istanbul", "utc": "UTC", "gmt": "UTC",
           "new york": "America/New_York", "london": "Europe/London", "paris": "Europe/Paris",
           "berlin": "Europe/Berlin", "tokyo": "Asia/Tokyo", "beijing": "Asia/Shanghai",
           "los angeles": "America/Los_Angeles", "san francisco": "America/Los_Angeles", "tehran": "Asia/Tehran"}


def zone(name: str) -> ZoneInfo:
    key = ALIASES.get(name.strip().lower(), name.strip())
    try:
        return ZoneInfo(key)
    except (ZoneInfoNotFoundError, ValueError):
        matches = [z for z in available_timezones() if z.lower().endswith("/" + key.lower().replace(" ", "_"))]
        if matches:
            return ZoneInfo(matches[0])
        raise ToolError(f"Unknown time zone '{name}'. Use an IANA name such as 'Europe/Istanbul' or "
                        f"'America/New_York'.")


@agent_tool(category="internet", provider="python zoneinfo", tags=["time", "date", "clock", "timezone", "today"],
            requires_network=False, dependencies=["tzdata"], reference="HF First_agent_template "
            "get_current_time_in_timezone")
def get_current_datetime(timezone: str = "UTC") -> str:
    """Returns the current date, time and weekday in a time zone. Use it whenever 'today', 'now' or 'recent' matters.

    Args:
        timezone: An IANA time zone such as 'Europe/Istanbul' or 'America/New_York', or a city in the alias list
            ('Istanbul', 'London', 'Tokyo', ...). Defaults to UTC.
    """
    now = datetime.now(zone(timezone))
    return (f"Current time in {now.tzinfo}: {now.strftime('%Y-%m-%d %H:%M:%S')} ({now.strftime('%A')}), "
            f"UTC offset {now.strftime('%z')}, ISO week {now.isocalendar().week}.")


@agent_tool(category="internet", provider="python zoneinfo", tags=["time", "timezone", "convert", "meeting"],
            requires_network=False, dependencies=["tzdata"])
def convert_timezone(time: str, from_timezone: str, to_timezone: str) -> str:
    """Converts a date and time from one time zone to another.

    Args:
        time: Date and time as 'YYYY-MM-DD HH:MM' (or 'HH:MM' for today), e.g. '2026-12-20 15:30'.
        from_timezone: Source time zone, e.g. 'Europe/Istanbul'.
        to_timezone: Target time zone, e.g. 'America/Los_Angeles'.
    """
    src, dst = zone(from_timezone), zone(to_timezone)
    text = time.strip()
    for fmt in ("%Y-%m-%d %H:%M", "%Y-%m-%dT%H:%M", "%Y-%m-%d %H:%M:%S", "%H:%M"):
        try:
            parsed = datetime.strptime(text, fmt)
            break
        except ValueError:
            continue
    else:
        raise ToolError(f"Could not read the time '{time}'. Use 'YYYY-MM-DD HH:MM' or 'HH:MM'.")
    if parsed.year == 1900:
        today = datetime.now(src)
        parsed = parsed.replace(year=today.year, month=today.month, day=today.day)
    local = parsed.replace(tzinfo=src)
    converted = local.astimezone(dst)
    return (f"{local.strftime('%Y-%m-%d %H:%M')} {src} = {converted.strftime('%Y-%m-%d %H:%M')} {dst} "
            f"({converted.strftime('%A')}).")
