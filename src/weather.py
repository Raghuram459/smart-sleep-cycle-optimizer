"""Weather service for sleep environment temperature and guidance."""

from __future__ import annotations

import re
from urllib.parse import quote

import requests

from src.config import DEFAULT_CITY
from src.models import WeatherContext

_TEMP_PATTERN = re.compile(r"[-+]?\d+(?:\.\d+)?")


def generate_weather_tip(temp_c: float) -> str:
    """Return actionable sleep environment advice for a given Celsius temperature."""
    if temp_c > 28:
        return (
            f"It's {temp_c:.0f}°C — warm night! Keep your room ventilated or cool (18–22°C ideal) for deeper REM sleep."
        )
    if temp_c < 18:
        return (
            f"It's {temp_c:.0f}°C — chilly weather! Use a warm blanket to avoid micro-awakenings."
        )
    return f"Pleasant {temp_c:.0f}°C night — ideal thermal comfort for uninterrupted sleep cycles."


def get_weather_context(city: str = DEFAULT_CITY, timeout: float = 4.0) -> WeatherContext:
    """Fetch current temperature from wttr.in with safe parsing and offline fallback."""
    clean_city = city.strip() or DEFAULT_CITY
    url = f"https://wttr.in/{quote(clean_city)}?format=%t"

    try:
        response = requests.get(url, timeout=timeout)
        response.raise_for_status()
        match = _TEMP_PATTERN.search(response.text.strip())
        if not match:
            raise ValueError(f"Unparseable temperature string: {response.text!r}")

        temp_c = float(match.group(0))
        return WeatherContext(
            city=clean_city,
            temp_c=temp_c,
            tip=generate_weather_tip(temp_c),
            status="ok",
        )
    except (requests.RequestException, ValueError):
        return WeatherContext(
            city=clean_city,
            temp_c=None,
            tip="Weather service unavailable — aim for a cool, dark bedroom around 19–22°C.",
            status="fallback",
        )
