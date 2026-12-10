"""Fetch current weather and retrieve web sources for time-sensitive questions."""

from datetime import datetime
import re
from urllib.parse import quote, urlsplit
from xml.etree import ElementTree

from ddgs import DDGS
from ddgs.exceptions import DDGSException
import requests

WEATHER_PURPOSE = re.compile(r"\b(?:weather|forecast|temperature)\b", re.IGNORECASE)
WEATHER_LOCATION = re.compile(
    r"\b(?:weather|forecast|temperature)\s+"
    r"(?:(?P<before>today|tomorrow|right now|now|currently)\s+)?"
    r"(?:in|for|at)\s+"
    r"(?P<place>[\w .,'’-]+?)"
    r"(?:\s+(?P<when>today|tomorrow|right now|now|currently))?[?!.]*$",
    re.IGNORECASE,
)
SHORT_WEATHER = re.compile(
    r"^(?P<place>[\w .,'’-]+?)\s+(?:weather|forecast|temperature)"
    r"(?:\s+(?P<when>today|tomorrow|right now|now|currently))?[?!.]*$",
    re.IGNORECASE,
)
CURRENT_TOPIC = re.compile(
    r"\b(?:today|current|latest|right now|this week|this weekend|tomorrow)\b.*"
    r"\b(?:news|weather|price|score|rate|forecast|results|version|traffic|outage)\b"
    r"|\b(?:news|weather|price|score|rate|forecast|results|version|traffic|outage)\b.*"
    r"\b(?:today|current|latest|right now|this week|this weekend|tomorrow)\b",
    re.IGNORECASE,
)


def weather_request(prompt):
    if not WEATHER_PURPOSE.search(prompt):
        return None
    if re.search(r"\b(?:yesterday|tonight|this weekend|next week|next month|average|normal|history)\b", prompt, re.I):
        return None
    match = WEATHER_LOCATION.search(prompt) or SHORT_WEATHER.fullmatch(prompt)
    if not match:
        return None
    place = match["place"].strip(" .")
    if place.casefold() in {"me", "near me", "my area", "my city", "here"}:
        return None
    if not 2 <= len(place) <= 70 or len(place.split()) > 7:
        return None
    when = match["when"] or match.groupdict().get("before") or "now"
    return place, when.casefold()


WEATHER_CODES = {
    0: "Clear", 1: "Mostly clear", 2: "Partly cloudy", 3: "Overcast",
    45: "Fog", 48: "Freezing fog",
    51: "Light drizzle", 53: "Drizzle", 55: "Heavy drizzle",
    56: "Freezing drizzle", 57: "Freezing drizzle",
    61: "Light rain", 63: "Rain", 65: "Heavy rain",
    66: "Freezing rain", 67: "Freezing rain",
    71: "Light snow", 73: "Snow", 75: "Heavy snow", 77: "Snow grains",
    80: "Light rain showers", 81: "Rain showers", 82: "Heavy rain showers",
    85: "Snow showers", 86: "Heavy snow showers",
    95: "Thunderstorm", 96: "Thunderstorm with hail", 99: "Thunderstorm with hail",
}


def fetch_json(url, params):
    response = requests.get(url, params=params, timeout=5)
    response.raise_for_status()
    return response.json()


def weather_answer(place, when):
    locations = fetch_json(
        "https://geocoding-api.open-meteo.com/v1/search",
        {"name": place, "count": 1, "language": "en"},
    ).get("results", [])
    if not locations:
        return f"I couldn’t find weather for **{place}**. Try giving the city and country."
    location = locations[0]
    data = fetch_json(
        "https://api.open-meteo.com/v1/forecast",
        {
            "latitude": location["latitude"],
            "longitude": location["longitude"],
            "timezone": "auto",
            "forecast_days": 2,
            "current": "temperature_2m,apparent_temperature,relative_humidity_2m,wind_speed_10m,weather_code",
            "daily": "temperature_2m_max,temperature_2m_min,precipitation_probability_max",
        },
    )
    city = ", ".join(location[key] for key in ("name", "country") if location.get(key))
    index = 1 if when == "tomorrow" else 0
    daily = data["daily"]
    day = datetime.fromisoformat(daily["time"][index]).strftime("%A, %d %B")
    summary = [
        f"**{'Tomorrow’s forecast' if index else 'Weather'} for {city}**",
        f"{day} forecast · **{daily['temperature_2m_min'][index]:g}–{daily['temperature_2m_max'][index]:g} °C**"
        f" · {daily['precipitation_probability_max'][index]}% chance of precipitation",
    ]
    if not index:
        current = data["current"]
        time = datetime.fromisoformat(current["time"]).strftime("%H:%M")
        zone = data["timezone_abbreviation"]
        condition = WEATHER_CODES.get(current.get("weather_code"))
        conditions = f"{condition} · " if condition else ""
        summary.insert(
            1,
            f"{conditions}**{current['temperature_2m']:g} °C** at {time} {zone}"
            f" · Feels like {current['apparent_temperature']:g} °C"
            f" · Humidity {current['relative_humidity_2m']}%"
            f" · Wind {current['wind_speed_10m']:g} km/h",
        )
    summary.append("Source: [Open-Meteo](https://open-meteo.com/)")
    return "\n\n".join(summary)


def usable_sources(results):
    sources = []
    seen = set()
    for result in results:
        url = result.get("href", "")
        snippet = result.get("body", "").strip()
        parsed = urlsplit(url)
        if parsed.scheme in {"http", "https"} and parsed.hostname and snippet and url not in seen:
            seen.add(url)
            sources.append((result.get("title", ""), snippet[:550], url))
    return sources[:4]


def search_web(query):
    query = query[:350]
    try:
        results = DDGS(timeout=5).text(query, max_results=5, backend="bing,yahoo")
        sources = usable_sources(results)
        if sources:
            return sources
    except DDGSException:
        pass

    response = requests.get(
        "https://www.bing.com/search",
        params={"q": query, "format": "rss"},
        timeout=5,
    )
    response.raise_for_status()
    items = ElementTree.fromstring(response.content).findall("./channel/item")
    return usable_sources(
        {"title": item.findtext("title", ""), "body": item.findtext("description", ""), "href": item.findtext("link", "")}
        for item in items
    )


def source_links(sources):
    links = []
    for index, (_, _, url) in enumerate(sources, 1):
        safe_url = quote(url, safe=":/?#[]@!$&'*+,;=%")
        links.append(f"[{index}. {urlsplit(url).hostname}]({safe_url})")
    return "**Web sources** · " + " · ".join(links)
