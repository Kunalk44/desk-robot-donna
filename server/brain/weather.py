"""The weather, when you ask him: "what's the weather?", "will it rain in Boston tomorrow?"

From Open-Meteo (free for personal use, no account or key), like the weather on his clock screen. Only a place leaves
this computer: the town's name to find it, then its coordinates rounded to about 1 km. The town is the one set for
the clock screen (dashboard: Weather); ask about another and he looks that one up instead.
"""

from __future__ import annotations

import difflib
import time

from . import settings

TIMEOUT_S = 5.0
KEEP_S = 10 * 60.0     # the same place again within this long: the answer he already has
DAYS = 3
NEXT_HOURS = 12        # "today" is what's still to come: the day's summary counts the hours already past
RAIN_WORTH_SAYING = 20   # % chance

# WMO weather codes, as Open-Meteo gives them
CODES = {0: "clear sky", 1: "mostly clear", 2: "partly cloudy", 3: "overcast", 45: "fog", 48: "freezing fog",
         51: "light drizzle", 53: "drizzle", 55: "heavy drizzle", 56: "freezing drizzle", 57: "freezing drizzle",
         61: "light rain", 63: "rain", 65: "heavy rain", 66: "freezing rain", 67: "freezing rain",
         71: "light snow", 73: "snow", 75: "heavy snow", 77: "snow grains", 80: "light showers", 81: "showers",
         82: "violent showers", 85: "snow showers", 86: "heavy snow showers", 95: "thunderstorm",
         96: "thunderstorm with hail", 99: "thunderstorm with hail"}

TOOL = {"type": "function", "function": {
    "name": "weather",
    "description": "Get the real weather, now and for the next days. Always call it when someone asks about the weather, "
                   "the temperature outside, rain, snow, or what to wear; never guess it. You can do this yourself: it "
                   "needs no computer and no switch.",
    "parameters": {"type": "object", "properties": {
        "town": {"type": "string", "description": "only if they named a place: the town alone, like \"Boston\""},
        "region": {"type": "string", "description": "its state or country in full, if they said it: \"Pennsylvania\""},
    }, "required": []}}}

_home: dict = {}
_kept: dict[tuple, tuple[float, dict]] = {}


def configure(s: dict) -> None:
    """The weather part of the settings: the town he means when nobody names one, and the units."""
    global _home
    _home = dict(s)


def tool() -> dict:
    """TOOL, with the town he's in: told only that it's optional, he asked "which town?" instead."""
    home = _home_place()
    if not home:
        return TOOL
    where = home[0].split(",")[0]
    f = TOOL["function"]
    return {**TOOL, "function": {**f, "description": f["description"] + (
        f" You live in {where} and it knows that: when they name no town, call it right away with no town. Never ask "
        "which town they mean.")}}


def _alike(a: str, b: str) -> bool:
    """Speech-to-text spells towns its own way ("Pittsburg" for "Pittsburgh")."""
    return difflib.SequenceMatcher(None, a.lower().strip(), b.lower().strip()).ratio() >= 0.85


def _home_place() -> tuple[str, float, float] | None:
    if _home.get("lat") is None or _home.get("lon") is None:
        return None
    return _home.get("location") or "home", _home["lat"], _home["lon"]


def _find(town: str, region: str) -> tuple[str, float, float] | None:
    home = _home_place()
    parts = [p.strip() for p in town.split(",") if p.strip()]    # "Pittsburgh, Pennsylvania" in one go
    town, region = (parts or [""])[0], region.strip() or (parts[1] if len(parts) > 1 else "")
    if not town:
        return home
    if home:
        h = [p.strip() for p in home[0].split(",")]
        if _alike(town, h[0]) and (not region or any(_alike(region, p) for p in h[1:])):
            return home
    found = settings.geocode(town, 20)
    if region:
        found = [r for r in found if r["country_code"].lower() == region.lower()
                 or any(_alike(region, p) for p in r["label"].split(", ")[1:])]
    return (found[0]["label"], found[0]["lat"], found[0]["lon"]) if found else None


def _forecast(lat: float, lon: float) -> dict:
    metric = _home.get("units") == "c"
    key = (round(lat, 2), round(lon, 2), metric)
    if key in _kept and time.time() - _kept[key][0] < KEEP_S:
        return _kept[key][1]
    d = settings.open_meteo("https://api.open-meteo.com/v1/forecast", {
        "latitude": f"{lat:.2f}", "longitude": f"{lon:.2f}", "timezone": "auto", "forecast_days": DAYS,
        "current": "temperature_2m,apparent_temperature,weather_code,wind_speed_10m",
        "hourly": "weather_code,precipitation_probability", "forecast_hours": NEXT_HOURS,
        "daily": "weather_code,temperature_2m_max,temperature_2m_min,precipitation_probability_max",
        "temperature_unit": "celsius" if metric else "fahrenheit", "wind_speed_unit": "kmh" if metric else "mph"}, TIMEOUT_S)
    _kept[key] = (time.time(), d)
    return d


def _rain(code: int, chance: float | None) -> str:
    if chance is not None and chance >= RAIN_WORTH_SAYING:
        return f", {round(chance)}% chance of rain or snow"
    return ", dry" if code < 50 else ""


def _describe(place: str, d: dict) -> str:
    now, day, hours = d["current"], d["daily"], d["hourly"]
    wind = "km/h" if _home.get("units") == "c" else "miles per hour"
    worst = max(hours["weather_code"])                       # the codes go from clear up to thunderstorm
    chance = max((p for p in hours["precipitation_probability"] if p is not None), default=None)
    out = [f"Real weather for {place}. Right now: {round(now['temperature_2m'])} degrees, "
           f"{CODES.get(now['weather_code'], 'unknown sky')}, feels like {round(now['apparent_temperature'])}, "
           f"wind {round(now['wind_speed_10m'])} {wind}.",
           f"Next {NEXT_HOURS} hours: {CODES.get(worst, 'unknown sky')} at worst{_rain(worst, chance)}.",
           f"Today's high {round(day['temperature_2m_max'][0])}, low {round(day['temperature_2m_min'][0])}."]
    for i, date in enumerate(day["time"][1:], 1):
        name = "Tomorrow" if i == 1 else time.strftime("%A", time.strptime(date, "%Y-%m-%d"))
        code = day["weather_code"][i]
        out.append(f"{name}: {CODES.get(code, 'unknown sky')}, high {round(day['temperature_2m_max'][i])}, low "
                   f"{round(day['temperature_2m_min'][i])}{_rain(code, day['precipitation_probability_max'][i])}.")
    return " ".join(out) + " Tell them only what they asked, in one or two short lines, with the numbers as given."


def look_up(args: dict) -> str:
    """The ability: what to tell them, or plainly why not."""
    town = str(args.get("town") or "")[:80]
    try:
        place = _find(town, str(args.get("region") or "")[:80])
        if place is None:
            return (f"You found no place called {town}. Ask which town they mean." if town.strip() else
                    "You don't know which town you are in. Ask them for the town.")
        return _describe(place[0], _forecast(place[1], place[2]))
    except (OSError, ValueError, KeyError, IndexError, TypeError) as e:
        print(f"(weather: {e})")
        return "The weather service did not answer. Say that, and that they can ask again in a minute. Do not guess."


if __name__ == "__main__":   # try it: python -m brain.weather Boston
    import sys
    configure(settings.load()["weather"])
    print(look_up({"town": " ".join(sys.argv[1:])}))
