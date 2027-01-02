"""One picture of the home right now, for every decision that wants it.

Each part of him used to look at its own clue. This is the one place that says what is going on: is the TV on, is
music playing, what part of the day it is, and whatever else another part tells it with set(). It holds no rule
about this particular home: nothing here says where a sofa is. What it knows about places it learns, from where
searches really found someone (searched()), per situation. Until it has seen enough, it says nothing and the old
way applies.

First use: where to look first (finder.py keeps the order; this only scores the directions it asks about).

Counts only, on this computer, in server/memory/learn/where_first.bandit.json. LEARN=off switches it off.
"""

import datetime
import threading
import time

from . import learning

BUCKET = 30.0        # degrees of pan counted as one direction
ENOUGH = 3           # times someone was found in a situation before it has a say
FRESH_S = 600.0      # a fact told with set() counts for this long, then it's unknown again

sources: dict = {}   # name -> a quick function giving True / False / None; main.py fills it in
_facts: dict = {}    # name -> (value, when), told by whoever knows
_lock = threading.Lock()
where = learning.Bandit("where_first")


def load() -> None:
    try:
        where.load()
    except Exception as e:
        print(f"(context: couldn't read what he learned about places: {type(e).__name__})")


def set(name: str, value, now: float | None = None) -> None:
    """Something another part knows right now ("music", True). Forgotten after FRESH_S."""
    with _lock:
        _facts[name] = (value, now or time.time())


def part_of_day(hour: int) -> str:
    return "night" if hour < 6 else "morning" if hour < 12 else "day" if hour < 18 else "evening"


def now(at: float | None = None) -> dict:
    """The picture: {"tv": True/False/None, "music": ..., "part": "evening", "weekend": False, ...}. Never raises."""
    at = at or time.time()
    when = datetime.datetime.fromtimestamp(at)
    picture = {"tv": None, "music": None, "part": part_of_day(when.hour), "weekend": when.weekday() >= 5,
               "hour": when.hour}
    with _lock:
        for name, (value, told) in _facts.items():
            if at - told <= FRESH_S:
                picture[name] = value
    for name, ask in list(sources.items()):
        try:
            value = ask()
        except Exception:
            value = None
        if value is not None:
            picture[name] = value
    return picture


def _say(value) -> str:
    return "?" if value is None else "on" if value else "off"


def situations(picture: dict) -> list[str]:
    """From the most exact to the roughest: what has been seen in the exact one counts first."""
    tv, music = _say(picture.get("tv")), _say(picture.get("music"))
    days = "weekend" if picture.get("weekend") else "weekday"
    return [f"tv {tv}, music {music}, {picture.get('part')}, {days}", f"tv {tv}, {picture.get('part')}", f"tv {tv}"]


def bucket(pan: float) -> str:
    return str(int(round(float(pan) / BUCKET) * BUCKET))


def scores(pans: list, who: str | None = None, now_: float | None = None) -> list[float]:
    """How likely someone is in each of these directions right now, 0 to 1, one per pan. [] when he hasn't seen
    enough in a situation like this one: then the caller's own order applies. Never raises."""
    if not learning.ENABLED or not pans:
        return []
    try:
        for situation in situations(now(now_)):
            seen = {b: where.rate(situation, b) for b in {bucket(p) for p in pans}}
            # (each found search adds one good count; pans in one bucket are one direction, not several searches)
            if sum(round(rate * n) for rate, n in seen.values() if n) >= ENOUGH:
                rates = [seen[bucket(p)] for p in pans]
                return [((rate * n if n else 0.0) + 1.0) / (n + 2.0) for rate, n in rates]
    except Exception as e:
        print(f"(context: no scores: {type(e).__name__})")
    return []


def searched(tried: list, found: float | None, who: str | None, seconds: float, now_: float | None = None) -> None:
    """A search ended: these directions were looked in, and someone was found at `found` (or nobody). Never raises."""
    if not learning.ENABLED or (found is not None and not who):
        return      # a face he couldn't name may be one on the TV: it teaches nothing (as in places.py)
    try:
        there = bucket(found) if found is not None else None
        looked = {bucket(p) for p in tried or []}
        for situation in situations(now(now_)):
            if there is not None:
                where.reward(situation, there, True)
            for b in looked - {there}:
                where.reward(situation, b, False)
    except Exception as e:
        print(f"(context: a search wasn't counted: {type(e).__name__})")


def status() -> dict:
    picture = now()
    return {"now": picture, "situation": situations(picture)[0]}
