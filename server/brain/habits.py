"""Habits: what he's asked to do, by whom and when, so he gets to know their routines.

What's kept, in server/memory/habits.json on this computer (never committed):
- A log of what he did when asked, for HABITS_DAYS days: when, who asked (only when he was sure; else nobody),
  and which ability with a short label ("home: cozy", "music: play Jazz Vibes", "weather"). Never the words of the
  question, never search words or web addresses, never anything sensitive (memory.sensitive).
- Arrivals: the first time each day he sees someone he knows.
- Routines, worked out from the log (`routines`): the same thing, by the same person (or anyone), around the same
  time of day on at least MIN_DAYS different days out of the last LOOK_BACK_DAYS, weekdays and weekends apart.

How it's used: with each question, the routines that fit right now (this hour, and who's here) go into his prompt
as a line or two. He may mention or offer one once, when it fits; he never does something on his own because of a
routine. "Stop offering that" (or Delete on the dashboard) mutes one for good.

Sent to the AI service: only those routine lines, inside the memory block with a question. The log itself stays here.
HABITS=off in server/.env turns it off (so does MEMORY=off).
"""

from __future__ import annotations

import json
import os
import statistics
import threading
import time
from pathlib import Path

from . import memory

HABITS_DAYS = 60            # the log keeps this many days
LOOK_BACK_DAYS = 28         # routines are worked out from this many days
MIN_DAYS = 3                # ... and need this many different days
SPREAD_MIN = 75             # ... within this many minutes either side of the usual time
NEAR_MIN = 60               # a routine "fits now" within this many minutes of its usual time
FILE = "habits.json"
MAX_EVENTS = 20000

ENABLED = memory.ENABLED and os.environ.get("HABITS", "on").strip().lower() not in ("off", "0", "false", "no")

# Abilities worth learning from, and which of their arguments make the label. Anything else (looking around,
# following a face, memory itself, search words, web addresses) isn't logged.
LABELS = {
    "home": ("action", "only"), "apple_tv": ("action",), "music": ("action", "name"), "play_music": ("name",),
    "run_shortcut": ("name",), "open_app": ("name",), "media": ("action",), "weather": (), "count_days": (),
    "focus_mode": (), "watch_for": (), "dance": (), "draw": (), "search_web": (), "open_website": (),
    "computer_volume": (), "pictionary": (),
}
SKIP_ACTIONS = {("pictionary", "guess"), ("pictionary", "hint"), ("pictionary", "give_up")}


def label(ability: str, args: dict) -> str | None:
    """'home: cozy lights', 'music: play Jazz Vibes', 'weather'; None: not logged."""
    if ability not in LABELS:
        return None
    if (ability, str(args.get("action") or "")) in SKIP_ACTIONS:
        return None
    parts = []
    for key in LABELS[ability]:
        value = args.get(key)
        if isinstance(value, list):
            value = " ".join(str(v) for v in value)
        value = " ".join(str(value or "").split())[:40]
        if value:
            parts.append(value)
    text = ability + (": " + " ".join(parts) if parts else "")
    return None if memory.sensitive(text) else text


def _day(t: float) -> str:
    return time.strftime("%Y-%m-%d", time.localtime(t))


def _minute(t: float) -> int:
    lt = time.localtime(t)
    return lt.tm_hour * 60 + lt.tm_min


def _weekend(t: float) -> bool:
    return time.localtime(t).tm_wday >= 5


def _clock(minute: float) -> str:
    h, m = divmod(int(round(minute)) % 1440, 60)
    return time.strftime("%I:%M %p", time.struct_time((2000, 1, 1, h, m, 0, 0, 1, -1))).lstrip("0")


class Habits:
    def __init__(self, folder: Path | None = None) -> None:
        self.folder = folder
        self.lock = threading.Lock()
        self.events: list[dict] = []      # {"t", "who", "what"}; what = a label, or "arrived"
        self.muted: list[str] = []        # routine keys he mustn't bring up
        self._cache: tuple[float, list[dict]] | None = None

    def _path(self) -> Path:
        return (self.folder or memory.MEMORY_DIR) / FILE

    def load(self) -> None:
        try:
            data = json.loads(self._path().read_text())
        except FileNotFoundError:
            data = {}
        except (OSError, json.JSONDecodeError) as e:
            print(f"habits: could not read {self._path()} ({type(e).__name__}); starting a new log")
            data = {}
        with self.lock:
            self.events = [e for e in data.get("events", []) if isinstance(e, dict) and e.get("what")]
            self.muted = [m for m in data.get("muted", []) if isinstance(m, str)]
            self._cache = None

    def _save(self) -> None:
        path = self._path()
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".part")
        tmp.write_text(json.dumps({"events": self.events, "muted": self.muted}, ensure_ascii=False))
        tmp.replace(path)

    # ── the log ────────────────────────────────────────────────────────────
    def did(self, who: str | None, what: str, now: float | None = None) -> None:
        if not ENABLED or not what:
            return
        now = now or time.time()
        with self.lock:
            self.events.append({"t": now, "who": who, "what": what})
            cutoff = now - HABITS_DAYS * 86400
            self.events = [e for e in self.events if e["t"] >= cutoff][-MAX_EVENTS:]
            self._cache = None
            self._save()

    def arrived(self, who: str, now: float | None = None) -> None:
        """He saw someone he knows: logged once a day per person (their first sighting)."""
        now = now or time.time()
        today = _day(now)
        with self.lock:
            if any(e["what"] == "arrived" and e["who"] == who and _day(e["t"]) == today for e in self.events[-200:]):
                return
        self.did(who, "arrived", now)

    def forget_person(self, who: str) -> int:
        with self.lock:
            before = len(self.events)
            self.events = [e for e in self.events if (e.get("who") or "").lower() != who.lower()]
            if len(self.events) != before:
                self._cache = None
                self._save()
            return before - len(self.events)

    def clear(self) -> None:
        with self.lock:
            self.events, self.muted, self._cache = [], [], None
            self._save()

    # ── routines ───────────────────────────────────────────────────────────
    def routines(self, now: float | None = None) -> list[dict]:
        """What keeps happening around the same time: [{key, who, what, weekend, minute, days, of}], best first."""
        now = now or time.time()
        with self.lock:
            if self._cache and now - self._cache[0] < 600:
                return self._cache[1]
            events = [e for e in self.events if e["t"] >= now - LOOK_BACK_DAYS * 86400]
            muted = set(self.muted)
        found: list[dict] = []
        groups: dict[tuple, list[dict]] = {}
        for e in events:
            for who in {e.get("who"), None} if e["what"] != "arrived" else {e.get("who")}:
                if e["what"] == "arrived" and not who:
                    continue
                groups.setdefault((who, e["what"], _weekend(e["t"])), []).append(e)
        for (who, what, weekend), es in groups.items():
            days = {}
            for e in es:
                days.setdefault(_day(e["t"]), _minute(e["t"]))   # the first time that day
            if len(days) < MIN_DAYS:
                continue
            mid = statistics.median(days.values())
            close = [m for m in days.values() if abs(m - mid) <= SPREAD_MIN]
            if len(close) < MIN_DAYS:
                continue
            seen = {_day(now - d * 86400) for d in range(LOOK_BACK_DAYS) if _weekend(now - d * 86400) == weekend}
            key = f"{who or 'anyone'}|{what}|{'weekend' if weekend else 'weekday'}"
            if key in muted:
                continue
            found.append({"key": key, "who": who, "what": what, "weekend": weekend,
                          "minute": statistics.median(close), "days": len(close), "of": len(seen)})
        # a person's own routine makes "anyone" doing the same thing redundant
        personal = {(r["what"], r["weekend"]) for r in found if r["who"]}
        found = [r for r in found if r["who"] or (r["what"], r["weekend"]) not in personal]
        found.sort(key=lambda r: (-r["days"], r["minute"]))
        with self.lock:
            self._cache = (now, found)
        return found

    def mute(self, key: str) -> bool:
        """He never brings this one up again; a person's routine takes "anyone doing the same" with it."""
        keys = [key]
        who, _, rest = key.partition("|")
        if who != "anyone":
            keys.append("anyone|" + rest)
        with self.lock:
            new = [k for k in keys if k not in self.muted]
            if not new:
                return False
            self.muted += new
            self._cache = None
            self._save()
        return True

    def mute_like(self, what: str, who: str | None, now: float | None = None) -> list[dict]:
        """"Stop offering that": the routines fitting now whose label has these words (or all fitting now)."""
        want = set(what.lower().split()) - {"that", "this", "it", "the", "me", "offering", "suggesting"}
        gone = []
        for r in self.now(who, [who] if who else [], now):
            if not want or want & set(r["what"].lower().replace(":", " ").split()):
                if self.mute(r["key"]):
                    gone.append(r)
        return gone

    def now(self, speaker: str | None, in_view: list[str], now: float | None = None) -> list[dict]:
        """The routines that fit this moment: near the usual time, this kind of day, and someone here (or anyone)."""
        now = now or time.time()
        here = {n.lower() for n in [*(in_view or []), *([speaker] if speaker else [])]}
        minute, weekend = _minute(now), _weekend(now)
        out = []
        for r in self.routines(now):
            if r["weekend"] != weekend:
                continue
            gap = abs(minute - r["minute"])
            if min(gap, 1440 - gap) > NEAR_MIN:
                continue
            if r["who"] and r["who"].lower() not in here:
                continue
            out.append(r)
        return out[:4]

    def describe(self, r: dict) -> str:
        who = r["who"] or "Someone at home"
        when = f"around {_clock(r['minute'])} on {'weekends' if r['weekend'] else 'weekdays'}"
        if r["what"] == "arrived":
            return f"{who} usually shows up {when} ({r['days']} of the last {r['of']} such days)"
        return f"{who} usually asks you for {r['what']} {when} ({r['days']} of the last {r['of']} such days)"

    def prompt(self, ctx: memory.Context, now: float | None = None) -> str:
        if not ENABLED:
            return ""
        fits = self.now(ctx.speaker, ctx.in_view, now)
        if not fits:
            return ""
        lines = "\n".join(f"- {self.describe(r)}." for r in fits)
        return f"""
Routines you've noticed that fit right now (from what you were asked and when, over the last weeks):
{lines}
- You may mention or offer one, once, if it fits the moment. Never do anything on your own because of a routine. \
If they say to stop offering something, use `memory` with action stop_offering."""

    def status(self, now: float | None = None) -> dict:
        now = now or time.time()
        rs = self.routines(now)
        with self.lock:
            return {"on": ENABLED, "days": HABITS_DAYS, "logged": len(self.events),
                    "routines": [dict(r, text=self.describe(r)) for r in rs], "muted": list(self.muted)}


class Recorder:
    """Wraps his abilities: each one used in a reply is noted, and logged once the reply is done (`flush`)."""

    def __init__(self) -> None:
        self.used: list[str] = []

    def wrap(self, abilities: dict) -> dict:
        def one(name, fn):
            def run(args):
                what = label(name, args or {})
                if what and what not in self.used:
                    self.used.append(what)
                return fn(args)
            return run
        return {name: one(name, fn) for name, fn in abilities.items()}

    def flush(self, who: str | None, store: Habits, now: float | None = None) -> list[str]:
        used, self.used = self.used, []
        for what in used:
            store.did(who, what, now)
        return used


store = Habits()
recorder = Recorder()
