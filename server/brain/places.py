"""Places: where in the room he sees the people he knows, kept over a restart.

After a restart he knew nothing, and turned right at "Hey Rocky" when the sofa was on his left (2026-12-30). So finder.py
keeps the last place he recognized someone (REMEMBER_S), and one sighting every few minutes for a week: where they
usually are. Only for faces he has learned.

The angles are only true as long as his base stands where it stood. So he also keeps landmarks of the room: corners and
edges, as numbers (neck.landmarks), no pictures. After a restart, a new connection or a sleep he compares them with what
he sees: if two pictures agree that everything is turned by MOVED_DEG or more, the base was turned, and he forgets the
places. Moved somewhere else altogether he can't always tell; then the old places cost him one look in vain, until
new ones take over.

It's all in one file on this computer (FILE, git ignores it), with names and angles in it.
"""

from __future__ import annotations

import base64
import json
import math
import os
import time
from pathlib import Path

import numpy as np

from . import neck

FILE = Path(__file__).resolve().parent.parent / "places.local.json"
REMEMBER_S = 12 * 3600.0     # how long the last place he saw someone is worth a first look
WEEK_S = 7 * 86400.0         # sightings older than this go
FADE_S = 2 * 86400.0         # ... and one this old counts half
SIGHT_S = 300.0              # one sighting a person in this time, unless they've moved
SIGHTS = 200                 # kept for each person
USUAL = 3                    # this many near one another make a usual place
NEAR_DEG = 25.0
STEP_DEG = 30.0              # landmarks for each of these directions ...
FRESH_S = 600.0              # ... renewed this often
CHECKS = 8                   # pictures he compares before he leaves it at that
MOVED_DEG = 25.0             # (the neck's play is 15)
SAVE_S = 30.0


class Places:
    def __init__(self, file: Path | None = None) -> None:
        self.file = file
        self.last: dict[str, tuple[float, float, float]] = {}            # name -> pan, tilt, when he last saw them there
        self.sights: dict[str, list[tuple[float, float, float]]] = {}    # name -> the same, now and then
        self.marks: dict[int, tuple[float, float, tuple]] = {}           # direction -> pan, when, neck.landmarks()
        self.checks = 0              # pictures left to compare with them
        self._turned: list[float] = []
        self.off: float | None = None        # look()
        self._saved_at, self._saved = -1e9, None
        if file is not None:
            self._load()

    # ── people ──────────────────────────────────────────────────────────────

    def saw(self, name: str, pan: float, tilt: float, when: float) -> None:
        self.last[name] = (pan, tilt, when)
        kept = self.sights.setdefault(name, [])
        if not kept or when - kept[-1][2] >= SIGHT_S or abs(kept[-1][0] - pan) > NEAR_DEG:
            kept.append((pan, tilt, when))
            self.sights[name] = [s for s in kept if when - s[2] < WEEK_S][-SIGHTS:]

    def only(self, names) -> None:
        """Forget everyone else (their face has been forgotten)."""
        for kept in (self.last, self.sights):
            for name in set(kept) - set(names):
                del kept[name]

    def usual(self, name: str | None, now: float) -> tuple[float, float] | None:
        """Where they usually are (None: anyone he knows), if he has seen them there a few times."""
        best = (0.0, None)
        for who, sights in self.sights.items():
            if name not in (None, who):
                continue
            sights = [s for s in sights if now - s[2] < WEEK_S]
            for pan, _, _ in sights:
                near = [s for s in sights if abs(s[0] - pan) <= NEAR_DEG]
                weights = [0.5 ** ((now - s[2]) / FADE_S) for s in near]
                if len(near) >= USUAL and sum(weights) > best[0]:
                    best = sum(weights), tuple(sum(s[i] * w for s, w in zip(near, weights)) / sum(weights) for i in (0, 1))
        return best[1]

    def likely(self, name: str | None, now: float) -> list[tuple[float, float]]:
        """Where to look for them (None: for anyone he knows), the likeliest first."""
        last = sorted(((when, pan, tilt) for who, (pan, tilt, when) in self.last.items()
                       if name in (None, who) and now - when < REMEMBER_S), reverse=True)
        usual = self.usual(name, now)
        return [(pan, tilt) for _, pan, tilt in last] + ([usual] if usual else [])

    # ── does his base still stand where it stood? ───────────────────────────

    def recheck(self) -> None:
        self.checks, self._turned = CHECKS if self.marks else 0, []

    def wants(self, pan: float, now: float) -> bool:
        """Is a picture from this direction of any use now?"""
        old = self.marks.get(round(pan / STEP_DEG))
        return self.checks > 0 or old is None or now - old[1] >= FRESH_S

    def look(self, pan: float, marks: tuple | None, now: float, unsure: bool = False) -> bool:
        """The landmarks of a picture taken with his head at rest at `pan`. True: the base was turned, all forgotten.
        unsure: his head may not be at `pan` at all. Then nothing is forgotten or kept, but `off` says how far off it
        is, once two pictures agree (0: it's where it should be)."""
        self.off = None
        if marks is None:
            self.checks = max(0, self.checks - 1)
            return False
        if self.checks > 0:
            self.checks -= 1
            off = [turn[0] - (pan - at) for at, _, old in self.marks.values()
                   if (turn := neck.shift(old, marks)) is not None]
            if any(abs(o) < MOVED_DEG for o in off):
                self.checks, self.off = 0, 0.0       # it's where it was
            elif off:
                if any(abs(off[0] - o) < 8 for o in self._turned):
                    if unsure:
                        self.off = off[0]
                        return False
                    self.forget()
                    return True
                self._turned.append(off[0])
            if self.checks > 0:
                return False                         # (nothing new is kept until that's clear)
        if unsure and self.off is None:
            return False
        self.marks[round(pan / STEP_DEG)] = (pan, now, marks)
        return False

    def where(self, marks: tuple | None) -> float | None:
        """Where his head points, by the landmarks of a picture. None: they don't say, or don't agree."""
        if marks is None:
            return None
        at = [pan + turn[0] for pan, _, old in list(self.marks.values()) if (turn := neck.shift(old, marks)) is not None]
        return sum(at) / len(at) if at and max(at) - min(at) < 10 else None

    def forget(self) -> None:
        self.last.clear()
        self.sights.clear()
        self.marks.clear()
        self.checks, self._turned = 0, []

    # ── the file ────────────────────────────────────────────────────────────

    def _load(self) -> None:
        now = time.time()
        num = lambda *v: tuple(x if math.isfinite(x := float(n)) else 1 / 0 for n in v)
        try:
            d = json.loads(self.file.read_text())
            last = {str(k): num(*v) for k, v in d["last"].items() if now - float(v[2]) < REMEMBER_S}
            sights = {str(k): [num(*s) for s in v if now - float(s[2]) < WEEK_S] for k, v in d["sights"].items()}
            marks = {}
            for pan, when, points, codes in d["marks"]:
                points = np.array(points, np.float32).reshape(-1, 4)
                codes = np.frombuffer(base64.b64decode(codes), np.uint8).reshape(len(points), 32)
                marks[round(float(pan) / STEP_DEG)] = (*num(pan, when), (points, codes))
            if any(len(v) != 3 for v in last.values()) or any(len(s) != 3 for v in sights.values() for s in v):
                raise ValueError("not three numbers")
        except FileNotFoundError:
            return
        except (OSError, ValueError, LookupError, TypeError, AttributeError, ArithmeticError) as e:
            print(f"(places: starting anew: {e})")
            return
        self.last, self.sights, self.marks = last, sights, marks
        self._saved = self._now()
        self.recheck()

    def _now(self) -> tuple:
        """What's worth writing down again when it changes."""
        return ({k: (round(v[0] / 10), int(v[2] / 60)) for k, v in self.last.items()},
                {k: v[-1][2] for k, v in self.sights.items() if v}, {k: v[1] for k, v in self.marks.items()})

    def save(self, now: float) -> None:
        if self.file is None or now - self._saved_at < SAVE_S or (state := self._now()) == self._saved:
            return
        self._saved_at, self._saved = now, state
        try:
            part = self.file.with_name(self.file.name + ".part")
            part.unlink(missing_ok=True)
            with open(os.open(part, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as f:
                json.dump({"last": self.last, "sights": self.sights, "marks": [
                    (pan, when, [[round(float(n), 1) for n in p] for p in points], base64.b64encode(codes.tobytes()).decode())
                    for pan, when, (points, codes) in self.marks.values()]}, f)
            os.replace(part, self.file)
        except OSError as e:
            print(f"(places: couldn't keep them: {e})")
