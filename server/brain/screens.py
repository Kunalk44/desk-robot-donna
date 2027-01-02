"""Screens: a face on the TV isn't someone in the room.

With a TV next to him he turned to whoever was on it, took them for the one talking to him, and a wave in a film woke him
(2026-12-31). The model that finds bodies (bodies.py) knows a TV and a laptop when it sees one. So a face counts as being
on a screen if it's inside one, and there's no body around it that sticks out of it: someone in front of the TV does.

One picture misses the TV now and then, so he remembers where in the room it stands, in degrees. On public photos with a
TV (2027-01-01: 109 faces on a screen, 50 in front of one) one picture tells 83% of those on it (76% dim and grainy), and
with the place known about 97%. Of those in front of it 1 was taken for the TV (8 when dim and grainy, 7 of them an
audience in the dark). That's why someone whose face he knows always counts (tracker.py), and there's a new look every LOOK_S.

A laptop isn't remembered: it's on somebody's lap, and then the place would be theirs (2027-01-01: a face on the sofa was
"on a screen"). Nor does he go by the memory where he has recognized people: they sit there.

"That's the TV" (main.py) tells him where it is, if he never sees it himself. All of it on this computer, no pictures kept;
after a restart he finds out again.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from . import config, neck

INSIDE = 0.85        # this share of a face is on the screen ...
STICKS_OUT = 0.15    # ... and no more than this share of the body around it is off it
BIGGEST = 0.8        # a face this much of the screen's height, or more, is someone in front of it
LOOK_S = 1.0         # another look at the whole picture this often, while there's a face to judge
TWICE_S = 0.8        # seen twice, this far apart: he remembers it
WEEK_S = 7 * 86400.0
MISSES = 4           # looked there and there was none, this often in a row: it's gone
SEAT_DEG = 6.0       # he recognized someone this close to there ...
SEAT_TIMES = 3       # ... this many times, a minute apart: people sit there, and it's no screen ...
SEAT_S = 86400.0     # ... for a day
TOLD_DEG = (16.0, 11.0)     # told where it is but he doesn't see it: this far across and up from there

Box = tuple[float, float, float, float]      # x, y, width, height


@dataclass
class Screen:
    """Where it is in the room (degrees: left edge, top edge (down is +), width, height)."""
    at: Box
    first: float
    seen: float
    sure: bool = False
    told: bool = False
    misses: int = 0


def inside(a: Box, b: Box) -> float:
    """How much of `a` (x, y, width, height) lies in `b`."""
    across = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])
    up = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
    return max(0.0, across) * max(0.0, up) / max(1e-6, a[2] * a[3])


def shows(screen: Box, face: Box, people: list[Box]) -> bool:
    """Is that face on that screen?"""
    return (inside(face, screen) >= INSIDE and face[3] < BIGGEST * screen[3]
            and not any(inside(face, p) > 0.7 and 1 - inside(p, screen) > STICKS_OUT for p in people))


class Screens:
    def __init__(self) -> None:
        self.find: Callable[[object], tuple] | None = None    # main.py: (people, TVs, laptops) in a picture (bodies.py);
        # None: he only knows what he's told
        self._seats: list[list[float]] = []      # where he recognized someone: pan, down, when last, how often
        self.known: list[Screen] = []
        self._looked = -1e9
        self._people: list[Box] = []         # the bodies of that look, in the room
        self._here: list[Box] = []           # its screens, in the room

    # ── pixels to degrees in the room, with his head there ──
    @staticmethod
    def place(box: Box, size: tuple[int, int], head: tuple[float, float]) -> Box:
        """A box in a picture (size: width, height) as x, y, width, height in the room: x to the right, y down."""
        (x, y, bw, bh), (w, h) = box, size
        pans = neck.bearing(np.array([x, x + bw]), w, neck.pan_fov()) * config.TRACK_PAN_SIGN + head[0]
        ups = neck.bearing(np.array([y, y + bh]), h, neck.tilt_fov()) * config.TRACK_TILT_SIGN - head[1]
        left, top = float(min(pans)), float(min(ups))
        return left, top, float(max(pans)) - left, float(max(ups)) - top

    def judge(self, img, boxes: list[Box], head: tuple[float, float], rested: bool, now: float) -> list[bool]:
        """Which of these faces in the picture (BGR) are on a screen. rested: his head is at rest, so its angles are true."""
        if not boxes:
            return []
        h, w = img.shape[:2]
        if self.find is not None and rested and now - self._looked >= LOOK_S:
            self._looked = now
            people, screens, *laptops = self.find(img)
            self._people = [self.place(p, (w, h), head) for p in people]
            self._here = [self.place(s, (w, h), head) for s in screens]
            self._remember(self._here, self.place((0, 0, w, h), (w, h), head), now)
            self._here += [self.place(s, (w, h), head) for found in laptops for s in found]
        fresh = self._here if rested and now - self._looked < 2 * LOOK_S else []
        people = self._people if now - self._looked < 2 * LOOK_S else []
        known = [s.at for s in self.known if s.sure]
        faces = [self.place(b, (w, h), head) for b in boxes]
        return [any(shows(s, f, people) for s in fresh) or (not self._seat(f, now) and any(shows(s, f, people) for s in known))
                for f in faces]

    def _seat(self, face: Box, now: float) -> bool:
        x, y = face[0] + face[2] / 2, face[1] + face[3] / 2
        return any(n >= SEAT_TIMES and now - t < SEAT_S and abs(x - p) < SEAT_DEG and abs(y - d) < SEAT_DEG
                   for p, d, t, n in self._seats)

    def someone(self, pan: float, tilt: float, now: float, sure: bool = False) -> None:
        """He recognized someone who was there, in the room. Now and then that's in front of the TV; often, they sit there.
        sure: it even looked like a screen, and they were there."""
        self._seats = [s for s in self._seats if now - s[2] < SEAT_S][-40:]
        for s in self._seats:
            if abs(s[0] - pan) < SEAT_DEG / 2 and abs(s[1] + tilt) < SEAT_DEG / 2:
                if sure or now - s[2] >= 60.0:
                    s[2], s[3] = now, SEAT_TIMES if sure else s[3] + 1
                return
        self._seats.append([pan, -tilt, now, SEAT_TIMES if sure else 1])

    def _remember(self, found: list[Box], view: Box, now: float) -> None:
        for at in found:
            old = next((s for s in self.known if min(inside(at, s.at), inside(s.at, at)) > 0.4
                        or (s.told and max(inside(at, s.at), inside(s.at, at)) > 0.5)), None)
            cut = min(at[0] - view[0], view[0] + view[2] - at[0] - at[2],
                      at[1] - view[1], view[1] + view[3] - at[1] - at[3]) < 1.0      # only part of it is in the picture
            if old is None:
                # (a known one of which this picture shows a part isn't a new one)
                if not any(inside(at, s.at) > 0.6 for s in self.known):
                    self.known.append(Screen(at, now, now))
                continue
            old.sure = old.sure or now - old.first >= TWICE_S
            old.seen, old.misses = now, 0
            if not cut or at[2] * at[3] > old.at[2] * old.at[3]:
                old.at = at
        for s in self.known:
            if s.seen != now and not s.told and inside(s.at, view) > 0.9:
                # Someone may be standing in front of it, or he missed it: only after a few times.
                s.misses += not any(inside(s.at, p) > 0.3 for p in self._people)
        self.known = [s for s in self.known if s.misses < (MISSES if s.sure else 2) and now - s.seen < WEEK_S][-6:]

    def told(self, pan: float, tilt: float, now: float) -> None:
        """"That's the TV": about there. If he sees one there later, its real edges count."""
        across, up = TOLD_DEG
        self._seats = [s for s in self._seats if abs(s[0] - pan) > across or abs(s[1] + tilt) > up]
        if any(s.at[0] <= pan <= s.at[0] + s.at[2] and s.at[1] <= -tilt <= s.at[1] + s.at[3] for s in self.known):
            for s in self.known:
                s.sure = True
            return
        self.known.append(Screen((pan - across, -tilt - up, 2 * across, 2 * up), now, now, True, True))

    def point(self, img, x: float, y: float, head: tuple[float, float]) -> bool:
        """Is that point of this picture on a screen, with nobody in front of it? (A wave on TV. From perception's thread,
        so it changes nothing here. One look at the whole picture: for rare things only.)"""
        h, w = img.shape[:2]
        people, *screens = self.find(img) if self.find is not None else ([],)
        screens = [s for found in screens for s in found]
        room = lambda b: self.place(b, (w, h), head)
        at = room((x - 1, y - 1, 2, 2))
        people = [p for p in map(room, people) if inside(at, p) > 0.5]
        return any(inside(at, s) > 0.5 and not any(1 - inside(p, s) > STICKS_OUT for p in people)
                   for s in [*map(room, screens), *(s.at for s in list(self.known) if s.sure)])

    def forget(self) -> None:
        """His base was turned: the angles are wrong now."""
        self.known, self._here, self._people, self._seats = [], [], [], []
        self._looked = -1e9
