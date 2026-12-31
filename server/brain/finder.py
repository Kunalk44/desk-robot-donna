"""Finder: someone talks to him, and he turns until he's facing them.

He has one microphone, so he can't hear which side a voice comes from. His camera has to find them. When he's spoken to
(main.py calls spoken_to()) and nobody he knows is in view, he looks where he last saw someone, then round the rest of
his reach (the full +-95 degrees, from the middle outward), stopping briefly in each direction because a picture taken while the
head turns is a blur. A body without a face (a waist, an arm at the edge) is a clue: he turns and tilts to where its head should be
(bodies.py) before looking elsewhere. The first face he recognizes ends it: he faces them and the tracker keeps him on them, with an
occasional smooth turn when they move. A face he can't place gets a moment to be recognized; if no one he knows turns
up anywhere, he comes back to it. No one at all: back to where he was.

If the voice says who it is (speaker(), optional), he looks for that person, and passes over anyone else he knows.

It's kept short, since the camera's full rate heats him: FIND_MAX_S at most, not again for FIND_AGAIN_S unless he hears
his name, and when he's hot only the place he last saw someone. If the camera shows that the head didn't turn when told
to (tracker.stuck_until), he waits a moment and tries that turn once more, and stops if it fails again.
"""

from __future__ import annotations

import asyncio
import contextlib
import math
import time
from collections.abc import Awaitable, Callable

from . import bodies, config, neck
from .tracker import Face, Tracker, View, say

FIRST_PICTURE_S = 3.0     # the camera is off while he sleeps: this long for its first picture
NEXT_PICTURE_S = 4.5      # (a picture that doesn't change after a turn is given up on after 4 s: tracker.LAG_MAX_S)
LISTEN_S = 4.0            # looking for them, he waits this long in all for people to finish what they're saying
NAME_S = 1.2              # a face in view gets this long to be recognized
EMPTY_LOOKS = 2           # pictures without a face before he looks elsewhere
BODY_TURNS = 3            # turns toward one body's head before he looks elsewhere
REMEMBER_S = 12 * 3600.0  # how long the last place he saw someone is worth a first look


class Stuck(Exception):
    pass


class Finder:
    def __init__(self, tracker: Tracker, send: Callable[[dict], Awaitable[object]]) -> None:
        self.tracker = tracker
        self.send = send                     # main.send_to_robot
        # main.py plugs in:
        self.hold = contextlib.nullcontext   # body language keeps still meanwhile (body.hold)
        self.allowed: Callable[[], bool] = lambda: True       # awake, and nothing else needs the head
        self.knows: Callable[[], bool] = lambda: True         # there are faces he could recognize
        self.hot: Callable[[], bool] = lambda: False
        self.speaker: Callable[[], str | None] = lambda: None   # whose voice it is, if something can tell
        self.started: Callable[[], Awaitable[object]] | None = None   # ask for the full camera rate now
        self.clock, self.sleep = time.time, asyncio.sleep
        self.places: dict[str, tuple[float, float, float]] = {}   # name -> pan, tilt, when he last saw them there
        self.failed_at = 0.0
        self.neck_failed = False             # the last look round ended because his head didn't turn
        self.listening: Callable[[], bool] = lambda: False      # someone's speaking (main.py)
        self._waited = 0.0
        self._asked = False                  # they asked him to look for them: everywhere, even when he's hot
        self._tried: list[Face] = []         # people he already looked at closely and couldn't place
        self.last = ""                       # how the last look round ended (the dashboard's /status)
        self._task: asyncio.Task | None = None

    @property
    def active(self) -> bool:
        return self._task is not None and not self._task.done()

    def spoken_to(self, called: bool) -> None:
        """Someone said something to him. called: with his name in it."""
        now = self.clock()
        if self.active or not self.allowed():
            return
        if self.tracker.walking and self.tracker.attending:
            return                           # he's on them, and they're walking: stopping to look would lose them
        if now < self.tracker.stuck_until and not (called and self.tracker.called()):
            say(f"(not looking for who's talking: his neck is resting for {self.tracker.stuck_until - now:.0f} s)")
            return
        if not called and now - self.failed_at < config.FIND_AGAIN_S:
            return
        self._asked, self._waited = False, 0.0
        self._task = asyncio.ensure_future(self._go())

    async def look_for_them(self) -> tuple[str, str]:
        """"Look at me", "find me": look now, all round if need be, whatever FACE_TALKER says. How it ended: ("found",
        their name), ("someone", "") for a face he can't place, "none", "neck" (it doesn't turn), "busy", or "stopped". It
        keeps still for a moment while someone speaks: the motor hums."""
        t = self.tracker
        if not self.active:
            if not self.allowed():
                return "busy", ""
            if t.walking and t.attending and t.who:
                return "found", t.who                # he's on them, and they're walking
            if self.clock() < t.stuck_until and not t.called():
                return "neck", ""
            self._asked, self._waited = True, 0.0
            self._task = asyncio.ensure_future(self._go())
        task = self._task
        await asyncio.wait({task})
        if task.cancelled():
            return "stopped", ""
        name = task.result()
        return ("found", name) if name else ("someone", "") if name == "" else ("neck" if self.neck_failed else "none", "")

    def stop(self) -> None:
        """Something else has the head now (a look, a dance, sleep): stop looking round, and stop staying on anyone."""
        if self._task is not None and not self._task.done():
            self._task.cancel()
        self._task = None
        self.tracker.attending = self.tracker.eager = False
        self.tracker.who = None

    # ── looking round ───────────────────────────────────────────────────────

    async def _go(self) -> str | None:
        try:
            return await self.find()
        except Exception as e:    # never mind: he answers all the same
            say(f"finder: {e}")
            return None
        finally:
            self._asked = False

    async def find(self) -> str | None:
        """Look for whoever is talking and face them. Returns their name ("" = someone he doesn't recognize), or None."""
        t = self.tracker
        began = self.clock()
        self.note_places()
        t.attending = False                  # the head is ours until we're done
        t.eager = True
        moved = self.neck_failed = False
        try:
            if self.started is not None:
                await self.started()
            async with self.hold():
                start, best = (t.pan, t.tilt), None
                seen: list[float] = []       # directions looked in
                self._tried = []
                goal, tried_twice = None, False
                try:
                    first = self._remembered()
                    if not (t.view.faces and began - t.view.at < 1.0):   # no one in view (or no picture yet, just
                        here = (t.motion["pan"].head, config.FIND_TILT)      # woken): start turning straight away
                        goal = first or here
                        began += await self._let_them_finish()
                        moved = await self._turn(*self._aimed(*goal))
                    while True:
                        seen.append(t.motion["pan"].target_head())
                        try:
                            found, best = await self._examine(
                                best, FIRST_PICTURE_S if len(seen) == 1 else NEXT_PICTURE_S)
                        except Stuck:
                            if tried_twice or goal is None or t.stuck_until - self.clock() > 5:
                                raise
                            tried_twice = True
                            seen.pop()
                            await self.sleep(t.stuck_until - self.clock() + 0.1)
                            await self._turn(*self._aimed(*goal))
                            continue
                        if found is not None:
                            return self._stay(found, began)
                        seen.append(t.motion["pan"].head)
                        if self.clock() - began > config.FIND_MAX_S:
                            break
                        there = self._next(seen, first)
                        if there is None:
                            break
                        began += await self._let_them_finish()
                        goal = there
                        moved = await self._turn(*self._aimed(*there)) or moved
                    if best is not None:
                        await self._turn(*self._aimed(best.pan, best.tilt))
                        return self._stay(best, began)
                    if moved:
                        await self._turn(*start)
                except Stuck:
                    self.neck_failed = True
                    self._ended("the head didn't turn, so he stopped looking", began)
                    return None
            self.failed_at = self.clock()
            self._ended("found no one", began)
            return None
        finally:
            t.eager = False

    async def _let_them_finish(self) -> float:
        """The servos hum at his microphone: no turn while someone speaks, for LISTEN_S in all. How long that took."""
        waited = 0.0
        while self.listening() and self._waited < LISTEN_S:
            self._waited += 0.1
            waited += 0.1
            await self.sleep(0.1)
        return waited

    async def _examine(self, best: Face | None, wait: float) -> tuple[Face | None, Face | None]:
        """Who's in this direction? (the person to stay on or None, the best face so far that he couldn't place)"""
        t = self.tracker
        empty, turned_to, until, clues = 0, False, None, 0
        while True:
            view = await self._picture(wait)
            if view is None:
                return None, best
            wait = NEXT_PICTURE_S
            self.note_places(view)
            if not view.faces:
                empty += 1
                if empty < EMPTY_LOOKS or (until is not None and self.clock() <= until):
                    continue
                head = await self._head_nearby(view) if clues < BODY_TURNS else None
                if head is None or max(abs(head.off_pan), abs(head.off_tilt)) < config.TRACK_START:
                    return None, best              # no one, or someone facing away
                clues, empty = clues + 1, 0
                await self._let_them_finish()
                if not await self._turn(*t.aim_at(head)):
                    return None, best              # it's as far as the neck goes
                continue
            who = self.speaker()
            named = [f for f in view.faces if f.name]
            face = next((f for f in named if f.name == who), None)
            if face is None and named and not who:
                face = max(named, key=_size)
            if face is not None:
                if not turned_to and max(abs(face.off_pan), abs(face.off_tilt)) > config.TRACK_START:
                    name, again = face.name, await self._picture(wait)     # a second picture, before turning
                    near = [f for f in again.faces if _near(f, face)] if again is not None else []
                    face = min(near, key=lambda f: math.hypot(f.pan - face.pan, f.tilt - face.tilt), default=face)
                    face.name = name
                    await self._turn(*t.aim_at(face))
                return face, best
            new = [f for f in view.faces if not f.name and (until is not None or not any(
                _near(f, g) for g in self._tried))]
            face = max(new, key=_size, default=None)
            if not self.knows() and face is not None:
                await self._turn(*t.aim_at(face))
                return face, best
            if face is None:                       # only people it isn't, or he has tried already
                return None, best
            if best is None or _size(face) > _size(best) or _near(face, best):
                best = face
            if until is None:
                until = self.clock() + NAME_S
                self._tried.append(face)
            if self.clock() > until:
                return None, best
            if not turned_to and max(abs(face.off_pan), abs(face.off_tilt)) > config.TRACK_START:
                turned_to = True                   # square on, a face is easier to recognize
                await self._turn(*t.aim_at(face))
                until = self.clock() + t.arrival_in(self.clock()) + config.TRACK_LATENCY_S + NAME_S

    async def _head_nearby(self, view: View) -> Face | None:
        """No face in this picture: where the head of the biggest body in it should be, if there's a body."""
        t = self.tracker
        if t.bodies is None or view.img is None:
            return None
        found = await asyncio.get_running_loop().run_in_executor(None, t.bodies, view.img)
        if not found:
            return None
        h, w = view.img.shape[:2]
        return t.face_at(found[0], *bodies.head_from(found[0], w, h))

    async def _picture(self, wait: float) -> View | None:
        """The next picture taken with the head at rest."""
        t = self.tracker
        seq = t.view.seq
        until = self.clock() + t.arrival_in(self.clock()) + config.TRACK_LATENCY_S + wait
        while self.clock() < until:
            await self.sleep(0.03)
            view = t.view
            if self.clock() < t.stuck_until or t.tilt_locked:
                raise Stuck
            if view.seq != seq and view.still:
                return view
        return None

    async def _turn(self, pan: float, tilt: float) -> bool:
        """Send the head there (it's on its way when this returns). False if it's there already."""
        t = self.tracker
        if self.clock() < t.stuck_until or t.tilt_locked:
            raise Stuck
        pan = round(max(-config.TRACK_PAN_LIMIT, min(config.TRACK_PAN_LIMIT, pan)), 1)
        tilt = round(max(config.TRACK_TILT_MIN, min(config.TRACK_TILT_MAX, tilt)), 1)
        move_pan, move_tilt = abs(pan - t.pan) >= 1, abs(tilt - t.tilt) >= 1
        if move_pan:
            await self.send({"type": "pan", "deg": pan})
        move_tilt = move_tilt and t.may_tilt()
        if move_tilt:
            await self.send({"type": "tilt", "deg": tilt})
        t.note_pose(pan if move_pan else None, tilt if move_tilt else None)
        return move_pan or move_tilt

    # ── where to look ───────────────────────────────────────────────────────

    def note_places(self, view: View | None = None) -> None:
        view = view or self.tracker.view
        if view.still:
            for f in view.faces:
                if f.name:
                    self.places[f.name] = (f.pan, f.tilt, view.at)

    def _remembered(self) -> tuple[float, float] | None:
        """Where he last saw whoever is talking, or if he can't tell who that is, anyone he knows."""
        who, now = self.speaker(), self.clock()
        places = [(when, pan, tilt) for name, (pan, tilt, when) in self.places.items()
                  if now - when < REMEMBER_S and who in (None, name)]
        if not places:
            return None
        _, pan, tilt = max(places)
        return pan, tilt

    def _next(self, seen: list[float], first: tuple[float, float] | None) -> tuple[float, float] | None:
        """The next direction: the remembered one, then ahead, then outward to the ends of his reach."""
        sees = 0.4 * neck.pan_fov()           # a face nearer the edge than this is hard to make out
        if first is not None and all(abs(first[0] - s) > sees / 2 for s in seen):
            return first
        if self.hot() and not self._asked:
            return None                       # that one place only
        limit, spots = config.TRACK_PAN_LIMIT, [0.0]
        while spots[-1] < limit:              # straight ahead, then outward, each just overlapping the last
            spots.append(min(limit, spots[-1] + 1.9 * sees))
        for spot in spots:                    # both sides before the far ends: few people talk to him from behind
            left = [p for p in (spot, -spot) if all(abs(p - s) > 0.6 * sees for s in seen)]
            if left:
                tilt = first[1] if first is not None else config.FIND_TILT
                return min(left, key=lambda p: abs(p - seen[-1])), tilt
        return None

    def _aimed(self, pan: float, tilt: float) -> tuple[float, float]:
        """What to send for the head to point there."""
        lo, hi = config.TRACK_TILT_MIN, config.TRACK_TILT_MAX
        return self.tracker.motion["pan"].aim(pan), max(lo, min(hi, tilt))

    def _stay(self, face: Face, began: float) -> str:
        t = self.tracker
        t.who = face.name
        t._where, t._where_at = (face.pan, face.tilt), self.clock()
        t.last_seen = self.clock()
        t._after = (face.off_pan, face.off_tilt, 0.0)
        t.attending = True
        self.failed_at = 0.0
        self._ended(f"found {face.name or 'someone he does not recognize'}", began)
        return face.name or ""

    def _ended(self, how: str, began: float) -> None:
        t = self.tracker
        self.last = f"{how} ({self.clock() - began:.1f} s, now at pan {t.pan:.0f}, tilt {t.tilt:.0f})"
        say(f"(looking for who's talking: {self.last})")


def _size(face: Face) -> int:
    return face.box[2] * face.box[3]


def _near(a: Face, b: Face) -> bool:
    return math.hypot(a.pan - b.pan, a.tilt - b.tilt) <= 12.0
