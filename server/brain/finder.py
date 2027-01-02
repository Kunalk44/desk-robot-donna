"""Finder: someone talks to him, and he turns until he's facing them.

He has one microphone, so he can't hear which side a voice comes from. His camera has to find them. When he's spoken to
(main.py calls spoken_to()) and he isn't facing anyone, he looks where he last saw anyone, whether he knew them or
not, then on to the nearer end of his reach and from there across to the other: one sweep, not from side to side. He
stops briefly in each direction because a picture taken while the head turns is a blur. A body without a face (a waist,
an arm at the edge) is a clue: he turns and tilts to where its head should be (bodies.py) before looking elsewhere.

The first face ends it: he faces them, and the tracker keeps him on them. In dim light he often can't tell who a face is, so
one he can't place gets a moment to be recognized, and then he stays on it all the same: someone is talking to him, and
there they are. He doesn't leave a face for a look round unless it has been gone for GONE_S. When whoever he's facing
gets away, he looks nearby by himself (lost()).

If the voice says who it is (speaker(), optional), he looks for that person, and passes over anyone else he recognizes.
A face he can't place is then taken to be theirs (tracker.guess), but he never says or learns a name from that.

If all he found is a face he can't place, and someone he knows was last seen or usually is on another side (places.py),
he looks there as well before he settles for that face. "No, turn around" (`other`): whoever is where he's looking isn't
it, so he starts on the other side.

Asked to find someone ("find Sam"), he looks for that one person: only their recognized face ends it. A face he can't
place gets its moment and is passed over (`unsure` remembers there was one), and if they aren't found he goes back to
where he was.

It's kept short, since the camera's full rate heats him: FIND_MAX_S at most, not again for FIND_AGAIN_S unless he hears
his name, and when he's hot only the place he last saw someone. If the camera shows that the head didn't turn when told
to (tracker.stuck_until), he waits a moment and tries that turn again, twice at most, each time after a longer rest.
"""

from __future__ import annotations

import asyncio
import contextlib
import itertools
import math
import time
from collections.abc import Awaitable, Callable

import numpy as np

from . import bodies, config, neck
from .people import MIN_FACE_PX
from .places import REMEMBER_S, Places
from .tracker import Face, Tracker, View, say

FIRST_PICTURE_S = 3.0     # the camera is off while he sleeps: this long for its first picture
HOME_S = 1.5              # ... or only this long, to see whether his head is where he thinks
NEXT_PICTURE_S = 4.5      # (a picture that doesn't change after a turn is given up on after 4 s: tracker.LAG_MAX_S)
LISTEN_S = 4.0            # looking for them, he waits this long in all for people to finish what they're saying
NAME_S = 1.2              # a face in view gets this long to be recognized ...
SURE_S = 0.3              # ... or this long if the voice has said who's talking (one picture can be wrong)
BLINK_S = 1.5             # a face that was there a moment ago gets this long to be found again
EMPTY_LOOKS = 1           # pictures without a face before he looks elsewhere (2 the second time round) ...
AGAIN_LOOKS = 5           # ... and where someone was a moment ago: a small, distant face comes and goes
AGAIN_S = 60.0
GONE_S = 3.0              # facing someone whose face can't be seen for less than this: he's still facing them
LOST_AGAIN_S = 20.0       # looks nearby by himself for someone who got away, at most this often
SPOT_S = 600.0            # how long the place of a face he couldn't put a name to is worth a first look
BODY_TURNS = 3            # turns toward one body's head before he looks elsewhere
FRESH_S = 60.0            # seen this recently: he starts there, whatever the scores say
SCORE_STEP = 15.0         # directions to ask scores() about, this far apart
SCORE_LEAD = 0.2          # a direction has to score this much higher to change his order
OTHER_DEG = 50.0          # this far from where he is counts as another side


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
        self.scores: Callable[[list[float], str | None], list[float]] = lambda pans, who: []    # how likely someone
        # (who, or None: anyone) is in each of these directions, 0 to 1 (0.5: nothing known about that direction).
        # []: no idea at all, then his own order counts
        self.searched: Callable[[list[float], float | None, str | None, float], None] = lambda *_: None
        # a look round is over: the directions he saw, where the face was (None: nowhere), whose face it is (or whom
        # he looked for in vain), seconds. Only if the camera and his neck worked.
        self.clock, self.sleep = time.time, asyncio.sleep
        self.memory = Places()               # where he saw people (main.py gives it a file)
        self._noted = 0                      # the last picture it has had ...
        self._noted_still = 0.0              # ... and the last sharp still
        self.failed_at = 0.0
        self.neck_failed = False             # the last look round ended because his head didn't turn
        self.listening: Callable[[], bool] = lambda: False      # someone's speaking (main.py)
        self._waited = 0.0
        self._asked = False                  # they asked him to look for them: everywhere, even when he's hot
        self._near = False                   # they got away just now: only look nearby
        self._for: str | None = None         # the one person he was asked to find
        self._passed: list[tuple[float, float]] = []       # faces he couldn't place, looking for that person
        self._began = 0.0
        self._looks: list[dict] = []         # what this look round showed, direction by direction, for the log
        self._scored: list[tuple[float, float]] = []       # what scores() said, this look round: (direction, score)
        self._side = 0                       # "I'm on your left" (-1), right (1): there first
        self._other = False                  # "no, turn around": not where he's looking now ...
        self._avoid: float | None = None     # ... which was here
        self.ended_at = -1e9
        self.unsure = False                  # there was one of those
        self.far = False                     # the face he found, or passed over, was too small to tell: too far away
        self.blind = self.broke = False      # the last look round got no pictures, or an error ended it
        self._first_at = -1e9                # when he saw them in the place he remembers
        self._start = 0.0                    # the direction this look round began with
        self._empty_looks = EMPTY_LOOKS
        self._bodies: list[tuple[float, float]] = []       # someone's head should be there, but he saw no face
        self._lost_at = -1e9
        self.last = ""                       # how the last look round ended (the dashboard's /status)
        self._task: asyncio.Task | None = None

    @property
    def places(self) -> dict[str, tuple[float, float, float]]:
        return self.memory.last

    @property
    def active(self) -> bool:
        return self._task is not None and not self._task.done()

    def spoken_to(self, called: bool) -> None:
        """Someone said something to him. called: with his name in it."""
        now = self.clock()
        if self.active:
            self._near = False               # now he looks everywhere
            return
        if not self.allowed():
            return
        if self.tracker.walking and self.tracker.attending:
            return                           # he's on them, and they're walking: stopping to look would lose them
        may = called and self.tracker.called()
        if now < self.tracker.stuck_until and not may:
            say(f"(not looking for who's talking: his neck is resting for {self.tracker.stuck_until - now:.0f} s)")
            return
        if not called and now - self.failed_at < config.FIND_AGAIN_S:
            return
        self._asked, self._waited, self._near = False, 0.0, False
        self._task = asyncio.ensure_future(self._go())

    def facing(self) -> bool:
        """Is he facing whoever is talking already? Any face he's on counts, unless he knows it's someone else's."""
        t, who = self.tracker, self.speaker()
        if not (t.attending or t.enabled) or self.clock() - t.last_seen > GONE_S:
            return False
        if who is None or who == t.who:
            return True
        if t.who is None and t.guess in (None, who):
            t.guess = who
            return True
        return False

    def lost(self) -> None:
        """Whoever he was facing is gone: look for them nearby, once. (He's still talking with them, or just was.)"""
        t, now = self.tracker, self.clock()
        if self.active or not t.attending or t.enabled or t.last_spot is None or not self.allowed() or self.hot() \
                or now < t.stuck_until or now - self._lost_at < LOST_AGAIN_S \
                or now - self.failed_at < config.FIND_AGAIN_S:
            return
        self._lost_at = now
        self._asked, self._waited, self._near = False, 0.0, True
        self._task = asyncio.ensure_future(self._go())

    async def look_for_them(self, name: str | None = None, other: bool = False,
                            side: int = 0) -> tuple[str, str]:
        """"Look at me", "find me": look now, all round if need be, whatever FACE_TALKER says. How it ended: ("found",
        their name), ("someone", "") for a face he can't place, "far" if it's too far away to tell, "none", "neck" (it doesn't turn), "blind" (no pictures),
        "busy", or "stopped". It keeps still for a moment while someone speaks: the motor hums.
        other: "no, turn around": not whoever is where he's looking now, so on the other side first.
        side: "I'm on your left" (-1), right (1): there first.
        name: "find Sam": that person, whoever is talking. "unsure": not found, but there was a face he couldn't place."""
        t = self.tracker
        if (name or other or side) and self.active:             # (he was looking for whoever is talking)
            old, self._task = self._task, None
            old.cancel()
            await asyncio.wait({old})
        if not self.active:
            if not self.allowed():
                return "busy", ""
            if t.walking and t.attending and t.who and name in (None, t.who) and not other and not side:
                return "found", t.who                # he's on them, and they're walking
            if not t.called() and self.clock() < t.stuck_until:
                return "neck", ""
            self._asked, self._waited, self._near, self._for = True, 0.0, False, name
            self._other, self._side = other, side
            self._task = asyncio.ensure_future(self._go())
        task = self._task
        await asyncio.wait({task})
        if task.cancelled():
            return "stopped", ""
        found = task.result()
        if found is not None:
            return ("found", found) if found else ("far" if self.far else "someone", "")
        return ("busy" if self.broke else "neck" if self.neck_failed else "blind" if self.blind else
                ("far" if self.far else "unsure") if name and self.unsure else "none"), ""

    def stop(self) -> None:
        """Something else has the head now (a look, a dance, sleep): stop looking round, and stop staying on anyone."""
        if self._task is not None and not self._task.done():
            self._task.cancel()
        self._task = None
        self.tracker.attending = self.tracker.eager = False
        self.tracker.who = self.tracker.guess = None

    # ── looking round ───────────────────────────────────────────────────────

    async def _go(self) -> str | None:
        self.broke = False
        try:
            return await self.find()
        except Exception as e:    # never mind: he answers all the same
            say(f"finder: {e}")
            self.broke = True
            return None
        finally:
            self._asked, self._near, self._for, self._other = False, False, None, False
            self._side = 0
            self.ended_at = self.clock()

    def _who(self) -> str | None:
        """Whom he's looking for, if he knows."""
        return self._for or self.speaker()

    async def find(self) -> str | None:
        """Look for whoever is talking and face them. Returns their name ("" = someone he doesn't recognize), or None."""
        t = self.tracker
        began = self.clock()
        self.note_places()
        before, was_on = (t.who, t.guess), t.attending
        self._passed, self.unsure, self.far, self.blind = [], False, False, False
        self._someone: Face | None = None    # someone he recognized, but not the one he takes to be talking
        self._began, self._looks, self._scored = began, [], []
        self._avoid = t.motion["pan"].head if self._other else None
        if self._other:
            t.last_spot = None               # (that wasn't them)
        t.attending = False                  # the head is ours until we're done
        t.eager = True
        t.closer.again()
        moved = self.neck_failed = False
        try:
            if self.started is not None:
                await self.started()
            waited = 0.0                     # nobody saw his head come back before he slept: first look where it is
            while t.unsure is not None and t.home_from is not None and waited < HOME_S:
                await self.sleep(0.05)
                waited += 0.05
            async with self.hold():
                await self.sleep(max(0.0, t.stuck_until - self.clock()))      # (called right after a turn that failed)
                if t.unsure is not None:
                    # Still not known. Sent there he ends up there, whether he had come back or not: then it's known.
                    say(f"(no one knows whether his head came back from {t.unsure:.0f}: he begins there)")
                    there = abs(t.unsure) / 100 + 0.6        # (if he has to go there)
                    at = t.pan_in(t.unsure)
                    servo = config.pan_in(at + math.copysign(t.motion["pan"].play / 2, at))     # (the head stays behind)
                    t.put(at)
                    await self.send({"type": "pan", "deg": servo})
                    t.note_pose(pan=servo, judge=False)
                    await self.sleep(there)
                start = (t.pan, t.tilt)
                seen: list[float] = []       # directions looked in
                self._bodies, self._empty_looks = [], EMPTY_LOOKS
                goal, tries, pictures, first_seq = None, 1, t.view.seq, t.view.seq
                try:
                    first = self._remembered()
                    if self._avoid is not None:
                        first = self._opposite(self._avoid)
                        seen.append(self._avoid)
                    if self._side:
                        first = self.toward(self._side)
                    guess, guessed = None, False
                    if self._avoid is None and not self._side and not self._near:
                        guess = self._best_guess(first)
                        if first is None or self.hot() and not self._asked:       # (hot: one place only)
                            guessed = guess is not None
                            first, guess = guess or first, None
                    self._start = first[0] if first is not None else t.motion["pan"].head
                    if self._avoid is not None or self._side or not (t.view.faces and began - t.view.at < 1.0):   # no one in view (or no picture yet, just
                        here = (t.motion["pan"].head, config.FIND_TILT)      # woken): start turning straight away
                        goal = guess or first or here
                        began += await self._let_them_finish()
                        moved = await self._turn(*self._aimed(*goal))
                    if first is not None and t.last_spot is not None and began - t.last_spot[2] < AGAIN_S:
                        self._empty_looks = AGAIN_LOOKS
                    looked = False
                    while True:
                        seen.append(t.motion["pan"].target_head())
                        try:
                            found = await self._examine(NEXT_PICTURE_S if looked else FIRST_PICTURE_S)
                            looked = True
                            found = found or await self._from_still()
                        except Stuck:
                            self._looks[-1]["why"] += " (his head hadn't turned)"
                            if tries > 2 or goal is None or t.stuck_until - self.clock() > 10 or (
                                    self.clock() - began > config.FIND_MAX_S):
                                raise
                            tries += 1
                            seen.pop()
                            await self.sleep(t.stuck_until - self.clock() + 0.1)
                            await self._turn(*self._aimed(*goal))
                            continue
                        if found is not None:
                            likely = self._likelier(found, seen, began)
                            if likely is None:
                                self._report(found, began)
                                return self._stay(found, began)
                            begun = await self._let_them_finish()
                            better = await self._compare(found, likely)
                            self._report(better, began + begun)
                            self._stay(better, began + begun)
                            if better is found:
                                t._after = None          # (he came back to it: nothing to compare)
                            return better.name or ""
                        if self._empty_looks == AGAIN_LOOKS:
                            self._empty_looks = EMPTY_LOOKS
                        seen.append(t.motion["pan"].head)
                        if self.clock() - began > config.FIND_MAX_S or (t.view.seq == pictures and len(seen) > 2):
                            break            # (or the camera sends nothing)
                        there = self._next(seen, first)
                        if there is None and self._empty_looks == EMPTY_LOOKS and not self._near and len(seen) > 2 \
                                and self.clock() - began < 0.7 * config.FIND_MAX_S:
                            # Everywhere, and no one. One picture can miss a face: once more, two looks in each place.
                            self._empty_looks, seen, self._passed = EMPTY_LOOKS + 1, [], []
                            self._start = first[0] if first is not None else t.motion["pan"].head
                            there = self._next(seen, None)
                        if there is None:
                            break
                        began += await self._let_them_finish()
                        goal = there
                        moved = await self._turn(*self._aimed(*there)) or moved
                    found = await self._from_still() or (None if self._asked else self._someone)
                    if found is not None:    # ("look at me" in someone else's voice: he says he didn't find them)
                        # Not the one whose voice he thinks he heard, perhaps, but better than facing no one.
                        await self._face_them(found)
                        self._report(found, began)
                        return self._stay(found, began)
                    self.blind = t.view.seq == first_seq
                    why = ("where he began" if self._for or not (self._bodies or first) else
                           "where someone was" if self._bodies else
                           "the likeliest place" if guessed else "where he last saw someone")
                    back = start if self._for else self._bodies[0] if self._bodies else first or start
                    if back is first and first is not None:
                        back = first[0], max(first[1], config.FIND_TILT)     # (he has looked lower down)
                    if moved:                # someone's there who didn't show their face, or was; or where he began
                        await self._turn(*(self._aimed(*back) if back is not start else start))
                    if self._for:            # back with whoever asked, then
                        t.attending = was_on
                        t.who, t.guess = before
                    elif self._bodies or self._near:
                        t.attending = True   # (when their face turns up, he's on it)
                        t.who, t.guess = before if self._near else (None, self.speaker())
                except Stuck:
                    face = max((f for f in t.real_faces(t.view.faces, self.clock()) if self._for in (None, f.name)
                                and not self._not_there(f)),
                               key=_size, default=None)
                    if face is not None and self.clock() - t.view.at < 2.0:
                        return self._stay(face, began)       # he can't turn, but there's someone in front of him
                    self.neck_failed = True
                    self._ended("the head didn't turn, so he stopped looking", began)
                    return None
            if not self._for:
                self.failed_at = self.clock()
            self._ended(f"did not find {self._for or 'anyone'}{', but a face he could not place' if self.unsure else ''}",
                        began)
            self._report(None, began)
            say(f"(he looked {self._saw()}; then back to {why})")
            return None
        finally:
            t.eager = False

    def _report(self, face: Face | None, began: float) -> None:
        """Tell whoever learns from it (searched()) how this look round went."""
        t = self.tracker
        saw = [n["pan"] for n in self._looks if n["pictures"]]
        if self._near or t.unsure is not None or not saw:
            return          # one step after someone he was facing; or nobody knows where his head was; or no pictures
        try:
            self.searched(saw, None if face is None else face.pan, self._who() if face is None else face.name,
                          self.clock() - began)
        except Exception as e:
            say(f"finder: searched: {e}")

    def _ask_scores(self) -> None:
        lo, hi = self.tracker.reach()
        pans = [float(p) for p in np.linspace(lo, hi, max(2, round((hi - lo) / SCORE_STEP) + 1))]
        try:
            scores = [float(s) for s in self.scores(pans, self._who())]
        except Exception as e:
            say(f"finder: scores: {e}")
            return
        if len(scores) == len(pans) and all(map(math.isfinite, scores)):
            self._scored = list(zip(pans, scores))

    def _score(self, pan: float) -> float:
        return min(self._scored, key=lambda s: abs(s[0] - pan))[1] if self._scored else 0.0

    def _best_guess(self, first: tuple[float, float] | None) -> tuple[float, float] | None:
        """Where scores() puts them, if that's clearly better than `first`, where he'd look by himself."""
        self._ask_scores()
        if not self._scored or first is not None and self.clock() - self._first_at < FRESH_S:
            return None
        best = max(s for _, s in self._scored)
        if best <= 0.5 or best - (self._score(first[0]) if first is not None else min(s for _, s in self._scored)) < SCORE_LEAD:
            return None
        at = next(i for i, (_, s) in enumerate(self._scored) if s == best)
        same = [p for p, _ in itertools.takewhile(lambda s: best - s[1] < 0.01, self._scored[at:])]
        pan = same[len(same) // 2]           # (the middle of several that score the same)
        if first is not None and abs(pan - first[0]) < 0.4 * neck.pan_fov():
            return None                      # he sees that from there as well
        return pan, config.FIND_TILT

    def _saw(self) -> str:
        """What a look round in vain showed, for the log: where were they?"""
        return "; ".join(
            f"at {n['pan']:.0f}: " + ("no picture" if not n["pictures"] else
                                      f"{n['pictures']} pictures, light {'?' if n['light'] is None else round(n['light'])}, "
                                      + (f"{n['faces']} faces" if n["faces"] else "no face")
                                      + ("" if n["body"] is None else f", a body at {n['body']:.0f}")) + n["why"]
            for n in self._looks)

    async def _let_them_finish(self) -> float:
        """The servos hum at his microphone: no turn while someone speaks, for LISTEN_S in all. How long that took."""
        waited = 0.0
        while self.listening() and self._waited < LISTEN_S:
            self._waited += 0.1
            waited += 0.1
            await self.sleep(0.1)
        return waited

    async def _examine(self, wait: float) -> Face | None:
        """Who's in this direction? The person to stay on, or None."""
        t = self.tracker
        empty, turned_to, until, clues, seen_at = 0, False, None, 0, 0.0
        look = {"pan": t.motion["pan"].target_head(), "pictures": 0, "faces": 0, "light": None, "body": None, "why": ""}
        last_face = None
        self._looks.append(look)
        while True:
            view = await self._picture(wait)
            if view is None:
                return None
            look["pictures"] += 1
            look["faces"] = max(look["faces"], len(view.faces))
            if view.gray is not None and np.ndim(view.gray) == 2:
                look["light"] = float(np.mean(view.gray[::8, ::8]))
            wait = NEXT_PICTURE_S
            self.note_places(view)
            faces = t.real_faces(view.faces, self.clock())
            who = self._who()
            if self._for or self._avoid is not None:         # (those he has looked at already, he passes over)
                faces = [f for f in faces if not self._not_there(f) and (f.name or all(
                    math.hypot(f.pan - p, f.tilt - q) > 12.0 for p, q in self._passed))]
                if not faces and view.faces:
                    return None
            if not faces:
                if view.faces:
                    look["why"] = ", but one that turns along with his head: a reflection, say"
                if self._still_told():
                    return None                    # _from_still() has the rest
                empty += 1
                late = max(t._lags) > 0.15         # (late pictures: this one may be from before he got here)
                if empty < self._empty_looks + late or (until is not None and self.clock() - seen_at < BLINK_S):
                    continue
                if self._still_coming():
                    continue                       # a small face comes and goes, but a sharp still of it is on its way
                if last_face is not None and not self._for:
                    # Someone was there, gone before he could tell who: if he finds no one else, he goes back to them.
                    look["why"] = f", at {last_face.pan:.0f}, gone again before he could tell who it was"
                    self._bodies.insert(0, (last_face.pan, last_face.tilt))
                    last_face = None
                head = await self._head_nearby(view) if clues < BODY_TURNS else None
                if head is None:
                    return None                    # no one
                look["body"] = head.pan
                if max(abs(head.off_pan), abs(head.off_tilt)) < config.TRACK_START:
                    self._bodies.append((head.pan, head.tilt))
                    if clues or self._empty_looks > EMPTY_LOOKS or empty > EMPTY_LOOKS:
                        return None                # someone facing away
                    continue                       # (or the camera missed their face: one more look)
                clues, empty = clues + 1, 0
                await self._let_them_finish()
                if not await self._turn(*t.aim_at(head)):
                    self._bodies.append((head.pan, head.tilt))
                    return None                    # it's as far as the neck goes
                continue
            seen_at, last_face = self.clock(), max(faces, key=_size)
            named = [f for f in faces if f.name]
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
                return face
            face = max((f for f in faces if not f.name), key=_size, default=None)
            if face is None:                       # only people it isn't
                self._someone = max(named, key=_size, default=self._someone)
                return None
            if until is None:
                until = self.clock() + (SURE_S if not self._for and (who or not self.knows()) else NAME_S)
            elif self.clock() > until and t.closer.busy(self.clock()):
                pass                               # a sharp still of them is on its way: that may tell
            elif self.clock() > until and self._for:       # someone, but he can't say it's them: on to the next
                self._passed.append((face.pan, face.tilt))
                self.far = _far(face) and (self.far or not self.unsure)      # (all of them)
                self.unsure, until, turned_to = True, None, False
            elif self.clock() > until:             # he can't place them, but there they are
                if not turned_to and max(abs(face.off_pan), abs(face.off_tilt)) > config.TRACK_START:
                    await self._turn(*t.aim_at(face))
                return face
            if not turned_to and until is not None and (self._for or not who) \
                    and max(abs(face.off_pan), abs(face.off_tilt)) > config.TRACK_START:
                turned_to = True                   # square on, a face is easier to recognize
                await self._turn(*t.aim_at(face))
                until = self.clock() + t.arrival_in(self.clock()) + config.TRACK_LATENCY_S + NAME_S

    async def _from_still(self) -> Face | None:
        """A sharp still taken in this look round showed someone he knows, too small or dim for the ordinary pictures
        (closer.py): turn to them."""
        t, who = self.tracker, self._who()
        while self._still_coming() and not self._still_told():
            # (if he turned away now, it would be blurred, or show somewhere else)
            await self.sleep(0.05)
        self._note_still()
        got, t.recognized = t.recognized, None
        if got is None or got[0] < self._began:
            return None
        faces = [f for f in (t.in_still[1] if t.in_still[0] == got[0] else [got[1]]) if not self._not_there(f)]
        face = next((f for f in faces if who in (None, f.name)), None)
        if face is None:
            if faces:
                say(f"(a sharp still showed {faces[0].name}, but he's looking for {who})")
                self._someone = faces[0]
            return None
        await self._face_them(face)
        return face

    def _still_told(self) -> bool:
        """A sharp still showed someone he knows in this look round."""
        got = self.tracker.recognized
        return got is not None and got[0] >= self._began

    def _still_coming(self) -> bool:
        """A sharp still that he asked for in this look round is on its way."""
        c = self.tracker.closer
        return c.busy(self.clock()) and not 0 < c._asked < self._began

    async def _face_them(self, face: Face) -> None:
        t = self.tracker
        face.off_pan, face.off_tilt = face.pan - t.motion["pan"].head, face.tilt - t.motion["tilt"].head
        await self._turn(*t.aim_at(face))

    def _not_there(self, face: Face) -> bool:
        """They told him that whoever he was looking at isn't the one."""
        return self._avoid is not None and abs(face.pan - self._avoid) < 25 and (not self._for or face.name != self._for)

    def _likelier(self, face: Face, seen: list[float], began: float) -> tuple[float, float] | None:
        """He can't place this face: where someone he knows was last seen, or usually is, if that's on another side."""
        t, now = self.tracker, self.clock()
        if face.name or self._for or self._near or self._avoid is not None or (self.hot() and not self._asked) \
                or now - began > config.FIND_MAX_S - 4.0:
            return None
        if t.last_spot is not None and now - t.last_spot[2] < AGAIN_S and abs(t.last_spot[0] - face.pan) < 25:
            return None                            # he was with them a moment ago
        likely = self.memory.likely(self.speaker(), now)
        if not likely:
            return None
        pan, tilt = t.pan_in(likely[0][0]), likely[0][1]
        if abs(pan - face.pan) < OTHER_DEG or any(abs(pan - s) < 0.2 * neck.pan_fov() for s in seen):
            return None                            # that's them, probably, or he has looked there
        return pan, tilt

    async def _compare(self, face: Face, there: tuple[float, float]) -> Face:
        """Look there too. The one to stay on: whoever is there, or else this one."""
        say(f"(a face he can't place at pan {face.pan:.0f}: looking where someone he knows usually is, at {there[0]:.0f})")
        try:
            await self._turn(*self._aimed(*there))
            found = await self._examine(NEXT_PICTURE_S)
            if found is None:
                await self._let_them_finish()
                await self._turn(*self._aimed(face.pan, face.tilt))
        except Stuck:
            found = None
        return found or face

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
        pan = round(t.pan_in(pan), 1)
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
        if view.still and self.tracker.unsure is None:       # (else he may not be looking where he thinks)
            for f in view.faces:
                if f.name:
                    self.memory.saw(f.name, f.pan, f.tilt, view.at)

    def _note_still(self) -> None:
        """The same for a sharp still: often the only picture a distant face is recognized in."""
        got = self.tracker.recognized
        if got is not None and got[0] != self._noted_still:
            self._noted_still = got[0]
            if self.tracker.unsure is not None:
                return
            self.memory.saw(got[1].name, got[1].pan, got[1].tilt, got[0])

    async def notice(self) -> None:
        """Every second or so while he's awake (main.py): who is where, and whether his base still stands as it did."""
        t, now, m = self.tracker, self.clock(), self.memory
        self._note_still()
        view, pan = t.view, t.motion["pan"].head
        if view.seq == self._noted or not view.still or t.asleep or view.gray is None \
                or not all(x.rested(view.at - 0.4) for x in t.motion.values()):
            return
        if t.turn_failed() is not False or t._check is not None or t.fails and now - t.fails[-1] < 60:
            return                           # (a head that didn't turn looks just like a base that did)
        self._noted = view.seq
        run = asyncio.get_running_loop().run_in_executor
        if m.checks == 0:
            self.note_places(view)
        unsure = t.unsure is not None
        if m.wants(pan, now) and not (unsure and not m.checks):
            people = [(x - w, y - h // 2, 3 * w, len(view.gray)) for x, y, w, h in (f.box for f in view.faces)]
            marks = await run(None, neck.landmarks, view.gray, people)
            if m.look(pan, marks, now, unsure):
                t.last_spot = None
                say("(his base was turned: he forgets where he saw people)")
            elif unsure and m.off is not None and abs(t.motion["pan"].head - pan) < 1:
                if not m.off:
                    t.unsure = None          # he's where he thinks
                elif t.unsure is not None and abs(pan + m.off - t.unsure) < 30:
                    say(f"neck: by the room he's at about {pan + m.off:.0f}, not at {pan:.0f}: he never came back")
                    t.put(t.pan_in(pan + m.off))
        await run(None, m.save, now)

    def _remembered(self) -> tuple[float, float] | None:
        """Where he last saw whoever is talking: the place where he recognized them, or a newer one of someone he
        couldn't place. If he can't tell who's talking, where he last saw anyone."""
        t, who, now = self.tracker, self._who(), self.clock()
        self._first_at = -1e9                # when that was
        places = [(when, pan, tilt) for name, (pan, tilt, when) in self.places.items()
                  if now - when < (REMEMBER_S if name else SPOT_S) and (
                      name == who if self._for else not name or who in (None, name))]
        if t.last_spot is not None and now - t.last_spot[2] < SPOT_S and (
                t.who == who if self._for else who is None or t.who in (None, who)):
            places.append((t.last_spot[2], *t.last_spot[:2]))
        if not places:
            usual = self.memory.usual(who, now)
            return None if usual is None else (t.pan_in(usual[0]), usual[1])
        self._first_at, pan, tilt = max(places)
        return t.pan_in(pan), tilt

    def _opposite(self, pan: float) -> tuple[float, float]:
        """The other side, seen from there: where he knows someone to be, if that's there."""
        t = self.tracker
        known = [p for p in self.memory.likely(self._who(), self.clock()) if abs(p[0] - pan) >= OTHER_DEG]
        side = -1 if pan > 0 else 1
        if abs(pan) >= 15:
            known = [p for p in known if (p[0] - pan) * side > 0]
        if known:
            return t.pan_in(known[0][0]), known[0][1]
        return t.pan_in(side * 60.0), config.FIND_TILT

    def toward(self, side: int) -> tuple[float, float]:
        """That side: where he knows someone to be there, if he does."""
        for pan, tilt in self.memory.likely(None, self.clock()):
            if pan * side >= 30.0:
                return self.tracker.pan_in(pan), max(tilt, config.FIND_TILT)
        return self.tracker.pan_in(side * 75.0), config.FIND_TILT

    def _next(self, seen: list[float], first: tuple[float, float] | None) -> tuple[float, float] | None:
        """The next direction: the remembered one, then on to the nearer end of his reach, then across to the other."""
        sees = 0.4 * neck.pan_fov()           # a face nearer the edge than this is hard to make out
        if first is not None and all(abs(first[0] - s) > sees / 2 for s in seen):
            return first
        if self.hot() and not self._asked:
            return None                       # that one place only
        known = self._seen_lately(seen)
        if known is not None:
            self._start = known[0]            # and on from there
            return known
        lo, hi = self.tracker.reach()
        step, start = 1.9 * sees, max(lo, min(hi, self._start))         # each just overlapping the last
        # The height he saw them at counts in that place, and nearby if they got away just now. Else: where people are.
        tilt = first[1] if first is not None and self._near else config.FIND_TILT
        sides = sorted((1, -1), key=lambda side: (hi - start) if side > 0 else (start - lo))
        if self._scored and not self._near:
            best = {side: max((s for p, s in self._scored if (p - start) * side > 0
                               and all(abs(p - at) > 0.6 * sees for at in seen)), default=0.0) for side in sides}
            if best[sides[1]] - best[sides[0]] >= SCORE_LEAD:
                sides.reverse()              # the far end is the likelier one
        for side in sides:
            spots, end = [start], hi if side > 0 else lo
            while (end - spots[-1]) * side > 0:
                spots.append(spots[-1] + side * min(step, abs(end - spots[-1])))
                if self._near:
                    break
            left = [p for p in spots if all(abs(p - s) > 0.6 * sees for s in seen)]
            if left:
                return left[0], tilt
        return None

    def _seen_lately(self, seen: list[float]) -> tuple[float, float] | None:
        """Nobody at the newest place (someone he couldn't name went that way, say): where he recognized someone in the
        last minutes, if he hasn't looked there."""
        t, who, now = self.tracker, self._who(), self.clock()
        if self._near or self._avoid is not None:
            return None
        for when, pan, tilt in sorted(((w, p, q) for name, (p, q, w) in self.places.items()
                                       if name and who in (None, name)), reverse=True):
            pan = t.pan_in(pan)
            if now - when < SPOT_S and all(abs(pan - s) > 0.24 * neck.pan_fov() for s in seen):
                return pan, tilt
        return None

    def _aimed(self, pan: float, tilt: float) -> tuple[float, float]:
        """What to send for the head to point there."""
        lo, hi = config.TRACK_TILT_MIN, config.TRACK_TILT_MAX
        return self.tracker.motion["pan"].aim(pan), max(lo, min(hi, tilt))

    def _stay(self, face: Face, began: float) -> str:
        t = self.tracker
        t.who, t.guess = face.name, None if face.name else self.speaker()
        t.last_spot = (face.pan, face.tilt, self.clock())
        t._where, t._where_at = (face.pan, face.tilt), self.clock()
        t.last_seen = self.clock()
        t._after = (face.off_pan, face.off_tilt, 0.0)
        t.attending = True
        self.failed_at = 0.0
        self.far = not face.name and _far(face)
        self._ended(f"found {face.name or ('someone too far away to tell who' if self.far else 'someone he does not recognize')}",
                    began)
        return face.name or ""

    def _ended(self, how: str, began: float) -> None:
        t = self.tracker
        self.last = f"{how} ({self.clock() - began:.1f} s, now at pan {t.pan:.0f}, tilt {t.tilt:.0f})"
        say(f"(looking for who's talking: {self.last})")


def _size(face: Face) -> int:
    return face.box[2] * face.box[3]


def _far(face: Face) -> bool:
    """Too small for people.py to say anything about: not someone he doesn't know, but someone too far away."""
    return min(face.box[2:4]) < MIN_FACE_PX


def _near(a: Face, b: Face) -> bool:
    return math.hypot(a.pan - b.pan, a.tilt - b.tilt) <= 12.0
