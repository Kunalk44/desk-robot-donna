"""Closer looks: a sharp still for a face he can see but can't place.

The stream is small (640x480) so the robot stays cool. A person on the sofa is then about 30 to 40 pixels of face, too
few to tell anyone by. The same camera takes stills of 1600x1200: 2.5 times as many pixels across the same face. So when
a face has no name, the head is at rest and nobody is speaking, he asks for one (tracker.py runs all this, in its own
thread), looks who's in it (people.py, sharp() and whose()) and remembers who sits where. The faces in the small pictures that
follow get their name from that place, for as long as they stay there and he sees them (CARRY_S at most).

A still pauses the stream for about a second and costs as much WiFi as ten small pictures, and it warms him, so there are
only a few: two soon, then ever fewer while the answer stays "can't tell" (GAPS), also if the face is gone for a moment. The
first few come sooner when the face turns toward him: the side of a face says little. main.py says how many a minute
(budget()): fewer when he's warm, and then not for bodies without a face; none when he's close to too warm, but for one when
someone calls him. Stills taken for a question count too, and are as big as his own while there's a face he can't place (size()).

Everything stays on this computer, and the stills aren't kept.
"""

from __future__ import annotations

import math
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field

SIZE = "uxga"           # 1600x1200, the most the robot's firmware sends
SMALLER = "xga"         # 1024x768: when two in a row of those didn't come (a grainy picture can get too big to send) ...
SMALLER_S = 600.0       # ... for this long
STEADY_S = 0.4          # the head at rest and the face in view this long before he asks: he may be about to turn to it
WAIT_S = 3.0            # a still that hasn't come by then won't
GAPS = (0.0, 2.0, 20.0, 60.0, 180.0, 300.0)    # s after a look that didn't tell: the next one (the last goes on)
FACING_S = 12.0         # ... but this soon when the face has turned toward him, for the first FACING_TRIES
FACING_TRIES = 4
PER_MINUTE = 3
CALLED_S = 30.0         # someone calls him: another look, if the last was longer ago than this
CALL_S = 20.0           # too warm for stills: one within this long of being called, if there was none for a minute
KEEP_S = 600.0          # how long he remembers having looked at a place in vain
BIG_PX = 110            # a face this big in the small picture gains nothing from a still
SAME_DEG = 5.0          # a face this close to where one was a moment ago is the same one ...
ALONE_DEG = 12.0        # ... and with only one there, this close (the neck's play)
GONE_S = 2.0            # a place where no face has been seen for this long is forgotten
BODY_EVERY_S = 1.2      # no face there: how often he checks that their body still is (less than GONE_S) ...
BODY_CARRY_S = 300.0    # ... which keeps their name this long: turned to the TV, or bent over something
CARRY_S = 120.0         # a name stays with a face that stays in view this long after he last recognized it ...
TOGETHER_S = 25.0       # stills this close together can be laid over each other
AGAIN_S = 90.0          # ... and from here on he looks again


@dataclass
class Spot:
    """A face that stays about where it is, in head degrees."""
    pan: float
    tilt: float
    since: float
    seen: float
    name: str | None = None
    named: float = 0.0          # when he last recognized them
    face: float = 0.0           # when there was last a face there (0: never, just a body) ...
    held: float = 0.0           # ... and when only their body was, or a face too small to be sure of
    bodies: int = 0             # how many people's bodies were at that place then
    tries: int = 0              # stills since then that didn't tell
    looked: float = 0.0         # when the last still was
    cutouts: deque = field(default_factory=lambda: deque(maxlen=4))    # (when, the face) of the last stills


@dataclass
class Body:
    """A person in the picture, in head degrees. Their head is somewhere in the upper part: top is the top of it."""
    left: float
    right: float
    top: float
    bottom: float

    def head_off(self, s) -> float:
        """How far that is from where their head would be if they stood or sat upright."""
        return math.hypot(s.pan - (self.left + self.right) / 2, s.tilt - self.top + 0.1 * (self.top - self.bottom))

    def has(self, s) -> bool:
        return self.left - 2 <= s.pan <= self.right + 2 and self.bottom + 0.4 * (self.top - self.bottom) <= s.tilt <= self.top + 4


class Closer:
    def __init__(self) -> None:
        self.enabled = True
        self.ask: Callable[[str], None] = lambda size: None     # main.py: have the robot take a still of that size
        self.allowed: Callable[[], bool] = lambda: False    # main.py: awake, cool enough, nobody's speaking
        self.budget: Callable[[], int] = lambda: PER_MINUTE     # main.py: this many a minute now (0: too warm)
        self.spots: list[Spot] = []
        self._bodies_at = 0.0
        self.reading = False        # he's finding out who's in a still
        self.missed: Callable[[], None] = lambda: None      # someone he knows was there, and it took him more than one still
        self._past: list[Spot] = []     # faces that are gone, for how often he has looked there
        self._asked = 0.0           # a still is on its way since then (0: none is)
        self._asks: deque[float] = deque(maxlen=PER_MINUTE)
        self._full = False          # the last one for a question was as big as his own
        self._called = -1e9         # when someone last called him
        self._missed = 0            # stills in a row that never came
        self._smaller_until = 0.0
        self._still: tuple[bytes, float, bool] | None = None
        self._lock = threading.Lock()

    # ── the stills ──
    def lately(self, now: float) -> int:
        """How many stills the robot took in the last minute, whatever for (PER_MINUTE at most: it doesn't count further)."""
        return sum(now - t < 60.0 for t in list(self._asks))    # (a copy: two threads use it)

    def spent(self, now: float, size: str = "") -> None:
        """The robot was asked for a still, here or for a question (main.py): it counts in the budget."""
        self._asks.append(now)
        self._full = size == SIZE

    def left(self, now: float) -> int:
        """How many more he may take this minute."""
        most = self.budget()
        if most <= 0 and 0.0 <= now - self._called < CALL_S:
            most = 1
        return most - self.lately(now)

    def size(self, now: float) -> str | None:
        """How big a still for a question should be, so that it also tells who's there: None if that's no matter."""
        unsure = self.enabled and any(not s.name and now - s.seen < GONE_S for s in list(self.spots))
        return SIZE if unsure and now >= self._smaller_until else None

    def spare(self, now: float) -> bool:
        """May he take one that may turn out not to be needed? Only if that leaves one this minute for a face he can't
        place, and none is on its way."""
        return self.lately(now) + 1 < self.budget() and not self.busy(now)

    def busy(self, now: float | None = None) -> bool:
        """A still is on its way: worth waiting for."""
        return self._still is not None or self.reading or 0.0 <= (now or time.time()) - self._asked < WAIT_S

    def arrived(self, jpeg: bytes, now: float | None = None) -> None:
        """A still came from the robot (called from main.py's thread). One he took for a question will do as well."""
        with self._lock:
            self._still = jpeg, now or time.time(), self._asked > 0 or self._full
            self._asked, self._missed, self._full = 0.0, 0, False

    def take(self) -> tuple[bytes, float, bool] | None:
        """The still that has come, if one has: the picture, when, and whether it's one he asked for here."""
        with self._lock:
            still, self._still = self._still, None
        return still

    def again(self, now: float | None = None) -> None:
        """Someone's calling him: worth another look, however often it didn't tell before."""
        now = self._called = now or time.time()
        for s in self.spots + self._past:
            if not s.name and now - s.looked > CALLED_S:
                s.tries = 0

    # ── who sits where ──
    def _match(self, faces: list) -> list[tuple[object, Spot | None]]:
        """Each face with the spot it belongs to, nearest pairs first; one face to a spot."""
        reach = ALONE_DEG if len(faces) == 1 and len(self.spots) == 1 else SAME_DEG
        pairs = sorted(((math.hypot(f.pan - s.pan, f.tilt - s.tilt), i, j)
                        for i, f in enumerate(faces) for j, s in enumerate(self.spots)))
        got: dict[int, int] = {}
        for d, i, j in pairs:
            if d <= reach and i not in got and j not in got.values():
                got[i] = j
        return [(f, self.spots[got[i]] if i in got else None) for i, f in enumerate(faces)]

    def wants_bodies(self, faces: list, now: float) -> bool:
        """Is it worth finding the people in this picture (the head is at rest)? If someone he knows has no face there now,
        or he sees no face at all and may take a still."""
        if not self.enabled or now - self._bodies_at < BODY_EVERY_S:
            return False
        return any(s.name and now - s.seen > 0.3 and now - s.seen < GONE_S for s in self.spots) or (
            not faces and self.budget() > 0 and self.allowed())

    def bodies(self, bodies: list[Body], now: float) -> None:
        """The people in the picture, faces or not. Whoever sat there and turned away is still there if their body is. And a
        person without a face in the small picture may have one in a still: a place to look at, like a face he can't tell."""
        self._bodies_at = now
        for b in bodies:
            there = [s for s in self.spots if now - s.seen < GONE_S and b.has(s)]
            if any(s.face for s in there):       # (where he only guessed their head to be has served its purpose)
                self.spots = [s for s in self.spots if s.face or s not in there]
            elif not there:
                f = Spot((b.left + b.right) / 2, b.top - 0.15 * (b.top - b.bottom), now, now)
                self._new(f, now)
        left = list(bodies)         # each body keeps one of them: two on a sofa are in each other's boxes
        spots = [s for s in self.spots if now - s.seen < GONE_S]
        for _, s, b in sorted(((b.head_off(s), s, b) for s in spots for b in bodies if b.has(s)), key=lambda x: x[0]):
            there = sum(o.has(s) for o in bodies)
            if s.held == now or b not in left or there < s.bodies:     # (one of them has left: which?)
                continue
            left.remove(b)
            s.seen = s.held = now
            s.bodies = there

    def faintly(self, faces: list, now: float) -> None:
        """Faces too small or unclear to count by themselves. Where he knew someone a moment ago, one is enough to say
        that they're still there."""
        for s in self.spots:
            if s.name and 0.3 < now - s.seen < GONE_S and sum(math.hypot(f.pan - s.pan, f.tilt - s.tilt) <= SAME_DEG
                                                              for f in faces) == 1:
                s.seen = s.held = now

    def look(self, faces: list, still: bool, facing: bool, now: float) -> None:
        """The faces of one small picture (tracker.Face): name those he knows by their place, and ask for a still if
        one is worth it. still: the head was at rest; facing: a face is turned toward him."""
        if not self.enabled:
            return
        self._past = [s for s in self._past + [s for s in self.spots if now - s.seen >= GONE_S] if now - s.seen < KEEP_S][-20:]
        self.spots = [s for s in self.spots if now - s.seen < GONE_S]
        here = {f.name for f in faces if f.name}
        for s in self.spots:            # two faces where there was one: whose name is it? Nobody's, until he looks again
            if s.name and sum(math.hypot(f.pan - s.pan, f.tilt - s.tilt) <= SAME_DEG for f in faces) > 1:
                s.name = None
                s.cutouts.clear()
        wanted = False
        for f, s in self._match(faces):
            if s is None:
                if not still:           # (the direction isn't sure while the head moves)
                    continue
                s = self._new(f, now)
            s.pan, s.tilt, s.seen, s.face, s.bodies = f.pan, f.tilt, now, now, 0
            if f.name:
                self._named(s, f.name, now)
            elif s.name in here or now - s.named > CARRY_S:
                s.name = None           # (that person is somewhere else)
            f.name = f.name or s.name
            if min(f.box[2:4]) < BIG_PX and self._due(s, facing, now):
                wanted = True
        for s in self.spots:            # a body without a face (bodies()): a still may show one. Not when he's warm.
            if self.budget() > 1 and now - s.held < GONE_S and now - s.face > 1.0 and self._due(s, False, now):
                wanted = True
        if wanted and still and not self.busy(now) and self.allowed() and \
                self.left(now) > 0:
            if self._asked:             # (the last one never came)
                self._missed += 1
                if self._missed >= 2:
                    self._smaller_until, self._missed = now + SMALLER_S, 0
            self._asked = now
            self.spent(now)
            self.ask(SMALLER if now < self._smaller_until else SIZE)

    def _due(self, s: Spot, facing: bool, now: float) -> bool:
        if now - s.since < STEADY_S:
            return False
        if s.name:
            return now - max(s.named, s.looked) > AGAIN_S
        gap = GAPS[min(s.tries, len(GAPS) - 1)]
        return now - s.looked >= (min(gap, FACING_S) if facing and s.tries < FACING_TRIES else gap)

    def _new(self, f, now: float) -> Spot:
        """A face where there was none a moment ago. A small one comes and goes: if there was one about there lately, he
        remembers how often he has looked, but not who it was."""
        s = Spot(f.pan, f.tilt, now, now)
        near = [p for p in self._past if math.hypot(f.pan - p.pan, f.tilt - p.tilt) <= ALONE_DEG]
        if near:
            s.tries, s.looked = max(p.tries for p in near), max(p.looked for p in near)
        self.spots.append(s)
        return s

    def _named(self, s: Spot, name: str, now: float) -> None:
        for other in self.spots:
            if other is not s and other.name == name:
                other.name = None
        if s.name != name:
            s.cutouts.clear()
            if not s.name and s.tries > 1:
                self.missed()
        s.name, s.named, s.tries = name, now, 0

    def told(self, faces: list, now: float, ours: bool = True) -> list[list]:
        """The faces of a still: (tracker.Face, its cutout or None, turned to him). Returns for each the cutouts that show
        the same person: this one, and those of the last stills if they sat still there and faced the same way. ours: he
        asked for it here (one he took for a question is smaller, and doesn't count as a try)."""
        out = []
        for s in self.spots:
            if ours:
                s.looked = now
                s.tries += 1
        for (f, s), (_, cutout, facing) in zip(self._match([f for f, _, _ in faces]), faces):
            if s is None:
                s = self._new(f, now)
                if ours:
                    s.looked, s.tries = now, s.tries + 1
            s.face = now
            if cutout is None:
                out.append([])
                continue
            while s.cutouts and now - s.cutouts[0][0] > TOGETHER_S:
                s.cutouts.popleft()
            s.cutouts.append((now, cutout, facing))
            out.append([c for _, c, to in s.cutouts if to == facing])      # (from the front and from the side don't mix)
        return out

    def judged(self, faces: list, names: list[tuple[str | None, bool]], now: float) -> None:
        """... and who they are: (name or None, surely nobody he knows)."""
        for (_, s), (name, someone_else) in zip(self._match(faces), names):
            if s is None:
                continue
            if name:
                self._named(s, name, now)
            elif someone_else:
                s.name = None

    def names(self, now: float | None = None) -> list[str]:
        """Who's in view by their place, for the note to the model."""
        return [s.name for s in self.here(now)]

    def here(self, now: float | None = None) -> list[Spot]:
        now = now or time.time()
        return [s for s in list(self.spots) if s.name and now - s.seen < GONE_S
                and now - s.named < (BODY_CARRY_S if s.held > s.face else CARRY_S)]

    def near(self, f) -> bool:
        """Was there someone at about this place just now?"""
        return any(math.hypot(f.pan - s.pan, f.tilt - s.tilt) <= SAME_DEG for s in self.spots)
