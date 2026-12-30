"""How loud he talks: quieter to someone close by, up to the volume that's set for someone across the room.

How far away they are comes from how tall their face is in the camera's picture, which is rough (within a third or so)
but plenty for this. The volume that's set is the loudest he gets: more makes his small speaker distort, and the
quieter he is, the better his own microphone hears someone talking over him (interrupt.py).
"""

from __future__ import annotations

import math
import threading
import time
from collections import deque

from . import config, neck

FACE_M = 0.20           # how tall the face detector's box is around a face, in meters
RECENT_S = 8.0          # goes by where they were this lately
FORGET_S = 60.0         # nobody seen for this long: back to the set volume


def distance(face_height: float, picture_height: float) -> float:
    """Meters to a face this tall in the picture."""
    focal = picture_height / 2 / math.tan(math.radians(neck.tilt_fov() / 2))
    return FACE_M * focal / max(1.0, face_height)


def wanted_db(meters: float) -> float:
    """How much below the set volume (0 or less)."""
    far = config.LOUDNESS_FULL_M
    return max(-config.LOUDNESS_CLOSE_DB, min(0.0, config.LOUDNESS_DB * math.log2(max(0.1, meters) / far)))


class Loudness:
    def __init__(self, clock=time.time) -> None:
        self.clock = clock
        self.db = 0.0                       # below the set volume, for what he says now
        self.meters: float | None = None    # how far away he takes them to be
        self._seen: deque[tuple[float, str | None, bool, float]] = deque(maxlen=200)  # (when, name, facing them, m)
        self._seq = -1
        self._lock = threading.Lock()

    def look(self, view, facing=None) -> None:
        """The newest picture (tracker.View). facing: the box of whoever he's facing."""
        if view.seq == self._seq or view.gray is None:
            return
        self._seq = view.seq
        now, tall = self.clock(), view.gray.shape[0]
        with self._lock:
            for f in view.faces:
                self._seen.append((now, f.name, facing is not None and tuple(f.box) == tuple(facing),
                                   distance(f.box[3], tall)))

    def _where(self, name: str | None) -> float | None:
        now = self.clock()
        with self._lock:
            seen = [s for s in self._seen if now - s[0] <= RECENT_S]
        for them in ([s for s in seen if name and s[1] == name], [s for s in seen if s[2]]):
            if them:
                d = sorted(s[3] for s in them)
                return d[len(d) // 2]
        # Nobody in particular: for the farthest of those in view, so all of them hear him.
        per_look: dict[float, float] = {}
        for t, _, _, m in seen:
            per_look[t] = max(m, per_look.get(t, 0.0))
        d = sorted(per_look.values())
        return d[len(d) // 2] if d else None

    def next(self, name: str | None = None, noisy: bool = False) -> float:
        """For the answer that starts now: what to multiply the set volume by. name: who he's answering, if he knows.
        noisy: a TV or music is on, so nothing below the set volume."""
        if not config.LOUDNESS_BY_DISTANCE:
            self.db, self.meters = 0.0, None
            return 1.0
        self.meters = self._where(name)
        with self._lock:
            forgotten = not self._seen or self.clock() - self._seen[-1][0] > FORGET_S
        if noisy or (self.meters is None and forgotten):
            goal = 0.0
        else:
            goal = self.db if self.meters is None else wanted_db(self.meters)
        step = config.LOUDNESS_STEP_DB
        self.db += max(-step, min(step, goal - self.db))      # a little at a time, so it's never a jump
        return self.factor

    @property
    def factor(self) -> float:
        return 10 ** (self.db / 20)


loudness = Loudness()
