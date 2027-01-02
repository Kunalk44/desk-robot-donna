"""Tracker: find the faces in each camera frame, work out where in the room they are, and keep the head on one.

Runs in its own thread (OpenCV is blocking). For every new frame from Eyes it detects faces (YuNet, ~6 ms at 640x480)
and turns each into a direction: where the head pointed plus how far off the middle of the picture the face is. That
View goes to finder.py (which looks for whoever is talking), and when the head should follow, _steer() turns it. The
proposed head pose goes into an outbox; main.py sends it to the robot.

The head moves like eyes do: one smooth turn onto the face, then still. A frame shows the head as it was some time ago,
and nobody knows how long: usually 0.2-0.4 s, but WiFi can hold pictures back for seconds. Believing old pictures, he
turns again and again after a face he is already past. So after a turn he waits until the picture itself has changed and
come to rest (_settled), and only then believes where faces are. A face within TRACK_START of the middle is close
enough: no constant small moves. Once he knows who he's facing, he stays on them: other faces, or things that look like
one, don't draw him away.

Someone walking is out of the picture before turn, stop, look has come round. Once pictures taken at rest show that a
person moves while the room doesn't, he follows without stopping (_follow_walk, walk.py), by their body too when their
face is turned away, until they stop. If they get away, he looks further on the side where they left.

The pan gear has play: after a change of direction the servo turns a few degrees before the head comes along. Motion
keeps track of that too, and aim() turns that much further.

If the picture doesn't change although the head was told to turn, or by far less than it should (neck.py), the neck
isn't following. Then he goes back to where he was, so the motor doesn't push, and tries again after a short rest;
after several failures in a row it gets a try only now and then (RESTS). If it was far out to one side, he doesn't go
that far for a while (reach).
"""

from __future__ import annotations

import math
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from . import bodies, config, neck
from .closer import Closer
from .eyes import Eyes, upright
from .people import FACING, nobody, nose_off
from .walk import GONE_S, START_DEG, START_SPEED, STEP_S, STOP_SPEED, Walk
from .neck_trials import Orders

MODEL = Path(__file__).resolve().parent.parent / "models" / "face_detection_yunet_2023mar.onnx"
TILT_PICTURES = 3    # this many pictures in a row, taken with the head at rest, have to show that it didn't tilt
LATE_GAP_S = 0.7     # no picture for this long: the next ones were probably stuck on the WiFi ...
LATE_SKIP_S = 0.3    # ... so don't trust what arrives in the first moment after it
SAME_DEG = 12.0      # a face this close to where one was a moment ago is the same one
QUIET_START = 20.0   # while someone's speaking to him he only turns if they're this far off (deg)
FAR_S = 30.0         # he looks for tiny faces too for this long after he last saw whoever he's on
TILT_ZONE = 14.0     # after tilting one way and back: a face this little above or below the middle is fine (deg)
TILT_FLIP_S = 20.0   # the other way within this long was too far
TILT_CALM_S = 60.0   # up, down, up, down: no tilting after a face for this long
STILL_TAKES_S = 0.2   # the robot takes a still at least this long after he asked for one (the third picture at that size) ...
STILL_SENT_S = 0.2    # ... which takes at least this long to get here ...
STILL_MOST_S = 3.0    # ... and no more than this in all (closer.WAIT_S)
STILL_S = 1.5        # a sharp still was taken at most this long before it arrived
WIFI_S = 0.15        # what the WiFi and the servo add to the age that the robot gives a picture
BODY_S = 15.0        # going by someone's body alone: this long after his last look at their face
LIVELY_S = 8.0       # more pictures a second for this long after someone has walked about
TOLD_FROM = 9.0      # high up, told to come down less than this (deg): too little to see
STAYED_S = 1.0       # high up, told to come down: the picture is still the same this long after he should be there
TILT_CHECK_DEG = 12.0    # less tilting than this, in one go or several, can be lost in the play of its screws
DATED_LAG_S = 2.0    # like LAG_MAX_S, when the robot says how old its pictures are
CROWD_DEG = 8.0      # ... and then a face or body has to be this close to where they were, to be them
CROWD_S = 10.0       # he saw two people at once in the last this many seconds
JUDGE_AGREE = 3      # it takes this many pictures that agree to say that a turn failed ...
JUDGE_MAX = 6        # ... out of this many at most: else it isn't known
LAG_MAX_S = 4.0      # the picture still hasn't changed this long after a turn: it isn't late, the head didn't turn
RESTS = (3.0, 8.0, config.NECK_REST_S)   # s to leave the neck alone after its 1st, 2nd, further failures in a row
LETS_GO_S = 1.5      # the robot stops driving the motor this long after it has arrived (firmware: SERVO_RELAX_MS) ...
OFF_S = 3.0          # ... and only a motor that has been off this long is tried again (what has helped the tilt motor)
IN_A_ROW_S = 180.0   # failures longer ago than this don't count any more
TRY_AGAIN_S = 6.0    # ... but someone who says his name gets a try once this much of a long rest is over


PROOF_MAX_S = 10.0        # no longer than this after the order: then it isn't known whether he turned
TELL_DEG = 45.0           # turns this big get a line in the log, however they end


def say(line: str) -> None:
    """A line for the log, with the time: what the head does is over in tenths of a second."""
    now = time.time()
    print(f"{time.strftime('%H:%M:%S', time.localtime(now))}.{int(now * 10) % 10} {line}")


class Motion:
    """One neck axis as the firmware moves it (ServoNeck::update: 50 Hz, speed and acceleration limited), so we can
    tell where the head was pointing at any moment of the last four seconds."""

    DT = 0.02

    def __init__(self, speed: float, accel: float, play: float = 0.0) -> None:
        self.speed, self.accel, self.play = speed, accel, play
        self.pos = self.target = self.vel = 0.0
        self.head = 0.0       # where the head itself is: dragged along by pos, once the play is used up
        self.t = time.time()
        self.moved_at = 0.0   # when it was last on its way
        self.hist: deque[tuple[float, float]] = deque([(self.t, 0.0)], maxlen=200)
        self.heads: deque[tuple[float, float]] = deque([(self.t, 0.0)], maxlen=200)   # the same for the head

    def set_target(self, deg: float, now: float) -> None:
        self.advance(now)
        self.target = deg

    def advance(self, now: float) -> None:
        if now - self.t > 3.0:                  # idle a long while: it has long arrived
            if self.pos != self.target:
                self.moved_at = self.t + 1.0
            self.pos, self.vel, self.t = self.target, 0.0, now - self.DT
            self._drag()
        while self.t + self.DT <= now:
            self.t += self.DT
            diff = self.target - self.pos
            if abs(diff) > 0.05 or abs(self.vel) > 0.5:
                self.moved_at = self.t
                h = self.accel * self.DT * 0.5
                want = min(self.speed, math.sqrt(h * h + 2 * self.accel * abs(diff)) - h) * (1 if diff > 0 else -1)
                self.vel += max(-self.accel * self.DT, min(self.accel * self.DT, want - self.vel))
                step = self.vel * self.DT
                if (diff > 0 and step >= diff) or (diff < 0 and step <= diff) or (abs(diff) < 0.05 and abs(self.vel) < 3):
                    self.pos, self.vel = self.target, 0.0
                else:
                    self.pos += step
                self._drag()
            self.hist.append((self.t, self.pos))
            self.heads.append((self.t, self.head))

    def _drag(self) -> None:
        self.head = max(self.pos - self.play / 2, min(self.pos + self.play / 2, self.head))

    def target_head(self) -> float:
        """Where the head will be when this move is over."""
        return max(self.target - self.play / 2, min(self.target + self.play / 2, self.head))

    def aim(self, deg: float) -> float:
        """What to send so that the head itself ends up at `deg`."""
        return deg + math.copysign(self.play / 2, deg - self.head) if abs(deg - self.head) > 0.5 else self.pos

    def rested(self, when: float) -> bool:
        """Was it already standing still at `when`, where it is now?"""
        # (all the time since then: a nod is back where it began)
        return self.pos == self.target and not self.vel and self.at(when) == self.pos and all(
            pos == self.pos for t, pos in self.hist if t > when)

    def arrival_in(self, now: float) -> float:
        """Seconds until the head stops at its target (0 if it's there already)."""
        self.advance(now)
        pos, vel, t, hist, head, heads, moved_at = (self.pos, self.vel, self.t, self.hist, self.head, self.heads,
                                                    self.moved_at)
        self.hist, self.heads = deque(maxlen=1), deque(maxlen=1)              # simulate on a copy of the state, then put it back
        steps = 0
        while (self.pos != self.target or self.vel) and steps < 250:
            steps += 1
            self.advance(self.t + self.DT)
        left = max(0.0, self.t - now)
        self.pos, self.vel, self.t, self.hist, self.head, self.heads = pos, vel, t, hist, head, heads
        self.moved_at = moved_at
        return left

    def at(self, when: float) -> float:
        """Where the servo was at time `when` (the oldest we remember if it's further back)."""
        self.advance(when)
        for t, pos in reversed(self.hist):
            if t <= when:
                return pos
        return self.hist[0][1]

    def head_at(self, when: float) -> float:
        """Where the head itself was then."""
        for t, head in reversed(self.heads):
            if t <= when:
                return head
        return self.heads[0][1]


def turned_here(row) -> bool:
    """Is it turned to the camera, give or take 30 degrees?"""
    return nose_off(row) < FACING


@dataclass
class Face:
    """A face in the picture, and where in the room it is (head degrees)."""
    box: tuple[int, int, int, int]
    pan: float
    tilt: float
    off_pan: float           # how far off the middle of the picture
    off_tilt: float
    name: str | None = None  # who, if he recognized them in this picture


@dataclass
class View:
    """What one picture showed."""
    seq: int = 0
    at: float = 0.0          # when it arrived
    still: bool = False      # taken with the head at rest: the directions are true
    looked: bool = False     # the faces in it were compared with the people he knows
    faces: list[Face] = field(default_factory=list)
    gray: object = None      # the picture itself, for neck.py ...
    img: object = None       # ... and in color, for bodies.py
    taken: float = 0.0       # about when it was taken (0: long before it arrived)


@dataclass
class Move:
    """A turn that the camera hasn't shown to be over yet."""
    before: object           # the picture just before it (None: there was none)
    sure: bool               # ... taken with the head at rest
    was: float               # where the head was, and where it should end up
    want: float
    pan: float               # the pan command before it, to go back to
    level: bool              # no tilting in it (tilt has no play: that always shows)
    at: float = 0.0          # when it began
    rested: float = 0.0      # when the head should have come to rest
    changed: float = 0.0     # when the picture had changed
    last: object = None      # the picture before this one
    tilted: tuple[float, float] = (0.0, 0.0)     # the same for tilting: from, to
    gap: bool = False        # pictures were held up since: they don't prove that it failed to tilt
    seen: int = 0            # pictures since it came to rest
    low: int = 0             # ... in a row that show too little tilt
    roamed: bool = False     # pictures from on the way there showed another view than the one before it
    up: float | None = None  # how far it tilted, seen while the turn itself wasn't
    good: float | None = None       # the last pan command before it that the pictures had shown
    values: list = field(default_factory=list)       # how far it turned and tilted, going by each picture (_judge)
    walked: bool = False     # not one turn, but all of them while following someone walking


@dataclass
class Rescue:
    """The head stayed up when it was told to come down, and is being freed (config.TILT_AGAIN_S)."""
    before: object           # a picture from up there (None: there's none, so it can't see whether it worked)
    start: float             # how far up that was
    want: float              # where he was going: he goes on there afterwards
    at: float                # when level was last sent
    again: int = 0           # times that level was sent again
    low: int = 0             # pictures in a row that show him still up ...
    down: int = 0            # ... or down
    began: float = 0.0


@dataclass
class Chase:
    """Following someone who's walking."""
    began: float
    before: object           # the picture, the head and the pan command when it began (as in Move)
    was: float
    pan: float
    seen: float              # when they were last seen
    sent: float = 0.0        # when he last corrected his aim
    slow: float = 0.0        # since when they've stood still
    tilt: float = 0.0        # how it was tilted when it began
    off: float | None = None    # how far off the middle they were in the last picture (None: not in it)
    trail: deque = field(default_factory=deque)      # when and where he saw them on the way


class Tracker:
    def __init__(self, eyes: Eyes, on_pose: Callable[[float | None, float | None, bool], None]) -> None:
        """on_pose(pan, tilt, tracking) is called from the tracker thread
        whenever the head should move (None = leave that axis alone)."""
        self.eyes = eyes
        self.on_pose = on_pose
        self.pan = 0.0     # our estimate of where the head is (deg)
        self.tilt = 0.0
        self.tracking = False
        self.face: tuple[int, int, int, int] | None = None  # x, y, w, h in the frame
        self.last_seen = 0.0
        self.turned: deque[tuple] = deque(maxlen=400)   # pictures: when, any face, one turned to him, nose_off() of each
        self.enabled = config.TRACKING   # "follow me": the head is the tracker's until told otherwise
        self.ask_proof: Callable[[], object] | None = None   # main.py: send the robot a ping, and then set ...
        self.proof = (-1e9, -1e9)   # ... when it was sent, and when the answer came. Pictures that arrive after the
        # answer were sent after the ping: the WiFi can't have held them back from before it
        self._proof_at, self._late, self._gray = -1e9, 0.0, None
        self._off_until = 0.0       # by then the motor has been off long enough, after a turn that failed
        self._had = (-1e9, 0.0)     # when the robot surely had an order (of which turn)
        self.where: Callable[[object], float | None] = lambda gray: None    # main.py: where his head points, going by
        # what he remembers of the room (places.py)
        self.orders = Orders()   # what the neck was told, and what the robot says about it (main.py fills it in)
        self.attending = False   # keeps facing whoever is talking to him, between his own gestures (finder.py)
        self.who: str | None = None      # who it stays on (None: whoever is there)
        self.guess: str | None = None    # ... if he couldn't tell from their face: whose voice it was (finder.py)
        self.last_spot: tuple[float, float, float] | None = None    # where he last faced anyone: pan, tilt, when
        self.eager = False       # recognize faces in every picture, not twice a second (finder.py is looking)
        self.free: Callable[[], bool] = lambda: True    # main.py: nothing else is moving the head (for attending)
        self.quiet: Callable[[], bool] = lambda: False  # main.py: someone's speaking, and the servos hum: big turns only
        self.offset = (0.0, 0.0)     # how far body language has the head off where it's aimed (body.py)
        self.view = View()
        self.bodies: Callable[[object], list] | None = None   # main.py: boxes of the people in a picture (bodies.py)
        self._body_at = 0.0      # when he last went by a body, with the face gone ...
        self._glimpses: deque[tuple[float, float]] = deque(maxlen=3)   # when and where he last saw them, even turning
        self._height = 0         # how big their face was in the picture
        self._face_at = 0.0      # when he last saw the face he follows
        self._body_turns = 0     # ... and how many turns that has led to
        self.stuck_until = 0.0   # the head didn't turn when told to: leave it alone until then
        self.measure = neck.turned
        self.clock = time.time
        self._det = self._far = None
        self.home_from: tuple[object, float] | None = None     # sent to the middle to sleep: a picture from before, and
        #                          how far he was turned, until it's clear that he got there
        self._size = (0, 0)
        self.people = None   # main.py: people.recognizer, which says who each face is
        self.in_still: tuple[float, list[Face]] = (-1e9, [])   # everyone he knows in the last sharp still, and when
        self.recognized: tuple[float, Face] | None = None   # whom the last sharp still that told showed, and when
        self.closer = Closer()   # sharp stills for faces he can't place, and who sits where
        self._lost_reported = True
        self._where: tuple[float, float] | None = None   # where the face it follows was last
        self._where_at = 0.0
        self._prev_at = self._late_until = 0.0
        self._ready = 0          # pictures in a row that said "turn"
        self._offs = (0.0, 0.0)  # where the last of them had the face
        self._turns: deque[tuple[float, int]] = deque(maxlen=4)   # recent pan turns: when, which way
        self._calm_until = 0.0
        self._gain = 1.0         # how much of the way a turn goes: less after overshooting
        self._move: Move | None = None
        self.tilted: Callable[[object, object], float | None] = lambda a, b: (neck.moved(a, b) or (None, None))[1]
        self._tilts: deque[tuple[float, int]] = deque(maxlen=4)   # the same up and down
        self._tilt_gain, self._tilt_calm = 1.0, 0.0
        self._tilt_rest = 0.0    # the head didn't tilt when told to: don't try again until then
        self._tilt_run = (0.0, 0.0, 0.0)   # tilts the same way since the last check: from, how far told, how far seen
        self._tilt_fails = 0     # times in a row
        self._top: tuple[object, float] | None = None    # on his way down from high up: a picture from there, how far up
        self._top_low = (0, 0.0)     # pictures in a row at rest that look as if he still were: how many, since when
        self._rescue: Rescue | None = None
        self._up_at = 0.0        # since when he's been looking up with no one there (0: he isn't)
        self.needed: Callable[[], bool] = lambda: False     # main.py: he's looking up on purpose (watching something)
        self.unsure: float | None = None     # he may still be turned this far: nobody saw him come back to the middle
        self.asleep = False      # main.py: his camera slows down or stops, and the robot centers its head by itself
        self.tilt_locked = False    # twice in a row: the head is left alone (pan too: the firmware powers the tilt
        #                             servo whenever the head pans) until a tilt check passes
        self.on_tilt_lock: Callable[[], None] = lambda: None     # (called from the tracker thread)
        self.checking = False    # a tilt check or a slow recovery has the head: nothing holds its moves back
        self.known_at = 0.0      # when he last recognized the person he's on
        self.judging = True      # neck.measure() does its own
        self._again: tuple[float, float, float] | None = None    # a turn that failed, to send once more: when, to, from
        self._jam = (0, 0.0, 0.0)        # the side where the neck stuck, how far he goes there now, until when
        self.fails: list[float] = []     # when the neck didn't follow, since it last did
        self._seen_it = True     # the pictures showed the last turn: they're up to date
        self._dated = False      # the robot says when it took them: that shows it too
        self._lags: deque[float] = deque([0.0], maxlen=4)   # how much later than TRACK_LATENCY_S the last turns showed
        self._good_pan = 0.0     # the last pan command that they showed
        self._unmoved = 0        # small turns in a row that changed nothing
        self._after: tuple[float, float, float] | None = None   # the last turn to a face: its offsets, how far it went
        self._glued = 0          # turns in a row that left a face at the same spot in the picture
        self._spot: tuple[float, float, float] | None = None    # ... so it's no face: where, and ignored until when
        self.same = neck.same
        self.elsewhere = neck.elsewhere
        self.clearly = neck.moved_clearly    # (before, after, boxes of people to leave out): what a failure needs
        self._img = None         # the newest picture, in color
        self._taken = 0.0        # ... and about when it was taken
        self._stale = False      # ... which was long ago
        self._check: Move | None = None      # a turn whose pictures are still being compared, while he goes on
        self._steered: tuple[float, float] | None = None    # when and where he last turned after them
        self.seen_faces: tuple[float, list] = (0.0, [])    # when he last saw any faces, and their boxes in the picture
        self._walk = Walk()      # where the person he follows was in the last few pictures
        self._crowd_at = -1e9    # when he last saw two people at once
        self._spots: deque[tuple[float, float]] = deque(maxlen=30)     # when, direction: faces seen with the head at rest
        self._chase: Chase | None = None
        self._moved_on = 0.0     # when he last had to turn after them
        self._walked_at = 0.0    # when that last ended
        self._left = 0           # they walked out of the picture on this side (+1 = his right) ...
        self._left_at = 0.0      # ... and this is when he looked there (0: not yet)
        self._going = 40.0       # ... about this fast (deg/s)
        self._looks = 0          # turns he has made to look there
        self._empty = 0          # pictures at rest without them since
        self.motion = {"pan": Motion(config.TRACK_PAN_SPEED, config.TRACK_PAN_ACCEL, config.TRACK_PAN_PLAY),
                       "tilt": Motion(config.TRACK_TILT_SPEED, config.TRACK_TILT_ACCEL)}

    def start(self) -> None:
        threading.Thread(target=self._run, daemon=True).start()

    def arrival_in(self, now: float | None = None) -> float:
        """Seconds until the head finishes its current move, on both axes."""
        now = now or time.time()
        return max(m.arrival_in(now) for m in self.motion.values())

    def reach(self) -> tuple[float, float]:
        """How far he turns now (his left, his right): as set, less where the neck lately stuck."""
        lo, hi = config.TRACK_PAN_MIN, config.TRACK_PAN_MAX
        side, deg, until = self._jam
        if side and self.clock() < until:
            lo, hi = (max(lo, deg), hi) if side < 0 else (lo, min(hi, deg))
        return lo, hi

    def pan_in(self, deg: float) -> float:
        lo, hi = self.reach()
        return max(lo, min(hi, deg))

    def may_tilt(self, to: float | None = None) -> bool:
        """May a tilt be sent now? Level (to = 0) also while it rests."""
        return self.checking or (not self.tilt_locked and (to == 0.0 or self.clock() >= self._tilt_rest))

    def lock_tilt(self) -> None:
        """The head doesn't tilt: leave it alone. Whoever listens (on_tilt_lock) sends it level once."""
        self.tilt_locked = True
        self._chase, self._walk, self._move = None, Walk(), None
        self.offset = (0.0, 0.0)
        self.tilt = 0.0
        self._rescue = self._top = None
        self.motion["tilt"].set_target(0.0, self.clock())
        self.on_tilt_lock()

    def unlock_tilt(self) -> None:
        self.tilt_locked, self._tilt_fails, self._tilt_rest, self._tilt_run = False, 0, 0.0, (0.0, 0.0, 0.0)

    # ── down from high up ───────────────────────────────────────────────────

    def high_picture(self) -> tuple[object, float] | None:
        """If he's high up, or on his way down from there and not seen to have arrived: a picture from there (or None),
        and how far up."""
        m, r = self.motion["tilt"], self._rescue
        m.advance(self.clock())
        if r is not None or self._top is not None:
            return (r.before, r.start or config.TILT_HIGH) if r is not None else self._top
        return (self.view.gray if self.view.still else None, m.pos) if m.pos >= config.TILT_HIGH else None

    def _aim_tilt(self, deg: float, now: float) -> None:
        """The tilt servo's new target (where it's really sent)."""
        m = self.motion["tilt"]
        m.advance(now)
        start = m.pos if self._top is None else self._top[1]
        if deg >= start:
            self._top = None
        elif self._top is None and start >= config.TILT_HIGH:
            view = self.view
            self._top, self._top_low = (view.gray if view.still and now - view.at < 2.0 else None, start), (0, 0.0)
        if self._rescue is not None:
            self._rescue.want = deg              # (only level gets here: someone wants him there)
        m.set_target(deg, now)

    def drop_seen(self, before, start: float, gray) -> float | None:
        """How far down he has come since that picture. None: it can't tell."""
        if before is None:
            return None
        if self.same(before, gray):
            return 0.0
        clear = self._clear(before, gray)
        return None if clear is None else -clear[1]

    def _watch_down(self, gray, seen_at: float, rested: bool, now: float) -> None:
        """Told to come down from high up: did he?"""
        if self._top is None or self._rescue is not None or self.tilt_locked:
            return
        if self.asleep or self.checking or not self.judging:
            self._top = None                     # (main.fall_asleep() and the tilt check see to it themselves)
            return
        (before, start), target = self._top, self.motion["tilt"].target
        n, since = self._top_low
        if not rested:
            self._top_low = (0, 0.0)
            return
        n, since = n + 1, since or seen_at
        self._top_low = (n, since)
        told, late = start - target, seen_at - since
        if told < TOLD_FROM:
            return                               # (so little is lost in the play up there: wait for more)
        came = self.drop_seen(before, start, gray)
        if came is not None and came >= max(1.5, 0.4 * (told - config.TILT_HIGH_PLAY)):
            if came >= 0.6 * told:
                self._top = None
            # (else it may be play, or he's stuck after all: the next move down will tell)
        elif late < STAYED_S + min(1.0, max(self._lags)) or n < TILT_PICTURES:
            pass
        elif came is not None:
            say(f"tilt: sent down from {start:.0f} to {target:.0f}, but the camera saw it come down {came:.0f}: level, "
                "and again once the servo has let go")
            self._free(before, start, now)
        else:
            self._top = None
            if target == 0.0:                    # it can't tell: once more to be safe
                self._free(None, start, now)

    def _free(self, before, start: float, now: float) -> None:
        """Begin to free a head that stayed up (or may have)."""
        m = self.motion["tilt"]
        want, self._top, self._move, self._chase, self._walk = m.target, None, None, None, Walk()
        self.offset, self.tilt = (self.offset[0], 0.0), 0.0
        m.set_target(0.0, now)
        if want != 0.0:
            self._send(None, 0.0, None)
        self._tilt_rest = max(self._tilt_rest, now + 30.0)       # (ends with the rescue)
        self._rescue = Rescue(before, start, want, now, began=now)

    def _freed(self, now: float, line: str = "", go_on: bool = False) -> None:
        r, self._rescue = self._rescue, None
        self._tilt_rest = 0.0 if r.start else now + config.TILT_REST_S
        if line:
            say(f"tilt: {line}")
        if go_on:
            self._tilt_fails = 0
            if r.want != 0.0:
                self._turn(None, r.want)
                self._send(None, r.want, None)

    def _free_step(self, now: float, gray=None, seen_at: float = 0.0, rested: bool = False, dated: bool = False) -> None:
        """The next step of it: with each picture, and at least once a second."""
        r = self._rescue
        if r is None:
            return
        if self.asleep or self.checking or self.tilt_locked:
            self._freed(now)
            return
        self._calm_until = max(self._calm_until, now + 0.5)      # (turning sideways would keep the servo switched on)
        if now - r.began > 25.0:
            self._freed(now, "couldn't see whether his head came down")
            return
        if rested and gray is not None:
            came = self.drop_seen(r.before, r.start, gray)
            if came is None:
                r.low = r.down = 0
            elif came >= 0.5 * r.start:
                r.low, r.down = 0, r.down + 1
            else:
                r.low, r.down = r.low + 1, 0
            if r.down >= 2:
                self._freed(now, f"his head came down{' after ' + str(r.again) + 'x level again' if r.again else ''}", True)
                return
            if r.again >= config.TILT_AGAIN_MAX and r.low >= TILT_PICTURES and seen_at - r.at > (
                    DATED_LAG_S if dated else LAG_MAX_S):
                say(f"tilt: his head stayed up at about {r.start - came:.0f} though level was sent again {r.again} times: "
                    "it's left alone until a tilt check passes")
                self.lock_tilt()
                return
        for m in self.motion.values():
            m.advance(now)
        if r.again < config.TILT_AGAIN_MAX and (now - max(r.at, *(m.moved_at for m in self.motion.values()))
                                               >= config.TILT_AGAIN_S):
            r.at, r.again, r.low, r.down = now, r.again + 1, 0, 0
            self._late_until = max(self._late_until, now + 0.6)      # (it moves now, if it does)
            self.on_pose(None, 0.0, None)
            if r.before is None:
                self._freed(now)

    def _rest_from_high(self, now: float) -> None:
        """Holding the head up there is work for the motor: not for long, unless someone's there."""
        m = self.motion["tilt"]
        if m.target < config.TILT_HIGH or self.asleep or self.checking or not self.may_tilt() or self.needed() or (
                (self.enabled or self.attending) and now - self.last_seen < 5.0):
            self._up_at = 0.0
        elif not self._up_at:
            self._up_at = now
        elif now - self._up_at > config.TILT_UP_MAX_S:
            self._up_at = 0.0
            say(f"tilt: he has looked up at {m.target:.0f} for {config.TILT_UP_MAX_S:.0f} s with no one there: level")
            self.offset = (self.offset[0], 0.0)
            self._turn(None, 0.0)
            self._send(None, 0.0, None)

    # Called from main.py when it moves the head itself, so we stay in sync.
    def note_pose(self, pan: float | None = None, tilt: float | None = None, sure: bool = False,
                  judge: bool = True) -> None:
        """sure: it really went there, even if the neck is being left alone (asleep, the robot centers its head).
        judge: False for moves by hand and tests from outside: whether the head followed is theirs to say."""
        if self.tilt_locked and not self.checking and not sure:
            return                               # (it wasn't sent)
        if not (sure or self.may_tilt(tilt)):
            tilt = None
        if pan is not None:
            self._after = None               # (that isn't a turn to the face he was on)
        self.offset = (self.offset[0] if pan is None else 0.0, self.offset[1] if tilt is None else 0.0)
        self._turn(pan, tilt, sure)
        if not judge and self._move is not None:
            self._move.sure = False

    def lean(self, dpan: float, dtilt: float, home: bool = False) -> tuple[float, float] | None:
        """Body language: the head goes this far off where it's aimed. The pose to send, or None: not now (he's after
        someone walking, or waiting for the picture that shows his last turn). home: whatever he's doing."""
        now, mv = self.clock(), self._move
        if (self.enabled or self.attending) and not home and (self.walking or (
                mv is not None and now - mv.at < LAG_MAX_S)):
            return None
        if mv is not None and mv.sure and not home and abs(mv.want - mv.was) >= neck.STUCK_FROM \
                and now - mv.at < LAG_MAX_S:
            return None                      # (a big turn, whoever asked for it: first see whether he made it)
        if self._check is not None and not home:
            if self._check.low:
                return None                      # (it looks as if his last turn failed: a moment, to be sure)
            self._check = None
        if self.tilt_locked or self._rescue is not None or (now < self.stuck_until and not home):
            return None
        if not self.may_tilt():
            dtilt = self.offset[1]               # (that axis stays as it is)
        moves, self.offset = self.offset != (dpan, dtilt), (dpan, dtilt)
        if mv is not None and moves:         # what it measures won't be just that turn any more
            mv.sure, mv.before = False, None
        pose = self._offset(self.pan, self.tilt)
        self.motion["pan"].set_target(pose[0], now)
        self._aim_tilt(pose[1], now)
        return pose

    def _offset(self, pan: float | None, tilt: float | None) -> tuple[float | None, float | None]:
        lo, hi = config.TRACK_TILT_MIN, config.TRACK_TILT_MAX
        return (None if pan is None else round(config.pan_in(pan + self.offset[0]), 1),
                None if tilt is None else round(max(lo, min(hi, tilt + self.offset[1])), 1))

    def _send(self, pan: float | None, tilt: float | None, tracking: bool | None) -> None:
        if self.tilt_locked:
            return
        self.on_pose(*self._offset(pan, tilt if self.may_tilt() else None), tracking)

    def _turn(self, pan: float | None = None, tilt: float | None = None, sure: bool = False) -> None:
        """Aim there (body language's offset comes on top)."""
        now, self._again = self.clock(), None
        if pan is not None:
            self.home_from = None
        if not (sure or self.may_tilt(tilt)):
            tilt = None
        real_pan, real_tilt = self._offset(pan, tilt)
        self._chase = self._check = None
        self._walk = Walk()
        p, t = self.motion["pan"], self.motion["tilt"]
        for m in (p, t):
            m.advance(now)
        was, tilted, before = p.head, t.pos, self.pan
        if pan is not None:
            self.pan = pan
            p.set_target(real_pan, now)
        if tilt is not None:
            self.tilt = tilt
            self._aim_tilt(real_tilt, now)
        size = max(abs(p.target_head() - was), abs(t.target - tilted))
        pending = self._move
        if size >= 4.0:
            fresh = now - self.view.at < 2.0
            # (sent while the turn before was still on its way: no picture shows where this one began, so it's not judged)
            self._move = Move(self.view.gray if fresh else None, fresh and self.view.still and (self._seen_it or self._dated) and
                              not self.asleep and (pending is None or pending.changed > 0),
                              was, p.target_head(), before, abs(t.target - tilted) < 4.0, at=now, tilted=(tilted, t.target))
        elif pending is not None and size > 0:
            pending.sure = False             # it goes somewhere else now

    def turn_failed(self) -> bool | None:
        """Did the last turn fail? None: the pictures haven't shown it yet."""
        return None if self._move is not None else self.clock() < self.stuck_until

    def _settled(self, gray, seen_at: float, rested: bool, now: float, taken: float | None = None) -> bool:
        """Has the head come to rest in the picture too, after its last turn? taken: when this one was, if the robot says."""
        mv = self._move
        if mv is None:
            return rested
        if rested and not mv.rested:
            mv.rested = seen_at
        waited = seen_at - mv.rested if mv.rested else 0.0
        mv.seen += bool(rested)
        if self.asleep:
            mv.sure = False
        if taken is not None:
            return self._settled_dated(mv, gray, rested, waited, taken, now)
        lag_max = LAG_MAX_S
        if not mv.changed:
            alike = self.same(mv.before, gray)
            if alike:
                # A small turn may all go into the play, so that nothing changes: that costs only as long as the
                # pictures have lately been late. Being wrong is worth one small turn; the
                # second in a row gets the full wait.
                small = not self._unmoved and mv.level and abs(mv.want - mv.was) < 16
                if not mv.rested or waited < (min(LAG_MAX_S, max(0.3, 2 * max(self._lags))) if small else lag_max):
                    return False
                if mv.sure and not mv.level and mv.seen < TILT_PICTURES:
                    return False
                self._move, self._seen_it = None, True
                if self._clear(mv.before, gray) is not None:     # (a plain wall is no proof)
                    self._check_tilt(mv, 0.0 if mv.up is None else mv.up, now)
                    self._did_not_turn(mv, 0.0, now)
                return True
            if alike is None and mv.before is not None:      # too dark or bare to tell: a good while is all there is
                if waited < 1.5:
                    return False
                self._move, self._seen_it = None, False
                return True
            mv.changed = seen_at
            if mv.before is not None and mv.rested:
                self._lags.append(waited)
        still = self.same(mv.last, gray) if mv.last is not None else False
        if rested and still is False and mv.last is not None:      # (someone moving in front of him changes the picture too)
            across, up = self.measure(mv.last, gray), self.tilted(mv.last, gray)
            still = across is not None and up is not None and max(abs(across), abs(up)) < 1.0
        mv.last = gray
        if not rested:
            return False
        want = mv.want - mv.was
        real = self.measure(mv.before, gray) if mv.sure and abs(want) >= neck.STUCK_FROM else None
        if not still:            # someone's moving in it, or it's a late one from the middle of the turn
            if waited < (lag_max / 2 if real is None else lag_max) and (
                    real is None or abs(real - want) > 8 or seen_at - mv.changed < 0.8):
                return False
        if real is not None and abs(real) < 5 and waited < lag_max:
            up = self.tilted(mv.before, gray)
            if up is not None and abs(up) >= 4.0:
                mv.up = up
            mv.before, mv.changed = gray, 0.0      # something else changed (a late picture of the turn before this)
            return False
        partly = real is not None and neck.stuck(want, real) and abs(real) >= 5
        if partly and waited < lag_max / 2:
            return False         # (a late picture from the middle of the turn looks like this)
        tilt = mv.tilted[1] - mv.tilted[0]
        up = self.tilted(mv.before, gray) if mv.sure and abs(tilt) >= 4.0 else None
        due = self._tilt_due(mv.tilted[0], tilt)
        if up is not None and due >= TILT_CHECK_DEG and up * math.copysign(1, tilt) < 0.4 * due:
            mv.low += 1          # (the same for a tilt: it isn't called a failure before the pictures must be up to date)
            if waited < lag_max or mv.low < TILT_PICTURES:
                return False
        else:
            mv.low = 0
        self._move, self._unmoved, self._seen_it = None, 0, mv.before is not None
        self._good_pan = self.pan
        short = real is not None and neck.stuck(want, real)
        if (short or mv.low) and (clear := self._clear(mv.before, gray)) is None:
            return True                      # (that may be someone walking by)
        elif short or mv.low:
            real, up = clear[0] if real is not None else None, clear[1] if up is not None else None
        if up is not None:
            self._check_tilt(mv, up, now)
        if self.judging and real is not None and not (mv.walked and partly):
            if neck.stuck(want, real) and (abs(real) < 5 or real * want > 0):    # (the other way: a wrong reading)
                self._did_not_turn(mv, real, now)
            elif real * want > 0:
                self._turn_worked(mv)
        return True

    def _settled_dated(self, mv: Move, gray, rested: bool, waited: float, taken: float, now: float) -> bool:
        """The same when the robot says how old its pictures are: one taken after the head came to rest is good at once,
        unless it shows just what he saw before the turn. Whether he got all the way there is found out while he goes on
        (_judge)."""
        alike = self.same(mv.before, gray) if mv.before is not None else None
        if taken > mv.at + 0.1 and alike is False and not mv.roamed:
            across = self.measure(mv.before, gray)       # (someone passing by changes the picture, but not the room)
            mv.roamed = across is None or abs(across) >= 8
        if not rested:
            return False
        if alike and (mv.sure or waited < 0.3):
            small = not self._unmoved and mv.level and abs(mv.want - mv.was) < 16      # (it may all go into the play)
            if waited < (0.3 if small else DATED_LAG_S):
                return False
            if mv.roamed:                    # he did turn, and ended where he had been: he was there all along, then
                say(f"neck: he was at {self.pan:.0f} already, not at {mv.pan:.0f}")
                self._move, self._seen_it, self._good_pan = None, True, self.pan
                return True
            if small:
                self._move, self._seen_it = None, True
                self._did_not_turn(mv, 0.0, now)
                return True
            if self._judge(mv, gray, now) is None and len(mv.values) < JUDGE_MAX:
                return False
            self._move, self._seen_it = None, True
            return True
        self._move, self._unmoved, self._seen_it, mv.good = None, 0, True, self._good_pan
        if not mv.walked or alike is False:
            self._good_pan = self.pan
        if mv.sure and mv.before is not None and max(abs(mv.want - mv.was), abs(mv.tilted[1] - mv.tilted[0])) >= 4.0:
            self._check = mv
            self._judge(mv, gray, now)
        return True

    def _clear(self, before, gray, people: bool = True) -> tuple[float, float] | None:
        """How far he turned and tilted, if the room itself shows it beyond doubt. (People are only left out of the newer
        picture: what's missing in one can't be matched with the other.)"""
        boxes = self.bodies(self._img) if people and self.bodies is not None and self._img is not None else []
        return self.clearly(before, gray, boxes)

    def _judge(self, mv: Move, gray, now: float) -> bool | None:
        """One more picture from after that turn: did he get there? None: not known (yet). It takes pictures that agree to
        call it a failure; if they don't, it never is."""
        want, tilt = mv.want - mv.was, mv.tilted[1] - mv.tilted[0]
        if mv.last is gray:
            return None                                  # (this one has been looked at)
        mv.last = gray
        if not self.judging or not mv.sure or (abs(want) < neck.STUCK_FROM and abs(tilt) < 4.0):
            self._check = None
            return True
        turned = abs(want) >= neck.STUCK_FROM

        def good(c) -> bool:
            due = self._tilt_due(*mv.tilted[:1], tilt)
            return (not turned or (not neck.stuck(want, c[0]) and c[0] * want > 0)) and (
                due < TILT_CHECK_DEG or c[1] * math.copysign(1, tilt) >= 0.4 * due)
        got = self._clear(mv.before, gray, people=False)
        if got is not None and not good(got):
            got = self._clear(mv.before, gray)           # (150 ms, so only then)
            if got is not None and not good(got) and not self._proven(mv, now):
                if now - mv.at < PROOF_MAX_S:
                    return None                          # (an old picture would show just that)
                self._check = None
                self._tell(mv, "it looks as if the head didn't turn, but the pictures may be old ones")
                return True
            mv.low += got is not None and not good(got)
        mv.values.append(got)
        if got is None and turned and abs(want) > 35 and len(mv.values) == 2 and np.ndim(gray) == 2 \
                and self.elsewhere(mv.before, gray):
            self._check = None                           # another part of the room: that's a big turn
            self._turn_worked(mv)
            return True
        known = [v for v in mv.values if v is not None]
        if got is not None and good(got) and len(known) == 1:
            self._check = None                           # (the usual end of it, with the first picture)
            if turned:
                self._turn_worked(mv)
            self._check_tilt(mv, got[1], now)
            return True
        if len(known) >= JUDGE_AGREE:
            last = known[-JUDGE_AGREE:]
            if all(max(v[i] for v in last) - min(v[i] for v in last) <= 3.0 for i in (0, 1)):
                self._check = None
                across, up = (sorted(v[i] for v in last)[JUDGE_AGREE // 2] for i in (0, 1))
                self._check_tilt(mv, up, now)
                if not turned:
                    return True
                if neck.stuck(want, across) and (abs(across) < 5 or (across * want > 0 and not mv.walked)):
                    if mv.good is not None:
                        self._good_pan = mv.good
                    self._did_not_turn(mv, across, now)
                    return False
                return True
        if len(mv.values) >= JUDGE_MAX:
            self._check = None                           # can't tell
            self._tell(mv, "the pictures don't overlap, or don't tell")
        return None

    def _proven(self, mv: Move, now: float) -> bool:
        """Was this picture surely taken since the head came to rest? (The robot says how old it was when it was sent, but
        not how long it was on its way.)"""
        if self.ask_proof is None:
            return True
        asked, answered = self.proof
        if asked > mv.at and self._had[0] != mv.at:
            self._had = mv.at, answered      # a ping after the order came back: by then the robot had the order, too
        far = self.motion["pan"]
        there = self._had[1] + abs(mv.want - mv.was) / far.speed + far.speed / far.accel + 0.3
        if self._had[0] == mv.at and asked - self._late >= there and self._prev_at > answered:
            return True                      # (nor was it on its way, if the order came late)
        if self._had[0] == mv.at and now < there + self._late:
            return False
        if now - self._proof_at > (1.5 if answered < self._proof_at else 0.0):
            self._proof_at = now
            self.ask_proof()
        return False

    def _tell(self, mv: Move, how: str) -> None:
        """A big turn is over: for the log, so that those that fail can be compared with those that don't."""
        if abs(mv.want - mv.was) >= TELL_DEG and not mv.walked:
            say(f"neck: head {mv.was:.0f} to {mv.want:.0f}: {how} ({self.clock() - mv.at:.1f} s after the order); "
                f"{self.orders.tell(mv.at)}")

    def _turn_worked(self, mv: Move) -> None:
        self.unsure = None       # (the servo goes to an angle, not by one: now he's where he was sent)
        self.fails.clear()
        self._tell(mv, "turned")
        side = self._jam[0]
        if side and max(side * mv.was, side * mv.want) >= neck.STUCK_FROM:
            self._jam = (0, 0.0, 0.0)
            say("neck: turns on that side work again: no limit there any more")

    @staticmethod
    def _tilt_due(start: float, want: float) -> float:
        """How far a tilt of `want` from there should at least go (deg): high up, the way down begins with play."""
        return max(0.0, abs(want) - (config.TILT_HIGH_PLAY if start >= config.TILT_HIGH and want < 0 else 0.0))

    def _check_tilt(self, mv: Move, real: float | None, now: float) -> None:
        """Did it tilt too? It may slip, or fall back (firmware config.h, TILT_RELAX): then a face stays just as far
        below or above him whatever he does, and he'd end up at the end of his range."""
        want = mv.tilted[1] - mv.tilted[0]
        if real is None or not self.judging or not mv.sure or abs(want) < 4.0 or not self.may_tilt():
            return
        if self.asleep or mv.gap:
            self._tilt_run = (0.0, 0.0, 0.0)
            return
        start, before_that, came = self._tilt_run
        if before_that * want <= 0:
            start, before_that, came = mv.tilted[0], 0.0, 0.0
        want, real = want + before_that, real + came      # (small tilts one after the other count together)
        self._tilt_run = (start, want, real)
        due = self._tilt_due(start, want)
        if due < TILT_CHECK_DEG:
            return
        self._tilt_run = (0.0, 0.0, 0.0)
        if real * math.copysign(1, want) >= 0.4 * due:
            self._tilt_fails = 0
            return
        self._tilt_fails += 1
        what = f"tilt: sent from {start:.0f} to {mv.tilted[1]:.0f}, but the camera saw it tilt {real:+.0f}. "
        if self._tilt_fails < 2:
            # Never back to where it came from: that may be up, and he may be down already. Level, in one move (high
            # up, small ones get lost), then the rest.
            say(what + f"Failure 1: level, again once the servo has let go, then no tilting for "
                f"{config.TILT_REST_S:.0f} s")
            self._free(None, 0.0, now)           # (level, and once more when the servo has let go)
            self._rescue.want = 0.0
            return
        say(what + "Failure 2: his head goes level once and is left alone until a tilt check passes")
        self.lock_tilt()

    def _did_not_turn(self, mv: Move, real: float, now: float) -> None:
        """The pictures say the head stayed behind."""
        want = mv.want - mv.was
        if not self.judging or not mv.sure or abs(want) < 5.0:
            return
        if self.unsure is not None and abs(real) < 5 and abs(mv.want - self.unsure) < 25:
            # Nobody saw him come back from there, now he was sent there and nothing moved: he was there all along.
            say(f"neck: he was at about {self.unsure:.0f} already: he never came back to the middle")
            self.unsure, self._good_pan, self._move, self._unmoved = None, self.pan, None, 0
            return
        here = self.where(self._gray) if abs(want) >= neck.STUCK_FROM else None
        if here is not None:
            say(f"neck: going by what he remembers of the room his head is at about {here:.0f}")
            if abs(here - mv.want) < 15:     # two witnesses, and they don't agree: that's no failure
                self._tell(mv, "the room says he's there")
                return
        if abs(want) < 16.0:              # it may all have gone into the play, once
            self._unmoved += 1
            if self._unmoved < 2:
                return
        self._unmoved = 0
        self.fails = [t for t in self.fails if now - t < IN_A_ROW_S] + [now]
        # Back to where it really is, so the motor doesn't push and the angles are true again. The robot thinks that its
        # head got there, so it works its way back first, and lets go only after that: the rest begins then.
        away = self.unsure is not None and abs(real) < 5     # (never seen to have come back from there: he's still there)
        back, meant = config.pan_in(self.unsure) if away else self._good_pan if abs(real) < 5 else round(
            config.pan_in(mv.was + real - self.offset[0]), 1), self.pan
        rest = max(RESTS[min(len(self.fails), len(RESTS)) - 1],
                   self._way_back(back) + LETS_GO_S + OFF_S)
        self.stuck_until, again = now + rest, None
        self._off_until = now + self._way_back(back) + LETS_GO_S + OFF_S
        face = self._after
        say(f"neck: sent from {mv.pan:.0f} to {self.pan:.0f} (head {mv.was:.0f} to {mv.want:.0f}), but the camera saw "
              f"it turn {real:.0f}" + (f"; the face was {face[0]:+.0f} deg across, {face[1]:+.0f} up" if face else "")
              + f". Failure {len(self.fails)}: resting it {rest:.0f} s")
        self._tell(mv, self.orders.verdict(mv.at, mv.pan, self.pan + self.offset[0]))
        if len(self.fails) >= config.PAN_JAM_FAILS and abs(mv.was) >= config.PAN_JAM_FROM and mv.was * want < 0 \
                and abs(real) < 0.4 * abs(want):
            side = 1 if mv.was > 0 else -1       # it doesn't come back from out there: not that far again for a while
            self._jam = (side, side * (abs(mv.was) - config.PAN_JAM_LESS), now + config.PAN_JAM_S)
            say(f"neck: no further than {self._jam[1]:.0f} on that side for {config.PAN_JAM_S / 60:.0f} minutes, or until "
                "he's called")
        elif len(self.fails) == 1 and abs(mv.was) >= config.PAN_JAM_FROM and mv.was * want < 0:
            again = meant                    # (on the way back from far out: once more when the servo has let go)
        self._turn(back)
        self._move, self._good_pan = None, back
        self._send(back, None, None)
        if again is not None:
            self._again = (self.stuck_until + 0.1, again, back)

    def _way_back(self, pan: float) -> float:
        """Seconds that the robot takes to get there."""
        m = self.motion["pan"]
        far, full = abs(pan + self.offset[0] - m.pos), m.speed ** 2 / m.accel
        return 2 * math.sqrt(far / m.accel) if far < full else far / m.speed + m.speed / m.accel

    def leave_it(self) -> None:
        """Whoever sent that turn tries again themselves."""
        self._again = None

    def _once_more(self, now: float) -> None:
        """The turn that failed, again after its rest, if nothing else has turned the head since."""
        if self._again is None or now < self._again[0]:
            return
        (_, pan, back), self._again = self._again, None
        if abs(self.pan - back) < 1 and not (self.asleep or self.eager or self.checking or self.tilt_locked):
            say(f"neck: once more from {back:.0f} to {pan:.0f}")
            self._turn(pan)
            self._send(pan, None, None)

    def called(self) -> bool:
        """Someone said his name: may the neck be tried, even if it was resting? Yes, but not before the motor has been off
        for OFF_S: whoever turns him waits for stuck_until."""
        now = self.clock()
        if self.tilt_locked:
            return False
        self._jam = (0, 0.0, 0.0)
        if now >= self.stuck_until:
            return True
        if len(self.fails) < len(RESTS) or now - self.fails[-1] >= TRY_AGAIN_S:
            self.stuck_until = min(self.stuck_until, self._off_until)
            return True
        return False

    def _detector(self, w: int, h: int):
        if self._det is None or self._size != (w, h):
            self._det = cv2.FaceDetectorYN.create(str(MODEL), "", (w, h), score_threshold=0.6)
            self._size = (w, h)
        return self._det

    def _far_faces(self, img, w: int, h: int):
        """Someone across the room is 8 to 12 pixels of face, which the detector mostly misses: at twice the size it finds
        them (sample photos, 2026-12-30: 10 pixels, dim: 6 of 36 before, 30 so). Takes some 40 ms."""
        big = cv2.resize(img, (2 * w, 2 * h), interpolation=cv2.INTER_CUBIC)
        if self._far is None or self._far[0] != (w, h):
            self._far = (w, h), cv2.FaceDetectorYN.create(str(MODEL), "", (2 * w, 2 * h), score_threshold=0.7)
        _, rows = self._far[1].detect(big)
        if rows is None:
            return []
        rows = rows.copy()
        rows[:, :14] /= 2
        return rows

    def came_home(self, before, start: float, gray) -> bool | None:
        """He was turned that far when `before` was taken, and then sent to the middle: is he there? None: can't tell."""
        if before is None:
            return None
        alike = self.same(before, gray)
        if alike:
            return False
        real = (self._clear(before, gray) or (None,))[0]
        if real is not None:
            return real * -math.copysign(1, start) >= 0.5 * abs(start)
        across, up = self.measure(before, gray), self.tilted(before, gray)
        if across is not None and abs(across) < 4 and up is not None and abs(up) < 10:
            return False             # (people who move fill most of the picture, but what is left of the room is where it was)
        # Nothing in common: that's a big turn, if it isn't the light that changed.
        return True if alike is False and abs(start) > 35 and self.elsewhere(before, gray) else None

    def put(self, pan: float) -> None:
        """The head is really there, whatever it was told."""
        m, now = self.motion["pan"], self.clock()
        m.advance(now)
        m.pos = m.target = m.head = self.pan = self._good_pan = pan
        m.vel = 0.0
        self.unsure = None
        self.offset, self._move = (0.0, self.offset[1]), None

    def _check_home(self, gray, rested: bool) -> None:
        """Awake again, and nobody saw whether he had come back to the middle: does he still see what he saw before?"""
        if self.home_from is None or self.asleep or not rested:
            return
        (before, start), self.home_from = self.home_from, None
        home = self.came_home(before, start, gray)
        if home:
            self.unsure = None
        if home is False:
            say(f"neck: he never came back to the middle before he slept: he's still at about {start:.0f}")
            self.put(start)

    def _run(self) -> None:
        seq = -1
        while True:
            self._free_step(self.clock())
            old, seq = seq, self.eyes.wait_for_new(seq, timeout=STEP_S if self.walking else 1.0)
            if seq == old and self.walking:
                self._aim_ahead(time.time())
                continue
            jpeg, seen_at, taken_at = self.eyes.jpeg, self.eyes.frame_at, getattr(self.eyes, "taken_at", None)
            self._stale = getattr(self.eyes, "stale", False)
            if not jpeg:
                continue
            img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                continue
            h, w = img.shape[:2]
            now = time.time()
            people = self.people
            self._sharp_still(now)
            following = self.enabled or self.attending
            look = people is not None and (people.wants_look(now) or (   # who's there: twice a second, following or not
                (self.eager or self.walking) and people.enabled and people.ready))
            rows = None
            if following or look or self.eager:
                _, rows = self._detector(w, h).detect(img)
                rows = rows if rows is not None else []
                self.turned.append((now, len(rows) > 0, any(turned_here(r) for r in rows), [nose_off(r) for r in rows]))
            if rows is not None and not len(rows) and (self.eager or (following and now - self.last_seen < FAR_S)):
                rows = self._far_faces(img, w, h)        # (only for turning to them: `turned` stays as it is)
            looked = False
            if look:
                try:
                    people.see(img, rows, now)
                    looked = True
                except Exception as e:  # never let recognition stop the head following you
                    say(f"face recognition: {e}")
            boxes = [tuple(int(v) for v in r[:4]) for r in (rows if rows is not None else [])]
            names = {box: name for box, name in people.labels if name != "?"} if looked else {}
            try:
                face = self.observe([(b, names.get(b)) for b in boxes], w, h, cv2.cvtColor(img, cv2.COLOR_BGR2GRAY),
                                    now, seen_at or now, looked, img, taken_at)
            except Exception as e:      # one odd picture mustn't end this thread
                say(f"tracker: {e}")
                face = None
            self.eyes.publish(self._annotate(img, face, w, h))

    def _sharp_still(self, now: float) -> None:
        """A still has come from the robot: who's in it, and where they are."""
        got = self.closer.take()
        if got is None or self.people is None or not (self.people.enabled and self.people.ready):
            return
        try:
            img = cv2.imdecode(np.frombuffer(upright(got[0]), np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                return
            h, w = img.shape[:2]
            found = self.people.sharp(img)
            pan, tilt = self.motion["pan"], self.motion["tilt"]
            boxes = [tuple(int(v) for v in row[:4]) for row, _ in found]
            faces = [self._face(b, w, h, pan.head, tilt.head) for b in boxes]
            facing = [turned_here(row) for row, _ in found]
            rested = not self.walking and pan.rested(got[1] - STILL_S) and tilt.rested(got[1] - STILL_S)
            if rested:           # (else he knows who's there, but not which one is where)
                cutouts = self.closer.told([(f, c, to) for f, (_, c), to in zip(faces, found, facing)], now, got[2])
            else:
                cutouts = [[c] if c is not None else [] for _, c in found]
            who = [(*self.people.whose(c), len(c)) if c else (None, -1.0, -1.0, None, 0) for c in cutouts]
            sizes = [min(b[2:]) for b in boxes]
            self.people.still([(n, score, second, px, f, to) for (n, score, second, f, k), px, to
                               in zip(who, sizes, facing) if k], len(found), now)
            if rested:
                self.closer.judged(faces, [(n, k > 0 and nobody(score, px, to)) for (n, score, _, _, k), px, to
                                           in zip(who, sizes, facing)], now)
                known = [f for f, (n, *_) in zip(faces, who) if n]
                for f, (n, *_) in zip(faces, who):
                    f.name = n
                if known:
                    small = 1.0 if self.view.gray is None else self.view.gray.shape[1] / w      # (as in a small picture)
                    best = max(known, key=lambda f: f.box[2] * f.box[3])
                    best.box = tuple(int(v * small) for v in best.box)
                    self.recognized = now, best
            self._whom_it_showed(got[1], boxes, [n for n, *_ in who], w, h, rested, img, now)
            say(f"closer look ({w}x{h}, light {img.mean():.0f}): " + (", ".join(
                f"{n or 'can not tell'} ({score:.2f}, {px} px, {'facing' if to else 'turned away'}, {k} together)"
                for (n, score, _, _, k), px, to in zip(who, sizes, facing)) or "no face"))
        except Exception as e:   # never let recognition stop the head following you
            say(f"closer look: {e}")

    @staticmethod
    def _face(box, w: int, h: int, pan: float, tilt: float, name: str | None = None) -> Face:
        """A box in a picture taken with the head there, as a direction in the room."""
        x, y, fw, fh = box
        off_pan = float(neck.bearing(x + fw / 2, w, neck.pan_fov())) * config.TRACK_PAN_SIGN
        off_tilt = -float(neck.bearing(y + fh / 2, h, neck.tilt_fov())) * config.TRACK_TILT_SIGN
        return Face(box, pan + off_pan, tilt + off_tilt, off_pan, off_tilt, name)

    def _whom_it_showed(self, came: float, boxes: list, names: list, w: int, h: int, rested: bool, img, now: float) -> None:
        """Everyone he knows in a still, each where they are in the room, also if his head has turned since or had just
        arrived: then by where it was when the still was taken."""
        if not any(names) or self.walking:
            return
        pose = (self.motion["pan"].head, self.motion["tilt"].head) if rested else self._pose_of(came, img)
        if pose is None:
            say("closer look: his head was turning then, so he can't tell where that was")
            return
        small = 1.0 if self.view.gray is None else self.view.gray.shape[1] / w
        known = [self._face(b, w, h, *pose, n) for b, n in zip(boxes, names) if n]
        for f in known:
            f.box = tuple(int(v * small) for v in f.box)
        known.sort(key=lambda f: -f.box[2] * f.box[3])
        self.in_still = now, known
        if not rested:
            self.recognized = now, known[0]
            say(f"closer look: taken with his head at {pose[0]:.0f}, so {known[0].name} is at about {known[0].pan:.0f}")

    def _pose_of(self, came: float, img) -> tuple[float, float] | None:
        """Where his head was for a still that came at `came`: where it stood still between the asking and the sending (a face
        he can recognize isn't from a moving head). Two places: the one that looks like it, by the room. None: no telling."""
        asked = max((t for t in list(self.closer._asks) if t <= came), default=came - STILL_MOST_S)
        begin, end = max(asked + STILL_TAKES_S, came - STILL_MOST_S), came - STILL_SENT_S
        pan, tilt = self.motion["pan"], self.motion["tilt"]
        places: list[tuple[float, float]] = []
        for t in np.arange(begin, end, 0.04):
            if pan.at(t) != pan.at(t - 0.06) or tilt.at(t) != tilt.at(t - 0.06):
                continue
            at = pan.head_at(t), tilt.head_at(t)
            if all(math.dist(at, p) > 5 for p in places):
                places.append(at)
        if len(places) > 1 and self.view.gray is not None:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            here = self.where(cv2.resize(gray, self.view.gray.shape[::-1], interpolation=cv2.INTER_AREA))
            places = [p for p in places if here is not None and abs(p[0] - here) < 12]
        return places[0] if len(places) == 1 else None

    def observe(self, boxes: list, w: int, h: int, gray, now: float, seen_at: float, looked: bool,
                img=None, taken_at: float | None = None):
        """One picture: its faces as (box, name or None). Updates the view, and turns the head if it's following.
        Returns the box it follows, if any. taken_at: the robot says when it took the picture (at the earliest: it
        can't know how long the WiFi held it back)."""
        late, self._dated = config.TRACK_LATENCY_S, taken_at is not None
        if taken_at is not None:
            late = max(0.25, seen_at - taken_at + WIFI_S)
        self._late, self._gray = late, gray
        if seen_at - self._prev_at > LATE_GAP_S:
            self._late_until = seen_at + LATE_SKIP_S
            if self._move is not None:
                self._move.gap = True
        self._prev_at = seen_at
        for m in self.motion.values():
            m.advance(now)
        rested = seen_at >= self._late_until and all(m.rested(seen_at - late - 0.1)
                                                     for m in self.motion.values())
        self._check_home(gray, rested)
        if self.walking:
            still, taken = False, seen_at - late          # the head as it was when this was taken
            head = {axis: m.head_at(taken) for axis, m in self.motion.items()}
        else:
            still = self._settled(gray, seen_at, rested, now, None if taken_at is None else seen_at - late)
            head = {axis: m.head if still or rested else m.head_at(seen_at - late) for axis, m in self.motion.items()}
        self._img, self._taken = img, seen_at - late
        if self._check is not None and rested and still and self._move is None:
            self._judge(self._check, gray, now)
        self._watch_down(gray, seen_at, rested, now)
        self._free_step(now, gray, seen_at, rested, taken_at is not None)
        self._rest_from_high(now)
        self._once_more(now)
        if boxes:
            self.seen_faces = (now, [box for box, _ in boxes])
        faces = [self._face(box, w, h, head["pan"], head["tilt"], name) for box, name in boxes]
        if not self.walking and self.people is not None and self.people.ready:
            facing = bool(self.turned) and self.turned[-1][0] == now and self.turned[-1][2]
            self.closer.look(faces, rested and still, facing, now)
        before, earlier = self.view.gray, self.view.faces
        if len(faces) > 1:
            self._crowd_at = now
        if rested and not self.walking:
            self._spots.extend((seen_at - late, f.pan) for f in faces)
        self.view = View(self.view.seq + 1, seen_at, still, looked, faces, gray, img,
                         0.0 if self._stale else seen_at - late)
        if not (self.enabled or self.attending):
            self.face, self._chase = None, None
            return None
        if self.walking:
            return self._follow_walk(faces, head, before, gray, img, w, h, taken, seen_at, now)

        def glimpse(f: Face) -> None:
            self._glimpses.append((now, self.motion["pan"].head_at(seen_at - late) + f.off_pan * config.TRACK_PAN_SIGN))
        target = self._pick(faces, now, still)
        self.face = target.box if target else None
        if target is not None:
            self.last_seen = now
            if target.name:
                self.known_at = now
                if self.attending and not self.enabled and self.who is None:
                    self.who, self.guess = target.name, None       # now he can tell who it is
            self._body_turns = 0
            self._face_at = now
            self._height = target.box[3]
            glimpse(target)
            self._lost_reported = False
            self.tracking = True
            if still:
                self._where, self._where_at = (target.pan, target.tilt), now
                self.last_spot = (target.pan, target.tilt, now)
                self._left = self._empty = 0
                mv = self._check
                if mv is not None and not mv.low and abs(mv.want - mv.was) >= neck.STUCK_FROM and self._after is not None \
                        and abs(self._after[0]) >= 15 and abs(target.off_pan) < 0.4 * abs(self._after[0]):
                    self._check = None       # he turned to them, and there they are
                    self._turn_worked(mv)
                if not self._walks_off(target, earlier, before, gray, seen_at - late, now):
                    self._steer(target, now)
            elif rested and self._walks_off(target, earlier, before, gray, seen_at - late, now, sure=False):
                pass             # (the room stood still in these pictures, so it's really them moving)
            else:                # (one of the two pictures that have to agree)
                self._ready, self._offs = 1, (target.off_pan, target.off_tilt)
        elif self.tracking and still:
            body = self._body(img, w, h, now)
            if body is not None:         # not lost while their body's there: they've only turned away
                glimpse(body)
                self._left = 0
                self.last_seen = now
                if not self._walks_off(body, [], before, gray, seen_at - late, now):
                    self._by_body(body, now)
            elif self._left or self._slipped_out(now):
                self._look_after(now)
            else:
                self._lost(now)
        elif self.tracking:
            body = self._body(img, w, h, now) if self.lively(now) else None      # (they may be setting off again)
            if body is not None:
                glimpse(body)
                if rested:
                    self._walks_off(body, earlier, before, gray, seen_at - late, now, sure=False)
            else:
                self._lost(now)
        return self.face

    def _lost(self, now: float) -> None:
        """No one for a while: stop following; the head stays where it is."""
        if now - self.last_seen > config.TRACK_LOST_SECONDS:
            self.tracking = False
            self._where = None
            if not self._lost_reported:
                self._lost_reported = True
                self.on_pose(None, None, False)

    # ── someone walking ─────────────────────────────────────────────────────

    @property
    def walking(self) -> bool:
        return self._chase is not None

    def lively(self, now: float) -> bool:
        """They're walking about, or were just now: worth more pictures a second (main.py)."""
        return self.walking or now - self._walked_at < LIVELY_S or now - self._moved_on < LIVELY_S / 2

    def _may_turn(self, now: float) -> bool:
        return not self.tilt_locked and now >= max(self.stuck_until, self._calm_until) and (self.enabled or self.free())

    def _walks_off(self, face: Face, earlier: list[Face], before, gray, taken: float, now: float,
                   sure: bool = True) -> bool:
        """The head is at rest: does this picture show that they're walking? Then start following them."""
        walk = self._walk
        if walk.last is not None and (taken - walk.last[0] > 0.8
                                      or abs(face.pan - walk.last[1]) > 25):
            self._walk = walk = Walk()
        walk.add(taken, face.pan)
        walk.trim()
        speed = walk.speed()
        enough = START_DEG if speed * face.off_pan > 0 else 1.6 * START_DEG      # (coming back to the middle: no hurry)
        if len(walk.seen) < 2 or abs(speed) < START_SPEED or abs(walk.moved()) < enough or not walk.steady() \
                or not self._may_turn(now) or (self._check is not None and self._check.low):
            return False
        if len(walk.seen) == 2 and (abs(walk.moved()) > 20 or any(abs(f.pan - face.pan) < 4 for f in earlier)):
            self._walk = Walk()              # that's not them walking: it's another face, which was there already
            return False
        # Two people, each missed in some pictures, look like one who jumps. One jump isn't a walk, then.
        if (now - self._crowd_at < CROWD_S or len(walk.seen) > 2
                or any(abs(pan - face.pan) < 6 for t, pan in self._spots if t < walk.seen[0][0] - 0.05)) and not walk.even():
            return False
        # A late picture of his own turn looks the same, except that the whole room moves with them.
        room = self.measure(before, gray)
        if (room is None and (len(walk.seen) < 3 or not sure)) or (room is not None and abs(room) > 2.0):
            if room is not None:
                self._walk = Walk()
            return False
        say(f"tracking: {face.name or 'someone'} is walking to his {'right' if speed > 0 else 'left'}, "
              f"{abs(speed):.0f} deg/s, now {face.off_pan:+.0f} deg across: following from pan {self.pan:.0f}")
        self._chase = Chase(now, gray, self.motion["pan"].head, self.pan, now, tilt=self.motion["tilt"].pos, off=face.off_pan)
        self._ready = 0
        self._aim_ahead(now, face.tilt)
        return True

    def _follow_walk(self, faces: list[Face], head: dict, before, gray, img, w: int, h: int, taken: float, seen_at: float,
                     now: float):
        """A picture taken while following someone who's walking."""
        chase, walk = self._chase, self._walk
        if not self._may_turn(now):
            self._end_walk(now)
            return None
        if abs(head["pan"] - chase.was) > 15 and self.same(chase.before, gray):
            self._end_walk(now)              # the head should have turned, and the picture is the same: is it stuck?
            return None
        guess = walk.at(taken)
        found = next((f for f in faces if self.who and f.name == self.who), None)
        if found is None:
            near = [f for f in faces if not (self.who and f.name) and abs(f.pan - guess) < 18]
            found = min(near, key=lambda f: abs(f.pan - guess), default=None)
        if found is None and self.bodies is not None and seen_at >= self._late_until:
            near = []                        # (walking, people don't look at him)
            for box in self.bodies(img):
                right, up = bodies.head_from(box, w, h)
                near.append(Face(box, head["pan"] + right * config.TRACK_PAN_SIGN,
                                 head["tilt"] + up * config.TRACK_TILT_SIGN, right, up))
            found = min((f for f in near if abs(f.pan - guess) < 22), key=lambda f: abs(f.pan - guess), default=None)
        self.face = found.box if found else None
        if found is not None and seen_at >= self._late_until:
            chase.seen = self.last_seen = now
            if found.name:
                self.known_at = now
            if found in faces:
                self._face_at, self._height = now, found.box[3]
            if abs(found.pan - guess) > 25:  # (recognized somewhere else)
                walk.seen.clear()
            # His own turning is in those directions, and if the pictures are later than he thinks, someone who stands
            # still seems to walk along with him. The room behind them tells how far he really turned in between.
            room = self.measure(before, gray) if chase.off is not None else None
            x, _, across, _ = found.box
            if found not in faces and walk.last is not None and (x <= bodies.EDGE * w or x + across >= (
                    1 - bodies.EDGE) * w):       # half out of the picture, a body's middle isn't where it seems
                step = walk.speed() * (taken - walk.last[0])
            elif room is not None:
                step = room + (found.off_pan - chase.off) * config.TRACK_PAN_SIGN
            elif walk.last is not None:      # not known: no faster than they were
                step, before_that = found.pan - walk.last[1], walk.speed() * (taken - walk.last[0])
                step = max(min(0.0, before_that), min(max(0.0, before_that), step))
            else:
                step = None
            walk.add(taken, found.pan, step)
            chase.off = found.off_pan
            chase.trail.append((taken, found.pan))
            while taken - chase.trail[0][0] > 1.6:
                chase.trail.popleft()
            if taken - chase.trail[0][0] > 1.2 and abs(found.pan - chase.trail[0][1]) < STOP_SPEED * 1.2:
                self._end_walk(now)          # getting nowhere: he's going back and forth between two people
                return self.face
            self._where, self._where_at = (found.pan, found.tilt), now
            self.last_spot = (found.pan, found.tilt, now)
            if abs(walk.speed()) >= STOP_SPEED:
                chase.slow = 0.0
            elif not chase.slow:
                chase.slow = now
        else:
            chase.off = None
        if now - chase.seen > GONE_S or (chase.slow and now - chase.slow > 0.35):
            if now - chase.seen > GONE_S:
                self._left, self._going = (1 if walk.speed() > 0 else -1), abs(walk.speed())
                self._glimpses.append((chase.seen, walk.last[1]))
            self._end_walk(now)
        else:
            self._aim_ahead(now, found.tilt if found in faces else None)
        return self.face

    def _aim_ahead(self, now: float, tilt: float | None = None) -> None:
        """Turn toward where they should be by now."""
        chase, p, t = self._chase, self.motion["pan"], self.motion["tilt"]
        if chase is None or not (self.enabled or self.attending) or now - chase.sent < STEP_S * 0.7:
            return
        speed = self._walk.speed()
        pan = self._walk.at(now) + math.copysign(p.play / 2, speed)
        pan = round(self.pan_in(pan), 1)
        lo, hi = config.TRACK_TILT_MIN, config.TRACK_TILT_MAX
        lo, hi = max(lo, chase.tilt - TILT_CHECK_DEG), min(hi, chase.tilt + TILT_CHECK_DEG)    # (not checked till later)
        tilt = None if tilt is None or now < max(self._tilt_rest, self._tilt_calm) or abs(tilt - self.tilt) < config.TRACK_START / 2 else round(
            max(lo, min(hi, tilt)), 1)
        if abs(pan - self.pan) < 1.0:
            pan = None
        if pan is None and (tilt is None or tilt == self.tilt):
            return
        chase.sent = now
        for m in (p, t):
            m.advance(now)
        if pan is not None:
            self.pan = pan
            p.set_target(self._offset(pan, None)[0], now)
        if tilt is not None:
            self.tilt = tilt
            self._aim_tilt(self._offset(None, tilt)[1], now)
        self._send(pan, tilt, True)

    def _end_walk(self, now: float) -> None:
        """They've stopped, or he's lost them: back to looking with the head at rest."""
        chase, p = self._chase, self.motion["pan"]
        if chase is None:            # (something else took the head just now)
            return
        say(f"tracking: {'lost them' if self._left else 'they stopped'} after {now - chase.began:.1f} s, now at pan "
              f"{self.pan:.0f}")
        self._chase, self._walk, self._walked_at = None, Walk(), now
        self._empty, self._looks, self._left_at, self._after = 0, 0, 0.0, None
        self._turns.clear()
        self._move = Move(chase.before, True, chase.was, p.target_head(), chase.pan, True,
                          tilted=(chase.tilt, self.motion["tilt"].target), walked=True)

    def _look_after(self, now: float) -> bool:
        """They walked out of the picture: look further on that side, twice at most, then back where they were last."""
        self._empty += 1
        if self._empty < 2 or not self._may_turn(now):
            return True
        self._empty = 0
        head = self.motion["pan"].head
        if self._looks < 2 and self._left * head < self._left * self.reach()[self._left > 0] - 10:
            self._looks += 1
            fov, when, at, speed = neck.pan_fov(), *self._glimpses[-1], self._going
            ahead = abs(at - head) + speed * (now - when + 0.4)      # where they'd be by now, if that's known
            pan, self._left_at = head + self._left * max(0.4 * fov, min(0.75 * fov, ahead)), now
            say(f"tracking: they went out of the picture to his {'right' if self._left > 0 else 'left'}: looking there, "
                f"from pan {self.pan:.0f} to {self.pan_in(pan):.0f}")
        else:
            self._left = 0
            if self._where is None or not self._left_at:
                return False
            pan = self._where[0]
        pan = round(self.pan_in(self.motion["pan"].aim(pan)), 1)
        self.last_seen = now         # (not lost yet)
        self._after = None
        self._turn(pan)
        self._send(pan, None, True)
        return True

    # ── bodies, and one turn at a time ──────────────────────────────────────

    def _body(self, img, w: int, h: int, now: float) -> Face | None:
        """Where their head should be going by their body, when their face can't be seen."""
        if self.bodies is None or now - self._face_at > BODY_S:
            return None
        near = [self.face_at(box, *bodies.head_from(box, w, h)) for box in self.bodies(img)]
        if self._where is not None:              # (further away, it's someone else's)
            reach = CROWD_DEG if now - self._crowd_at < CROWD_S else 30
            near = [f for f in near if abs(f.pan - self._where[0]) < reach]
            near.sort(key=lambda f: abs(f.pan - self._where[0]))
        return near[0] if near else None

    def _slipped_out(self, now: float) -> bool:
        """Were they on their way out of the picture when he last saw them?"""
        seen = [g for g in self._glimpses if now - g[0] < 2.0]
        if not seen:
            return False
        off, went = seen[-1][1] - self.motion["pan"].head, seen[-1][1] - seen[0][1]
        moving = abs(went) > START_DEG
        if abs(off) < (0.1 if moving else 0.3) * neck.pan_fov() or (moving and off * went < 0):
            return False
        self._going = abs(went) / max(0.1, seen[-1][0] - seen[0][0]) if moving else 40.0
        self._left, self._left_at, self._empty, self._looks = (1 if off > 0 else -1), 0.0, 0, 0
        return True

    def _by_body(self, body: Face, now: float) -> bool:
        """The face has gone but someone's body is there (they stood up, or stepped aside): turn to where their head
        should be. Twice at most, then it takes a face again."""
        if self._body_turns >= 2 or now - self._face_at < 0.8 or now - self._body_at < 0.8 \
                or now < max(self.stuck_until, self._calm_until) or (not self.enabled and not self.free()):
            return False
        self._body_at = now
        off_pan, off_tilt = body.off_pan * config.TRACK_PAN_SIGN, min(25.0, body.off_tilt * config.TRACK_TILT_SIGN)
        if max(abs(off_pan), abs(off_tilt)) < config.TRACK_START:
            return False               # facing where their head should be already: turned away, perhaps
        self._body_turns += 1
        pan, tilt = self.aim_at(self.face_at(body.box, off_pan, off_tilt))
        self._after = (off_pan, off_tilt, 0.0)
        say(f"tracking: no face, but a body whose head should be {off_pan:+.0f} deg across, {off_tilt:+.0f} up: pan "
              f"{self.pan:.0f} to {pan:.0f}, tilt {self.tilt:.0f} to {tilt:.0f}")
        self._turn(pan, tilt)
        self._send(pan, tilt, True)
        return True

    def face_at(self, box, off_pan: float, off_tilt: float) -> Face:
        """Someone's head, that far off the middle of the picture (+ = right, up in it), as a direction in the room."""
        off_pan, off_tilt = off_pan * config.TRACK_PAN_SIGN, off_tilt * config.TRACK_TILT_SIGN
        return Face(box, self.motion["pan"].head + off_pan, self.motion["tilt"].head + off_tilt, off_pan, off_tilt)

    def real_faces(self, faces: list[Face], now: float) -> list[Face]:
        """Without the one that turned out to turn along with his head."""
        if self._spot is not None and now > self._spot[2]:
            self._spot = None
        if self._spot is None:
            return faces
        return [f for f in faces if f.name or math.dist((f.off_pan, f.off_tilt), self._spot[:2]) > 3.0]

    def _pick(self, faces: list[Face], now: float, still: bool) -> Face | None:
        """The face to stay on: the person he turned to, else the one he was on, else the biggest."""
        faces = self.real_faces(faces, now)
        if not faces:
            return None
        for f in faces:
            if (self.who or self.guess) and f.name == (self.who or self.guess):
                return f
        others = [f for f in faces if not (self.who and f.name)]        # (someone else he knows isn't who he faces)
        if not others:
            return None
        if not still:            # their directions aren't true, so this only says someone's there
            return max(others, key=lambda f: f.box[2] * f.box[3])
        if self._where is not None:
            gone = now - self._where_at      # they may have walked on meanwhile; someone he knows, he recognizes again
            near = min(others, key=lambda f: math.hypot(f.pan - self._where[0], f.tilt - self._where[1]))
            crowd = bool(self.who) and now - self._crowd_at < CROWD_S      # (someone else is close by: only by name, then)
            alike = self.lively(now) and len(faces) == 1 and not crowd and 0.65 < near.box[3] / max(1, self._height) < 1.55
            reach = CROWD_DEG if crowd else SAME_DEG + (
                min(28.0, 20 * gone) if alike or not self.who else min(8.0, 5 * gone))
            if math.hypot(near.pan - self._where[0], near.tilt - self._where[1]) <= reach:
                return near
        if self._left and self._left_at:         # he's looking where they went, and there's someone
            return max(others, key=lambda f: f.box[2] * f.box[3])
        if len(faces) == 1 and self._where is None and now - self._crowd_at > CROWD_S:
            return others[0]     # lost for a while, no one else about, and there's one face he can't place: it's them
        if self.who or (self._where is not None and now - self.last_seen < config.TRACK_LOST_SECONDS):
            return None          # not them, as far as he can tell
        return max(faces, key=lambda f: f.box[2] * f.box[3])

    def _steer(self, face: Face, now: float) -> None:
        # (off where he's aimed: a sway of his own isn't them moving)
        pan, tilt = self.aim_at(face)
        # (past the end of his neck doesn't count: it kept him tilting for someone he can't turn further to)
        across = abs(face.off_pan + self.offset[0]) if abs(pan - self.pan) >= 1 else 0.0
        up = abs(face.off_tilt + self.offset[1]) if abs(tilt - self.tilt) >= 1 else 0.0
        if across < config.TRACK_START and up < (config.TRACK_START if self._tilt_gain == 1.0 else TILT_ZONE):
            up = 0.0
        off = max(across, up)
        if self._walk.steady() and abs(self._walk.speed()) > START_SPEED and off < 0.4 * neck.pan_fov():
            return               # they're moving: the next picture tells whether they're walking
        if self.tilt_locked or off < (QUIET_START if self.quiet() and not self.lively(now) else config.TRACK_START) or now < max(self.stuck_until, self._calm_until) or (
                self.attending and not self.enabled and not self.free()):
            self._ready = 0
            return
        if self._check is not None and self._check.low:
            return               # it looks as if his last turn failed: sure in a moment
        self._ready += 1
        last, self._offs = self._offs, (face.off_pan, face.off_tilt)
        if self._ready < 2 or math.dist(last, self._offs) > 5.0:     # one picture can be wrong: two that agree
            return
        self._ready = 0
        if self._after is not None and not face.name and self._after[2] >= 8 and \
                math.dist(self._after[:2], self._offs) < 1.5 and math.dist(last, self._offs) < 0.7:
            self._glued += 1
            # However he turns, it stays at that spot in the picture, and between turns it doesn't move either (someone
            # walking slowly does): it isn't a face.
            if self._glued >= 3:
                self._glued, self._after = 0, None
                self._spot, self._where = (*self._offs, now + 60), None
                say("tracking: that \"face\" turns along with his head, so it isn't one: ignoring it for a minute")
                return
        else:
            self._glued = 0
        if up < (4.5 if self._tilt_gain == 1.0 else TILT_ZONE):
            tilt = self.tilt
        if abs(pan - self.pan) < 1 and abs(tilt - self.tilt) < 1:
            return               # as far as the neck goes
        before, self._steered = self._steered, (self._taken, face.pan)
        if before is not None and 0.2 < self._taken - before[0] < 1.6 and now - self._crowd_at > CROWD_S:
            went = face.pan - before[1]
            speed = went / (self._taken - before[0])
            if abs(went) >= config.TRACK_START and 1.3 * START_SPEED < abs(speed) < 90 and went * face.off_pan > 0:
                # A second turn after them, further the same way: they're walking. From here on without stopping.
                self._chase = Chase(now, self.view.gray, self.motion["pan"].head, self.pan, now,
                                    tilt=self.motion["tilt"].pos, off=face.off_pan)
                self._walk = Walk()
                self._walk.add(before[0], before[1])
                self._walk.add(self._taken, face.pan)
                self._ready, self._check = 0, None
                say(f"tracking: {face.name or 'someone'} keeps going to his {'right' if speed > 0 else 'left'}, "
                    f"{abs(speed):.0f} deg/s: following from pan {self.pan:.0f}")
                self._aim_ahead(now, face.tilt)
                return
        way = (pan > self.pan) - (pan < self.pan)
        if abs(pan - self.pan) > config.TRACK_START:
            self._moved_on = now             # they've moved: perhaps they're not done
        if abs(pan - self.pan) >= 1:
            t = self._turns
            # Back the other way so soon: that was too far (the lens or the play isn't what config says). Go gentler.
            if not t or now - t[-1][0] > 5:
                self._gain = 1.0
            elif t[-1][1] != way:
                self._gain = max(0.3, self._gain * 0.6)
            else:                                # still short of them, so it wasn't too far after all
                self._gain = min(1.0, self._gain / 0.6)
            pan = round(self.pan + (pan - self.pan) * self._gain, 1)
            t.append((now, way))
            if len(t) == 4 and now - t[0][0] < 10 and all(t[i][1] != t[i + 1][1] for i in range(3)):
                self._calm_until = now + 10      # left, right, left, right: something's off, so rest
                t.clear()
                say("tracking: the head was swinging to and fro — resting it 10 s")
                return
        if abs(tilt - self.tilt) >= 1:
            tilt = self._calmly(tilt, now)
            if abs(pan - self.pan) < 1 and abs(tilt - self.tilt) < 1:
                return
        say(f"tracking: {face.name or 'a face'} {face.off_pan:+.0f} deg across, {face.off_tilt:+.0f} up: pan "
              f"{self.pan:.0f} to {pan:.0f}, tilt {self.tilt:.0f} to {tilt:.0f}")
        self._after = (face.off_pan, face.off_tilt, abs(pan - self.pan))
        self._turn(pan, tilt)
        self._send(pan, tilt, True)

    def _calmly(self, tilt: float, now: float) -> float:
        """Up and down without hunting: back the other way so soon means that was too far, whatever the reason (2027-01-01
        he nodded for a minute, each tilt seeming to go twice as far as told). Half as far then, and if it goes on, none."""
        way, t = 1 if tilt > self.tilt else -1, self._tilts
        if not t or now - t[-1][0] > TILT_FLIP_S:
            self._tilt_gain = 1.0
            t.clear()
        elif t[-1][1] != way:
            self._tilt_gain = max(0.25, self._tilt_gain * 0.5)
        t.append((now, way))
        if len(t) == 4 and all(t[i][1] != t[i + 1][1] for i in range(3)):
            self._tilt_calm = now + TILT_CALM_S
            t.clear()
            say(f"tracking: his head was going up and down: no more of that for {TILT_CALM_S:.0f} s")
            return self.tilt
        return round(self.tilt + (tilt - self.tilt) * self._tilt_gain, 1)

    def aim_at(self, face: Face) -> tuple[float, float]:
        """The pan and tilt to send for the head to face someone (an axis that's close enough stays as it is)."""
        lo, hi = config.TRACK_TILT_MIN, config.TRACK_TILT_MAX
        pan, tilt = self.pan, self.tilt
        if abs(face.off_pan + self.offset[0]) >= config.TRACK_START / 2:
            pan = self.pan_in(self.motion["pan"].aim(face.pan))
        if abs(face.off_tilt + self.offset[1]) >= config.TRACK_START / 2 and self.clock() >= max(self._tilt_rest, self._tilt_calm):
            tilt = max(lo, min(hi, face.tilt))
        return round(pan, 1), round(tilt, 1)

    def _annotate(self, img, face, w: int, h: int) -> bytes:
        cv2.drawMarker(img, (w // 2, h // 2), (90, 90, 90), cv2.MARKER_CROSS, 12, 1)
        p = getattr(self, "perception", None)
        if p is not None and p.enabled:
            for label, x, y, bw, bh in list(p.boxes):   # what perception notices: amber boxes, named
                cv2.rectangle(img, (x, y), (x + bw, y + bh), (92, 180, 242), 1)
                cv2.putText(img, label, (x + 2, max(9, y + 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.33, (92, 180, 242), 1)
        if face is not None:
            x, y, fw, fh = face
            cv2.rectangle(img, (x, y), (x + fw, y + fh), (80, 220, 120), 2)
        if self.people is not None and time.time() - self.people._last_look < 1.5:
            for (x, y, fw, fh), name in self.people.labels:   # who each face is: names under the boxes
                cv2.putText(img, name, (x, min(h - 4, y + fh + 14)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (80, 220, 120), 1)
        elif self.enabled:
            cv2.putText(img, "no face", (6, h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (120, 120, 200), 1)
        ok, out = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])
        return out.tobytes() if ok else b""
