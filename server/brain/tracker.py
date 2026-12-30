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

The pan gear has play: after a change of direction the servo turns a few degrees before the head comes along. Motion
keeps track of that too, and aim() turns that much further.

If the picture doesn't change although the head was told to turn, or by far less than it should (neck.py), the neck
isn't following. Then he goes back to where he was, so the motor doesn't push, and tries again after a short rest;
only after several failures is the neck left alone for longer (RESTS).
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
from .eyes import Eyes

MODEL = Path(__file__).resolve().parent.parent / "models" / "face_detection_yunet_2023mar.onnx"
LATE_GAP_S = 0.7     # no picture for this long: the next ones were probably stuck on the WiFi ...
LATE_SKIP_S = 0.3    # ... so don't trust what arrives in the first moment after it
SAME_DEG = 12.0      # a face this close to where one was a moment ago is the same one
LAG_MAX_S = 4.0      # the picture still hasn't changed this long after a turn: it isn't late, the head didn't turn
RESTS = (3.0, 20.0, config.NECK_REST_S)   # s to leave the neck alone after its 1st, 2nd, further failures in a row
TRY_AGAIN_S = 60.0   # ... but someone who says his name gets a try once this much of a long rest is over


class Motion:
    """One neck axis as the firmware moves it (ServoNeck::update: 50 Hz, speed and acceleration limited), so we can
    tell where the head was pointing at any moment of the last two seconds."""

    DT = 0.02

    def __init__(self, speed: float, accel: float, play: float = 0.0) -> None:
        self.speed, self.accel, self.play = speed, accel, play
        self.pos = self.target = self.vel = 0.0
        self.head = 0.0       # where the head itself is: dragged along by pos, once the play is used up
        self.t = time.time()
        self.hist: deque[tuple[float, float]] = deque([(self.t, 0.0)], maxlen=100)

    def set_target(self, deg: float, now: float) -> None:
        self.advance(now)
        self.target = deg

    def advance(self, now: float) -> None:
        if now - self.t > 3.0:                  # idle a long while: it has long arrived
            self.pos, self.vel, self.t = self.target, 0.0, now - self.DT
            self._drag()
        while self.t + self.DT <= now:
            self.t += self.DT
            diff = self.target - self.pos
            if abs(diff) > 0.05 or abs(self.vel) > 0.5:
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
        return self.pos == self.target and not self.vel and self.at(when) == self.pos

    def arrival_in(self, now: float) -> float:
        """Seconds until the head stops at its target (0 if it's there already)."""
        self.advance(now)
        pos, vel, t, hist, head = self.pos, self.vel, self.t, self.hist, self.head
        self.hist = deque(maxlen=1)              # simulate on a copy of the state, then put it back
        steps = 0
        while (self.pos != self.target or self.vel) and steps < 250:
            steps += 1
            self.advance(self.t + self.DT)
        left = max(0.0, self.t - now)
        self.pos, self.vel, self.t, self.hist, self.head = pos, vel, t, hist, head
        return left

    def at(self, when: float) -> float:
        """Where the servo was at time `when` (the oldest we remember if it's further back)."""
        self.advance(when)
        for t, pos in reversed(self.hist):
            if t <= when:
                return pos
        return self.hist[0][1]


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


@dataclass
class Move:
    """A turn that the camera hasn't shown to be over yet."""
    before: object           # the picture just before it (None: there was none)
    sure: bool               # ... taken with the head at rest
    was: float               # where the head was, and where it should end up
    want: float
    pan: float               # the pan command before it, to go back to
    level: bool              # no tilting in it (tilt has no play: that always shows)
    rested: float = 0.0      # when the head should have come to rest
    changed: float = 0.0     # when the picture had changed
    last: object = None      # the picture before this one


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
        self.enabled = config.TRACKING   # "follow me": the head is the tracker's until told otherwise
        self.attending = False   # keeps facing whoever is talking to him, between his own gestures (finder.py)
        self.who: str | None = None      # who it stays on (None: whoever is there)
        self.eager = False       # recognize faces in every picture, not twice a second (finder.py is looking)
        self.free: Callable[[], bool] = lambda: True    # main.py: nothing else is moving the head (for attending)
        self.view = View()
        self.bodies: Callable[[object], list] | None = None   # main.py: boxes of the people in a picture (bodies.py)
        self._body_at = 0.0      # when he last went by a body, with the face gone ...
        self._body_turns = 0     # ... and how many turns that has led to
        self.stuck_until = 0.0   # the head didn't turn when told to: leave it alone until then
        self.measure = neck.turned
        self.clock = time.time
        self._det = None
        self._size = (0, 0)
        self.people = None   # main.py: people.recognizer, which says who each face is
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
        self.judging = True      # neck.measure() does its own
        self.fails: list[float] = []     # when the neck didn't follow, since it last did
        self._seen_it = True     # the pictures showed the last turn: they're up to date
        self._lags: deque[float] = deque([0.0], maxlen=4)   # how much later than TRACK_LATENCY_S the last turns showed
        self._good_pan = 0.0     # the last pan command that they showed
        self._unmoved = 0        # small turns in a row that changed nothing
        self._after: tuple[float, float, float] | None = None   # the last turn to a face: its offsets, how far it went
        self._glued = 0          # turns in a row that left a face at the same spot in the picture
        self._spot: tuple[float, float, float] | None = None    # ... so it's no face: where, and ignored until when
        self.same = neck.same
        self.motion = {"pan": Motion(config.TRACK_PAN_SPEED, config.TRACK_PAN_ACCEL, config.TRACK_PAN_PLAY),
                       "tilt": Motion(config.TRACK_TILT_SPEED, config.TRACK_TILT_ACCEL)}

    def start(self) -> None:
        threading.Thread(target=self._run, daemon=True).start()

    def arrival_in(self, now: float | None = None) -> float:
        """Seconds until the head finishes its current move, on both axes."""
        now = now or time.time()
        return max(m.arrival_in(now) for m in self.motion.values())

    # Called from main.py when it moves the head itself, so we stay in sync.
    def note_pose(self, pan: float | None = None, tilt: float | None = None) -> None:
        now = self.clock()
        p, t = self.motion["pan"], self.motion["tilt"]
        for m in (p, t):
            m.advance(now)
        was, tilted, before = p.head, t.pos, self.pan
        if pan is not None:
            self.pan = pan
            p.set_target(pan, now)
        if tilt is not None:
            self.tilt = tilt
            t.set_target(tilt, now)
        size = max(abs(p.target_head() - was), abs(t.target - tilted))
        if size >= 4.0:
            fresh = now - self.view.at < 2.0
            self._move = Move(self.view.gray if fresh else None, fresh and self.view.still and self._seen_it,
                              was, p.target_head(), before, abs(t.target - tilted) < 4.0)

    def _settled(self, gray, seen_at: float, rested: bool, now: float) -> bool:
        """Has the head come to rest in the picture too, after its last turn?"""
        mv = self._move
        if mv is None:
            return rested
        if rested and not mv.rested:
            mv.rested = seen_at
        waited = seen_at - mv.rested if mv.rested else 0.0
        if not mv.changed:
            alike = self.same(mv.before, gray)
            if alike:
                # A small turn may all go into the play, so that nothing changes: that costs only as long as the
                # pictures have lately been late. Being wrong is worth one small turn; the
                # second in a row gets the full wait.
                small = not self._unmoved and mv.level and abs(mv.want - mv.was) < 16
                if not mv.rested or waited < (min(LAG_MAX_S, max(0.3, 2 * max(self._lags))) if small else LAG_MAX_S):
                    return False
                self._move, self._seen_it = None, True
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
        mv.last = gray
        if not rested:
            return False
        want = mv.want - mv.was
        real = self.measure(mv.before, gray) if mv.sure and abs(want) >= neck.STUCK_FROM else None
        if not still:            # someone's moving in it, or it's a late one from the middle of the turn
            if waited < (LAG_MAX_S / 2 if real is None else LAG_MAX_S) and (
                    real is None or abs(real - want) > 8 or seen_at - mv.changed < 0.8):
                return False
        if real is not None and abs(real) < 5 and waited < LAG_MAX_S:
            mv.before, mv.changed = gray, 0.0      # something else changed (a late picture of the turn before this)
            return False
        self._move, self._unmoved, self._seen_it = None, 0, mv.before is not None
        self._good_pan = self.pan
        if self.judging and real is not None:
            if neck.stuck(want, real) and (abs(real) < 5 or real * want > 0):    # (the other way: a wrong reading)
                self._did_not_turn(mv, real, now)
            elif real * want > 0:
                self.fails.clear()
        return True

    def _did_not_turn(self, mv: Move, real: float, now: float) -> None:
        """The pictures say the head stayed behind."""
        want = mv.want - mv.was
        if not self.judging or not mv.sure or abs(want) < 5.0:
            return
        if abs(want) < 16.0:              # it may all have gone into the play, once
            self._unmoved += 1
            if self._unmoved < 2:
                return
        self._unmoved = 0
        self.fails = [t for t in self.fails if now - t < 1800] + [now]
        rest = RESTS[min(len(self.fails), len(RESTS)) - 1]
        self.stuck_until = now + rest
        face = self._after
        print(f"neck: sent from {mv.pan:.0f} to {self.pan:.0f} (head {mv.was:.0f} to {mv.want:.0f}), but the camera saw "
              f"it turn {real:.0f}" + (f"; the face was {face[0]:+.0f} deg across, {face[1]:+.0f} up" if face else "")
              + f". Failure {len(self.fails)}: resting it {rest:.0f} s")
        # Back to where it really is, so the motor doesn't push and the angles are true again.
        back = self._good_pan if abs(real) < 5 else round(max(-config.TRACK_PAN_LIMIT, min(
            config.TRACK_PAN_LIMIT, mv.was + real)), 1)
        self.note_pose(pan=back)
        self._move, self._good_pan = None, back
        self.on_pose(back, None, None)

    def called(self) -> bool:
        """Someone said his name: may the neck be tried, even if it was resting?"""
        now = self.clock()
        if now >= self.stuck_until:
            return True
        if len(self.fails) < len(RESTS) or now - self.fails[-1] >= TRY_AGAIN_S:
            self.stuck_until = 0.0
            return True
        return False

    def _detector(self, w: int, h: int):
        if self._det is None or self._size != (w, h):
            self._det = cv2.FaceDetectorYN.create(str(MODEL), "", (w, h), score_threshold=0.6)
            self._size = (w, h)
        return self._det

    def _run(self) -> None:
        seq = -1
        while True:
            seq = self.eyes.wait_for_new(seq, timeout=1.0)
            jpeg, seen_at = self.eyes.jpeg, self.eyes.frame_at
            if not jpeg:
                continue
            img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                continue
            h, w = img.shape[:2]
            now = time.time()
            people = self.people
            following = self.enabled or self.attending
            look = people is not None and (people.wants_look(now) or (   # who's there: twice a second, following or not
                self.eager and people.enabled and people.ready))
            rows = None
            if following or look or self.eager:
                _, rows = self._detector(w, h).detect(img)
            looked = False
            if look:
                try:
                    people.see(img, rows, now)
                    looked = True
                except Exception as e:  # never let recognition stop the head following you
                    print(f"face recognition: {e}")
            boxes = [tuple(int(v) for v in r[:4]) for r in (rows if rows is not None else [])]
            names = {box: name for box, name in people.labels if name != "?"} if looked else {}
            try:
                face = self.observe([(b, names.get(b)) for b in boxes], w, h, cv2.cvtColor(img, cv2.COLOR_BGR2GRAY),
                                    now, seen_at or now, looked, img)
            except Exception as e:      # one odd picture mustn't end this thread
                print(f"tracker: {e}")
                face = None
            self.eyes.publish(self._annotate(img, face, w, h))

    def observe(self, boxes: list, w: int, h: int, gray, now: float, seen_at: float, looked: bool,
                img=None):
        """One picture: its faces as (box, name or None). Updates the view, and turns the head if it's following.
        Returns the box it follows, if any."""
        if seen_at - self._prev_at > LATE_GAP_S:
            self._late_until = seen_at + LATE_SKIP_S
        self._prev_at = seen_at
        for m in self.motion.values():
            m.advance(now)
        rested = seen_at >= self._late_until and all(m.rested(seen_at - config.TRACK_LATENCY_S)
                                                     for m in self.motion.values())
        still = self._settled(gray, seen_at, rested, now)
        head = {axis: m.head for axis, m in self.motion.items()}
        faces = []
        for box, name in boxes:
            x, y, fw, fh = box
            off_pan = float(neck.bearing(x + fw / 2, w, neck.pan_fov())) * config.TRACK_PAN_SIGN
            off_tilt = -float(neck.bearing(y + fh / 2, h, neck.tilt_fov())) * config.TRACK_TILT_SIGN
            faces.append(Face(box, head["pan"] + off_pan, head["tilt"] + off_tilt, off_pan, off_tilt, name))
        self.view = View(self.view.seq + 1, seen_at, still, looked, faces, gray, img)
        if not (self.enabled or self.attending):
            self.face = None
            return None
        target = self._pick(faces, now, still)
        self.face = target.box if target else None
        if target is not None:
            self.last_seen = now
            self._body_turns = 0
            self._lost_reported = False
            self.tracking = True
            if still:
                self._where, self._where_at = (target.pan, target.tilt), now
                self._steer(target, now)
            else:                # (one of the two pictures that have to agree)
                self._ready, self._offs = 1, (target.off_pan, target.off_tilt)
        elif self.tracking and still and self._by_body(img, w, h, now):
            pass
        elif self.tracking and now - self.last_seen > config.TRACK_LOST_SECONDS:
            # Lost them: stop following; the head stays where it is.
            self.tracking = False
            self._where = None
            if not self._lost_reported:
                self._lost_reported = True
                self.on_pose(None, None, False)
        return self.face

    def _by_body(self, img, w: int, h: int, now: float) -> bool:
        """The face has gone but someone's body is there (they stood up, or stepped aside): turn to where their head
        should be. Twice at most, then it takes a face again."""
        if self.bodies is None or self._body_turns >= 2 or now - self.last_seen < 0.8 or now - self._body_at < 0.8 \
                or now < max(self.stuck_until, self._calm_until) or (not self.enabled and not self.free()):
            return False
        self._body_at = now
        found = self.bodies(img)
        if not found:
            return False
        off_pan, off_tilt = bodies.head_from(found[0], w, h)
        if self._where is not None and abs(self.motion["pan"].head + off_pan - self._where[0]) > 30:
            return False               # someone else's
        if max(abs(off_pan), abs(off_tilt)) < config.TRACK_START:
            return False               # facing where their head should be already: turned away, perhaps
        self._body_turns += 1
        self.last_seen = now           # (not lost yet)
        pan, tilt = self.aim_at(self.face_at(found[0], off_pan, off_tilt))
        self._after = (off_pan, off_tilt, 0.0)
        print(f"tracking: no face, but a body whose head should be {off_pan:+.0f} deg across, {off_tilt:+.0f} up: pan "
              f"{self.pan:.0f} to {pan:.0f}, tilt {self.tilt:.0f} to {tilt:.0f}")
        self.note_pose(pan, tilt)
        self.on_pose(pan, tilt, True)
        return True

    def face_at(self, box, off_pan: float, off_tilt: float) -> Face:
        """Someone's head, that far off the middle of the picture (+ = right, up in it), as a direction in the room."""
        off_pan, off_tilt = off_pan * config.TRACK_PAN_SIGN, off_tilt * config.TRACK_TILT_SIGN
        return Face(box, self.motion["pan"].head + off_pan, self.motion["tilt"].head + off_tilt, off_pan, off_tilt)

    def _pick(self, faces: list[Face], now: float, still: bool) -> Face | None:
        """The face to stay on: the person he turned to, else the one he was on, else the biggest."""
        if self._spot is not None:
            if now > self._spot[2]:
                self._spot = None
            else:
                faces = [f for f in faces if f.name or math.dist((f.off_pan, f.off_tilt), self._spot[:2]) > 3.0]
        if not faces:
            return None
        for f in faces:
            if self.who and f.name == self.who:
                return f
        others = [f for f in faces if not (self.who and f.name)]        # (someone else he knows isn't who he faces)
        if not others:
            return None
        if not still:            # their directions aren't true, so this only says someone's there
            return max(others, key=lambda f: f.box[2] * f.box[3])
        if self._where is not None:
            gone = now - self._where_at      # they may have walked on meanwhile; someone he knows, he recognizes again
            reach = SAME_DEG + (min(8.0, 5 * gone) if self.who else min(28.0, 20 * gone))
            near = min(others, key=lambda f: math.hypot(f.pan - self._where[0], f.tilt - self._where[1]))
            if math.hypot(near.pan - self._where[0], near.tilt - self._where[1]) <= reach:
                return near
        if self.who or (self._where is not None and now - self.last_seen < 1.5):
            return None          # not them, as far as he can tell
        return max(faces, key=lambda f: f.box[2] * f.box[3])

    def _steer(self, face: Face, now: float) -> None:
        off = max(abs(face.off_pan), abs(face.off_tilt))
        if off < config.TRACK_START or now < max(self.stuck_until, self._calm_until) or (
                self.attending and not self.enabled and not self.free()):
            self._ready = 0
            return
        self._ready += 1
        last, self._offs = self._offs, (face.off_pan, face.off_tilt)
        if self._ready < 2 or math.dist(last, self._offs) > 5.0:     # one picture can be wrong: two that agree
            return
        self._ready = 0
        if self._after is not None and not face.name and self._after[2] >= 8 and \
                math.dist(self._after[:2], self._offs) < 1.5:
            self._glued += 1
            if self._glued >= 2:         # however he turns, it stays at that spot in the picture: it isn't a face
                self._glued, self._after = 0, None
                self._spot, self._where = (*self._offs, now + 300), None
                print("tracking: that \"face\" turns along with his head, so it isn't one: ignoring it for 5 min")
                return
        else:
            self._glued = 0
        pan, tilt = self.aim_at(face)
        if abs(pan - self.pan) < 1 and abs(tilt - self.tilt) < 1:
            return               # as far as the neck goes
        way = (pan > self.pan) - (pan < self.pan)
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
                print("tracking: the head was swinging to and fro — resting it 10 s")
                return
        print(f"tracking: {face.name or 'a face'} {face.off_pan:+.0f} deg across, {face.off_tilt:+.0f} up: pan "
              f"{self.pan:.0f} to {pan:.0f}, tilt {self.tilt:.0f} to {tilt:.0f}")
        self._after = (face.off_pan, face.off_tilt, abs(pan - self.pan))
        self.note_pose(pan, tilt)
        self.on_pose(pan, tilt, True)

    def aim_at(self, face: Face) -> tuple[float, float]:
        """The pan and tilt to send for the head to face someone (an axis that's close enough stays as it is)."""
        lo, hi = config.TRACK_FOLLOW_TILT
        lo, hi = max(lo, config.TRACK_TILT_MIN), min(hi, config.TRACK_TILT_MAX)
        pan, tilt = self.pan, self.tilt
        if abs(face.off_pan) >= config.TRACK_START / 2:
            pan = max(-config.TRACK_PAN_LIMIT, min(config.TRACK_PAN_LIMIT, self.motion["pan"].aim(face.pan)))
        if abs(face.off_tilt) >= config.TRACK_START / 2:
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
