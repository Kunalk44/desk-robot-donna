"""Tracker: find the faces in each camera frame, work out where in the room they are, and keep the head on one.

Runs in its own thread (OpenCV is blocking). For every new frame from Eyes it detects faces (YuNet, ~6 ms at 640x480)
and turns each into a direction: where the head pointed plus how far off the middle of the picture the face is. That
View goes to finder.py (which looks for whoever is talking), and when the head should follow, _steer() turns it. The
proposed head pose goes into an outbox; main.py sends it to the robot.

The head moves like eyes do: one smooth turn onto the face, then still. Correcting it on every frame gave many small
moves instead, and with a neck that stuck, ever bigger ones, up to the end of its reach (2026-12-30). A frame also shows
the head as it was some time ago, and nobody knows quite how long: WiFi can hold pictures back for a second. So only
pictures taken with the head at rest
count (a copy of the firmware's motion profile, class Motion, knows when it got there, and pictures that arrive late in
a clump are skipped), and a face within TRACK_START of the middle is close enough: no constant small moves.

The pan gear has play: after a change of direction the servo turns a few degrees before the head comes along. Motion
keeps track of that too, and aim() turns that much further.

The camera also says whether a turn really happened (neck.py). If it clearly didn't, the head is left alone for
NECK_REST_S instead of driving the motor against whatever is holding it.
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
        self._names: list[tuple[float, float, float, str]] = []   # recognized lately: (when, pan, tilt, name)
        self._prev_at = self._late_until = 0.0
        self._ready = 0          # pictures in a row that said "turn"
        self._turns: deque[tuple[float, int]] = deque(maxlen=4)   # recent pan turns: when, which way
        self._calm_until = 0.0
        self._vain: list = []    # turns the same way, one after the other, that brought the face no nearer the middle:
        #                          [which way, how far off it was, how many, the picture and head angle before them, when, and the pan sent before]
        self._vain_rest = 10.0   # s to rest when the picture can't tell; longer each time, until a turn works again
        self._gain = 1.0         # how much of the way a turn goes: less after overshooting
        self._check: tuple[object, float, float] | None = None   # before the last big turn: picture, head angle, when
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
        if pan is not None:
            m = self.motion["pan"]
            if self._check is None and self.view.gray is not None and self.view.still and \
                    abs(pan - m.pos) >= neck.STUCK_FROM:
                self._check = (self.view.gray, m.head, now)
            self.pan = pan
            self.motion["pan"].set_target(pan, now)
        if tilt is not None:
            self.tilt = tilt
            self.motion["tilt"].set_target(tilt, now)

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
        still = seen_at >= self._late_until and all(m.rested(seen_at - config.TRACK_LATENCY_S)
                                                    for m in self.motion.values())
        head = {axis: m.head for axis, m in self.motion.items()}
        faces = []
        for box, name in boxes:
            x, y, fw, fh = box
            off_pan = float(neck.bearing(x + fw / 2, w, neck.pan_fov())) * config.TRACK_PAN_SIGN
            off_tilt = -float(neck.bearing(y + fh / 2, h, neck.tilt_fov())) * config.TRACK_TILT_SIGN
            faces.append(Face(box, head["pan"] + off_pan, head["tilt"] + off_tilt, off_pan, off_tilt, name))
        if still:
            self._did_it_turn(gray, now)
        if looked and still:
            self._names = [n for n in self._names if now - n[0] < 2.0 and not any(f.name == n[3] for f in faces)] + \
                          [(now, f.pan, f.tilt, f.name) for f in faces if f.name]
        self.view = View(self.view.seq + 1, seen_at, still, looked, faces, gray, img)
        if not (self.enabled or self.attending):
            self.face = None
            return None
        target = self._pick(faces, now)
        self.face = target.box if target else None
        if target is not None:
            self.last_seen = now
            self._body_turns = 0
            self._lost_reported = False
            self.tracking = True
            if still:
                self._where = (target.pan, target.tilt)
                self._steer(target, now)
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
        if max(abs(off_pan), abs(off_tilt)) < config.TRACK_START:
            return False               # facing where their head should be already: turned away, perhaps
        self._body_turns += 1
        self.last_seen = now           # (not lost yet)
        pan, tilt = self.aim_at(self.face_at(found[0], off_pan, off_tilt))
        self.note_pose(pan, tilt)
        self.on_pose(pan, tilt, True)
        return True

    def face_at(self, box, off_pan: float, off_tilt: float) -> Face:
        """Someone's head, that far off the middle of the picture (+ = right, up in it), as a direction in the room."""
        off_pan, off_tilt = off_pan * config.TRACK_PAN_SIGN, off_tilt * config.TRACK_TILT_SIGN
        return Face(box, self.motion["pan"].head + off_pan, self.motion["tilt"].head + off_tilt, off_pan, off_tilt)

    def _pick(self, faces: list[Face], now: float) -> Face | None:
        """The face to stay on: the person he turned to, else the one he was on, else the biggest."""
        if not faces:
            return None
        if self.who:
            for f in faces:
                if f.name == self.who:
                    return f
            for t, pan, tilt, name in self._names:      # recognized a moment ago, though not in this picture
                near = [f for f in faces if math.hypot(f.pan - pan, f.tilt - tilt) <= SAME_DEG and not f.name]
                if name == self.who and near:
                    return near[0]
        if self._where is not None:
            near = min(faces, key=lambda f: math.hypot(f.pan - self._where[0], f.tilt - self._where[1]))
            if math.hypot(near.pan - self._where[0], near.tilt - self._where[1]) <= SAME_DEG:
                return near
        return max(faces, key=lambda f: f.box[2] * f.box[3])

    def _steer(self, face: Face, now: float) -> None:
        off = max(abs(face.off_pan), abs(face.off_tilt))
        if off < config.TRACK_START or now < max(self.stuck_until, self._calm_until) or (
                self.attending and not self.enabled and not self.free()):
            self._ready = 0
            return
        self._ready += 1
        if self._ready < 2:      # one picture can be wrong
            return
        self._ready = 0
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
            pan = round(self.pan + (pan - self.pan) * self._gain, 1)
            t.append((now, way))
            if self._in_vain(way, abs(face.off_pan), now):
                return
            if len(t) == 4 and now - t[0][0] < 10 and all(t[i][1] != t[i + 1][1] for i in range(3)):
                self._calm_until = now + 10      # left, right, left, right: something's off, so rest
                t.clear()
                print("tracking: the head was swinging to and fro — resting it 10 s")
                return
        self.note_pose(pan, tilt)
        self.on_pose(pan, tilt, True)

    def _in_vain(self, way: int, off: float, now: float) -> bool:
        """About to turn this way again although the last turns didn't bring the face nearer: is the head following at
        all? Small turns are too small for _did_it_turn, but together they'd drive a stuck neck to the end of its
        reach. Someone walking looks the same, so the picture decides; if it can't tell, rest a while."""
        head, v = self.motion["pan"].head, self._vain
        if not v or v[0] != way or now - v[5] > 5.0 or off < 0.6 * v[1]:
            if v and v[0] == way and off < 0.6 * v[1]:
                self._vain_rest = 10.0
            self._vain = [way, off, 0, self.view.gray, head, now, self.pan]
            return False
        v[1], v[2], v[5] = off, v[2] + 1, now
        if v[2] < 2:
            return False
        expected = head - v[4]
        real = self.measure(v[3], self.view.gray)
        self._vain = []
        if real is not None and real * way >= 0.4 * abs(expected):
            return False                # it turns: they're on the move
        rest = config.NECK_REST_S if real is not None else self._vain_rest
        self._vain_rest = min(config.NECK_REST_S, self._vain_rest * 6)
        self.stuck_until = now + rest
        said = "the camera can't tell" if real is None else f"the camera says {real:.0f}"
        print(f"neck: turned {expected:.0f} deg after a face that got no nearer ({said}) — leaving it alone for "
              f"{rest:.0f} s")
        if real is None:                # take those turns back, so that tries after a rest don't add up
            self.note_pose(pan=v[6])
            self.on_pose(v[6], None, True)
        return True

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

    def _did_it_turn(self, gray, now: float) -> None:
        """After a big turn, at rest again: does the picture agree that the head turned?"""
        if self._check is None:
            return
        (before, was, when), self._check = self._check, None
        expected = self.motion["pan"].head - was
        if abs(expected) < neck.STUCK_FROM or now - when > 8.0:   # (long ago: the room may have changed)
            return
        real = self.measure(before, gray)
        if neck.stuck(expected, real):
            self.stuck_until = now + config.NECK_REST_S
            print(f"neck: told to turn {expected:.0f} deg, the camera says {real:.0f} — leaving it alone for "
                  f"{config.NECK_REST_S / 60:.0f} minutes")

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
