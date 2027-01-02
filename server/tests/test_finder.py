"""Turning to whoever is talking, on a simulated robot: a neck with play (or a stuck one), a camera that lags and
sometimes stalls, and people round the room. No hardware, and simulated time."""

import asyncio
import contextlib
import io
import math
import random
import threading
import time
import unittest
from unittest import mock

import numpy as np

from brain import config, main, neck
from brain.finder import Finder
from brain.thinking import TOOLS
from brain.tracker import Face, Motion, Move, Tracker

W, H = 480, 640


class Person:
    def __init__(self, name, pan, tilt=15.0, clear=1.0, size=70):
        self.name, self.pan, self.tilt, self.clear, self.size = name, pan, tilt, clear, size
        # clear: how often he can recognize them


class Sim:
    """The robot, the room and the clock. `sleep` runs the world forward."""

    def __init__(self, people=(), play=15.0, lag=0.25, fps=10.0, fov=None, stuck_at=None, seed=1,
                 see_bodies=False, off=0.0):
        self.now, self.people, self.lag, self.fps, self.stuck_at = 1000.0, list(people), lag, fps, stuck_at
        self.fov = fov or neck.pan_fov()                  # the lens it really has
        self.rng = random.Random(seed)
        self.real = {"pan": Motion(150, 450, play), "tilt": Motion(160, 600)}
        self.tracker = Tracker(None, self.on_pose)
        self.tracker.clock = lambda: self.now
        for m in (*self.real.values(), *self.tracker.motion.values()):
            m.t = self.now
            m.hist.clear()
            m.hist.append((self.now, 0.0))
        self.tracker.same = lambda a, b: None if a is None or b is None else math.dist(a, b) < 2.0
        self.tracker.measure = lambda a, b: b[0] - a[0]         # its pictures are just the true angle here (see test_neck)
        self.tracker.tilted = lambda a, b: b[1] - a[1]

        def clearly(a, b, people):
            both = None if a is None or b is None else (self.tracker.measure(a, b), self.tracker.tilted(a, b))
            return None if both is None or None in both else both
        self.tracker.clearly = clearly
        self.tilt_stays = None                                  # its head stays tilted at this, whatever it's told
        self.tilt_scale = 1.0                                   # it tilts this many times as far as told
        self.jams = 0            # this many moves down from 20 up or more jam the servo: it ignores everything until
        self.jammed = None       # ... its signal has been off (1.5 s at rest at level). Then: up at this
        self.finder = Finder(self.tracker, self.send)
        self.finder.clock, self.finder.sleep = (lambda: self.now), self.sleep
        self.finder.started = None
        self.sent, self.next_frame, self.stall_until, self.track = [], self.now, 0.0, []
        self.queue, self.off, self.blur, self.jam_for = [], off, 40.0, 0
        self.bodies = {}
        if see_bodies:
            self.tracker.bodies = lambda img: self.bodies[id(img)][1]

    def turn(self, kind, deg):
        self.sent.append((self.now, kind, deg))
        m = self.real[kind]
        if kind == "tilt":
            m.advance(self.now)
            if self.jammed is not None and m.target == 0 and self.now - max(
                    r.moved_at for r in self.real.values()) > 1.5:
                if self.jam_for:                                # (a really stuck one stays, however often)
                    self.jam_for -= 1
                else:
                    self.jammed = None
            elif self.jammed is None and self.jams and m.pos >= 20 and deg < m.pos:
                self.jams, self.jammed = self.jams - 1, m.pos - 3
        m.set_target(deg, self.now)

    def on_pose(self, pan, tilt, tracking):
        if pan is not None:
            self.turn("pan", pan)
        if tilt is not None:
            self.turn("tilt", tilt)

    async def send(self, msg):
        self.turn(msg["type"], msg["deg"])

    def head(self, axis="pan"):
        m = self.real[axis]
        m.advance(self.now)
        if axis == "tilt" and (self.tilt_stays is not None or self.jammed is not None):
            return self.tilt_stays if self.tilt_stays is not None else self.jammed
        h = m.head + self.off if axis == "pan" else m.head * self.tilt_scale
        return max(-self.stuck_at, min(h, self.stuck_at)) if axis == "pan" and self.stuck_at is not None else h

    def picture(self):
        """Faces as the camera sees them now."""
        pan, tilt, boxes, bodies = self.head(), self.head("tilt"), [], []
        moving = max(abs(m.vel) for m in self.real.values()) > self.blur      # too blurred to make anyone out
        for p in self.people:
            dx, dy = p.pan - pan, tilt - p.tilt
            if not moving and abs(dx) < 80:      # their body: from the head down, 30 degrees wide at the shoulders
                col = lambda d: W / 2 * (1 + math.tan(math.radians(max(-85, min(85, d)))) /
                                         math.tan(math.radians(self.fov / 2)))
                row = H / 2 * (1 + math.tan(math.radians(max(-85, min(85, dy - 7)))) /
                               math.tan(math.radians(neck.tilt_fov() / 2)))
                x0, x1, y0 = max(0, col(dx - 15)), min(W, col(dx + 15)), max(0, row)
                if x1 - x0 > 25 and y0 < H - 100:
                    bodies.append((int(x0), int(y0), int(x1 - x0), int(H - y0)))
            if moving or abs(dx) > 80 or abs(dy) > 80:
                continue
            x = W / 2 * (1 + math.tan(math.radians(dx)) / math.tan(math.radians(self.fov / 2)))
            y = H / 2 * (1 + math.tan(math.radians(dy)) / math.tan(math.radians(neck.tilt_fov() / 2)))
            if 20 < x < W - 20 and 20 < y < H - 20:
                knows = p.name and self.rng.random() < p.clear
                boxes.append(((int(x - p.size / 2), int(y - p.size / 2), p.size, p.size), p.name if knows else None))
        return boxes, (pan, tilt), sorted(bodies, key=lambda b: -b[2] * b[3])

    def step(self, dt=0.01):
        self.now += dt
        self.track.append((self.now, self.head()))
        if self.now >= self.next_frame:
            self.next_frame += 1 / self.fps
            self.queue.append((self.now + self.lag, self.picture()))
        while self.queue and self.now >= max(self.queue[0][0], self.stall_until):
            _, (boxes, gray, bodies) = self.queue.pop(0)
            img = np.broadcast_to(np.uint8(0), (H, W, 3))
            self.bodies[id(img)] = (img, bodies)       # (kept, so ids stay unique)
            self.tracker.observe(boxes, W, H, gray, self.now, self.now, True, img)

    def run(self, seconds):
        end = self.now + seconds
        while self.now < end:
            self.step()

    async def sleep(self, seconds):
        self.run(seconds)

    def find(self):
        began = self.now
        found = asyncio.run(self.finder.find())
        took = self.now - began
        if self.finder.tracker.attending or found is None:
            self.run(3)
        return found, took

    def moves(self):
        return [s for s in self.sent if s[1] == "pan"]


class HintTests(unittest.TestCase):
    """Scores from outside (scores()) and what he tells about each look round (searched())."""

    def sim(self, people, scores=None, **kw):
        sim = Sim(people, **kw)
        self.told, self.asked = [], []
        sim.finder.searched = lambda *a: self.told.append(a)
        if scores is not None:
            def score(pans, who):
                self.asked.append((pans, who))
                return scores(pans)
            sim.finder.scores = score
        return sim

    @staticmethod
    def near(at, high=0.9):
        return lambda pans: [high if abs(p - at) <= 15 else 0.1 for p in pans]

    def test_starts_where_the_scores_say_when_he_knows_nothing_himself(self):
        for at in (-80, 80):
            sim = self.sim([Person("Alex", at)], self.near(at))
            found, took = sim.find()
            self.assertEqual(found, "Alex")
            self.assertGreater(sim.moves()[0][2] * at, 50 * abs(at))       # straight there
            self.assertLess(took, 3)
            self.assertEqual(len(self.asked), 1)
            self.assertTrue(all(-95 <= p <= 95 for p in self.asked[0][0]))

    def first_turn(self, age, scores):
        sim = self.sim([], scores)
        sim.finder.memory.last["Alex"] = (60.0, 15.0, sim.now - age)
        sim.find()
        return sim.moves()

    def test_a_sighting_from_the_last_minute_wins_and_an_old_one_comes_second(self):
        self.assertGreater(self.first_turn(20, self.near(-80))[0][2], 40)
        moves = self.first_turn(400, self.near(-80))
        self.assertLess(moves[0][2], -50)
        self.assertGreater(moves[1][2], 40)
        self.assertGreater(self.first_turn(400, self.near(-80, high=0.25))[0][2], 40)      # not clearly better

    def test_bad_or_no_scores_change_nothing(self):
        def broken(pans):
            raise RuntimeError("no")
        usual = [m[2] for m in self.first_turn(400, None)]
        for scores in (broken, lambda pans: [], lambda pans: [0.9], lambda pans: [math.nan] * len(pans),
                       lambda pans: [0.5] * len(pans)):
            self.assertEqual([m[2] for m in self.first_turn(400, scores)], usual)
        # A direction nobody has looked in isn't a clue: he still starts where he remembers them.
        moves = self.first_turn(400, lambda pans: [0.2 if p > 30 else 0.5 for p in pans])
        self.assertEqual(moves[0][2], usual[0])

    def test_tells_how_a_look_round_went(self):
        sim = self.sim([Person("Alex", 70)])
        _, took = sim.find()
        (tried, found, who, seconds), = self.told
        self.assertAlmostEqual(found, 70, delta=10)
        self.assertEqual(who, "Alex")
        self.assertGreater(len(tried), 1)
        self.assertLessEqual(seconds, took + 0.1)
        sim = self.sim([])
        sim.find()
        (tried, found, who, _), = self.told
        self.assertEqual((found, who), (None, None))
        self.assertLess(min(tried), -60)
        self.assertGreater(max(tried), 60)

    def test_tells_nothing_when_it_would_be_wrong(self):
        sim = self.sim([], stuck_at=5)                 # his head doesn't turn
        sim.find()
        self.assertEqual(self.told, [])
        sim = self.sim([Person("Alex", 20)])           # nobody knows where his head is: he finds that out first
        sim.tracker.unsure = 40.0
        sim.find()
        self.assertAlmostEqual(self.told[0][1], 20, delta=5)
        sim = self.sim([Person("Alex", 0)])            # an error there is no reason not to find them
        sim.finder.searched = lambda *a: 1 / 0
        self.assertEqual(sim.find()[0], "Alex")


class GlimpseTests(unittest.TestCase):
    def test_goes_back_to_a_face_that_was_gone_before_he_could_tell_who_it_was(self):
        """2027-01-01, 20:51: one face at 73, gone again; then he turned back to -33, where he had last seen someone."""
        sim = Sim([Person("Alex", 75, clear=0.0)])
        picture, seen = sim.picture, [0]

        def shortly():
            boxes, gray, found = picture()
            seen[0] += bool(boxes)
            return (boxes if seen[0] <= 9 else []), gray, found
        sim.picture = shortly
        sim.finder.memory.last["Alex"] = (-33.0, 15.0, sim.now - 300)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            found, _ = sim.find()
        self.assertIsNone(found)
        self.assertIn("gone again before he could tell who it was", out.getvalue())
        self.assertLess(abs(sim.head() - 75), 25)
        self.assertTrue(sim.tracker.attending)             # (when their face turns up, he's on it)


class FindTests(unittest.TestCase):
    def test_no_second_look_round_right_after_one_in_vain(self):
        sim = Sim()
        sim.run(1)
        asyncio.run(sim.finder._go())
        t = sim.tracker
        t.attending, t.last_spot = True, (80, 15, sim.now)
        with mock.patch.object(sim.finder, "_go", mock.Mock(side_effect=AssertionError)):
            sim.finder.lost()
        self.assertFalse(sim.finder.active)

    def test_one_low_sighting_does_not_lower_the_whole_search(self):
        """2026-12-31: last seen once low down at the edge; then every search looked too low all round, and found nobody."""
        for where, tilt in ((-30, 42), (20, 40), (80, 42)):
            sim = Sim([Person("Alex", where, tilt)])
            sim.finder.places["Alex"] = (-123, -6, sim.now - 3 * 3600)
            sim.run(1)
            found, took = sim.find()
            self.assertEqual(found, "Alex", (where, tilt))
            self.assertLess(took, 8)
        sim = Sim()
        sim.finder.places["Alex"] = (-123, -6, sim.now - 3 * 3600)
        sim.run(1)
        self.assertIsNone(sim.find()[0])
        self.assertEqual(sim.tracker.tilt, config.FIND_TILT)      # he doesn't go on looking down there

    def test_a_sharp_still_says_where_someone_is_too(self):
        sim = Sim()
        sim.run(1)
        sim.tracker.view.gray = None
        sim.tracker.recognized = sim.now, Face((0, 0, 36, 44), 40.0, 25.0, 0.0, 0.0, "Alex")
        asyncio.run(sim.finder.notice())
        self.assertEqual(sim.finder.places["Alex"], (40.0, 25.0, sim.now))
        sim.finder.memory.forget()
        asyncio.run(sim.finder.notice())             # (once)
        self.assertEqual(sim.finder.places, {})

    def test_the_log_says_what_a_search_in_vain_showed(self):
        class Faceless(Sim):                 # (too dim, say, or turned away)
            def picture(self):
                _, pose, bodies = super().picture()
                return [], pose, bodies
        for sim, back in ((Sim(), "where he began"), (Faceless([Person("Alex", -100)], see_bodies=True), "where someone was"),
                          (Sim(), "where he last saw someone")):
            if "last saw" in back:
                sim.finder.places["Alex"] = (-110, 15, sim.now - 300)
            sim.run(1)
            with mock.patch("brain.finder.say") as say:
                self.assertIsNone(sim.find()[0])
            line = say.call_args[0][0]
            self.assertRegex(line, r"^\(he looked at -?\d+: \d pictures, light ")
            self.assertTrue(line.endswith(f"; then back to {back})"), line)
            self.assertEqual("a body at -10" in line, back == "where someone was", line)

    def test_nobody_at_the_newest_place_then_where_he_knew_someone(self):
        """Someone he couldn't name went off to one side; before that he had recognized Alex on the other."""
        sim = Sim([Person("Alex", -62)])
        sim.finder.places["Alex"] = (-60, 15, sim.now - 200)
        sim.tracker.last_spot = (80, 15, sim.now - 60)
        sim.run(1)
        found, _ = sim.find()
        self.assertEqual(found, "Alex")
        pans = [d for _, _, d in sim.moves()]
        self.assertGreater(pans[0], 60)
        self.assertLess(pans[1], -20)

    def test_finds_them_wherever_they_are(self):
        for play in (0, 8, 15):
            for where in range(-115, 116, 23):
                sim = Sim([Person("Alex", where)], play=play)
                sim.run(1)
                found, took = sim.find()
                self.assertEqual(found, "Alex", (play, where))
                self.assertLess(took, 8.0, (play, where))
                facing = max(-95, min(95, where))
                self.assertLess(abs(sim.head() - facing), config.TRACK_START + 8, (play, where, sim.head()))

    def test_quick_when_they_are_in_front_or_where_they_were(self):
        sim = Sim([Person("Alex", 10)])
        sim.run(1)
        self.assertLess(sim.find()[1], 1.0)
        sim = Sim([Person("Alex", -80)])
        sim.finder.places["Alex"] = (-80, 15, sim.now - 600)
        sim.run(1)
        found, took = sim.find()
        self.assertEqual(found, "Alex")
        self.assertLess(took, 2.0)

    def test_stays_with_a_face_he_can_not_place(self):
        """2026-12-30, in dim light: he had found them, couldn't tell who it was, and went on to the far left."""
        for where in (20, -60, 95):
            for voice in (None, "Alex"):
                sim = Sim([Person(None, where)])
                sim.finder.speaker = lambda: voice
                sim.run(1)
                found, took = sim.find()
                self.assertEqual((found, sim.tracker.guess, sim.tracker.who), ("", voice, None))
                self.assertLess(took, 8)
                self.assertLess(abs(sim.head() - where), 17)
                self.assertTrue(sim.finder.facing())
                n = len(sim.moves())
                for _ in range(5):               # they go on talking: he doesn't look for anyone else
                    sim.run(6)
                    self.assertTrue(sim.finder.facing())
                self.assertLessEqual(len(sim.moves()) - n, 1)

    def test_someone_he_knows_is_not_taken_for_another(self):
        sim = Sim([Person("Sam", 20), Person(None, -60)])
        sim.finder.speaker = lambda: "Alex"
        sim.run(1)
        self.assertEqual(sim.find()[0], "")
        self.assertLess(abs(sim.head() + 60), 17)

    def test_he_can_tell_later_who_it_is(self):
        sim = Sim([Person("Alex", 20, clear=0.0)])
        sim.finder.speaker = lambda: "Alex"
        sim.run(1)
        self.assertEqual(sim.find()[0], "")
        sim.people[0].clear = 1.0                # the light goes on
        sim.run(1)
        self.assertEqual((sim.tracker.who, sim.tracker.guess), ("Alex", None))

    def test_starts_where_he_last_saw_a_face_known_or_not(self):
        """2026-12-30: he had lost them at 95 right, and began in the middle, then went to the left."""
        sim = Sim([Person(None, 90)])
        sim.run(1)
        sim.find()
        sim.finder.stop()
        for m, t in ((sim.real["pan"], sim.now), (sim.tracker.motion["pan"], sim.now)):
            m.set_target(0, t)
        sim.tracker.pan = 0.0
        sim.run(60)
        n = len(sim.moves())
        found, took = sim.find()
        self.assertEqual(found, "")
        self.assertLess(took, 3)
        self.assertTrue(all(d > 0 for _, _, d in sim.moves()[n:]))

    def test_one_sweep_and_quick(self):
        """All round in under 8 seconds, from the nearer end across to the other."""
        for reach in (75.0, 95.0):
            for start in (0, 40, -70):
                with mock.patch.multiple(config, TRACK_PAN_MIN=-reach, TRACK_PAN_MAX=reach):
                    sim = Sim([], fps=5.5, lag=0.35)
                    sim.finder.places["Alex"] = (start, 15, sim.now)
                    sim.run(1)
                    seen, there = [], sim.finder._next

                    def note(*a):
                        seen.append((sim.now, there(*a)))
                        return seen[-1][1]
                    sim.finder._next, began = note, sim.now
                    sim.find()
                    first = next(i for i, (_, p) in enumerate(seen) if p is None or sim.finder._empty_looks > 1 and i and
                                 seen[i - 1][1] is None)
                    self.assertLess(seen[first][0] - began, 8.0, (reach, start))
                    pans = [start] + [p[0] for _, p in seen[:first]]
                    ways = [b > a for a, b in zip(pans, pans[1:])]
                    self.assertLessEqual(sum(a != b for a, b in zip(ways, ways[1:])), 1, pans)
                    self.assertLessEqual(max(abs(p) for p in pans), reach)

    def test_gone_for_a_moment_he_stays_then_looks_nearby(self):
        sim = Sim([Person("Alex", 10)])
        sim.run(1)
        sim.find()
        alex, sim.people = sim.people, []
        sim.run(2.5)
        self.assertTrue(sim.finder.facing())     # (a hand before the face, a look down)
        sim.run(3)
        self.assertFalse(sim.finder.facing())
        n = len(sim.moves())

        async def lost():
            sim.finder.lost()
            await sim.finder._task
        asyncio.run(lost())
        pans = [d for _, _, d in sim.moves()[n:]]
        self.assertLess(max(map(abs, pans)), 80)
        self.assertGreater(max(pans), 40)
        self.assertLess(min(pans), -25)
        self.assertLess(abs(sim.tracker.pan - 10), 12)       # nothing: back, and still theirs if they turn up
        self.assertTrue(sim.tracker.attending)
        sim.people = alex
        sim.run(3)
        self.assertTrue(sim.finder.facing())

    def test_a_distant_face_that_comes_and_goes(self):
        """2026-12-30: he lost them in the kitchen, looked elsewhere, and took 12.8 s to come back."""
        for seed in range(12):
            sim = Sim([Person(None, 20, size=14)], fps=5.5, lag=0.35, seed=seed)
            sim.finder.speaker = lambda: "Alex"
            sim.run(1)
            self.assertEqual(sim.find()[0], "")
            real, people = sim.picture, sim.people
            sim.people = []
            sim.run(4)
            sim.people, n, began = people, len(sim.moves()), sim.now

            def picture():
                boxes, gray, bodies = real()
                return boxes if sim.now - began > 0.5 and sim.rng.random() < 0.7 else [], gray, bodies
            sim.picture = picture
            found, took = sim.find()
            self.assertEqual(found, "", seed)
            self.assertLess(took, 3.0, seed)
            self.assertLess(max((abs(d - 20) for _, _, d in sim.moves()[n:]), default=0), 20, seed)

    def test_tiny_faces_are_looked_for_at_twice_the_size(self):
        t = Tracker(None, lambda *a: None)
        row = np.arange(15, dtype=np.float32)[None] * 2
        t._far = (W, H), mock.Mock(detect=mock.Mock(return_value=(1, row)))
        out = t._far_faces(np.zeros((H, W, 3), np.uint8), W, H)
        self.assertEqual(t._far[1].detect.call_args[0][0].shape, (2 * H, 2 * W, 3))
        self.assertEqual(out[0][:14].tolist(), list(range(14)))
        self.assertEqual(out[0][14], 28)         # (how sure it is stays)

    def test_the_two_limits(self):
        with mock.patch.multiple(config, TRACK_PAN_MIN=-40.0, TRACK_PAN_MAX=70.0):
            sim = Sim([])
            sim.run(1)
            sim.find()
            self.assertEqual(min(d for _, _, d in sim.moves()), -40)
            self.assertTrue(50 < max(d for _, _, d in sim.moves()) <= 70)

    def test_a_neck_that_sticks_far_out_is_kept_from_there(self):
        """2026-12-30: at the far left his neck didn't come back, five times."""
        sim = Sim([Person("Alex", 40)], play=8)
        sim.finder.places["Alex"] = (-94, 15, sim.now)
        sim.run(1)
        turn, tries = sim.turn, []

        def jam(kind, deg):
            if kind == "pan" and sim.head() < -85 and deg > -80 and not tries:
                tries.append(sim.now)            # one move gets lost
                sim.sent.append((sim.now, kind, deg))
                return
            turn(kind, deg)
        sim.turn = jam
        found, took = sim.find()
        self.assertEqual(found, "Alex")          # he went on
        self.assertEqual(sim.tracker.reach()[0], config.TRACK_PAN_MIN)        # (once isn't enough to say so)
        self.assertEqual(sim.tracker.reach()[1], config.TRACK_PAN_MAX)
        self.assertLess(abs(sim.head() - 40), 17)
        self.assertTrue(tries)

    def test_recognized_in_only_some_pictures(self):
        for seed in range(8):
            sim = Sim([Person("Alex", 60, clear=0.4)], seed=seed)
            sim.run(1)
            self.assertEqual(sim.find()[0], "Alex", seed)

    def test_the_voice_picks_between_two_people(self):
        for who, where in (("Alex", -30), ("Sam", 35)):
            sim = Sim([Person("Alex", -30, size=90), Person("Sam", 35)])
            sim.finder.speaker = lambda: who
            sim.run(1)
            self.assertEqual(sim.find()[0], who)
            self.assertLess(abs(sim.head() - where), 17)

    @mock.patch.object(config, "TRACK_TILT_MAX", 85.0)       # (further up than he may by default)
    def test_a_waist_leads_up_to_the_face(self):
        """Someone standing close: their head is far above the picture."""
        for where, up in ((0, 72), (20, 65), (-60, 70), (80, 60)):
            for see in (False, True):
                sim = Sim([Person("Alex", where, tilt=up)], see_bodies=see)
                sim.run(1)
                found, took = sim.find()
                if see:
                    self.assertEqual(found, "Alex", (where, up))
                    self.assertLess(took, 8, (where, up))
                    self.assertGreater(sim.head("tilt"), 40)
                else:
                    self.assertIsNone(found)          # by faces alone he never gets there

    def test_an_arm_at_the_edge_leads_to_them_first(self):
        for side in (-1, 1):
            sim = Sim([Person("Alex", side * 44)], see_bodies=True)
            sim.run(1)
            found, took = sim.find()
            self.assertEqual(found, "Alex")
            self.assertTrue(all(d * side > 0 for _, _, d in sim.moves()), sim.moves())   # straight there
            self.assertLess(took, 4)

    def test_no_one_there_ends_and_goes_back(self):
        sim = Sim([])
        sim.run(1)
        found, took = sim.find()
        self.assertIsNone(found)
        self.assertLess(took, config.FIND_MAX_S + 2)
        self.assertLess(abs(sim.head()), 10)
        self.assertFalse(sim.tracker.attending)
        self.assertLessEqual(max(abs(d) for _, _, d in sim.moves()), config.PAN_REACH)
        self.assertGreater(max(d for _, _, d in sim.moves()), 90)          # he used his whole reach
        self.assertLess(min(d for _, _, d in sim.moves()), -90)

    def test_no_pictures_at_all(self):
        sim = Sim([Person("Alex", 0)], fps=0.01)
        sim.next_frame = 1e9
        found, took = sim.find()
        self.assertIsNone(found)
        self.assertLess(took, config.FIND_MAX_S + 5)

    def test_hot_looks_in_one_place_only(self):
        sim = Sim([Person("Alex", -90)])
        sim.finder.hot = lambda: True
        sim.run(1)
        self.assertIsNone(sim.find()[0])
        self.assertLessEqual(len(sim.moves()), 1)

    def test_a_stuck_neck_stops_the_search(self):
        sim = Sim([Person("Alex", 90)], stuck_at=12.0)
        sim.run(1)
        self.assertIsNone(sim.find()[0])
        self.assertGreater(sim.tracker.stuck_until, sim.now)
        self.assertLessEqual(len(sim.moves()), 6)          # there and back, and twice more
        n = len(sim.sent)
        sim.tracker.attending = True
        sim.people = [Person("Alex", 40)]
        sim.finder.stop()
        sim.tracker.attending = True
        sim.run(20)
        sim.run(200)
        self.assertLessEqual(len(sim.sent) - n, 3 * 220 / 30 + 3)      # a try now and then, no more
        self.assertGreaterEqual(len(sim.tracker.fails), 3)


class FollowTests(unittest.TestCase):
    def follow(self, sim):
        sim.tracker.attending = True
        return sim

    def test_still_person_means_a_still_head(self):
        """Any neck, a wrong idea of the lens, late pictures: it settles, and doesn't swing."""
        for play in (0, 5, 10, 16):
            for fov in (62, 80, 92):
                for lag in (0.1, 0.35):
                    sim = self.follow(Sim([Person("Alex", 26)], play=play, fov=fov, lag=lag))
                    sim.run(12)
                    self.assertLessEqual(len(sim.moves()), 5, (play, fov, lag, sim.moves()))
                    n = len(sim.moves())
                    sim.run(20)
                    self.assertEqual(len(sim.moves()), n, (play, fov, lag))
                    self.assertLess(abs(sim.head() - 26), 14, (play, fov, lag))

    def test_no_nodding_on_and_on(self):
        """2027-01-01, 18:59: told to tilt 11 deg, the face moved 22, and he went up and down for a minute, with someone
        further to his left than his neck goes."""
        for scale in (1.0, 1.5, 1.85, 2.3, 3.0):
            for where in (-115, -40):
                for up in (-12, 14):
                    sim = Sim([Person("Alex", where, tilt=up)], play=14)
                    sim.tilt_scale = scale
                    sim.turn("pan", max(where, -95))
                    sim.tracker.note_pose(pan=max(where, -95))
                    sim.run(3)
                    sim.sent.clear()
                    sim = self.follow(sim)
                    sim.run(60)
                    tilts = [(round(t - 1000), round(d)) for t, k, d in sim.sent if k == "tilt"]
                    self.assertLessEqual(len(tilts), 4, (scale, where, up, tilts))
                    self.assertLess(abs(sim.head("tilt") - up), 20, (scale, where, up, tilts))

    def test_he_still_looks_up_and_down_after_someone(self):
        sim = self.follow(Sim([Person("Alex", 0, tilt=0)]))
        for tilt in (20, -15, 20):                   # (they stand up, sit down, stand up)
            sim.people[0].tilt = tilt
            sim.run(25)
            self.assertLess(abs(sim.head("tilt") - tilt), 10)

    def test_a_neck_that_sticks_is_not_pushed_on_by_small_turns(self):
        for off in (12, 18, 25):
            sim = self.follow(Sim([Person("Alex", 5 + off)], stuck_at=5.0))
            sim.run(130)
            self.assertLess(max(abs(d) for _, _, d in sim.moves()), 60, (off, sim.moves()))
            self.assertGreaterEqual(len(sim.tracker.fails), 3)
            self.assertLessEqual(len(sim.moves()), 18, (off, sim.moves()))

    def test_late_pictures_do_not_turn_him_away(self):
        """2026-12-30: he found someone, then turned 57 degrees away from them, and locked his neck."""
        for lag in (0.25, 0.8, 1.5, 2.5):
            for leans in (0, -14, 14):
                sim = Sim([Person("Alex", 60)], play=14)
                sim.run(1)
                self.assertEqual(sim.find()[0], "Alex")
                sim.lag = lag                              # he's talking now, and WiFi is busy
                sim.people[0].pan += leans
                sim.track.clear()
                sim.run(20)
                where = sim.people[0].pan
                self.assertLess(max(abs(h - where) for _, h in sim.track), 30, (lag, leans))
                self.assertLess(abs(sim.head() - where), 14, (lag, leans))
                self.assertEqual(sim.tracker.fails, [], (lag, leans))

    def test_something_on_his_dome_that_looks_like_a_face(self):
        """It's at the same spot in the picture wherever he turns."""
        for who in ("Alex", None):
            sim = Sim([Person("Alex", 60, clear=1.0 if who else 0.0)], play=14)
            sim.run(1)
            sim.find()
            real = sim.picture

            def picture():
                boxes, gray, bodies = real()
                return [((60, 300, 90, 90), None)] + (boxes if sim.rng.random() < 0.3 else []), gray, bodies
            sim.picture = picture
            n = len(sim.moves())
            sim.run(40)
            if who:
                self.assertLess(abs(sim.head() - 60), 15)
            else:                                          # can't know better at first, but he sees through it
                self.assertLessEqual(len(sim.moves()) - n, 6, sim.moves())

    def test_a_neck_that_fails_once(self):
        """One bad turn costs a few seconds, and his name always gets a try."""
        sim = Sim([Person("Alex", 60)], stuck_at=2.0)
        sim.run(1)
        free, turn = sim.stuck_at, sim.turn

        def unstick(kind, deg):
            if len(sim.moves()) >= 2:
                sim.stuck_at = None
            turn(kind, deg)
        sim.turn = unstick
        found, took = sim.find()
        self.assertEqual(found, "Alex")
        self.assertLess(took, 13)

        t = sim.tracker
        t.fails, t.stuck_until = [sim.now], sim.now + 3
        self.assertTrue(t.called())
        t.fails, t.stuck_until = [sim.now - 9, sim.now - 5, sim.now], sim.now + 600
        self.assertFalse(t.called())                       # three in a row: rest a minute at least
        sim.now += 61
        self.assertTrue(t.called())

    def test_lands_short_from_one_side_only(self):
        """The real neck with its dome on: right on target turning left, 12 degrees short turning right."""
        for where in (-14, 14):
            sim = self.follow(Sim([Person("Alex", where)], play=12, off=-6))
            for goes in (where, -where, where):
                sim.people[0].pan = goes * 0.9
                sim.run(8)
                self.assertLess(abs(sim.head() - goes * 0.9), 12, (where, goes, sim.head()))
            self.assertEqual(sim.tracker.stuck_until, 0.0)
            self.assertLessEqual(len(sim.moves()), 8)
        for where in range(-115, 116, 23):
            sim = Sim([Person("Alex", where)], play=12, off=-6)
            sim.run(1)
            self.assertEqual(sim.find()[0], "Alex", where)
            self.assertEqual(sim.tracker.stuck_until, 0.0)

    def test_wifi_stalls_do_not_make_it_swing(self):
        sim = self.follow(Sim([Person("Alex", 26)]))
        for _ in range(6):
            sim.run(0.8)
            sim.stall_until = sim.now + 1.5
            sim.run(1.6)
        sim.run(3)
        self.assertLess(max(h for _, h in sim.track), 48)
        self.assertGreater(min(h for _, h in sim.track), -8)
        self.assertLess(abs(sim.head() - 26), 12)

    def test_follows_someone_walking(self):
        sim = self.follow(Sim([Person("Alex", -40)], fps=5))
        sim.run(3)
        behind = []
        while sim.people[0].pan < 60:
            sim.people[0].pan += 0.15           # 15 deg a second
            sim.step()
            behind.append(abs(sim.head() - sim.people[0].pan))
        self.assertLess(max(behind), 45)        # never out of the picture
        sim.run(3)
        self.assertLess(abs(sim.head() - 60), 14)
        self.assertLess(len(sim.moves()), 24)   # (small steps after them, without stopping)

    def test_stays_on_who_it_turned_to(self):
        sim = self.follow(Sim([Person("Alex", -20), Person("Sam", 25, size=120)]))
        sim.tracker.who = "Alex"
        sim.run(5)
        self.assertLess(sim.head(), 0)

    @mock.patch.object(config, "TRACK_TILT_MAX", 85.0)
    def test_they_stand_up(self):
        sim = self.follow(Sim([Person("Alex", 10)], see_bodies=True))
        sim.run(3)
        sim.people[0].tilt = 65
        sim.run(5)
        self.assertGreater(sim.head("tilt"), 45)
        n = len(sim.sent)
        sim.run(10)
        self.assertEqual(len(sim.sent), n)

    def test_facing_away_does_not_make_it_wander(self):
        sim = self.follow(Sim([Person("Alex", 10)], see_bodies=True))
        sim.run(3)
        real = sim.picture
        sim.picture = lambda: ([], *real()[1:])          # their back: a body, no face
        n = len(sim.sent)
        sim.run(20)
        self.assertLessEqual(len(sim.sent) - n, 4)

    def test_a_head_that_does_not_tilt(self):
        """2026-12-30: told to look down, step by step to the end, with the face just as far below him all the time."""
        for stays in (38, 18, -2, -20):                   # (in one big step, and in small ones)
            sim = self.follow(Sim([Person("Alex", 20, tilt=8)]))
            sim.tilt_stays = stays
            sim.run(60)
            tilts = [(t, d) for t, k, d in sim.sent if k == "tilt"]
            self.assertTrue(sim.tracker.tilt_locked)
            self.assertLess(max(abs(d) for _, d in tilts), 45, tilts)        # it doesn't creep to the end of its range
            self.assertLessEqual(len(tilts), 8, tilts)
            sim.people[0].pan, n = -10, len(sim.sent)     # from then on nothing moves, whoever asks
            self.assertIsNone(sim.tracker.lean(0, 4))
            self.assertIsNone(sim.tracker.lean(0, 0, home=True))
            sim.run(20)
            self.assertFalse(sim.tracker.called())
            asyncio.run(sim.finder.find())
            self.assertEqual(sim.sent[n:], [])
            sim.tracker.unlock_tilt()                     # a tilt check passed
            sim.tilt_stays = None
            sim.tracker.attending = True
            sim.run(8)
            self.assertLess(abs(sim.head() + 10), 14)

    def test_no_tilt_at_all_while_it_rests(self):
        sim = self.follow(Sim([Person("Alex", 20, tilt=25)]))
        sim.tilt_stays = 0
        while not sim.tracker._tilt_fails and sim.now < 1030:
            sim.step()
        t, now, n = sim.tracker, sim.now, len(sim.sent)
        self.assertEqual(t._tilt_fails, 1)
        while sim.now < now + config.TILT_REST_S - 0.1:
            sim.step()
            if round(sim.now * 100) % 40 == 0:            # gestures go on, but only from side to side
                before = t.motion["tilt"].target
                pose = t.lean(3, 6)
                self.assertTrue(pose is None or pose[1] == before)
                t.note_pose(tilt=-20)
                self.assertEqual(t.motion["tilt"].target, before)
        self.assertEqual([s for s in sim.sent[n:] if s[1:] != ("pan", s[2]) and s[2]], [])
        self.assertFalse(t.tilt_locked)

    def test_the_way_down_from_high_up_begins_with_play(self):
        for want, seen, fails in ((-10, 0, 0), (-18, 0, 0), (-25, -9, 0), (-25, 0, 1), (-45, -12, 1)):
            sim = Sim([])
            t = sim.tracker
            t.tilt = 45.0 + want
            t.motion["tilt"].set_target(t.tilt, sim.now)
            mv = Move(None, True, 0.0, 0.0, 0.0, False, tilted=(45.0, 45.0 + want), at=sim.now)
            t._check_tilt(mv, seen, sim.now)
            self.assertEqual(t._tilt_fails, fails, (want, seen))
            self.assertEqual(sim.sent, [(sim.now, "tilt", 0.0)] if fails and want != -45 else [])
            self.assertEqual(t.may_tilt(), not fails)

    def tilted_at(self, deg, **kw):
        sim = Sim([Person("Alex", 0, tilt=deg)], **kw)
        self.told(sim, deg)
        sim.run(6)
        self.assertEqual(sim.tracker._tilt_fails, 0)
        sim.sent.clear()
        return sim

    def told(self, sim, deg, **kw):
        """A tilt sent by something else than the tracker."""
        if sim.tracker.may_tilt(deg):
            sim.turn("tilt", deg)
        sim.tracker.note_pose(tilt=deg, **kw)

    def test_a_head_that_stays_up_is_freed(self):
        """2026-12-30, 19:17 to 19:21: up at 30 or 40, sent down in small steps or in one move, he stayed there and
        ignored level, until it was sent once more with the servo's signal off in between."""
        for up in (30, 40):
            for path in ((up - 10, 0), (0,), (up - 10, up - 20, up - 28), (up - 20,), (up - 10, up - 20, 5)):
                for lag, fps in ((0.3, 9), (0.5, 5), (1.0, 5)):
                    for wait in (0.5, 2.5):
                        for by_hand in (False, True):
                            sim = self.tilted_at(up, fps=fps, lag=lag)
                            sim.jams = 1
                            for deg in path:
                                self.told(sim, deg, judge=not by_hand)
                                sim.run(wait)
                            sim.run(12)
                            case = (up, path, lag, fps, wait, by_hand)
                            t = sim.tracker
                            self.assertIsNone(sim.jammed, case)
                            self.assertEqual((t._rescue, t._top, t.tilt_locked, t._tilt_fails), (None, None, False, 0), case)
                            self.assertEqual(sim.head("tilt"), t.motion["tilt"].target, case)
                            self.assertLess(sum(d == 0 for _, _, d in sim.sent), 5, case)
                            if wait > 2 and len(path) == 1:     # and he goes on where he was going
                                self.assertEqual(sim.head("tilt"), path[-1], case)

    def test_noticed_within_two_seconds_and_freed_in_six(self):
        sim = self.tilted_at(30, fps=5.5, lag=0.4)
        sim.jams = 1
        began = sim.now
        self.told(sim, 0)
        while sim.jammed is not None and sim.now < began + 20:
            sim.run(0.1)
        self.assertLess(sim.now - began, 6.0)

    def test_twice_and_then_the_lock(self):
        sim = self.tilted_at(35)
        sim.jams, sim.jam_for = 1, 1
        self.told(sim, 0)
        sim.run(15)
        self.assertFalse(sim.tracker.tilt_locked)              # the second time freed him
        self.assertIsNone(sim.jammed)
        sim = self.tilted_at(35)
        sim.jams, sim.jam_for = 1, 9
        self.told(sim, 0)
        sim.run(20)
        self.assertTrue(sim.tracker.tilt_locked)
        self.assertEqual([d for _, _, d in sim.sent], [0, 0, 0])

    def test_coming_down_as_told_nothing_more_is_sent(self):
        for up in (20, 30, 40):
            for to in (up - 5, up - 10, up - 15, 0, -20):
                for lag in (0.3, 1.0):
                    sim = self.tilted_at(up, lag=lag)
                    self.told(sim, to)
                    sim.run(12)
                    self.assertEqual([d for _, _, d in sim.sent], [to], (up, to, lag))

    def test_no_picture_to_tell_level_once_more(self):
        sim = self.tilted_at(35)
        sim.tracker.same = sim.tracker.tilted = lambda a, b: None
        sim.jams = 1
        self.told(sim, 0)
        sim.run(12)
        self.assertEqual([d for _, _, d in sim.sent], [0, 0])
        self.assertIsNone(sim.jammed)
        self.assertFalse(sim.tracker.tilt_locked)

    def test_following_goes_on_after_a_rescue(self):
        sim = Sim([Person("Alex", 0, tilt=38)])
        sim.tracker.enabled = True
        sim.run(5)
        self.assertGreater(sim.head("tilt"), 25)
        sim.jams = 1
        sim.people[0].tilt = 8
        sim.run(12)
        self.assertIsNone(sim.jammed)
        self.assertLess(abs(sim.head("tilt") - 8), config.TRACK_START + 1)
        self.assertFalse(sim.tracker.tilt_locked)

    def test_he_does_not_look_up_for_long_with_no_one_there(self):
        sim = self.tilted_at(35)
        sim.run(40)
        self.assertEqual(sim.sent, [])
        sim.run(30)
        self.assertEqual([d for _, _, d in sim.sent], [0])
        for needed in (True, False):                           # someone there, or something to watch
            sim = Sim([] if needed else [Person("Alex", 0, tilt=35)])
            sim.tracker.enabled, sim.tracker.needed = not needed, lambda: needed
            if needed:
                self.told(sim, 35)
            sim.run(100)
            self.assertGreater(sim.head("tilt"), 25)

    def test_the_false_alarms_of_18_38(self):
        """2026-12-30: 30, then 20 and 0 within two seconds, then to sleep with the camera stopping. The pictures still
        showed him up at 30 and he was sent back there, twice."""
        for wait in (None, 0.3, 1.0, 2.0):
            for fps in (2, 5, 9):
                for lag, stirs in ((0.3, 0), (1.0, 0), (0.3, 3)):
                    sim = self.tilted_at(30, fps=fps, lag=lag)
                    t = sim.tracker
                    sim.tilt_stays = 29                        # what the pictures show from here on
                    sim.off = stirs                            # (and something in them changes, but not from tilting)
                    if wait:
                        self.told(sim, 20)
                        sim.run(wait)
                    self.told(sim, 0)
                    sim.run(1.6)
                    self.told(sim, 0)                          # to sleep: centered again, fewer pictures, a late burst
                    t.asleep, sim.fps, sim.stall_until = True, 2, sim.now + 2.5
                    sim.run(12)
                    self.assertEqual((t._tilt_fails, t.tilt_locked), (0, False), (wait, fps, lag))
                    self.assertLessEqual({d for _, _, d in sim.sent}, {20, 0}, (wait, fps, lag))    # never up again
                    self.assertEqual(t.motion["tilt"].target, 0)

    def test_no_failure_without_good_pictures(self):
        for how in ("asleep", "held up", "by hand", "hardly any"):
            sim = self.tilted_at(0)
            sim.tilt_stays = 0
            self.told(sim, 25, judge=how != "by hand")
            sim.tracker.asleep = how == "asleep"
            if how == "held up":
                sim.stall_until = sim.now + 1.5
            sim.run(2.5 if how == "hardly any" else 10)
            self.assertEqual(sim.tracker._tilt_fails, 0, how)
        sim = self.tilted_at(0)                                # and with good ones it is one, and he goes level
        sim.tilt_stays = 0
        self.told(sim, 25)
        sim.run(10)
        self.assertEqual((sim.tracker._tilt_fails, sim.sent[-1][1:]), (1, ("tilt", 0.0)))

    def test_level_goes_through_while_it_rests(self):
        sim = self.tilted_at(0)
        t = sim.tracker
        t._tilt_rest = sim.now + 5
        t.tilt = 20.0
        t.motion["tilt"].set_target(20.0, sim.now)
        t.note_pose(tilt=10.0)
        self.assertEqual(t.tilt, 20.0)
        t.note_pose(tilt=0.0)
        self.assertEqual((t.tilt, t.motion["tilt"].target), (0.0, 0.0))

    def test_never_past_the_two_tilt_settings(self):
        for tilt in (70, -70):
          with mock.patch.object(config, "TRACK_TILT_MAX", 30.0), mock.patch.object(config, "TRACK_TILT_MIN", -30.0):
            sim = self.follow(Sim([Person("Alex", 0, tilt=tilt)]))
            sim.tracker.motion["tilt"].set_target(math.copysign(30, tilt), sim.now)
            sim.real["tilt"].set_target(math.copysign(30, tilt), sim.now)
            sim.tracker.tilt = math.copysign(30, tilt)
            sim.run(10)
            self.assertLessEqual(max([abs(d) for _, k, d in sim.sent if k == "tilt"] or [0]), 30)
            self.assertLessEqual(abs(sim.tracker.lean(0, 8)[1]), 30)

    def test_not_while_something_else_moves_the_head(self):
        sim = self.follow(Sim([Person("Alex", 35)]))
        sim.tracker.free = lambda: False
        sim.run(5)
        self.assertEqual(sim.sent, [])


class HonestTurnTests(unittest.TestCase):
    """2026-12-30, 20:53: a turn that failed while he talked went unnoticed, and the next one, which worked, was called
    a failure."""

    def robot(self):
        sim = Sim([Person("Alex", -60)], play=8, fps=5.5, lag=0.35)
        observe = sim.tracker.observe
        sim.tracker.observe = lambda b, w, h, g, now, at, looked, img: observe(b, w, h, g, now, at, looked, img, at - 0.3)
        sim.turn("pan", -77.0)
        sim.tracker.note_pose(pan=-77.0)
        sim.run(5)
        return sim

    def test_noticed_while_he_talks_and_the_tilt_is_not_blamed(self):
        sim = self.robot()
        sim.turn("tilt", 20.0)
        sim.tracker.note_pose(tilt=20.0)
        sim.run(3)
        sim.turn("tilt", 0.0)                       # the turn itself gets lost
        sim.tracker.note_pose(pan=0.0, tilt=0.0)
        for i in range(60):
            sim.tracker.lean(4.0 * (i % 2), 0.0)
            sim.run(0.1)
            if sim.tracker.fails:
                break
        self.assertEqual((len(sim.tracker.fails), sim.tracker._tilt_fails), (1, 0))
        self.assertTrue(sim.tracker.turn_failed())
        self.assertLess(abs(sim.tracker.pan + 77), 2)

    def test_he_did_turn_but_was_there_already(self):
        sim = self.robot()
        sim.tracker.pan = 0.0                       # he thinks he's at the middle
        for m in (sim.tracker.motion["pan"],):
            m.pos = m.target = m.head = 0.0
        sim.run(3)
        sim.turn("pan", 0.0)                        # the servo starts from where the robot thinks it is
        sim.run(0.5)
        sim.turn("pan", -77.0)
        sim.tracker.note_pose(pan=-77.0)
        sim.run(6)
        self.assertEqual(sim.tracker.fails, [])
        self.assertEqual(sim.tracker.pan, -77.0)

    def test_a_plain_wall_is_no_proof_and_he_keeps_following(self):
        """2026-12-30, 21:43: in front of a plain wall a turn that worked was called a failure. It cost 3 s, and his left
        side ended at 42 for half an hour."""
        for see in (lambda a, b, p: None, None):
            sim = self.robot()
            t = sim.tracker
            t.same = lambda a, b: None
            t.measure = t.tilted = lambda a, b: None
            seen = []
            def passing(a, b, people):                  # someone walks through the picture: another value in each
                if not any(b is s for s in seen):
                    seen.append(b)
                return ((0.0, 0.0), (-6.0, 0.0), None, (6.0, 1.0))[len(seen) % 4]
            t.clearly = see or passing
            t.attending = True
            for _ in range(700):
                sim.people[0].pan = min(20.0, sim.people[0].pan + 0.25)
                sim.step()
            self.assertEqual((t.fails, t.reach()), ([], (config.TRACK_PAN_MIN, config.TRACK_PAN_MAX)))
            self.assertLess(abs(sim.head() - 20), 14)

    def test_a_side_is_limited_after_three_clear_failures_until_a_turn_works(self):
        sim = self.robot()
        t = sim.tracker
        real, sim.turn = sim.turn, lambda *a: None                    # really jammed
        for n in (2, 3):                     # (the first time he tries again by himself, after a rest)
            t.note_pose(pan=0.0)
            sim.run(20)
            self.assertEqual(len(t.fails), n)
            self.assertAlmostEqual(t.pan, -77, delta=2)
            self.assertEqual(t.reach()[0] > config.TRACK_PAN_MIN, n == 3)
        limited = t._jam
        t.called()                           # his name: the people may be on that side
        self.assertEqual(t.reach()[0], config.TRACK_PAN_MIN)
        t._jam, t.stuck_until = limited, sim.now + 20
        sim.turn = real
        sim.run(21)
        sim.turn("pan", -20.0)
        t.note_pose(pan=-20.0)
        sim.run(3)
        self.assertEqual((t.fails, t.reach()[0]), ([], config.TRACK_PAN_MIN))

    def test_someone_passing_by_does_not_hide_a_failure(self):
        sim = self.robot()
        real, sim.tracker.same = sim.tracker.same, lambda a, b: False if 1 < sim.now - t0 < 1.6 else real(a, b)
        t0 = sim.now
        sim.tracker.note_pose(pan=0.0)
        sim.run(6)
        self.assertEqual(len(sim.tracker.fails), 1)


class WalkTests(unittest.TestCase):
    """Someone walks past at a normal pace: some 30 degrees a second at two metres."""

    def walk(self, to, start=-50, speed=30.0, away=False, blind=0.3, **sim):
        sim = Sim([Person("Alex", start, clear=0.4)], **{"play": 14, "fps": 5, "lag": 0.35, "see_bodies": True, **sim})
        sim.tracker.measure = lambda a, b: None if a is None or b is None or sim.rng.random() < blind else (
            b[0] - a[0] + sim.rng.gauss(0, 0.6))
        sim.run(1)
        self.assertEqual(sim.find()[0], "Alex")
        real, person, seen = sim.picture, sim.people[0], []

        def picture():
            boxes, gray, bodies = real()
            hidden = (away and walking) or sim.rng.random() < 0.15
            return [] if hidden else boxes, gray, bodies
        sim.picture = picture
        for goal in to:
            walking = True
            while abs(person.pan - goal) > 0.01:
                person.pan += max(-speed * 0.01, min(speed * 0.01, goal - person.pan))
                sim.step()
                if sim.tracker.walking and round(sim.now * 100) % 10 == 0:
                    sim.tracker._aim_ahead(sim.now)
                seen.append(abs(sim.head() - person.pan) < 33)
            walking = False
            sim.run(1.5)
        sim.run(4)
        self.assertEqual(sim.tracker.fails, [])
        return sim, sum(seen) / len(seen)

    def test_keeps_up_with_someone_walking(self):
        for speed, share in ((12, 0.95), (30, 0.8)):
            for play, off in ((14, 0), (12, -6)):
                for fps in (5, 9):
                    for seed in (1, 2):
                        case = (speed, play, fps, seed)
                        sim, seen = self.walk((50, -20), speed=speed, play=play, off=off, fps=fps, seed=seed)
                        self.assertGreater(seen, share, case)
                        self.assertLess(abs(sim.head() + 20), 16, case)
                        self.assertFalse(sim.tracker.walking, case)

    def test_by_their_body_when_they_look_away(self):
        for seed in (1, 2, 3):
            sim, seen = self.walk((50,), away=True, seed=seed)
            self.assertGreater(seen, 0.8, seed)
            self.assertLess(abs(sim.head() - 50), 16, seed)

    def test_looks_on_the_side_where_they_left(self):
        for start, to in ((0, 70), (10, -60)):
            sim, _ = self.walk((to,), start=start, speed=110)       # they run
            self.assertLess(abs(sim.head() - to), 16, to)

    def test_no_walking_in_late_pictures_of_his_own_turn(self):
        """The person stands still and the whole room moves: that's him."""
        sim = Sim([Person("Alex", 20)], play=0)
        sim.tracker.attending = True
        sim.run(3)
        t = sim.tracker
        for pan in (0.0, 8.0, 16.0):
            t.observe([((int(200 + 6 * pan), 300, 70, 70), "Alex")], W, H, (pan, 0.0), sim.now, sim.now, True, None)
            sim.now += 0.2
            self.assertFalse(t.walking)

    def test_a_neck_that_sticks_while_they_walk(self):
        sim = Sim([Person("Alex", 0)], stuck_at=4.0)
        sim.tracker.attending = True
        sim.run(2)
        while sim.people[0].pan < 60:
            sim.people[0].pan += 0.3
            sim.step()
        sim.run(12)
        self.assertGreater(len(sim.tracker.fails), 0)
        self.assertLess(len(sim.moves()), 40)


class WhileTalkingTests(unittest.TestCase):
    """His own gestures and sway go on top of following."""

    def talk(self, sim, goes=None, seconds=30.0, speed=30.0):
        """He talks for a while; goes: where the person walks meanwhile. Returns the share of that with them in view."""
        t, person, seen = sim.tracker, sim.people[0], []
        plan, until = [], sim.now + seconds
        while sim.now < until:
            if not plan:
                wait = sim.now + sim.rng.uniform(2.2, 3.5)
                if sim.rng.random() < 0.3:                 # a wiggle
                    plan = [(wait + i * 0.16, d) for i, d in enumerate(((-5, 6), (5, 1), (-4, 6), (4, 1), (0, 0)))]
                elif sim.rng.random() < 0.5:               # a nod
                    plan = [(wait, (0, -2.5)), (wait + 0.22, (0, 0))]
                else:
                    plan = [(wait, (sim.rng.uniform(-3, 3), 0))]
            if sim.now >= plan[0][0]:
                pose = t.lean(*plan.pop(0)[1])
                if pose is not None:
                    sim.turn("pan", pose[0])
                    sim.turn("tilt", pose[1])
            if goes is not None and abs(person.pan - goes) > 0.01 and sim.now > until - seconds + 4:
                person.pan += max(-speed * 0.01, min(speed * 0.01, goes - person.pan))
                seen.append(abs(sim.head() - person.pan) < 33)
            sim.step()
            if t.walking and round(sim.now * 100) % 10 == 0:
                t._aim_ahead(sim.now)
        return sum(seen) / len(seen) if seen else 1.0

    def test_his_own_moves_do_not_send_him_after_anyone(self):
        for seed in range(6):
            for play, off in ((14, 0), (12, -6)):
                sim = Sim([Person("Alex", 26)], play=play, off=off, seed=seed, fps=8, lag=0.4)
                sim.tracker.attending = True
                sim.run(6)
                aimed = sim.tracker.pan
                self.talk(sim, seconds=40)
                self.assertLess(abs(sim.tracker.pan - aimed), 16, (seed, play))
                self.assertLess(abs(sim.head() - 26), 17, (seed, play))
                self.assertEqual(sim.tracker.fails, [], (seed, play))
                self.assertFalse(sim.tracker.walking)

    def test_follows_them_while_he_talks(self):
        for seed in range(6):
            sim = Sim([Person("Alex", -40, clear=0.5)], play=14, seed=seed, fps=8, lag=0.45, see_bodies=True)
            sim.tracker.attending = True
            sim.run(5)
            self.assertGreater(self.talk(sim, goes=45, seconds=14), 0.8, seed)
            self.assertLess(abs(sim.head() - 45), 18, seed)

    def test_only_big_turns_while_someone_speaks(self):
        sim = Sim([Person("Alex", 14)], play=8)
        sim.tracker.attending, sim.tracker.quiet = True, lambda: True      # the servos would hum over their words
        sim.run(5)
        self.assertEqual(sim.moves(), [])
        sim.people[0].pan = 30
        sim.run(5)
        self.assertLess(abs(sim.head() - 30), 14)

    def test_leaning_waits_for_a_turn_to_be_seen(self):
        sim = Sim([Person("Alex", 28)])
        sim.tracker.attending = True
        while not sim.moves() and sim.now < 1010:
            sim.step()
        self.assertIsNone(sim.tracker.lean(5, 5))
        self.assertIsNotNone(sim.tracker.lean(0, 0, home=True))
        sim.run(5)
        self.assertEqual(sim.tracker.lean(5, 0)[0], round(sim.tracker.pan + 5, 1))
        sim.tracker.note_pose(pan=0.0)                    # told where to look: that's where, with no offset
        self.assertEqual(sim.tracker.motion["pan"].target, 0.0)


class TwoPeopleTests(unittest.TestCase):
    """Someone next to the person he talks to, and each of them missed in some pictures."""

    def pair(self, gap, seed, who="Alex"):
        sim = Sim([Person("Alex", 8, clear=0.4), Person(None, 8 + gap, size=74)], play=14, seed=seed, fps=5.5, lag=0.45,
                  see_bodies=True)
        sim.tracker.attending, sim.tracker.who, real = True, who, sim.picture
        sim.tracker.measure = lambda a, b: None if a is None or b is None or sim.rng.random() < 0.3 else (
            b[0] - a[0] + sim.rng.gauss(0, 0.6))

        def picture():
            boxes, gray, bodies = real()
            return [((x + int(sim.rng.gauss(0, 4)), y, w, h), name) for (x, y, w, h), name in boxes
                    if sim.rng.random() < 0.7], gray, bodies
        sim.picture = picture
        return sim

    def test_two_people_are_not_one_who_walks(self):
        for who in ("Alex", None):
            for gap in (12, 18, -15):
                for seed in range(8):
                    with mock.patch("brain.tracker.say") as said:
                        sim = self.pair(gap, seed, who)
                        sim.run(20)
                    self.assertFalse([c for c in said.call_args_list if "is walking" in c.args[0]], (who, gap, seed))
                    if who:              # he doesn't look from one to the other either
                        self.assertLessEqual(len([m for m in sim.moves() if m[0] > 1006]), 2, (gap, seed))

    def test_still_goes_with_the_one_he_talks_to(self):
        for seed in range(8):
            sim = self.pair(-15, seed)
            sim.run(6)
            while sim.people[0].pan < 55:
                sim.people[0].pan += 0.2
                sim.step()
            sim.run(6)
            self.assertLess(abs(sim.head() - 55), 18, seed)


class StayUpTests(unittest.TestCase):
    def test_he_does_not_nod_off_in_the_face_of_someone_he_knows(self):
        now = time.time()

        class Seen:
            attending = tracking = True
            known_at = now
        for ran_out, seen_ago, chip, stays in ((10, 1, 66.0, True), (-10, 1, 66.0, False), (10, 40, 66.0, False),
                                               (10, 1, 75.0, False), (now, 1, 66.0, False),       # (told to sleep)
                                               (config.STAY_UP_S + 5, 1, 66.0, False)):
            Seen.known_at = now - seen_ago
            with mock.patch.object(main, "tracker", Seen), mock.patch.object(main, "awake_until", now - ran_out), \
                    mock.patch.object(main.eyes, "temperature", chip):
                self.assertEqual(main.facing_someone(), stays, (ran_out, seen_ago, chip))


class LookAtMeTests(unittest.TestCase):
    """"Look at me", "find me": a search of the whole room, and what he says is what he saw (2026-12-30, 20:08: five
    times, he looked 40 degrees each way at most and said "Eyes on ..." with nobody in view)."""

    def ask(self, text, people=(), play=8.0, held=True, setup=lambda sim: None, then=None):
        sim = Sim(people, play=play)
        sim.run(1)
        sim.tracker.view.at = sim.now
        sim.finder.allowed = lambda: True
        setup(sim)
        self.said, self.model = [], mock.AsyncMock(return_value=True)

        async def say(line):
            self.said.append(line)

        async def send(msg):
            if msg["type"] in ("pan", "tilt"):
                sim.turn(msg["type"], msg["deg"])
            return True
        now = time.time()
        with contextlib.ExitStack() as stack:
            for target, name, value in (
                    (main, "tracker", sim.tracker), (main, "finder", sim.finder), (main, "robot_socket", object()),
                    (main, "send_to_robot", send), (main, "say", say), (main, "converse", self.model),
                    (main, "head_held", held), (main, "awake_until", now + 5), (main, "body", None),
                    (main, "dancer", None), (main, "_telling", None), (main, "_told_at", main._told_at),
                    (main, "_held_until", main._held_until), (main, "ears", None), (main, "_search", None), (main, "_reply_until", 0.0),
                    (main, "persist", lambda *a: None),
                    (main.bodies.bodies, "start", lambda: None), (config, "FACE_TALKER", False),
                    (config, "HUMAN_NAME", "Alex"),
                    (main.personality, "LINES", {**main.personality.LINES, "track_on": "Eyes on Alex."})):
                stack.enter_context(mock.patch.object(target, name, value))

            async def go():
                await main._handle_heard((text, now, now, now, 0.1))
                task = main._search or main._telling
                if then:                     # (said while he's looking)
                    await asyncio.sleep(0.05)
                    self.assertFalse(task.done())
                    at = time.time()
                    await main._handle_heard((then, at, at, at, 0.1))
                if task is not None:
                    await asyncio.wait({task})
            asyncio.run(go())
            self.talker = config.FACE_TALKER
        sim.run(3)
        return sim

    def test_finds_them_all_round_with_the_switch_off(self):
        for text in ("Hey Rocky, look at me.", "Hey Rocky, can you find me?", "Look at me, please!", "Find me."):
            for where in (-100, 75, 110):
                sim = self.ask(text, [Person("Alex", where, tilt=20)])
                self.assertEqual(self.said, ["Eyes on Alex."], (text, where))
                facing = max(-95, min(95, where))
                self.assertLess(abs(sim.head() - facing), config.TRACK_START + 8, (text, where))
                self.assertFalse(self.talker)
        self.model.assert_not_awaited()

    def test_honest_when_there_is_no_one_or_someone_else(self):
        sim = self.ask("Hey Rocky, look at me.")
        self.assertEqual(self.said, [main.personality.FIND_LINES["none"]])
        self.assertEqual((min(d for _, k, d in sim.sent if k == "pan"), max(d for _, k, d in sim.sent if k == "pan")),
                         (-95, 95))
        self.assertFalse(sim.tracker.enabled)
        self.ask("Hey Rocky, find me.", [Person(None, 60)])
        self.assertEqual(self.said, [main.personality.FIND_LINES["someone"]])
        self.ask("Hey Rocky, find me.", [Person("Sam", 60)])
        self.assertEqual(self.said, ["Eyes on Sam."])
        def alexs_voice(sim):
            sim.finder.speaker = lambda: "Alex"
        self.ask("Hey Rocky, find me.", [Person("Sam", 60)], setup=alexs_voice)      # it's Alex who asked
        self.assertEqual(self.said, [main.personality.FIND_LINES["none"]])

    def test_also_when_hot_but_not_with_a_locked_or_resting_neck(self):
        def hot(sim):
            sim.finder.hot = lambda: True
        self.ask("Hey Rocky, find me.", [Person("Alex", -90)], setup=hot)
        self.assertEqual(self.said, ["Eyes on Alex."])

        def locked(sim):
            sim.tracker.tilt_locked = True
        sim = self.ask("Hey Rocky, find me.", [Person("Alex", -90)], setup=locked)
        self.assertEqual((self.said, sim.sent), ([main.personality.FIND_LINES["neck"]], []))

        def busy(sim):
            sim.finder.allowed = lambda: False
        self.ask("Hey Rocky, find me.", [Person("Alex", -90)], setup=busy)
        self.assertEqual(self.said, [main.personality.FIND_LINES["busy"]])

    def test_he_listens_while_he_looks_and_stops_for_what_they_say(self):
        def slow(sim):
            async def find():
                await asyncio.sleep(30)
            sim.finder.find = find
        for then, answered in (("Hey Rocky, what time is it?", "what time is it?"), ("What time is it?", "What time is it?"),
                               ("Never mind.", None), ("Stop.", None)):
            began = time.time()
            sim = self.ask("Hey Rocky, find me.", setup=slow, then=then)
            self.assertLess(time.time() - began, 5)
            self.assertEqual((self.said, sim.finder.active), ([], False), then)
            self.assertEqual([c.args[0] for c in self.model.await_args_list], [answered] if answered else [], then)

    def test_someone_elses_talk_does_not_stop_him(self):
        def slow(sim):
            async def find():
                await asyncio.sleep(0.3)
                return ""
            sim.finder.find = find
        with mock.patch.object(main, "_dropped_as_faraway", lambda item, woke: not woke):
            self.ask("Hey Rocky, find me.", setup=slow, then="Did you buy the onions?")
        self.assertEqual(self.said, [main.personality.FIND_LINES["someone"]])

    def test_put_to_sleep_meanwhile_he_says_nothing_about_it(self):
        def stopped(sim):
            async def find():
                asyncio.get_running_loop().call_soon(sim.finder.stop)
                await asyncio.sleep(5)
            sim.finder.find = find
        self.ask("Hey Rocky, find me.", setup=stopped)
        self.assertEqual(self.said, [])

    def test_he_keeps_still_while_someone_speaks_but_not_for_long(self):
        def talking(sim):
            sim.began, until = sim.now, sim.now + 6
            sim.finder.listening = lambda: sim.now < until
        sim = self.ask("Hey Rocky, find me.", [Person("Alex", -90)], setup=talking)
        self.assertEqual(self.said, ["Eyes on Alex."])
        waited = sim.sent[0][0] - sim.began            # (before the first turn: that one hums into the question)
        self.assertTrue(3.9 < waited < 5, waited)

        def tv(sim):
            sim.finder.listening = lambda: True
        self.ask("Hey Rocky, find me.", [Person("Alex", -90)], setup=tv)
        self.assertEqual(self.said, ["Eyes on Alex."])

    def test_the_search_after_his_name_keeps_still_too(self):
        sim = Sim([Person("Alex", -90)])
        until = sim.now + 3
        sim.finder.listening = lambda: sim.now < until
        self.assertEqual(asyncio.run(sim.finder.find()), "Alex")
        self.assertGreaterEqual(sim.sent[0][0], until)

    def test_switching_it_on_says_what_he_sees_too(self):
        self.ask("Hey Rocky, look at us when we talk.")
        self.assertEqual(self.said, [main.personality.FIND_LINES["later"]])
        self.assertTrue(self.talker)
        self.ask("Hey Rocky, look at us when we talk.", [Person("Alex", 60)])
        self.assertEqual(self.said, ["Eyes on Alex."])

    def test_other_sentences_go_to_the_model(self):
        for text in ("Hey Rocky, find me a recipe.", "Hey Rocky, where is my phone?", "Hey Rocky, can you see me next week?"):
            self.ask(text)
            self.assertEqual(self.said, [], text)
            self.model.assert_awaited_once()

    # ── the side where they usually are, and "no, turn around" ─────────────

    def test_after_a_restart_he_starts_where_they_were(self):
        """2026-12-30, 23:43: after a restart he turned to the far right, and the sofa is on his left."""
        def known(sim):
            sim.finder.memory.saw("Alex", -90, 15, sim.now - 900)
        sim = self.ask("Hey Rocky, look at me.", [Person("Alex", -90), Person(None, 89)], setup=known)
        self.assertEqual(self.said, ["Eyes on Alex."])
        self.assertLess(max(d for _, k, d in sim.sent if k == "pan"), 0)

        def usual(sim):
            for i in range(4):
                sim.finder.memory.saw("Alex", -90, 15, sim.now - 90000 + 400 * i)
        sim = self.ask("Hey Rocky, look at me.", [Person("Alex", -90), Person(None, 89)], setup=usual)
        self.assertLess(max(d for _, k, d in sim.sent if k == "pan"), 0)

    def test_a_face_he_cannot_place_is_not_enough_if_someone_he_knows_is_usually_elsewhere(self):
        def known(sim):
            sim.finder.memory.saw("Alex", -80, 15, sim.now - 900)
            sim.tracker.last_spot = (80, 15, sim.now - 300)       # (so he looks there first)
        sim = self.ask("Hey Rocky, look at me.", [Person("Alex", -80), Person(None, 80)], setup=known)
        self.assertEqual(self.said, ["Eyes on Alex."])
        self.assertLess(abs(sim.head() + 80), 14)
        sim = self.ask("Hey Rocky, look at me.", [Person(None, 80)], setup=known)          # no one there: back to them
        self.assertEqual(self.said, [main.personality.FIND_LINES["someone"]])
        self.assertLess(abs(sim.head() - 80), 14)
        self.assertTrue(any(d < -60 for _, k, d in sim.sent if k == "pan"))
        self.assertTrue(sim.tracker.attending)
        sim = self.ask("Hey Rocky, look at me.", [Person(None, 80), Person(None, -80)], setup=known)
        self.assertLess(abs(sim.head() + 80), 14)                 # two he can't place: the one where Alex usually is

    def test_too_far_away_to_tell_is_not_a_stranger(self):
        lines = main.personality.FIND_LINES
        sim = self.ask("Hey Rocky, look at me.", [Person(None, 60, size=30)])
        self.assertEqual(self.said, [lines["far"]])
        self.assertLess(abs(sim.head() - 60), 14)
        self.assertTrue(sim.tracker.attending)
        for people, how in (([Person(None, 60, size=30)], "far"), ([Person(None, 60, size=30), Person(None, -60)], "unsure")):
            self.find("Hey Rocky, find Sam.", people)
            self.assertEqual(self.said, [main.personality.FIND_NAMED_LINES[how].replace("{name}", "Sam")])

    def test_he_does_not_look_away_from_someone_he_was_just_with(self):
        def known(sim):
            sim.finder.memory.saw("Alex", -80, 15, sim.now - 900)
            sim.tracker.last_spot = (80, 15, sim.now - 20)
        sim = self.ask("Hey Rocky, look at me.", [Person("Alex", -80), Person(None, 80)], setup=known)
        self.assertLess(abs(sim.head() - 80), 14)
        self.assertGreater(min(d for _, k, d in sim.sent if k == "pan"), 0)

    def told(self, text, at=0.0, usual=None, jammed=0, **kw):
        """He's told where to turn. jammed: so many turns fail first. Returns where he ends up, and what he sent."""
        def setup(sim):
            sim.turn("pan", at)
            sim.tracker.note_pose(pan=at)
            sim.run(3)
            sim.sent.clear()
            if usual is not None:
                sim.finder.memory.saw("Alex", usual, 15, sim.now - 900)
        tries = []

        async def failed(turned):
            tries.append(turned)
            return "no" if len(tries) <= jammed else ""
        with mock.patch.object(main, "_turn_failed", failed):
            sim = self.ask(text, setup=setup, held=False, **kw)
        return round(sim.tracker.pan), [round(d) for _, k, d in sim.sent if k == "pan"]

    def test_spoken_directions(self):
        for text, at, usual, to in (("Turn left.", 0, None, -75), ("Rocky, turn to your left.", 0, -93, -93),
                                    ("Turn left.", -76, None, -95), ("Turned right, please.", 0, None, 75),
                                    ("Rocky turned all the way left.", 0, None, -95), ("Look a little bit to the right.", -40, None, -20),
                                    ("Turn 30 degrees to the left", 10, None, -20), ("Look to my left.", 0, None, 75),
                                    ("Turn all the way.", -40, None, -95), ("Look straight ahead.", -95, None, 0)):
            self.assertEqual(self.told("Hey Rocky, " + text, at, usual), (to, [to]), text)
            self.assertEqual(self.said, [], text)
        self.model.assert_not_awaited()

    def test_turn_around_goes_as_far_as_it_goes_and_says_so(self):
        for text, at, usual, to in (("Turn around.", 0, -93, -95), ("Look behind you!", 0, 60, 95), ("Turn around.", -90, -93, 95)):
            self.assertEqual(self.told("Hey Rocky, " + text, at, usual)[0], to, text)
            self.assertEqual(self.said, [main.personality.NECK_LINES["end"]])

    def test_a_turn_that_fails_is_tried_once_more_and_then_he_says_so(self):
        self.assertEqual(self.told("Hey Rocky, turn left.", jammed=1)[0], -75)
        self.assertEqual(self.said, [])
        self.told("Hey Rocky, turn around.", jammed=2)
        self.assertEqual(self.said, [main.personality.NECK_LINES["rests"]])

    def test_a_word_is_enough_right_after_a_direction(self):
        self.assertEqual(self.told("Hey Rocky, a bit more.", -40)[1], [])
        self.model.assert_awaited_once()
        with mock.patch.object(main, "_told_at", time.time() - 5), mock.patch.object(main, "_told_side", -1):
            self.assertEqual(self.told("Hey Rocky, a bit more.", -40)[0], -60)

    def test_he_stays_where_he_was_told_to_look_for_a_while(self):
        with mock.patch.object(main, "head_held", True), mock.patch.object(main, "_held_until", time.time() + 5):
            self.assertTrue(main.held())
            main._held_until = time.time() - 1
            self.assertFalse(main.held())

    def test_on_your_left_means_look_for_me_there(self):
        def lost(sim):
            sim.finder.failed_at = time.time() - 5
        for text, setup in (("Hey Rocky, I'm on your left.", lambda sim: None), ("To your left.", lost)):
            sim = self.ask(text, [Person("Alex", -80)], setup=setup)
            self.assertEqual(self.said, ["Eyes on Alex."], text)
            self.assertLess(sim.moves()[0][2], -50)
        self.model.assert_not_awaited()

    def test_no_turn_around_means_the_other_side(self):
        for people, said in (([Person(None, 80), Person("Alex", -80)], "Eyes on Alex."),
                             ([Person("Sam", 80), Person("Alex", -30)], "Eyes on Alex."),
                             ([Person(None, 80), Person(None, -90)], main.personality.FIND_LINES["someone"]),
                             ([Person(None, 80)], main.personality.FIND_LINES["none"])):
            for text in ("No, turn around.", "Hey Rocky, I'm on the other side!", "No. Look the other way, please."):
                def there(sim):
                    sim.turn("pan", 80)
                    sim.tracker.note_pose(pan=80)
                    sim.run(3)
                    sim.tracker.attending = True
                    sim.sent.clear()
                sim = self.ask(text, people, setup=there)
                self.assertEqual(self.said, [said], (text, len(people)))
                self.assertLess(sim.moves()[0][2], 0)
                if len(people) > 1:
                    self.assertLess(sim.head(), 0)
        self.model.assert_not_awaited()

    def test_that_is_not_me_only_counts_after_a_search(self):
        def just_looked(sim):
            sim.finder.ended_at = time.time()
        self.ask("No, that's not me.", [Person("Alex", -80)], setup=just_looked)
        self.assertEqual(self.said, ["Eyes on Alex."])
        for text in ("No, that's not me.", "Turn around the picture.", "What is on the other side?"):
            self.ask(text, [Person("Alex", -80)])
            self.assertEqual(self.said, [], text)
            self.model.assert_awaited_once()

    def test_the_model_can_ask_for_the_other_side(self):
        with mock.patch.multiple(main, _search_next=None, _search_who=None, _search_other=False):
            self.assertTrue(asyncio.run(main.look({"direction": "other_side", "see": True}))[2])
            self.assertEqual((main._search_next, main._search_other), (False, True))

    # ── one person ("find Sam") ─────────────────────────────────────────────

    def find(self, text, people, faces=("Alex", "Sam"), setup=lambda sim: None, then=""):
        """Alex asks; Pat is on the list too, but he has never been shown Pat's face."""
        known = mock.Mock(enabled=True, ready=True, gallery=mock.Mock(names=list(faces)))
        known.hides = lambda name: False
        with mock.patch.object(main.people, "recognizer", known), mock.patch.object(config, "HOUSEHOLD_RAW", "Sam, Pat"), \
                mock.patch.object(config, "FAMILY_RAW", ""):
            return self.ask(text, people, setup=setup, then=then)

    def test_finds_the_person_he_was_asked_for_and_passes_over_the_others(self):
        for text in ("Not me. Can you find Sam?", "Hey Rocky, find Sam.", "Hey Rocky, can you look for Sam, please?",
                     "Hey Rocky, look at Sam."):
            for others in ([Person("Alex", 0)], [Person(None, 0)], [Person("Alex", 0), Person(None, 40)]):
                sim = self.find(text, [*others, Person("Sam", -80)])
                self.assertEqual(self.said, ["Found Sam! I see you, Sam!"], (text, len(others)))
                self.assertLess(abs(sim.head() + 80), config.TRACK_START + 8)
                self.assertEqual(sim.tracker.who, "Sam")
        self.model.assert_not_awaited()

    def test_the_voice_of_who_asks_does_not_change_whom_he_looks_for(self):
        def alexs_voice(sim):
            sim.finder.speaker = lambda: "Alex"
            sim.tracker.attending, sim.tracker.who = True, "Alex"
        self.find("Hey Rocky, find Sam.", [Person("Alex", 0), Person("Sam", 75)], setup=alexs_voice)
        self.assertEqual(self.said, ["Found Sam! I see you, Sam!"])

    def test_says_so_when_he_did_not_find_them_and_turns_back(self):
        lines = main.personality.FIND_NAMED_LINES
        sim = self.find("Hey Rocky, find Sam.", [Person("Alex", 0)])
        self.assertEqual(self.said, [lines["none"].replace("{name}", "Sam")])
        pans = [d for _, k, d in sim.sent if k == "pan"]
        self.assertEqual((min(pans), max(pans)), (-95, 95))
        self.assertLess(abs(sim.head()), 14)
        sim = self.find("Hey Rocky, find Sam.", [Person("Alex", 0), Person(None, 70)])
        self.assertEqual(self.said, [lines["unsure"].replace("{name}", "Sam")])
        self.assertLess(abs(sim.head()), 14)

        def broken(sim):
            async def find():
                raise RuntimeError("oops")
            sim.finder.find = find
        self.find("Hey Rocky, find Sam.", [], setup=broken)
        self.assertEqual(self.said, [lines["busy"].replace("{name}", "Sam")])

    def test_does_not_search_for_a_face_he_was_never_shown(self):
        sim = self.find("Hey Rocky, find Pat.", [Person(None, 60)])
        self.assertEqual(self.said, [main.personality.FIND_NAMED_LINES["unknown"].replace("{name}", "Pat")])
        self.assertEqual(sim.sent, [])
        for text in ("Hey Rocky, find Sam's keys.", "Hey Rocky, find Sam a gift.", "Hey Rocky, find my phone."):
            self.find(text, [])
            self.assertEqual(self.said, [], text)
            self.model.assert_awaited_once()

    def test_the_model_can_look_for_someone_too(self):
        known = mock.Mock(enabled=True, ready=True, gallery=mock.Mock(names=["Alex", "Sam"]))
        with mock.patch.object(main.people, "recognizer", known), mock.patch.object(config, "HOUSEHOLD_RAW", "Sam, Pat"), \
                mock.patch.multiple(main, _search_next=None, _search_who=None, _search_refused=False):
            out = asyncio.run(main.look({"direction": "person", "see": True, "name": "sam"}))
            self.assertEqual((out[2], main._search_next, main._search_who), (True, False, "Sam"))
            main._search_next = None
            for name in ("Pat", "Robin"):
                out = asyncio.run(main.look({"direction": "person", "see": True, "name": name}))
                self.assertIn(name, out[0])
                self.assertEqual((len(out), main._search_next, main._search_refused), (2, None, True))

    def test_saying_that_he_searches_is_a_promise(self):
        known = mock.Mock(enabled=True, ready=True, gallery=mock.Mock(names=["Alex", "Sam"]))
        with mock.patch.object(main.people, "recognizer", known), mock.patch.object(config, "HOUSEHOLD_RAW", "Sam, Pat"):
            for question, reply, who in (
                    ("Not me. Can you find Sam?", "Yes yes! Searching for Sam!", "Sam"),
                    ("I wonder, could you find Sam for us?", "Okay. I look around now.", "Sam"),
                    ("Is anyone in the kitchen?", "I look for Pat now.", "Pat"),
                    ("Find Sam!", "Understand, not you, I search for Sam.", "Sam"),
                    ("I moved.", "Okay, I look for you!", ""),
                    ("Can you find Sam?", "I not can find Sam. Neck is tired.", None),
                    ("Can you find Sam?", "Should I look for Sam?", None),
                    ("Can you find Sam's keys?", "I look on desk. Many keys.", None),
                    ("Find me a recipe.", "Searching. Soup is good!", None),
                    ("How are you?", "Good good good!", None)):
                self.assertEqual(main.promised_search(question, reply), who, (question, reply))

    def test_a_promise_without_the_ability_starts_the_search(self):
        class Reply:
            stopped, passed, text, pcm = False, False, "Yes! Searching for Sam!", []

            def __init__(self, *a):
                pass

            def think_and_speak(self, *a):
                pass

            async def play(self, *a):
                return True

        async def send(msg):
            return True
        for text, called, expected in (("Yes! Searching for Sam!", False, [mock.call(False, who="Sam", other=False)]),
                                       ("I not know that face.", False, []), ("Ok.", True, [mock.call(False, who="Sam", other=False)])):
            Reply.text = text
            Reply.play = (lambda c: lambda self, *a: _played(c))(called)
            known = mock.Mock(enabled=True, ready=True, gallery=mock.Mock(names=["Alex", "Sam"]))
            known.here.return_value, known.note.return_value = [], ""

            async def _played(c):
                if c:
                    main.search_after(False)             # (without the name)
                return True
            with mock.patch.multiple(main, SpokenReply=Reply, send_to_robot=send, start_search=mock.DEFAULT, body=None,
                                     _search_next=None, _search_who=None, awake_until=0.0) as made, \
                    mock.patch.object(main.people, "recognizer", known), mock.patch.object(config, "HOUSEHOLD_RAW", "Sam"), \
                    mock.patch.object(main.memory.notebook, "heard"), mock.patch.object(config, "SEND_CAMERA_TO_BRAIN", False):
                self.assertTrue(asyncio.run(main.converse("Not me. Can you find Sam?")))
                self.assertEqual(made["start_search"].mock_calls, expected, text)

    def test_the_models_own_look_and_follow(self):
        look = next(t["function"] for t in TOOLS if t["function"]["name"] == "look")
        self.assertIn("person", look["parameters"]["properties"]["direction"]["enum"])
        for ability, follow in ((lambda: main.look({"direction": "person", "see": True}), False),
                                (lambda: main.track_ability({"on": True}), True)):
            with mock.patch.object(main, "_search_next", None):
                text, picture, done = asyncio.run(ability())
                self.assertTrue(done)                          # the reply ends there, and the search comes after it:
                self.assertEqual(main._search_next, follow)    # he can't hear them during a reply


class SpokenToTests(unittest.TestCase):
    """main.py: what sets it off, and what doesn't."""

    def setUp(self):
        self.sent = []

        async def send(msg):
            self.sent.append(msg)

        class Ears:
            source, talking, hearing, muted = "robot", False, False, threading.Event()

        self.tracker = Tracker(None, lambda *a: None)
        self.finder = Finder(self.tracker, send)
        self.calls = []
        self.finder.spoken_to = self.calls.append
        self.model = mock.AsyncMock(return_value=True)
        self.saved = []
        for target, name, value in (
                (main.bodies.bodies, "start", lambda: None), (main, "converse", self.model), (main, "say", mock.AsyncMock()), (main, "send_to_robot", send),
                (main, "ears", Ears()), (main, "awake_until", 0.0), (main, "tracker", self.tracker),
                (main, "finder", self.finder), (main, "head_held", False), (main, "_called_at", 0.0),
                (main, "persist", lambda *a: self.saved.append(a)), (config, "FACE_TALKER", True),
                (config, "NEARBY_LEVEL", 0.0)):
            p = mock.patch.object(target, name, value)
            p.start()
            self.addCleanup(p.stop)

    def hear(self, text):
        now = time.time()
        asyncio.run(main._handle_heard((text, now, now, now, 0.1)))

    def test_his_name_and_what_follows(self):
        self.hear("Did you buy the onions?")            # asleep, not for him
        self.assertEqual(self.calls, [])
        self.hear("Hey Rocky.")
        self.hear("How are you?")
        self.assertEqual(self.calls, [True, False])

    def test_not_when_off_facing_them_told_where_to_look_or_asked_what_he_sees(self):
        with mock.patch.object(config, "FACE_TALKER", False):
            self.hear("Hey Rocky, how are you?")
        with mock.patch.object(main, "head_held", True):
            self.hear("Hey Rocky, how are you?")
        self.hear("Hey Rocky, what am I holding?")
        self.tracker.attending, self.tracker.last_seen = True, time.time() + 5
        self.hear("Hey Rocky, how are you?")
        self.assertEqual(self.calls, [])

    def test_another_voice_than_the_one_he_faces(self):
        self.tracker.attending, self.tracker.who, self.tracker.last_seen = True, "Alex", time.time() + 5
        self.finder.speaker = lambda: "Sam"
        self.hear("Hey Rocky, how are you?")
        self.assertEqual(self.calls, [True])

    def test_switched_by_voice(self):
        self.hear("Hey Rocky, stop looking at me.")
        self.assertFalse(config.FACE_TALKER)
        self.hear("Hey Rocky, look at us when we talk.")
        self.assertTrue(config.FACE_TALKER)
        self.assertEqual([s[2] for s in self.saved], [False, True])
        self.assertFalse(self.tracker.enabled)

    def test_a_look_ends_it(self):
        self.tracker.attending = True
        asyncio.run(main.look({"direction": "left", "see": False}))
        self.assertFalse(self.tracker.attending)

    def test_the_log_says_when_his_head_turned(self):
        head, pan = main.HeadLog(), self.tracker.motion["pan"]
        for i in range(60):                  # 3 s; the turn is sent after 0.5
            if i == 10:
                pan.target = 60.0
            head.look(1000.0 + i / 20)
        self.assertEqual([head.at(1000.0 + s) for s in (0.2, 0.6, 1.8, 2.9)], ["still", "turning", "just stopped", "still"])
        (began, until, *what), = head.turns
        self.assertEqual((began, what), (1000.5, ["pan", 0.0, 60.0]))
        self.assertAlmostEqual(until, 1000.5 + 60 / pan.speed + pan.speed / pan.accel)
        self.assertRegex(head.said(), r"^\d\d:\d\d:\d\d\.5-\d\d\.\d pan 0 to 60$")
        for i in range(20):                  # following someone: a new angle with every picture
            pan.target = 60.0 - i
            head.look(1004.0 + i / 10)
        self.assertEqual(len(head.turns), 2)
        self.assertEqual(head.turns[1][2:], ["pan", 60.0, 41.0])

    def test_the_log_after_his_name_alone(self):
        class Heard(main.Ears):
            def __init__(self): pass
            def expect_question(self): pass
            def since_name(self, head=None): return head(time.time())

        async def run():
            main._expect_question()
            await main._name_log
        out = io.StringIO()
        with mock.patch.object(main, "ears", Heard()), mock.patch.object(main, "CALLED_S", 0.1), \
                contextlib.redirect_stdout(out):
            asyncio.run(run())
        self.assertIn("after his name: still)", out.getvalue())
        self.assertIn("(his head's turns in that time: none)", out.getvalue())

    def test_a_look_in_the_middle_of_looking_round(self):
        """Cancelled mid-search, he lets go of the head and body language can play again."""
        async def run():
            f = Finder(self.tracker, self.finder.send)
            body = main.Body(self.finder.send, self.tracker)
            f.hold = body.hold
            f.spoken_to(True)
            await asyncio.sleep(0.1)
            self.assertTrue(f.active)
            self.assertEqual(body._holds, 1)
            f.stop()
            await asyncio.sleep(0.05)
            self.assertEqual((f.active, body._holds, self.tracker.eager), (False, 0, False))
        asyncio.run(run())


if __name__ == "__main__":
    unittest.main()
