"""Closer looks: sharp stills for faces he can't place, and names that stay with a place. No camera, no robot."""

import asyncio
import time
import unittest
from unittest import mock

import cv2
import numpy as np

from brain import closer, config, main, people, voices
from brain.closer import Closer
from brain.eyes import Eyes
from brain.tracker import Face, Tracker
from tests.test_finder import Person, Sim


def face(pan, tilt=0.0, name=None, px=35):
    return Face((0, 0, px, px + 8), pan, tilt, pan, tilt, name)


class Base(unittest.TestCase):
    def setUp(self):
        self.c, self.asked, self.now, self.ok = Closer(), [], 1000.0, True
        self.sizes = []
        self.c.ask = lambda size: (self.asked.append(self.now), self.sizes.append(size))
        self.c.allowed = lambda: self.ok

    def see(self, *faces, still=True, facing=False, seconds=0.0):
        """The same faces for that long, five pictures a second; the names they end up with."""
        for _ in range(int(seconds * 5) + 1):
            now = [Face(f.box, f.pan, f.tilt, f.pan, f.tilt, f.name) for f in faces]
            self.c.look(now, still, facing, self.now)
            self.now += 0.2
        return [f.name for f in now]

    def answer(self, *named, facing=True):
        """The still comes: (direction, name) of each face in it."""
        self.c.arrived(b"x", self.now)
        self.assertIsNotNone(self.c.take())
        faces = [face(p, px=90) for p, _ in named]
        together = self.c.told([(f, p, facing) for f, (p, _) in zip(faces, named)], self.now)
        self.c.judged(faces, [(n, False) for _, n in named], self.now)
        return [len(t) for t in together]


class AskTests(Base):
    def test_asks_once_he_and_the_face_are_steady(self):
        self.see(face(10))
        self.assertEqual(self.asked, [])
        self.see(face(10), seconds=1)
        self.assertEqual(len(self.asked), 1)
        self.assertTrue(self.c.busy(self.now))

    def test_when_he_is_warm(self):
        self.c.budget = lambda: 0
        self.see(face(10), seconds=5)
        self.assertEqual(self.asked, [])
        self.c.again(self.now)                       # someone calls him: one
        self.see(face(10), seconds=15)
        self.assertEqual(len(self.asked), 1)
        self.c.again(self.now)                       # (none for a minute, called or not)
        self.see(face(10), seconds=30)
        self.assertEqual(len(self.asked), 1)
        self.c.budget = lambda: 1                    # a little cooler: for faces, not for bodies without one
        self.now += 100
        for _ in range(10):
            self.c.bodies([closer.Body(-40, -20, 10, -40)], self.now)
            self.see(seconds=0.8)
        self.assertEqual(len(self.asked), 1)
        self.see(face(10), seconds=3)
        self.assertEqual(len(self.asked), 2)

    def test_a_picture_for_a_question_is_big_while_he_cannot_place_a_face(self):
        self.assertIsNone(self.c.size(self.now))
        self.see(face(10), seconds=0.2)
        self.assertEqual(self.c.size(self.now), closer.SIZE)
        self.c.spent(self.now, closer.SIZE)
        self.c.arrived(b"x", self.now)
        self.assertTrue(self.c.take()[2])            # it counts as a look at them
        self.see(face(10, name="Alex"))
        self.assertIsNone(self.c.size(self.now))

    def test_not_for_a_face_he_knows_or_a_big_one(self):
        self.see(face(10, name="Alex"), seconds=5)
        self.see(face(30, px=150), seconds=5)
        self.assertEqual(self.asked, [])

    def test_not_while_someone_speaks_or_the_head_moves(self):
        self.ok = False
        self.see(face(10), seconds=5)
        self.ok = True
        self.see(face(10), still=False, seconds=5)
        self.assertEqual(self.asked, [])

    def test_ever_fewer_and_never_many(self):
        for _ in range(600):                    # ten minutes of someone he can't tell
            n = len(self.asked)
            self.see(face(10), seconds=0.8)
            if len(self.asked) > n:
                self.answer((10, None))
        gaps = np.diff(self.asked)
        self.assertLess(len(self.asked), 8)
        self.assertGreater(gaps[-1], 170)

    def test_sooner_when_they_turn_to_him_but_with_a_limit(self):
        for _ in range(300):
            n = len(self.asked)
            self.see(face(10), facing=True, seconds=0.8)
            if len(self.asked) > n:
                self.answer((10, None))
        per_minute = max(sum(t <= a < t + 60 for a in self.asked) for t in self.asked)
        self.assertEqual(per_minute, closer.PER_MINUTE)
        self.assertLess(len(self.asked), 9)

    def test_a_face_that_comes_and_goes_is_not_a_new_one_each_time(self):
        for i in range(60):                     # five minutes: a small face the detector keeps losing
            n = len(self.asked)
            self.see(face(10 + i % 3), seconds=1.6)
            if len(self.asked) > n:
                self.answer((10 + i % 3, None))
            self.see(seconds=3)
        self.assertLess(len(self.asked), 8)

    def test_fewer_when_warm_and_none_when_warmer(self):
        for budget in (1, 0):
            self.setUp()
            self.c.budget = lambda: budget
            for _ in range(60):
                n = len(self.asked)
                self.see(face(10), facing=True, seconds=0.8)
                if len(self.asked) > n:
                    self.answer((10, None))
            self.assertLessEqual(len(self.asked), 2 * budget)
            self.assertGreaterEqual(len(self.asked), budget)

    def test_called_he_looks_again_but_not_at_once(self):
        for _ in range(100):
            n = len(self.asked)
            self.see(face(10), seconds=0.8)
            if len(self.asked) > n:
                self.answer((10, None))
        n = len(self.asked)
        self.c.spots[0].looked = self.now - closer.CALLED_S - 1
        self.c.again(self.now)
        self.see(face(10), seconds=1)
        self.assertEqual(len(self.asked), n + 1)
        self.answer((10, None))
        self.c.spots[0].tries = 3
        self.c.again(self.now)
        self.assertEqual(self.c.spots[0].tries, 3)

    def test_a_still_that_never_comes(self):
        self.see(face(10), seconds=1)
        self.see(face(10), seconds=closer.WAIT_S)
        self.assertGreaterEqual(len(self.asked), 2)
        self.see(face(10), seconds=90)
        self.assertEqual(self.sizes[:4], ["uxga", "uxga", "xga", "xga"])         # (too big to send, maybe)

    def test_switched_off(self):
        self.c.enabled = False
        self.see(face(10), seconds=5)
        self.assertEqual(self.asked, [])


    def test_a_still_he_took_for_a_question_does_not_count_as_a_try(self):
        self.see(face(10), seconds=1)
        self.c.told([(face(10, px=60), 1, True)], self.now, ours=False)
        self.assertEqual(self.c.spots[0].tries, 0)


class PlaceTests(Base):
    def test_the_name_stays_with_the_face(self):
        self.see(face(10), face(25), seconds=1)
        self.answer((10, "Alex"), (25, None))
        self.assertEqual(self.see(face(11), face(24)), ["Alex", None])
        self.assertEqual(self.c.names(self.now), ["Alex"])

    def test_not_for_ever(self):
        self.see(face(10), seconds=1)
        self.answer((10, "Alex"))
        self.ok = False
        self.assertEqual(self.see(face(10), seconds=closer.CARRY_S - 5), ["Alex"])
        self.assertEqual(self.see(face(10), seconds=10), [None])

    def test_someone_who_left_takes_the_name_along(self):
        self.see(face(10), seconds=1)
        self.answer((10, "Alex"))
        self.see(seconds=closer.GONE_S + 0.5)
        self.assertEqual(self.see(face(10)), [None])
        self.assertEqual(self.c.names(self.now), [])

    def test_seen_elsewhere(self):
        self.see(face(10), face(30), seconds=1)
        self.answer((10, "Alex"), (30, None))
        self.assertEqual(self.see(face(10), face(30, name="Alex")), [None, "Alex"])
        self.assertEqual(self.see(face(10), face(30)), [None, "Alex"])

    def test_two_faces_where_there_was_one(self):
        self.see(face(10), seconds=1)
        self.answer((10, "Alex"))
        self.assertEqual(self.see(face(9), face(12)), [None, None])

    def test_surely_someone_else(self):
        self.see(face(10), seconds=1)
        self.answer((10, "Alex"))
        self.c.judged([face(10)], [(None, True)], self.now)
        self.assertEqual(self.see(face(10)), [None])

    def test_stills_are_laid_over_each_other_only_for_one_person_facing_him(self):
        self.see(face(10), face(30), seconds=1)
        self.assertEqual(self.answer((10, None), (30, None)), [1, 1])
        self.see(face(10), face(30))
        self.assertEqual(self.answer((10, None), (30, None)), [2, 2])
        self.see(face(10), face(30))
        self.assertEqual(self.answer((10, None), (30, None), facing=False), [1, 1])
        self.see(face(30), seconds=closer.GONE_S + 1)
        self.assertEqual(self.answer((10, None), (30, None)), [1, 3])
        self.see(face(10), face(30), seconds=closer.TOGETHER_S + 1)
        self.assertEqual(self.answer((10, None), (30, None)), [1, 1])


class BodyTests(Base):
    """2027-01-01: side-on on the sofa, looking at a laptop or the TV, there's often no face to be found."""
    SOFA = closer.Body(left=-5.0, right=35.0, top=5.0, bottom=-40.0)

    def sit(self, *bodies, seconds):
        for _ in range(int(seconds * 5)):
            if self.c.wants_bodies([], self.now):
                self.c.bodies(list(bodies), self.now)
            self.see()

    def test_turned_away_they_are_still_there(self):
        self.see(face(10), seconds=1)
        self.answer((10, "Alex"))
        self.sit(self.SOFA, seconds=closer.CARRY_S)
        self.assertEqual(self.c.names(self.now), ["Alex"])
        self.assertEqual(self.see(face(12)), [None])                   # a face again, after a long while: he looks again
        self.sit(seconds=closer.GONE_S + 1)
        self.assertEqual(self.c.names(self.now), [])

    def test_not_for_ever(self):
        self.see(face(10), seconds=1)
        self.answer((10, "Alex"))
        self.sit(self.SOFA, seconds=closer.BODY_CARRY_S + 2)
        self.assertEqual(self.c.names(self.now), [])

    def test_gone_with_their_body(self):
        self.see(face(10), seconds=1)
        self.answer((10, "Alex"))
        self.sit(closer.Body(60, 80, 5, -40), seconds=closer.GONE_S + 1)       # someone else, elsewhere
        self.assertEqual(self.c.names(self.now), [])

    def test_one_of_two_has_left(self):
        self.see(face(10), seconds=1)
        self.answer((10, "Alex"))
        self.sit(self.SOFA, closer.Body(5, 40, 6, -40), seconds=closer.GONE_S + 1)
        self.assertEqual(self.c.names(self.now), ["Alex"])
        self.sit(self.SOFA, seconds=closer.GONE_S + 1)                 # one of the two left
        self.assertEqual(self.c.names(self.now), [])

    def test_two_next_to_each_other(self):
        """2027-01-01, 19:34: both recognized in sharp stills, one behind the other, and a moment later only one was left."""
        self.see(face(10), face(22), seconds=1)
        self.answer((10, "Alex"), (22, "Sandra"))
        self.sit(self.SOFA, closer.Body(5, 40, 6, -40), seconds=60)
        self.assertEqual(sorted(self.c.names(self.now)), ["Alex", "Sandra"])

    def test_a_faint_face_where_they_were(self):
        self.see(face(10), face(22), seconds=1)
        self.answer((10, "Alex"), (22, "Sandra"))
        for _ in range(100):
            self.see(face(10, name="Alex"))
            self.c.faintly([face(10), face(23), face(60)], self.now)
        self.assertEqual(sorted(self.c.names(self.now)), ["Alex", "Sandra"])
        self.assertEqual(len(self.c.spots), 2)                         # (elsewhere it says nothing)

    def test_a_body_without_a_face_gets_a_few_looks(self):
        for _ in range(300):
            n = len(self.asked)
            self.sit(self.SOFA, seconds=1)
            if len(self.asked) > n:
                self.answer()                                          # no face in it either
        self.assertIn(len(self.asked), (4, 5), self.asked)             # ever fewer, over five minutes
        self.answer((-1, "Alex"))                                      # the head wasn't where he guessed
        self.sit(self.SOFA, seconds=10)
        self.assertEqual((self.c.names(self.now), len(self.c.spots)), (["Alex"], 1))

    def test_not_while_asleep(self):
        self.ok = False
        self.assertFalse(self.c.wants_bodies([], self.now))


class FakePeople:
    """Stands in for people.recognizer: the still has one face right of the middle, and it's Alex."""
    enabled = ready = True

    def __init__(self):
        self.stills = []

    def sharp(self, img):
        h, w = img.shape[:2]
        row = np.array([0.7 * w, 0.45 * h, 90, 110, *[0.0] * 11], np.float32)
        row[4:10] = [0, 0, 40, 0, 20, 20]       # square on
        return [(row, np.zeros((112, 112, 3), np.uint8))]

    def whose(self, cutouts, facing=True):
        return "Alex", 0.55, 0.1, np.zeros(128, np.float32)

    def still(self, faces, total, now, room=False):
        self.stills.append((faces, total))


class TrackerTests(unittest.TestCase):
    """The way of a still through the tracker: turned upright, faces placed in the room, names on the next picture."""

    def test_the_next_small_picture_has_the_name(self):
        t = Tracker(Eyes(), lambda *a: None)
        t.people, now = FakePeople(), 1000.0
        ok, jpeg = cv2.imencode(".jpg", np.zeros((1200, 1600, 3), np.uint8))       # as the sensor sends it, on its side
        for m in t.motion.values():
            m.advance(now - 10)
        t.closer.arrived(jpeg.tobytes(), now)
        t._sharp_still(now)
        self.assertEqual(t.people.stills[0][1], 1)
        spot = t.closer.spots[0]
        self.assertEqual(spot.name, "Alex")
        w, h = 480, 640
        if not config.CAMERA_ROTATE % 180:
            w, h = h, w
        # The same place in the small picture: 1200 or 1600 pixels across there, w here.
        k = w / (1200 if config.CAMERA_ROTATE % 180 else 1600)
        big_w, big_h = w / k, h / k
        box = tuple(int(v * k) for v in (0.7 * big_w, 0.45 * big_h, 90, 110))
        f = t._face(box, w, h, 0.0, 0.0)
        when, known = t.recognized
        self.assertEqual((when, known.name), (now, "Alex"))
        self.assertAlmostEqual(known.pan, spot.pan, delta=0.5)
        self.assertAlmostEqual(f.pan, spot.pan, delta=0.5)
        self.assertAlmostEqual(f.tilt, spot.tilt, delta=0.5)

    def test_the_head_moved_meanwhile(self):
        t = Tracker(Eyes(), lambda *a: None)
        t.people, now = FakePeople(), 1000.0
        t.motion["pan"].advance(now - 0.5)
        t.motion["pan"].set_target(40.0, now - 0.5)
        ok, jpeg = cv2.imencode(".jpg", np.zeros((1200, 1600, 3), np.uint8))
        t.closer.arrived(jpeg.tobytes(), now)
        t._sharp_still(now)
        self.assertEqual((len(t.people.stills), t.closer.spots, t.recognized), (1, [], None))


class StillSim(Sim):
    """The simulated robot with a camera that takes stills: faces too small to tell by, that a still can tell."""

    def __init__(self, people, takes=1.3, **kw):
        super().__init__(people, **kw)
        self.tracker.people, self.takes, self.due, self.stills = FakePeople(), takes, None, []
        self.tracker.closer.ask, self.tracker.closer.allowed = self.shoot, lambda: True

    def shoot(self, size):
        self.due, self.stall_until = self.now + self.takes, self.now + self.takes
        self.stills.append(self.now)
        self.taken = self.head(), self.head("tilt")

    def step(self, dt=0.01):
        if self.due is not None and self.now >= self.due:
            self.due, t, (pan, tilt) = None, self.tracker, self.taken
            t.closer.arrived(b"x", self.now)
            t.closer.take()
            seen = [p for p in self.people if abs(p.pan - pan) < 35]
            if abs(self.head() - pan) < 1:
                m = t.motion["pan"].head - pan          # (he takes the head to be there)
                faces = [Face((0, 0, 90, 110), p.pan + m, p.tilt, p.pan - pan, p.tilt - tilt) for p in seen]
                t.closer.told([(f, 1, True) for f in faces], self.now)
                t.closer.judged(faces, [(p.name, False) for p in seen], self.now)
                known = [f for f, p in zip(faces, seen) if p.name]
                if known:
                    known[0].name = next(p.name for p in seen if p.name)
                    t.recognized = self.now, known[0]
        super().step(dt)


class FadingSim(StillSim):
    """... and once a still is asked for, the small pictures don't show the face any more: too small, too dim."""
    def picture(self):
        boxes, pose, bodies = super().picture()
        return ([] if self.stills else boxes), pose, bodies


class FindTests(unittest.TestCase):
    def test_finds_out_who_a_small_face_is(self):
        for where in (0, 25, -70, 95):
            for play in (0, 15):
                sim = StillSim([Person("Alex", where, clear=0.0, size=36)], play=play)
                sim.run(1)
                found, took = sim.find()
                self.assertEqual(found, "Alex", (where, play))
                self.assertLess(took, 9, (where, play))
                self.assertEqual(sim.tracker.who, "Alex")

    def test_the_still_counts_when_the_small_pictures_lose_the_face(self):
        """2026-12-31: a still had shown them, facing him, and the look round ended with "did not find anyone"."""
        for where in (0, 25, -70, 90):
            for bodies in (False, True):
                sim = FadingSim([Person("Alex", where, clear=0.0, size=36)], see_bodies=bodies)
                sim.run(0.2)
                found, took = sim.find()
                self.assertEqual(found, "Alex", (where, bodies))
                self.assertLess(took, 9)
                self.assertLess(abs(sim.head() - where), 17)

    def test_a_still_of_someone_else_or_from_before_does_not_end_it(self):
        for name, ago in (("Sam", 0.0), ("Alex", 5.0)):
            sim = Sim([Person("Alex", 80)])
            sim.finder.speaker = lambda: "Alex"
            sim.run(1)
            sim.tracker.recognized = sim.now - ago, Face((0, 0, 36, 44), -60.0, 15.0, 0.0, 0.0, name)
            self.assertEqual(sim.find()[0], "Alex")
            self.assertLess(abs(sim.head() - 80), 17)

    def test_two_on_the_sofa(self):
        for wanted, other in (("Alex", "Sam"), ("Sam", "Alex")):
            sim = StillSim([Person("Alex", 60, clear=0.0, size=36), Person("Sam", 75, clear=0.0, size=36)])
            sim.finder.speaker = lambda: wanted
            sim.run(1)
            sim.find()
            sim.run(6)
            self.assertEqual(sim.tracker.who, wanted)
            self.assertEqual({f.name for f in sim.tracker.view.faces}, {"Alex", "Sam"})

    def test_a_stranger_or_no_still_does_not_hold_him_up(self):
        for takes in (1.3, 1e9):
            sim = StillSim([Person(None, 40, size=36)], takes=1.3)
            if takes > 10:
                sim.tracker.closer.ask = lambda size: None
            sim.run(1)
            found, took = sim.find()
            self.assertEqual(found, "")
            self.assertLess(took, config.FIND_MAX_S)


class LearnTests(unittest.TestCase):
    """Someone asks him to learn their face (main.py)."""

    def run_it(self, coroutine, answers, learned=(2, ""), **patches):
        sent, said = [], []

        async def send(msg):
            sent.append(msg["size"])
            if answers and answers.pop(0):
                main.on_snapshot(b"x")

        async def say(key, name="", face=""):
            said.append((key, name))
        learn = mock.Mock(return_value=learned)
        with mock.patch.multiple(main, send_to_robot=send, voice_say=say, tracker=None, body=None, upright=lambda j: j,
                                 wake_up=mock.AsyncMock(), **patches), \
                mock.patch.object(closer, "WAIT_S", 0.02), mock.patch.object(people.recognizer, "learn_stills", learn), \
                mock.patch.multiple(people.recognizer, enabled=True, ready=True), \
                mock.patch.object(main.memory.store, "may_keep", lambda name: True):
            out = asyncio.run(coroutine())
        return out, sent, said, learn

    def test_three_stills(self):
        out, sent, _, learn = self.run_it(lambda: main.learn_face("Sam"), [True] * 4)
        self.assertEqual((out, sent, len(learn.call_args[0][1])), ((2, ""), ["uxga"] * 3, 3))
        self.assertIsNone(main.learning_stills)

    def test_no_picture_comes(self):
        out, sent, _, learn = self.run_it(lambda: main.learn_face("Sam"), [])
        self.assertEqual((out, sent[-1]), ((0, "camera"), "xga"))
        learn.assert_not_called()

    def talk(self, words, guess, learned=(2, "")):
        main._naming = None
        turn = voices.Turn(1000.0, 1002.0, 2.0, np.ones(4, np.float32), guess, True)
        started = mock.AsyncMock()
        with mock.patch.object(voices.recognizer, "ready", True), \
                mock.patch.object(voices, "name_in", lambda n: "Sam" if "sam" in n else None):
            out, sent, said, _ = self.run_it(lambda: main.voice_talk(words, True, 1000.0), [True] * 9, learned,
                                             voice_turn=mock.AsyncMock(return_value=turn), voice_learn=started)
        self.assertTrue(out)
        return [k for k, _ in said], bool(sent), [c.args[0] for c in started.call_args_list]

    def test_face_and_voice_when_he_knows_the_voice(self):
        """2026-12-31: he asked for a name, although the voice had just matched."""
        sure, unsure = voices.Guess("Sam", 0.59, True), voices.Guess("Sam", 0.3, False)
        words = "remember my face and voice"
        self.assertEqual(self.talk(words, sure), (["look", "face"], True, []))
        self.assertEqual(self.talk(words, sure, (0, "none")), (["look", "no face"], True, []))
        self.assertEqual(self.talk(words, unsure), (["name"], False, []))
        self.assertEqual(self.talk(words + " i'm sam", unsure), (["look", "face"], True, ["Sam"]))
        self.assertEqual(self.talk(words + " i'm sam", voices.Guess("Alex", 0.6, True)), ([], False, ["Sam"]))
        self.assertEqual(self.talk("learn my voice", sure), ([], False, ["Sam"]))
        main._naming = None


class TurnEndTests(unittest.TestCase):
    """The still he takes as someone stops talking (main.py)."""

    def run_it(self, talk, awake=True, budget=3, answer=False):
        """talk(tracker) on the event loop; how many stills the robot was asked for."""
        sent, c = [], closer.Closer()
        c.budget = lambda: budget

        async def send(msg):
            sent.append(msg["size"])
            if answer:
                main.on_snapshot(b"still")

        async def go():
            out = await talk()
            await asyncio.sleep(0)
            await asyncio.sleep(0)
            return out
        with mock.patch.multiple(main, send_to_robot=send, tracker=mock.Mock(closer=c), robot_socket=object(),
                                 rotate_jpeg=lambda j, *a: j, snapshot=(b"", 0.0), snapshot_asked_at=0.0,
                                 snapshot_arrived=asyncio.Event(),
                                 awake_until=time.time() + (60 if awake else -60)), \
                mock.patch.multiple(config, SNAPSHOT_SIZE="xga", SEND_CAMERA_TO_BRAIN=True):
            return asyncio.run(go()), sent, c

    async def sentences(self, n=18):
        for _ in range(n):
            main.turn_ended()
            await asyncio.sleep(0)

    def test_none_while_asleep(self):
        self.assertEqual(self.run_it(self.sentences, awake=False)[1], [])

    def test_a_minute_of_talk_leaves_one_for_faces(self):
        """2026-12-31: 18 in a minute, one after every sentence."""
        for budget, taken in ((3, 2), (1, 0), (0, 0)):
            _, sent, c = self.run_it(self.sentences, budget=budget)
            self.assertEqual((len(sent), c.lately(time.time())), (taken, taken), budget)

    def test_a_question_about_seeing_still_gets_one(self):
        """Asleep, warm, or with the minute's stills gone: it's asked for once the words are known, and counts."""
        async def ask():
            ended = time.time()
            main.turn_ended()
            await asyncio.sleep(0)
            return await main.best_picture(since=ended)
        for awake, budget in ((False, 3), (True, 0), (True, 3)):
            out, sent, c = self.run_it(ask, awake, budget, answer=True)
            self.assertEqual((out, len(sent), c.lately(time.time())), (b"still", 1, 1), (awake, budget))


class RecognizerTests(unittest.TestCase):
    def setUp(self):
        self.r = people.Recognizer()
        self.f = np.zeros(128, np.float32)

    def test_a_face_in_a_still_that_he_can_not_tell_is_no_stranger(self):
        self.r.still([(None, 0.25, -1.0, 95, self.f, True), (None, 0.05, -1.0, 95, self.f, False),
                      (None, 0.05, -1.0, 60, self.f, True)], 3, 1000.0)
        self.assertEqual((self.r.looks[-1].faces, self.r.looks[-1].total, self.r.strangers), ([], 3, 0))

    def test_a_clear_stranger_is(self):
        self.r.still([(None, 0.05, -1.0, 95, self.f, True)], 1, 1000.0)
        self.assertEqual((len(self.r.looks[-1].faces), self.r.strangers), (1, 1))

    def test_who_he_recognizes_is_here(self):
        self.r.still([("Alex", 0.5, 0.1, 95, self.f, True)], 1, 1000.0)
        self.assertEqual(self.r.here(1000.0), ["Alex"])
        self.assertEqual(self.r.during(999.0, 1000.0), (["Alex"], False))
        self.assertEqual(self.r.labels, [])

    def test_the_note_keeps_who_sits_there(self):
        self.r.enabled = self.r.ready = True
        self.r.placed = lambda: ["Sam"]
        self.r.strangers, self.r.strangers_at = 1, 1000.0       # (that's them, in the small picture)
        with mock.patch.object(config, "HUMAN_NAME", "Alex"):
            note = self.r.note(1001.0)
        self.assertIn("Sam", note)
        self.assertNotIn("don't recognize", note)

    def test_what_he_says_he_sees_has_names_and_places(self):
        """2027-01-01, 19:34: "Alex and one person you don't recognize", when it was Alex both times, and then "a man
        on a couch"."""
        r = self.r
        r.enabled = r.ready = True
        a = np.zeros(128, np.float32)
        with mock.patch.object(config, "HUMAN_NAME", "Alex"), mock.patch.object(config, "HOUSEHOLD_RAW", "Sandra (wife)"):
            r._note([("Alex", 0.5, 0.1, 90, a), ("Sandra", 0.6, 0.1, 60, a)], 2, 1000.0)
            r._note([("Alex", 0.5, 0.1, 90, a)], 1, 1014.0)
            r._note([(None, 0.33, -1.0, 90, a)], 1, 1016.0)             # the next picture of the same face says less
            note = r.note(1016.5)
            self.assertNotIn("don't recognize", note)
            self.assertIn("less than a minute ago, probably still near: Sandra", note)
            r._note([("Alex", 0.5, 0.1, 90, a), (None, 0.1, -1.0, 90, a)], 2, 1017.0)       # two at once: someone else
            self.assertIn("one person you don't recognize", r.note(1017.5))
            r.placed, r.sides = lambda: ["Sandra"], lambda: {"Alex": "on the left", "Sandra": "on the right"}
            seeing = r.note(1017.5, seeing=True)
            self.assertIn("on the left", seeing)
            self.assertIn("Say these names", seeing)
            self.assertNotIn("don't recognize", seeing)
            self.assertNotIn("on the left", r.note(1017.5))

    def test_left_and_right_as_in_the_picture(self):
        t = Tracker(Eyes(), lambda *a: None)
        w, h = (480, 640) if config.CAMERA_ROTATE % 180 else (640, 480)
        for m in t.motion.values():
            m.advance(1000.0)
        now = closer.time.time()
        for name, x in (("Alex", 0.1), ("Sandra", 0.8), ("Sam", 0.47)):
            f = t._face((int(x * w), 200, 40, 50), w, h, t.motion["pan"].head, 0.0)
            t.closer.spots.append(closer.Spot(f.pan, f.tilt, now, now, name, now, now))
        self.assertEqual(t.sides(), {"Alex": "on the left", "Sandra": "on the right", "Sam": "in the middle"})


class WaitTests(unittest.TestCase):
    """main.py: a question about seeing waits for a still that's being looked at; a hello waits for a pause."""

    def test_none_while_he_cools_down(self):
        with mock.patch.object(main, "cooling", mock.Mock(active=True), create=True), \
                mock.patch.object(main.eyes, "temperature", 50.0):
            self.assertEqual((main.closer_look_budget(), main.closer_look_allowed()), (0, False))
            main.cooling.active = False
            self.assertEqual(main.closer_look_budget(), 3)

    def test_waits_for_who_is_in_the_picture(self):
        t = mock.Mock()
        t.closer.busy.side_effect = [True, True, False]
        with mock.patch.object(main, "tracker", t), mock.patch.object(people.recognizer, "ready", True):
            asyncio.run(main.faces_told())
            self.assertEqual(t.closer.busy.call_count, 3)
            t.closer.busy.side_effect = None
            with mock.patch.object(main, "FACES_WAIT_S", 0.1):         # and not for ever
                asyncio.run(asyncio.wait_for(main.faces_told(), 2))

    def hello(self, busy, there=True, runs=1.2):
        said = mock.AsyncMock()

        async def go():
            for _ in range(2):
                await main.person_arrived("Ann")
            await asyncio.sleep(runs)
        began = time.time()
        with mock.patch.multiple(main, robot_socket=object(), awake_until=began + 60, _greeted_at=0.0, _asked_until=0.0,
                                 HELLO_PAUSE_S=0.2, say_hello=said, _you_first=lambda now: now - began < busy), \
                mock.patch.object(people.recognizer, "around", lambda now=None: ["Ann"] if there else []):
            asyncio.run(go())
        return said.await_count

    def test_someone_joins_during_a_talk(self):
        self.assertEqual(self.hello(0), 2)               # free: at once (people.py asks once per half hour)
        self.assertEqual(self.hello(0.4), 1)             # in the next pause, once
        self.assertEqual(self.hello(0.4, there=False), 0)
        self.assertEqual(self.hello(9), 0)


if __name__ == "__main__":
    unittest.main()
