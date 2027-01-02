"""Faces on the TV aren't people in the room. No models: the boxes are given."""

import re
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np

from brain import config, main
from brain.bodies import Bodies
from brain.screens import MISSES, Screens
from brain.tracker import Tracker

IMG = np.zeros((640, 480, 3), np.uint8)
TV = (100, 200, 280, 170)
ON_TV = (200, 240, 50, 60)


class JudgeTests(unittest.TestCase):
    def setUp(self):
        self.s, self.people, self.screens = Screens(), [], [TV]
        self.s.find = lambda img: (self.people, self.screens)
        self.now = 1000.0

    def on(self, face=ON_TV, head=(0.0, 15.0), rested=True, after=1.1):
        self.now += after
        return self.s.judge(IMG, [face], head, rested, self.now)[0]

    def test_a_face_on_the_tv(self):
        self.assertTrue(self.on())
        self.people = [(180, 230, 90, 140)]                # the actor, all of them on the screen
        self.assertTrue(self.on())

    def test_someone_in_front_of_it(self):
        self.people = [(150, 225, 160, 400)]
        self.assertFalse(self.on())
        self.assertFalse(self.on((130, 190, 150, 170)))    # so close that their face hides it

    def test_a_face_next_to_it(self):
        self.assertFalse(self.on((20, 240, 50, 60)))
        self.assertFalse(self.on((75, 240, 50, 60)))

    def test_he_remembers_where_it_is(self):
        self.on(); self.on()
        self.screens = []                                  # (one picture misses it)
        self.assertTrue(self.on())
        across = config.TRACK_PAN_SIGN * 20.0              # ... and from another angle
        x = 240 + 240 * np.tan(np.radians(np.degrees(np.arctan((225 / 240 - 1) * np.tan(np.radians(
            main.neck.pan_fov() / 2)))) - 20)) / np.tan(np.radians(main.neck.pan_fov() / 2))
        self.assertTrue(self.on((x - 20, 240, 40, 60), head=(across, 15.0), rested=False, after=0.1))
        self.assertFalse(self.on((x + 150, 240, 40, 60), head=(across, 15.0), rested=False, after=0.1))

    def test_a_laptop_is_not_remembered(self):
        """2027-01-01: someone on the sofa with a laptop, and then their place was "a screen"."""
        self.s.find = lambda img: (self.people, [], self.screens)
        self.assertTrue(self.on()); self.assertTrue(self.on())
        self.screens = []
        self.assertFalse(self.on())

    def test_where_people_sit_is_no_screen(self):
        f = Tracker._face(ON_TV, 480, 640, 0.0, 15.0)
        for times, sure, screen in ((1, False, True), (3, False, False), (1, True, False)):
            self.setUp()
            self.on(); self.on()
            self.screens = []                              # (he goes by where he remembers it)
            for k in range(times):
                self.s.someone(f.pan, f.tilt, self.now - 200 + 70 * k, sure)
            self.assertEqual(self.on(), screen, (times, sure))
        self.assertTrue(self.on((120, 320, 30, 40)))       # only that place, not the rest of the screen
        self.s.told(f.pan, f.tilt, self.now)               # "that's the TV"
        self.assertTrue(self.on())

    def test_seen_once_is_not_remembered(self):
        self.on()
        self.screens = []
        self.assertFalse(self.on(after=2.5))

    def test_gone_or_turned(self):
        self.on(); self.on()
        self.screens = []
        self.assertEqual([self.on() for _ in range(MISSES + 1)][-1], False)
        self.screens = [TV]
        self.on(); self.on()
        self.s.forget()
        self.screens = []
        self.assertFalse(self.on())

    def test_someone_standing_in_front_does_not_make_him_forget(self):
        self.on(); self.on()
        self.screens, self.people = [], [(150, 225, 160, 400)]
        for _ in range(3 * MISSES):
            self.assertFalse(self.on())
        self.people = []
        self.assertTrue(self.on())

    def test_told(self):
        self.screens = []
        self.s.told(0.0, 15.0, self.now)
        self.assertTrue(self.on((215, 290, 50, 60)))
        self.assertFalse(self.on((20, 290, 50, 60)))

    def test_a_wave(self):
        self.assertTrue(self.s.point(IMG, 220, 300, (0.0, 15.0)))
        self.assertFalse(self.s.point(IMG, 50, 300, (0.0, 15.0)))
        self.people = [(150, 225, 160, 400)]
        self.assertFalse(self.s.point(IMG, 220, 300, (0.0, 15.0)))
        self.assertEqual(self.s.known, [])


class TrackerTests(unittest.TestCase):
    def rows(self, **people):
        t = Tracker(None, lambda *a: None)
        t.screens.find = lambda img: ([], [TV])
        t.people = SimpleNamespace(**people)
        row = np.array([*ON_TV, *[0] * 11], np.float32)
        return t, t._off_screen(IMG, [row], (0.0, 15.0), True, 1000.0)

    def test_left_out(self):
        t, left = self.rows(knows=lambda img, row: False)
        self.assertEqual((left, len(t.on_tv[1])), ([], 1))

    def test_someone_he_knows_counts(self):
        self.assertEqual(len(self.rows(knows=lambda img, row: True)[1]), 1)

    def test_an_error_leaves_all_in(self):
        self.assertEqual(len(self.rows()[1]), 1)           # (no such thing as knows())


class BodyTests(unittest.TestCase):
    def test_people_on_the_screen_are_no_bodies(self):
        b = Bodies()
        b._net = object()
        out = np.zeros((1, 85))
        boxes = {(0,): [(180, 210, 90, 150), (10, 100, 80, 500)], (62, 63): [TV]}
        with mock.patch.object(b, "_run", lambda img: (out, 1.0)), \
                mock.patch.object(b, "_boxes", lambda out, kinds, sure, scale: boxes[kinds]):
            self.assertEqual(b.people(IMG), [(10, 100, 80, 500)])


class WordsTests(unittest.TestCase):
    def test_that_is_the_tv(self):
        for said in ("that's the tv", "no that's the tv", "rocky that is just the television", "stop looking at the tv",
                     "that's the tv not me", "ignore the tv please", "no rocky that's a screen"):
            self.assertTrue(re.fullmatch(config.THAT_IS_TV, main.normalize(said)), said)
        for said in ("turn on the tv", "that's the tv show i like", "is that the tv", "look at the tv", "pause the tv"):
            self.assertFalse(re.fullmatch(config.THAT_IS_TV, main.normalize(said)), said)


if __name__ == "__main__":
    unittest.main()
