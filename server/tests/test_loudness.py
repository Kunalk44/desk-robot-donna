"""Quieter to someone close by: distance from the size of a face, and how his volume follows it."""

import asyncio
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np

from brain import config, loudness, main
from brain.loudness import Loudness


class LoudnessTests(unittest.TestCase):
    def setUp(self):
        self.now, self.seq = 100.0, 0
        self.l = Loudness(lambda: self.now)

    def see(self, *people, facing=None, seconds=3):
        """people: (name, meters)"""
        for _ in range(int(seconds / 0.5)):
            self.now += 0.5
            self.seq += 1
            faces = []
            for i, (name, m) in enumerate(people):
                h = loudness.FACE_M / loudness.distance(1, 480) ** -1 / m / loudness.FACE_M
                faces.append(SimpleNamespace(name=name, box=(i * 100, 50, int(h * 0.8), h)))
            self.l.look(SimpleNamespace(seq=self.seq, gray=np.zeros((480, 640), np.uint8), faces=faces),
                        faces[facing].box if facing is not None else None)

    def settle(self, **kw):
        for _ in range(6):
            self.l.next(**kw)
        return self.l.db

    def test_distance(self):
        with mock.patch.multiple(config, TRACK_VFOV=70.0, CAMERA_ROTATE=180):
            self.assertAlmostEqual(loudness.distance(68.5, 480), 1.0, places=1)      # 20 cm at 1 m
            self.assertAlmostEqual(loudness.distance(34.3, 480), 2.0, places=1)

    def test_closer_is_quieter_and_the_set_volume_is_the_most(self):
        got = []
        for m in (0.4, 1.25, 2.5, 5.0):
            self.setUp()
            self.see(("Ann", m))
            got.append(round(self.settle(name="Ann"), 1))
        self.assertEqual(got, [-6.0, -3.0, 0.0, 0.0])

    def test_a_little_at_a_time(self):
        self.see(("Ann", 0.4))
        self.l.next("Ann")
        self.assertEqual(self.l.db, -config.LOUDNESS_STEP_DB)

    def test_who_it_goes_by(self):
        self.see(("Ann", 0.6), ("Bob", 2.5), facing=0)
        self.assertEqual(self.settle(name="Bob"), 0.0)        # whoever asked
        self.assertLess(self.settle(), -5)                    # else whoever he's facing
        self.see(("Ann", 0.6), ("Bob", 2.5), seconds=10)
        self.assertEqual(self.settle(), 0.0)                  # else so that everyone hears him

    def test_nobody_in_view(self):
        self.see(("Ann", 0.4))
        self.settle(name="Ann")
        self.now += 20
        self.assertEqual(self.settle(name="Ann"), -6.0)       # looked away for a moment: as he was
        self.now += 60
        self.assertEqual(self.settle(name="Ann"), 0.0)

    def test_a_tv(self):
        self.see(("Ann", 0.4))
        self.assertEqual(self.settle(name="Ann", noisy=True), 0.0)

    def test_the_volume_you_set_still_counts(self):
        sent = []

        async def send(msg):
            sent.append(msg)
        self.see(("Ann", 0.4))
        with mock.patch.multiple(main, loudness=self.l, send_to_robot=send, persist=mock.Mock(), speaker_volume=0.7,
                                 _echo=SimpleNamespace(w=np.ones(3))), mock.patch("builtins.print"):
            asyncio.run(main.loudness_for_reply(None))
            self.assertAlmostEqual(sent[-1]["level"], 0.7 * 10 ** (-2 / 20), places=2)
            self.assertAlmostEqual(main._echo.w[0], 10 ** (-2 / 20), places=5)
            asyncio.run(main.set_volume(0.4))
            self.assertAlmostEqual(sent[-1]["level"], 0.4 * 10 ** (-2 / 20), places=2)
            self.assertEqual(main.speaker_volume, 0.4)        # what's kept and shown is what you chose
            main.persist.assert_called_with("rocky", "volume", 0.4)


if __name__ == "__main__":
    unittest.main()
