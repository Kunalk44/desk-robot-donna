"""Did the head turn? Told from pictures of a made-up room, through a lens like his."""

import asyncio
import math
import unittest

import cv2
import numpy as np

from brain import neck
from brain.tracker import Motion

W, H = 480, 640


def room(seed=3):
    """A 360 degree strip of wall with things on it, 10 pixels a degree."""
    rng = np.random.default_rng(seed)
    wall = np.full((900, 3600), 120, np.uint8)
    for _ in range(900):
        x, y = int(rng.integers(0, 3600)), int(rng.integers(0, 900))
        w, h = int(rng.integers(8, 90)), int(rng.integers(8, 90))
        cv2.rectangle(wall, (x, y), (x + w, y + h), int(rng.integers(20, 240)), -1)
    return cv2.GaussianBlur(wall, (3, 3), 0)


ROOM = room()


def picture(pan, fov=92.0, noise=6.0, seed=0, wall=ROOM):
    f = W / 2 / math.tan(math.radians(fov / 2))
    x, y = np.meshgrid(np.arange(W) - W / 2, np.arange(H) - H / 2)
    lon = np.degrees(np.arctan2(x, f)) + pan
    lat = np.degrees(np.arctan2(y, np.hypot(x, f)))
    img = cv2.remap(wall, (((lon + 180) % 360) * 10).astype(np.float32), (450 + lat * 10).astype(np.float32),
                    cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    rng = np.random.default_rng(seed + int(pan * 10) + 4000)
    return np.clip(img + rng.normal(0, noise, img.shape), 0, 255).astype(np.uint8)


class TurnedTests(unittest.TestCase):
    def test_measures_turns(self):
        for a, b in ((0, 0), (0, 10), (10, -20), (0, 47.5), (-95, -47.5)):
            got = neck.turned(picture(a), picture(b, seed=1), 92.0)
            self.assertIsNotNone(got, (a, b))
            self.assertAlmostEqual(got, b - a, delta=2.0, msg=f"{a} -> {b}")

    def test_says_so_when_it_cannot_tell(self):
        self.assertIsNone(neck.turned(picture(0), picture(170), 92.0))          # nothing in common
        dark = np.zeros((H, W), np.uint8)
        self.assertIsNone(neck.turned(dark, dark, 92.0))
        self.assertIsNone(neck.turned(None, picture(0), 92.0))

    def test_stuck(self):
        self.assertTrue(neck.stuck(47, 0))
        self.assertTrue(neck.stuck(47, 23))        # half way: what the real neck did on 2026-12-30
        self.assertTrue(neck.stuck(-47, 10))
        self.assertFalse(neck.stuck(47, 38))       # play
        self.assertFalse(neck.stuck(-47, -40))
        self.assertFalse(neck.stuck(47, None))     # not known
        self.assertFalse(neck.stuck(10, 0))        # too small to say


class MeasureTests(unittest.TestCase):
    def check(self, play=0.0, fov=92.0, limit=180.0, reach=30.0):
        m = Motion(150, 450, play)
        asked = []

        async def go(pan):
            asked.append(pan)
            m.set_target(pan, m.t)
            m.advance(m.t + 2.0)
            return picture(max(-limit, min(limit, m.head)), fov, seed=len(asked))
        return asyncio.run(neck.measure(go, reach)), asked

    def test_a_good_neck(self):
        r, _ = self.check()
        self.assertTrue(r["ok"], r)
        self.assertLess(abs(r["play"]), 3)
        self.assertAlmostEqual(r["fov"], 92, delta=6)

    def test_play_and_another_lens(self):
        for fov in (66.0, 104.0):
            r, _ = self.check(play=12, fov=fov)
            self.assertTrue(r["ok"], r)
            self.assertAlmostEqual(r["play"], 12, delta=4)
            self.assertAlmostEqual(r["fov"], fov, delta=8)

    def test_the_whole_reach(self):
        r, asked = self.check(play=8, reach=95)
        self.assertTrue(r["ok"], r)
        self.assertEqual((max(asked), min(asked)), (95, -95))

    def test_stops_when_the_head_does_not_follow(self):
        r, asked = self.check(limit=5, reach=60)
        self.assertFalse(r["ok"])
        self.assertIn("isn't following", r["why"])
        self.assertLess(len(asked), 6)


if __name__ == "__main__":
    unittest.main()
