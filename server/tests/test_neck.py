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


def picture(pan, fov=92.0, noise=6.0, seed=0, wall=ROOM, tilt=0.0):
    f = W / 2 / math.tan(math.radians(fov / 2))
    x, y = np.meshgrid(np.arange(W) - W / 2, np.arange(H) - H / 2)
    c, d = math.cos(math.radians(tilt)), math.sin(math.radians(tilt))
    y, z = y * c - f * d, f * c + y * d                    # (y: down)
    lon = np.degrees(np.arctan2(x, z)) + pan
    lat = np.degrees(np.arctan2(y, np.hypot(x, z)))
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

    def test_measures_tilts(self):
        for (p, a), (q, b) in (((0, 0), (0, 15)), ((0, 10), (0, -12)), ((0, 0), (15, 20)), ((0, 20), (10, 20))):
            got = neck.moved(picture(p, tilt=a), picture(q, seed=1, tilt=b), 92.0)
            self.assertIsNotNone(got, (a, b))
            self.assertAlmostEqual(got[1], b - a, delta=3.0, msg=f"{a} -> {b}")

    def test_other_lights_arent_another_view(self):
        """2027-01-01: the lights were fading while it was checked whether he had turned back to the middle."""
        there = picture(-91)

        def lit(img, by):
            return np.clip(img * by, 0, 255).astype(np.uint8)
        sideways = np.linspace(0.3, 1.1, W)[None]                # (one lamp goes out)
        self.assertIsNot(neck.same(there, lit(there, sideways)), True)
        for by in (0.5, 0.2, 0.05, sideways):
            self.assertFalse(neck.elsewhere(there, lit(picture(-91, seed=1), by)))
        self.assertTrue(neck.elsewhere(there, picture(0)))
        self.assertTrue(neck.elsewhere(there, lit(picture(0), 0.4)))
        self.assertFalse(neck.elsewhere(there, np.full((H, W), 90, np.uint8)))      # (a plain wall: can't tell)

    def test_says_so_when_it_cannot_tell(self):
        self.assertIsNone(neck.turned(picture(0), picture(170), 92.0))          # nothing in common
        dark = np.zeros((H, W), np.uint8)
        self.assertIsNone(neck.turned(dark, dark, 92.0))
        self.assertIsNone(neck.turned(None, picture(0), 92.0))

    def test_his_own_dome_in_the_picture_is_not_the_room(self):
        """The edge of the hole he looks through stays put however far he turns."""
        def through_the_dome(img):
            rng = np.random.default_rng(9)
            for y in range(0, H, 16):
                for x in (4, W - 26):
                    cv2.rectangle(img, (x, y), (x + int(rng.integers(6, 20)), y + int(rng.integers(5, 14))),
                                  int(rng.integers(0, 255)), -1)
            return img
        blank = np.full((900, 3600), 120, np.uint8)
        blank[:, 1800:] = np.linspace(60, 200, 1800).astype(np.uint8)
        a, b = (through_the_dome(picture(p, wall=blank, seed=p)) for p in (0, 60))
        self.assertIsNone(neck.turned(a, b, 92.0))
        same = through_the_dome(picture(0, seed=5))
        self.assertAlmostEqual(neck.turned(through_the_dome(picture(0)), same, 92.0), 0, delta=1)

    def test_stuck(self):
        self.assertTrue(neck.stuck(47, 0))
        self.assertTrue(neck.stuck(47, 23))        # half way: what the real neck did on 2026-12-30
        self.assertTrue(neck.stuck(-47, 10))
        self.assertFalse(neck.stuck(47, 38))       # play
        self.assertFalse(neck.stuck(-47, -40))
        for turn in (20, 35, 53, 95, 148):         # a steady 12 deg short, as measured with the dome on
            self.assertFalse(neck.stuck(turn, turn - 12), turn)
        self.assertFalse(neck.stuck(47, None))     # not known
        self.assertFalse(neck.stuck(10, 0))        # too small to say


def view(pan, things, light=1.0, seed=0, person=None):
    """A wall (blank but for `things` boxes) through his lens with its dark round edge, and someone in front of it."""
    rng = np.random.default_rng(3)
    wall = np.full((900, 3600), 120, np.uint8)
    for _ in range(things):
        x, y = int(rng.integers(0, 3500)), int(rng.integers(50, 850))
        cv2.rectangle(wall, (x, y), (x + int(rng.integers(20, 120)), y + int(rng.integers(20, 120))),
                      int(rng.integers(20, 230)), -1)
    img = picture(pan, fov=neck.pan_fov(), noise=0, wall=cv2.GaussianBlur(wall, (3, 3), 0)).astype(float)
    box = []
    if person is not None:
        x0, x1 = max(0, person - 75), min(W, person + 75)
        coat = cv2.resize(np.random.default_rng(5).integers(0, 255, (46, 15), np.uint8), (150, 460),
                          interpolation=cv2.INTER_NEAREST)
        img[180:, x0:x1] = coat[:, x0 - person + 75:x1 - person + 75]
        box = [(x0, 180, x1 - x0, 460)]
    y, x = np.mgrid[:H, :W]
    edge = np.clip((385 - np.hypot(x - W / 2 - 15, y - H / 2 + 10)) / 35, 0.05, 1)
    noise = np.random.default_rng(seed).normal(0, 4, (H, W))
    return np.clip(img * edge * light + noise, 0, 255).astype(np.uint8), box


class ClearlyTests(unittest.TestCase):
    """What it takes to say that a turn failed: the false alarms of 2026-12-30, 21:43 to 21:47."""

    def test_a_plain_wall_and_the_edge_of_his_lens_say_nothing(self):
        for light in (1.0, 0.35):
            for turn in (0, 25, 50):
                a, b = view(-60, 0, light)[0], view(-60 + turn, 0, light, 1)[0]
                self.assertIsNot(neck.same(a, b), True)
                self.assertIsNone(neck.moved_clearly(a, b))

    def test_someone_walking_through_is_not_the_room(self):
        for turn in (0, 25):
            for to in (120, 240, 400):
                (a, _), (b, box) = view(-60, 0, person=300), view(-60 + turn, 0, seed=1, person=to)
                self.assertIsNone(neck.moved_clearly(a, b, box), (turn, to))

    def test_a_head_that_stays_is_seen(self):
        for light in (1.0, 0.35):
            for to in (None, 380):
                (a, _), (b, box) = view(-90, 140, light, person=370 if to else None), view(-90, 140, light, 1, to)
                got = neck.moved_clearly(a, b, box)
                self.assertIsNotNone(got, (light, to))
                self.assertLess(max(map(abs, got)), 1.5)
            self.assertTrue(neck.same(view(-90, 140, light)[0], view(-90, 140, light, 1)[0]))
        got = neck.moved_clearly(view(0, 140)[0], view(25, 140, seed=1)[0])
        self.assertAlmostEqual(got[0], 25, delta=2)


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
