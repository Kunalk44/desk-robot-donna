"""The camera rate he asks the robot for: what he's doing, and how hot the chip is. And how late its pictures are."""

import unittest

from brain import config
from brain.eyes import Eyes
from brain.pace import CameraPace


class PaceTests(unittest.TestCase):
    def test_rate_follows_what_he_is_doing(self):
        p = CameraPace()
        self.assertEqual(p.fps(False, False, None), config.CAMERA_FPS_ASLEEP)
        self.assertEqual(p.fps(True, False, 60.0), config.CAMERA_FPS_AWAKE)
        self.assertEqual(p.fps(True, True, 60.0), config.CAMERA_FPS)
        self.assertLess(config.CAMERA_FPS_ASLEEP, config.CAMERA_FPS_AWAKE)
        self.assertLess(config.CAMERA_FPS_AWAKE, config.CAMERA_FPS)

    def test_hot_slows_him_until_he_has_cooled(self):
        p = CameraPace()
        self.assertEqual(p.fps(True, True, config.CAMERA_HOT_C), config.CAMERA_FPS_HOT)
        between = (config.CAMERA_HOT_C + config.CAMERA_COOL_C) / 2
        self.assertEqual(p.fps(True, True, between), config.CAMERA_FPS_HOT)    # no flapping
        self.assertEqual(p.fps(True, True, config.CAMERA_COOL_C), config.CAMERA_FPS)
        self.assertEqual(p.fps(True, True, between), config.CAMERA_FPS)

    def test_a_picture_can_say_how_old_it_is(self):
        eyes = Eyes()
        eyes.push_frame(b"jpeg", 0.25)
        self.assertAlmostEqual(eyes.frame_at - eyes.taken_at, 0.25, places=3)
        for age in (None, 65.535):        # older firmware, or a time that can't be right
            eyes.push_frame(b"jpeg", age)
            self.assertIsNone(eyes.taken_at)
            self.assertEqual(eyes.stale, age is not None)


if __name__ == "__main__":
    unittest.main()
