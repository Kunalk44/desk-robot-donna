"""Openers (brain/opener.py): a two-second look starts a conversation, and everything that holds him back."""

import asyncio
import contextlib
import datetime
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from brain import config, main, opener, people, settings
from brain.first_hello import FirstHello
from brain.opener import Opener, at_night, gaze

T = 1_000_000.0


def stare(o, start, seconds, fps=5, looking=True):
    n = int(seconds * fps) + 1
    for i in range(n):
        o.look(looking if isinstance(looking, bool) else looking(i), start + i / fps)
    return start + (n - 1) / fps


class LookTests(unittest.TestCase):
    def test_two_seconds_and_not_less(self):
        o = Opener()
        self.assertFalse(o.ready(stare(o, T, 1.6)))
        self.assertTrue(o.ready(stare(o, T + 1.8, 0.4)))

    def test_a_blink_is_fine_a_glance_around_is_not(self):
        o = Opener()
        self.assertTrue(o.ready(stare(o, T, 2.4, looking=lambda i: i != 5)))
        o = Opener()
        self.assertFalse(o.ready(stare(o, T, 4, looking=lambda i: i % 2 == 0)))

    def test_looked_away(self):
        o = Opener()
        t = stare(o, T, 1.6)
        t = stare(o, t + 0.2, 1.4, looking=False)
        self.assertFalse(o.ready(stare(o, t + 0.2, 1.0)))

    def test_slow_pictures(self):
        o = Opener()
        self.assertTrue(o.ready(stare(o, T, 2.5, fps=2)))


class HoldBackTests(unittest.TestCase):
    def opened(self, o, t):
        o.began(t)
        o.ended(t + 3)
        return t + 3

    def test_quiet_after_talk(self):
        o = Opener()
        o.sound(T)
        self.assertFalse(o.ready(stare(o, T + 5, 3)))
        self.assertTrue(o.ready(stare(o, T + 40, 3)))

    def test_gap_doubles_until_answered(self):
        o = Opener()
        t = self.opened(o, T)
        for gap in (600, 1200, 2400, 4800, 7200, 7200):
            if gap == 600:
                o.heard(t + 5, by_name=False)            # answered: the normal gap
            stare(o, t + 50, 2, looking=False)
            self.assertFalse(o.ready(stare(o, t + gap - 10, 3)), gap)
            stare(o, t + gap, 2, looking=False)
            now = stare(o, t + gap + 3, 3)
            self.assertTrue(o.ready(now), gap)
            t = self.opened(o, now)

    def test_look_away_first(self):
        o = Opener()
        t = self.opened(o, T)
        o.heard(t + 5, by_name=False)
        self.assertFalse(o.ready(stare(o, t + 700, 5)))   # still the same stare, seen after a camera pause
        t = stare(o, t + 706, 1, looking=False)
        self.assertTrue(o.ready(stare(o, t + 0.2, 3)))

    def test_told_to_be_quiet(self):
        o = Opener()
        o.hush(T)
        self.assertFalse(o.ready(stare(o, T + 3000, 3)))
        self.assertTrue(o.ready(stare(o, T + 3700, 3)))

    def test_told_to_sleep_until_his_name(self):
        o = Opener()
        o.hush(T, float("inf"))
        self.assertFalse(o.ready(stare(o, T + 90000, 3)))
        o.heard(T + 90010, by_name=True)
        self.assertTrue(o.ready(stare(o, T + 90100, 3)))

    def test_night(self):
        s = settings.defaults()["screen"]
        at = lambda h, m=0: datetime.datetime(2026, 12, 30, h, m).timestamp()
        self.assertEqual([at_night(s, at(*x)) for x in ((23,), (2,), (6, 59), (7,), (15,), (22, 59))],
                         [True, True, True, False, False, False])


class PeekTests(unittest.TestCase):
    def share(self, o, start, temp=60.0, seconds=120):
        ticks = [start + i / 4 for i in range(seconds * 4)]
        return sum(o.peek(t, temp) for t in ticks) / len(ticks)

    def test_a_little_of_the_time(self):
        self.assertAlmostEqual(self.share(Opener(), T), opener.PEEK_FOR / opener.PEEK_EVERY, places=2)

    def test_stays_on_while_someone_looks_back_but_not_forever(self):
        o = Opener()
        t0 = (T // opener.PEEK_EVERY) * opener.PEEK_EVERY
        on = []
        for i in range(48):
            t = t0 + i / 4
            on.append(o.peek(t, 60.0))
            if on[-1]:
                o.look(True, t)
        self.assertGreaterEqual(sum(on) / 4, 3)
        self.assertLessEqual(sum(on) / 4, opener.PEEK_MOST + 1)

    def test_never_when_warm_or_resting(self):
        o = Opener()
        self.assertEqual(self.share(o, T, temp=71), 0)
        self.assertEqual(self.share(o, T, temp=68), 0)      # not until he has cooled down
        self.assertGreater(self.share(o, T, temp=66), 0)
        o.hush(T)
        self.assertEqual(self.share(o, T), 0)


class GazeTests(unittest.TestCase):
    @staticmethod
    def turned(yaw, pitch=0.0):
        a, b = np.radians(yaw), np.radians(pitch)
        m = np.eye(4)
        m[:3, 2] = [np.sin(a) * np.cos(b), np.sin(b), np.cos(a) * np.cos(b)]
        return m

    def test_head_and_eyes_add_up(self):
        self.assertAlmostEqual(gaze(self.turned(20, -10), {}, True)[0], 20)
        self.assertAlmostEqual(gaze(self.turned(20, -10), {}, True)[1], -10)
        back = {"eyeLookInLeft": 0.6, "eyeLookOutRight": 0.6, "eyeLookUpLeft": 0.3, "eyeLookUpRight": 0.3}
        yaw, pitch = gaze(self.turned(20, -10), back, True)     # head turned away, eyes back on him
        self.assertLess(abs(yaw), 3)
        self.assertLess(abs(pitch), 3)
        self.assertAlmostEqual(gaze(self.turned(20), back, False)[0], 20)   # too far off to trust the eyes

    def test_nobody_there(self):
        self.assertFalse(opener.Gaze().looking(np.zeros((640, 480, 3), np.uint8), None))


class MainTests(unittest.TestCase):
    """Wired up: opener_loop, the camera, and what you say, with the robot, the model and his voice faked."""

    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.sent, self.said, self.asked = [], [], []

        async def send(payload):
            self.sent.append(payload)
            return True

        async def say(text):
            self.said.append(text)
            return b"x"

        async def converse(q, *a, **k):
            self.asked.append(q)
            return True

        day = settings.defaults()
        day["screen"].update(night_start="00:00", night_end="00:00")   # no night: the tests run at any hour
        self.o = Opener()
        self.save = mock.Mock()
        for name, value in dict(opener=self.o, first_hello=FirstHello(""), robot_socket=object(), ears=None,
                                send_to_robot=send, say=say, converse=converse, awake_until=time.time() + 60,
                                current_settings=day, persist=self.save, thinking=False, drawing_until=0.0,
                                camera_rate=(0.0, "")).items():
            self.patch(mock.patch.object(main, name, value))
        for name, value in dict(OPENERS=True, OPENERS_ASLEEP=False, PERCEPTION=True, HUMAN_NAME="Kunal").items():
            self.patch(mock.patch.object(config, name, value))
        self.patch(mock.patch.object(people, "PEOPLE_DIR", Path(self.dir.name)))
        self.patch(mock.patch.object(main.eyes, "temperature", 60.0))
        self.patch(mock.patch("builtins.print"))

    def patch(self, p):
        p.start()
        self.addCleanup(p.stop)

    def run_loop(self):
        async def go():
            with contextlib.suppress(asyncio.TimeoutError):
                await asyncio.wait_for(main.opener_loop(), 0.6)
        stare(self.o, time.time() - 2.4, 2.4)
        asyncio.run(go())

    def hear(self, text):
        now = time.time()
        asyncio.run(main._handle_heard((text, now, now, now)))

    def test_he_starts(self):
        self.run_loop()
        self.assertEqual(len(self.asked), 1)      # once, though the look goes on
        self.assertIn("start the conversation", self.asked[0])

    def test_what_he_is_told_does_not_ask_for_a_sharp_picture(self):
        for idea in opener.IDEAS:
            self.assertFalse(main.wants_camera(opener.note(idea)), idea)

    def test_never_before_the_first_hello(self):
        for armed in (False, True):
            main.first_hello = FirstHello("Sonia")
            if armed:
                main.first_hello.arm()
            config.OPENERS_ASLEEP = True
            for main.awake_until in (time.time() + 60, 0.0):
                self.run_loop()
                self.assertFalse(main.opener_allowed())
                main.camera_rate = (0.0, "")
                asyncio.run(main.send_camera_rate())
                self.assertNotEqual(self.sent[-1]["fps"], opener.PEEK_FPS)
        self.assertEqual(self.asked, [])
        main.first_hello.happened()
        self.run_loop()
        self.assertEqual(len(self.asked), 1)

    def test_not_while_busy_or_off(self):
        busy = [mock.patch.object(main.focus, "active", True), mock.patch.object(main.watcher, "active", True),
                mock.patch.object(main, "game", mock.Mock(playing=True)), mock.patch.object(main, "thinking", True),
                mock.patch.object(main, "robot_socket", None), mock.patch.object(config, "OPENERS", False),
                mock.patch.object(main.camera_pace, "hot", True), mock.patch.object(main, "speaking_now", lambda: True),
                mock.patch.object(main, "ears", mock.Mock(hearing=True)),
                mock.patch.object(main, "at_night", lambda s: True)]
        for p in busy:
            with p:
                self.run_loop()
            self.assertEqual(self.asked, [], p.attribute)
            self.o._sound_at = 0.0

    def test_asleep_only_if_allowed(self):
        main.awake_until = 0.0
        self.run_loop()
        self.assertEqual(self.asked, [])
        config.OPENERS_ASLEEP = True
        self.run_loop()
        self.assertEqual(len(self.asked), 1)
        self.assertIn({"type": "asleep", "on": False}, self.sent)
        self.assertLess(main.awake_until, time.time() + opener.LISTEN_S + 1)   # and soon back to sleep

    def test_asleep_the_camera_only_peeks(self):
        main.awake_until = 0.0
        for allowed, wanted in ((False, 0), (True, opener.PEEK_FPS)):
            config.OPENERS_ASLEEP = allowed
            with mock.patch.object(self.o, "peek", return_value=True):
                asyncio.run(main.send_camera_rate())
            self.assertEqual((self.sent[-1]["fps"], self.sent[-1]["on"]), (wanted, wanted > 0))

    def test_told_to_be_quiet(self):
        self.hear("Can you be quiet please")
        self.o._sound_at = 0.0
        self.run_loop()
        self.assertEqual(len(self.asked), 1)       # only the answer to that

    def test_switching_by_voice(self):
        self.hear("Hey Rocky, stop starting conversations.")
        self.assertFalse(config.OPENERS)
        self.save.assert_called_with("rocky", "openers", False)
        self.hear("Hey Rocky, you can start conversations.")
        self.assertTrue(config.OPENERS)
        self.assertEqual(len(self.said), 2)
        self.assertEqual(self.asked, [])

    def test_talk_nearby_holds_him_back(self):
        main.awake_until = 0.0
        self.hear("so I told her about the meeting")   # not to him
        config.OPENERS_ASLEEP = True
        self.run_loop()
        self.assertEqual(self.asked, [])


if __name__ == "__main__":
    unittest.main()
