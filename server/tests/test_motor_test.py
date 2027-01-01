"""The test that tells whether his motor hides a voice, on a simulated robot and room."""

import contextlib
import io
import unittest

from brain import motor_test
from brain.motor_test import KINDS, SPEAK_S, TURN_S, Test as MotorTest, report


class Room:
    """A robot whose motor hums this loud, and a voice that reaches him this loud. Time is simulated."""

    def __init__(self, hum=0.0, voice=0.016, clear=3.0, talks=False):
        self.now, self.hum, self.loud, self.clear, self.talks = 0.0, hum, voice, clear, talks
        self.turned = self.said = -1e9
        self.turns, self.volume = [], 0.3

    def sleep(self, s):
        self.now += s

    def head(self, pan):
        self.turned = self.now
        self.turns.append(pan)

    def status(self):
        voice = self.loud * self.volume / 0.3 if self.now - self.said < SPEAK_S - 0.3 else 0.0
        hum = self.hum if self.now - self.turned < TURN_S else 0.001
        return {"level_recent": max(voice, hum), "speech_recent": 0.9 if voice > self.clear * hum else 0.1, "speaking": self.talks}

    def __call__(self):                  # the voice
        self.said = self.now


def results(rounds=8, **kw):
    room = Room(**kw)
    test = MotorTest(room, room, clock=lambda: room.now, sleep=room.sleep, seed=1)
    with contextlib.redirect_stdout(io.StringIO()):
        return room, test.run(rounds)


class MotorTestTests(unittest.TestCase):
    def test_a_loud_motor_and_a_quiet_one(self):
        for hum, says in ((0.03, "clearly less often"), (0.002, "about as well")):
            room, got = results(hum=hum)
            self.assertEqual(len(got), 8 * len(KINDS))
            self.assertIn(says, report(got))
            self.assertEqual({abs(t) for t in room.turns}, {motor_test.SWING})
            self.assertTrue(all(a == -b for a, b in zip(room.turns, room.turns[1:])))     # (really turning every time)

    def test_when_it_can_not_tell(self):
        self.assertIn("with his head still too", report(results(voice=0.002)[1]))
        self.assertIn("Too few", report(results(rounds=2)[1]))
        many = [{"kind": k, "score": 0.9, "heard": True, "level": 0.01, "peak": 0.02} for k in KINDS for _ in range(8)]
        self.assertIn("motor alone counts as speech", report(many))

    def test_finds_the_volume(self):
        room = Room(voice=0.004)
        test = MotorTest(room, room, clock=lambda: room.now, sleep=room.sleep)
        self.assertAlmostEqual(test.find_volume(0.016), 0.016, delta=0.003)

    def test_stops_when_he_talks(self):
        with self.assertRaises(RuntimeError):
            results(talks=True)


if __name__ == "__main__":
    unittest.main()
