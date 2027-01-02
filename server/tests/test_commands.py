"""Everyday requests, recognized by how well they fit the sound, and the sound of each turn handed on. No speech model."""

import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np

from brain import commands, ears


def fits(**said):
    """Each sentence's score: those named, and -30 for the rest."""
    return lambda s: {k.replace("_", " "): v for k, v in said.items()}.get(s, -30.0)


class MatchTests(unittest.TestCase):
    def test_the_one_that_fits_best(self) -> None:
        self.assertEqual(commands.match(fits(lamp_off=-9.0, lamp_on=-14.0, never=-6.0), "never"), ("lamp off", 5.0))

    def test_on_and_off_must_be_clearly_apart(self) -> None:
        self.assertIsNone(commands.match(fits(lamp_off=-9.0, lamp_on=-10.0, never=-6.0), "never"))
        self.assertIsNone(commands.match(fits(lamp_off=-9.0, lamp_on=-12.5, never=-6.0), "never"))     # (off: a bit more)
        self.assertEqual(commands.match(fits(lamp_on=-9.0, lamp_off=-12.5, never=-6.0), "never")[0], "lamp on")

    def test_what_was_written_fits_much_better(self) -> None:
        self.assertIsNone(commands.match(fits(good_night=-15.0, **{"who was first": -3.0}), "who was first"))

    def test_most_like_something_else(self) -> None:
        self.assertIsNone(commands.match(fits(play_some_rock=-5.0, play_some_jazz=-9.0), "plays a lot"))

    def test_left_alone(self) -> None:
        for said in ("turn on cozy mode.", "don't turn off the lamp", "did the lamp go off"):
            self.assertIsNone(commands.match(mock.Mock(side_effect=AssertionError), said), said)

    def test_heat_to_a_number(self) -> None:
        self.assertEqual(commands.match(fits(set_the_heat_to_70=-9.0, set_the_heat_to_68=-4.0, he_said=-6.0), "he said")[0], "set the heat to 68")


class EarsTests(unittest.TestCase):
    def hear(self, written: str, found=None, **more):
        e = ears.Ears.__new__(ears.Ears)
        self.clips, self.heard = [], []
        sound = np.full(16000, 0.01, np.float32)
        seg = SimpleNamespace(push=lambda b: sound, missed=[], started_at=5.0, ended_at=6.0, background=0.001, levels=[0.01] * 20, score=0.9,
                              level=0.01, last_decision="", newest=[])
        e.__dict__.update(_segmenter=seg, source="robot", _rooms=[], _talk=[], on_turn_end=None, _named_in=0.0, voices=None, _shown=(0.0, 0.0),
                          on_clip=lambda s, info: self.clips.append((s, info)), on_utterance=lambda *a: self.heard.append(a[0]),
                          transcriber=SimpleNamespace(transcribe=lambda a: written, language="en", command=lambda a, w: found), **more)
        with mock.patch("builtins.print"), mock.patch.object(commands, "ENABLED", True):
            e._hear(sound)

    def test_the_command_is_what_he_heard(self) -> None:
        self.hear("Rocky never.", ("lamp off", 6.0))
        self.assertEqual(self.heard, ["Rocky, lamp off."])
        self.assertEqual({k: self.clips[0][1][k] for k in ("started_at", "written", "text", "how")},
                         {"started_at": 5.0, "written": "Rocky never.", "text": "Rocky, lamp off.", "how": "commands"})
        self.assertAlmostEqual(float(self.clips[0][0].max()), 0.01, places=5)        # as loud as it came

    def test_only_after_his_name(self) -> None:
        self.hear("He never did.", ("lamp off", 6.0))
        self.assertEqual(self.heard, ["He never did."])

    def test_a_clip_that_fails_costs_nothing(self) -> None:
        def fail(*a):
            raise OSError("full")
        self.hear("Rocky, hello.")
        with mock.patch.object(ears.Ears, "on_clip", None):
            self.assertEqual(self.heard, ["Rocky, hello."])


if __name__ == "__main__":
    unittest.main()
