"""Speech-boundary regressions; no microphone or downloaded models needed."""

import unittest
from unittest.mock import patch

import numpy as np

from brain import config
from brain.ears import Segmenter
from brain.turn import VAD_CHUNK, SileroVAD


class SegmenterSensitivityTests(unittest.TestCase):
    def setUp(self):
        self.settings = patch.multiple(
            config,
            VAD_THRESHOLD=0.4,
            TURN_PAUSE_SECONDS=0.2,
            TURN_RECHECK_SECONDS=0.6,
            TURN_MAX_SILENCE=2.5,
            CANCEL_MIN_SPEECH=0.3,
        )
        self.settings.start()
        self.addCleanup(self.settings.stop)
        self.probability = 0.0
        self.starts = []
        self.segmenter = Segmenter(
            lambda chunk: self.probability,
            judge=None,
            on_speech_start=lambda: self.starts.append(True),
        )
        self.chunk = np.zeros(VAD_CHUNK, dtype=np.float32)

    def feed(self, probability, count=1):
        self.probability = probability
        turns = []
        for _ in range(count):
            turn = self.segmenter.push(self.chunk)
            if turn is not None:
                turns.append(turn)
        return turns

    def test_recent_sums_up_the_last_moment(self):
        self.assertEqual(self.segmenter.recent(0.25), (0.0, 0.0, False))
        self.feed(0.1, 3)
        level, prob, voice = self.segmenter.recent(0.25)
        self.assertAlmostEqual(prob, 0.1)
        self.assertFalse(voice)
        self.feed(0.45)                     # a voice starts...
        self.feed(0.3)                      # ...and a softer syllable still counts once it has
        self.feed(0.05)
        level, prob, voice = self.segmenter.recent(0.25)
        self.assertAlmostEqual(prob, 0.45)  # the highest score in the window, not the latest
        self.assertTrue(voice)

    def test_soft_syllables_continue_a_turn_but_do_not_start_one(self):
        self.assertEqual(self.feed(0.3, 20), [])
        self.assertFalse(self.segmenter.speaking)
        self.feed(0.45)
        self.assertTrue(self.segmenter.speaking)
        self.assertEqual(self.feed(0.3, 20), [])
        self.assertEqual(self.segmenter.quiet_run, 0)
        self.assertTrue(self.segmenter.talking)
        self.assertEqual(len(self.starts), 1)

        turns = self.feed(0.05, self.segmenter.pause_chunks)
        self.assertEqual(len(turns), 1)
        self.assertFalse(self.segmenter.speaking)
        self.segmenter._more_until = 0.0        # (right after a turn it does: they may go on)
        self.feed(0.3, 20)
        self.assertFalse(self.segmenter.speaking)

    def test_a_breath_after_his_name(self):
        sure = type("Judge", (), {"last_ms": 0.0, "complete_probability": lambda self, sound: 0.97})()
        for why, name, pause, turns in (("his name, a breath, the request", True, 18, 1), ("his name, and nothing for long", True, 40, 2),
                                        ("something else", False, 18, 2)):
            self.segmenter.judge, self.segmenter.only_name = sure, lambda sound: name
            got = self.feed(0.9, 15) + self.feed(0.0, pause) + self.feed(0.9, 50) + self.feed(0.0, 60)
            self.assertEqual(len(got), turns, why)

    def test_in_doubt_he_waits_a_little_longer(self):
        """"Can you look?" p=0.70, and "Cheap, quiet, air purifiers." p=0.92: both went on."""
        for p, pause, turns in ((0.92, 18, 1), (0.92, 40, 2), (0.97, 18, 2)):
            judge = type("Judge", (), {"last_ms": 0.0, "complete_probability": lambda self, sound: p})()
            self.segmenter.judge = judge
            got = self.feed(0.9, 50) + self.feed(0.0, pause) + self.feed(0.9, 50) + self.feed(0.0, 60)
            self.assertEqual(len(got), turns, (p, pause))

    def test_going_on_softly_right_after_a_turn(self):
        self.segmenter.judge = None
        self.assertEqual(len(self.feed(0.9, 20) + self.feed(0.0, 10)), 1)
        self.feed(0.32)
        self.assertTrue(self.segmenter.speaking)

    def test_live_threshold_changes_affect_an_open_turn(self):
        self.feed(0.45)
        config.VAD_THRESHOLD = 0.6
        self.feed(0.3)
        self.assertEqual(self.segmenter.quiet_run, 1)
        config.VAD_THRESHOLD = 0.4
        self.feed(0.3)
        self.assertEqual(self.segmenter.quiet_run, 0)

    def test_lowest_console_threshold_still_allows_silence_to_end_a_turn(self):
        config.VAD_THRESHOLD = 0.1
        self.feed(0.2, 20)
        self.assertTrue(self.segmenter.speaking)
        self.assertEqual(len(self.feed(0.0, self.segmenter.pause_chunks)), 1)
        self.assertFalse(self.segmenter.speaking)


class FreshDetectorTests(unittest.TestCase):
    def test_it_forgets_after_a_second_without_speech_and_never_in_a_sentence(self):
        """Left running in a quiet room it went nearly deaf."""
        seen = []

        class Session:
            score = 0.05

            def run(self, names, inputs):
                seen.append(bool(inputs["state"].any()))
                return np.array([[self.score]], dtype=np.float32), np.ones((2, 1, 128), dtype=np.float32)
        vad = SileroVAD.__new__(SileroVAD)
        vad.session = Session()
        vad.reset()
        chunk = np.zeros(VAD_CHUNK, dtype=np.float32)
        fresh = lambda n: [not s for s in (seen.clear(), [vad(chunk) for _ in range(n)], seen[:])[2]].count(True)
        self.assertEqual(fresh(96), 3)              # 3 s of quiet
        Session.score = 0.9
        fresh(1)
        self.assertEqual(fresh(200), 0)             # someone talks, or a show
        for _ in range(4):                          # with pauses shorter than that
            Session.score = 0.05
            self.assertEqual(fresh(25), 0)
            Session.score = 0.9
            self.assertEqual(fresh(10), 0)


if __name__ == "__main__":
    unittest.main()
