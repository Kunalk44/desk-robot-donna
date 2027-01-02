"""His microphone sits inside the case and makes voices dull: the speech detector hears them brightened, and only it. And a
faint "Rocky" that a second look doesn't find doesn't wake him."""

import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np

from brain import ears

RATE = ears.SAMPLE_RATE


def tone(hz: float, seconds: float = 0.5, level: float = 0.02) -> np.ndarray:
    return (level * np.sin(2 * np.pi * hz * np.arange(int(seconds * RATE)) / RATE)).astype(np.float32)


class BrightenTests(unittest.TestCase):
    def gain(self, hz: float) -> float:
        x = tone(hz)
        y = ears.Brighten().process(x)[RATE // 10:]
        return 20 * np.log10(np.std(y) / np.std(x[RATE // 10:]))

    def test_treble_up_and_the_rest_left_alone(self) -> None:
        self.assertAlmostEqual(self.gain(200), 0, delta=0.5)
        self.assertAlmostEqual(self.gain(1500), 6, delta=0.5)
        self.assertAlmostEqual(self.gain(5000), 12, delta=0.5)

    def test_in_pieces_it_is_the_same(self) -> None:
        x, b = tone(2000), ears.Brighten()
        parts = np.concatenate([b.process(x[i:i + 512]) for i in range(0, len(x), 512)])
        np.testing.assert_allclose(parts, ears.Brighten().process(x), atol=1e-6)

    def test_loud_sound_stays_in_range(self) -> None:
        self.assertLessEqual(float(np.abs(ears.Brighten().process(tone(5000, level=0.9))).max()), 1.0)

    def test_only_the_detector_gets_it(self) -> None:
        seen: list[np.ndarray] = []

        def vad(chunk: np.ndarray) -> float:
            seen.append(chunk)
            return 0.9

        x = tone(4000, 0.032)
        for dull in (False, True):
            seg = ears.Segmenter(vad, None)
            seg.dull = dull
            seg.push(x)
            np.testing.assert_array_equal(seg.current[0], x)                 # what he writes down and knows voices by
            self.assertAlmostEqual(seg.levels[0], float(np.std(x)), places=4)
        np.testing.assert_array_equal(seen[0], x)
        self.assertGreater(np.std(seen[1]), 2 * np.std(x))

    def test_only_for_the_robots_microphone(self) -> None:
        e = ears.Ears.__new__(ears.Ears)
        e._segmenter, e.transcriber = SimpleNamespace(dull=False), SimpleNamespace(dull=False)
        e.set_source("robot")
        self.assertTrue(e._segmenter.dull and e.transcriber.dull)
        e.set_source("mac")
        self.assertFalse(e._segmenter.dull or e.transcriber.dull)

    def test_the_speech_model_gets_the_sound_as_it_is(self) -> None:
        t = ears.Transcriber.__new__(ears.Transcriber)
        t.model, x = mock.Mock(), tone(700, 1.0)
        t.model.transcribe.return_value = ([SimpleNamespace(text=" Hello.")], None)
        for dull, spans in ((False, None), (True, [{"start": 0, "end": 8000}])):
            t.dull = dull
            with mock.patch("faster_whisper.vad.get_speech_timestamps", return_value=spans):
                self.assertEqual(t._words(x, "en"), "Hello.")
            args = t.model.transcribe.call_args
            self.assertEqual(args.kwargs["vad_filter"], not dull)
            np.testing.assert_array_equal(args.args[0], x[:8000] if dull else x)
        with mock.patch("faster_whisper.vad.get_speech_timestamps", return_value=[]):
            self.assertEqual(t._words(x, "en"), "")


class FaintNameTests(unittest.TestCase):
    def doubt(self, text: str, plain: str, level: float = 0.004, source: str = "robot", background: float = 0.002) -> bool:
        e = ears.Ears.__new__(ears.Ears)
        e.source, e._faint, e._named_in = source, None, 0.0
        e._segmenter = SimpleNamespace(level=level, background=background, started_at=5.0)
        e.transcriber = SimpleNamespace(glance=lambda sound, hint: plain)
        e._check_faint(text, np.zeros(RATE, np.float32))
        return e.name_in_doubt(5.0)

    def test_a_faint_name_needs_a_second_look(self) -> None:
        self.assertTrue(self.doubt("Rocky, Sam.", "Thank you."))
        self.assertTrue(self.doubt("Hey Rocky.", "I don't know."))
        self.assertFalse(self.doubt("Rocky, what time is it?", "Rocky, what time is it?"))
        self.assertFalse(self.doubt("Rocky.", "K. Rocky"))

    def test_a_soft_call_in_a_quiet_room(self) -> None:
        self.assertFalse(self.doubt("Rocky.", "Right.", level=0.0064, background=0.0013))      # a real one, refused
        self.assertTrue(self.doubt("Rocky.", "Right.", level=0.0064, background=0.003))
        self.assertTrue(self.doubt("Rocky.", "Right.", level=0.0050, background=0.0008))       # the false ones
        self.assertFalse(self.doubt("Rocky, can you look up something?", "Right."))            # (no hint has that in it)
        self.assertTrue(self.doubt("Rocky, Sam, Alex.", "Right."))

    def test_louder_calls_and_other_sentences_are_left_alone(self) -> None:
        self.assertFalse(self.doubt("Rocky.", "Right.", level=0.012))
        self.assertFalse(self.doubt("Rocky.", "Right.", source="mac"))
        self.assertFalse(self.doubt("The store is closed.", "The store is closed."))
