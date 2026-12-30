"""Voices: who is talking, unsure means nobody, and learning or forgetting a voice by asking. No microphone or model."""

import asyncio
import contextlib
import io
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from brain import config, main, people, personality, voices
from brain.ears import Ears, Segmenter
from brain.turn import VAD_CHUNK
from brain.voices import Guess, Lesson, Recognizer, Turn, Voices

ANN, BEN, ZED = np.eye(voices.SIZE, dtype=np.float32)[:3]
ROSTER = {"ann": {"name": "Ann", "relation": "", "home": True, "human": True},
          "bennett": {"name": "Bennett", "relation": "friend", "home": True, "human": False}}


def mix(who, score):
    """A voice this alike to `who`, and nothing like anyone else."""
    return score * who + np.sqrt(1 - score * score) * np.eye(voices.SIZE, dtype=np.float32)[9]


class Case(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.patch(people, "PEOPLE_DIR", Path(d.name))
        self.patch(people, "roster", lambda: ROSTER)
        self.r = Recognizer()
        self.r.enabled = self.r.ready = True
        self.printed = io.StringIO()
        out = contextlib.redirect_stdout(self.printed)
        out.__enter__()
        self.addCleanup(out.__exit__, None, None, None)

    def patch(self, target, name, value):
        p = mock.patch.object(target, name, value)
        p.start()
        self.addCleanup(p.stop)

    def speak(self, voice, at=None, seconds=3.0, final=True):
        """The recognizer has heard this voice."""
        at = time.time() if at is None else at
        self.r.model = lambda audio: voice
        self.r._look(np.zeros(16000, np.float32), at, time.time(), seconds, final)
        return self.r._turns[at]


class MatchTests(Case):
    def setUp(self):
        super().setUp()
        self.r.voices.save("Ann", ANN)
        self.r.voices.save("Bennett", BEN)

    def test_only_a_clear_match_counts(self):
        match = self.r.voices.match
        self.assertEqual(match(mix(ANN, 0.6))[::2], ("Ann", True))
        self.assertFalse(match(mix(ANN, 0.45)).sure)
        self.assertFalse(match(voices._unit(ANN + 0.95 * BEN)).sure)       # like both: neither
        self.assertFalse(Voices().match(ANN).sure)

    def test_a_likely_voice_needs_the_face(self):
        t = self.speak(mix(ANN, 0.42))
        self.assertIsNone(self.r.who(t, []))
        self.assertIsNone(self.r.who(t, ["Bennett"]))
        self.assertEqual(self.r.who(t, ["Ann"]), "Ann")
        self.assertIsNone(self.r.who(self.speak(mix(ANN, 0.2)), ["Ann"]))  # the TV, while Ann is in view

    def test_the_voice_wins_over_the_face(self):
        self.assertEqual(self.r.who(self.speak(BEN), ["Ann"]), "Bennett")

    def test_note(self):
        note = lambda voice, seen=(): self.r.note(self.speak(voice), list(seen))
        self.assertIn("Bennett, Ann's friend" if config.HUMAN_NAME == "Ann" else "Bennett", note(BEN))
        self.assertIn("can't tell", note(mix(ANN, 0.42)))
        self.assertIn("doesn't sound like anyone", note(ZED, ["Ann"]))
        self.assertEqual(self.r.note(None, []), "")
        self.assertEqual(self.r.note(self.speak(ANN, seconds=0.4), []), "")   # too short to say anything
        self.patch(people.recognizer, "hides", lambda name: True)
        self.assertEqual(note(BEN), "")

    def test_speaking_now(self):
        self.assertIsNone(self.r.speaking())
        self.speak(BEN, at=1.0, final=False)                      # still talking: he knows already
        self.assertEqual(self.r.speaking(), "Bennett")
        self.assertIsNone(self.r.turn(1.0, wait=0))               # but it's not a finished turn
        self.speak(ANN, at=2.0, seconds=0.3)                      # "yes": tells nothing, changes nothing
        self.assertEqual(self.r.speaking(), "Bennett")
        self.speak(ZED, at=3.0)
        self.assertIsNone(self.r.speaking())
        self.speak(BEN, at=4.0)
        self.assertIsNone(self.r.speaking(max_age=-1))
        self.r.voices.forget("Bennett")
        self.assertIsNone(self.r.speaking())

    def test_kept_as_numbers_and_deleted(self):
        files = [f.name for f in people.PEOPLE_DIR.rglob("*") if f.is_file()]
        self.assertEqual(files, ["voice.npz", "voice.npz"])
        (people.PEOPLE_DIR / "Bad").mkdir()
        (people.PEOPLE_DIR / "Bad" / "voice.npz").write_bytes(b"no")
        again = Voices()
        again.load()
        self.assertEqual(set(again.prints), {"Ann", "Bennett"})
        self.assertTrue(again.forget("ann"))
        self.assertFalse(again.forget("ann"))
        self.assertEqual(sorted(f.parent.name for f in people.PEOPLE_DIR.rglob("voice.npz")), ["Bad", "Bennett"])

    def test_the_worker_answers_and_survives_a_bad_turn(self):
        def model(audio):
            if audio[0] == 1:
                raise RuntimeError("bad")
            return ANN
        self.patch(voices, "Model", lambda: model)
        self.r.ready = False
        threading.Thread(target=self.r._run, daemon=True).start()
        while not self.r.ready:
            time.sleep(0.01)
        self.r.hear(np.ones(16000, np.float32), 1.0, 2.0, True)
        self.r.hear(np.zeros(16000, np.float32), 2.0, 2.0, True)
        self.assertEqual(self.r.turn(2.0, wait=5).guess.name, "Ann")


class SoundTests(unittest.TestCase):
    def test_features(self):
        x = np.random.default_rng(0).standard_normal(16000).astype(np.float32) * 0.1
        f = voices.fbank(x)
        self.assertEqual(f.shape, (98, 80))
        np.testing.assert_allclose(f, voices.fbank(x * 0.2), atol=1e-3)     # how loud doesn't matter

    def test_the_ears_hand_over_the_voice_while_its_still_talking(self):
        got = []
        ears = Ears.__new__(Ears)
        ears.voices = mock.Mock(wanted=True, hear=lambda a, t, s, final: got.append((len(a), s, final)))
        ears._shown = (0.0, 0.0)
        ears._segmenter = s = Segmenter(lambda c: 0.9 if c.any() else 0.0, None)
        for level in [0.1] * 80 + [0.0] * s.pause_chunks:
            ears._show_voice(s.push(np.full(VAD_CHUNK, level, np.float32)))
        self.assertEqual([g[2] for g in got], [False, False, True])
        self.assertAlmostEqual(got[0][1], 1.0, delta=0.05)
        self.assertAlmostEqual(got[2][1], 80 * 0.032, delta=0.01)
        self.assertLessEqual(got[2][0], 83 * VAD_CHUNK)                    # the silence after it is left out


class WordsTests(Case):
    def test_asked(self):
        for text, want in {"learn my voice": ("learn", True), "learn my voice i'm ann": ("learn", True),
                           "can you remember my voice please": ("learn", True), "forget my voice": ("forget", True),
                           "delete bennett's voice": ("forget", False), "learn bennett's voice": ("learn", False),
                           "do you remember my voice": None, "save your voice": None, "record a voice memo": None,
                           "lower your voice": None, "remember my face": None, "did you forget my voice": None}.items():
            self.assertEqual(voices.asked(text), want, text)

    def test_names(self):
        self.assertEqual(voices.name_in("learn my voice i'm ann"), "Ann")
        self.assertEqual(voices.name_in("forget bennet's voice"), "Bennett")   # misheard
        self.assertIsNone(voices.name_in("ann and bennett"))
        self.assertIsNone(voices.name_in("learn my voice"))

    def test_stop(self):
        for text in ("stop", "rocky stop", "hey rocky stop", "never mind", "cancel that"):
            self.assertTrue(voices.STOP.match(text), text)
        self.assertFalse(voices.STOP.match("then the train did not stop until morning"))


class LessonTests(Case):
    """What people say to him, through main._handle_heard."""

    def setUp(self):
        super().setUp()
        self.said, self.model = [], mock.AsyncMock(return_value=True)
        self.clock = 0.0

        async def nothing(*a, **k):
            return True

        async def say(line):
            self.said.append(line)
        for name, value in (("say", say), ("wake_up", nothing), ("send_to_robot", nothing), ("converse", self.model),
                            ("update_talk", mock.AsyncMock(return_value=False)), ("awake_until", 0.0), ("ears", None),
                            ("lesson", Lesson()), ("_naming", None), ("voice_timeout", nothing)):
            self.patch(main, name, value)
        self.patch(voices, "recognizer", self.r)

    def line(self, key, name=""):
        return personality.VOICE_LINES[key].format(name=name)

    def hear(self, text, voice, seconds=3.0):
        self.clock += 0.001
        at = time.time() + self.clock
        self.speak(voice, at, seconds)
        asyncio.run(main._handle_heard((text, at, at, at, 1.0)))

    def teach(self, *turns):
        for voice in turns:
            self.hear("something private about my day", voice)

    def test_learn_in_one_go(self):
        self.hear("Hey Rocky, learn my voice. I'm Ann.", ANN)
        self.assertEqual(self.said, [self.line("start", "Ann")])
        self.teach(*[ANN, ZED] * 5)                                        # the TV talks in between
        self.assertTrue(main.lesson.active)
        self.teach(ANN)
        self.assertFalse(main.lesson.active)
        self.assertEqual(self.said[-1], self.line("done", "Ann"))
        self.assertGreater(float(self.r.voices.prints["Ann"] @ ANN), 0.99)
        self.model.assert_not_called()                                     # none of it went to the language model
        self.assertNotIn("private", self.printed.getvalue())
        self.hear("What time is it?", ANN)
        self.assertEqual(self.r.speaking(), "Ann")
        self.assertEqual(self.model.call_args.kwargs["spoken_at"], next(reversed(self.r._turns)))

    def test_he_asks_for_the_name(self):
        self.hear("Hey Rocky, learn my voice.", BEN)
        self.assertEqual(self.said, [self.line("name")])
        self.hear("Bennett.", BEN, 0.5)
        self.assertEqual(main.lesson.name, "Bennett")

    def test_a_name_he_does_not_have(self):
        self.hear("Hey Rocky, learn my voice.", ZED)
        self.hear("I'm Priya.", ZED, 0.5)
        self.assertEqual(self.said[-1], self.line("unknown"))
        self.assertFalse(main.lesson.active)

    def test_stop_keeps_nothing(self):
        self.hear("Hey Rocky, learn my voice, I'm Ann.", ANN)
        self.teach(ANN)
        self.hear("Rocky, stop.", ANN)
        self.assertEqual(self.said[-1], self.line("stop"))
        self.assertEqual(self.r.voices.prints, {})

    def test_not_under_someone_elses_name(self):
        self.r.voices.save("Ann", ANN)
        self.hear("Hey Rocky, learn my voice, I'm Bennett.", ANN)
        self.assertEqual(self.said[-1], self.line("other", "Ann"))
        self.hear("Hey Rocky, learn my voice, I'm Ann.", ZED)
        self.assertEqual(self.said[-1], self.line("changed", "Ann"))
        self.hear("Hey Rocky, learn Bennett's voice.", ANN)
        self.assertEqual(self.said[-1], self.line("own"))
        self.assertFalse(main.lesson.active)

    def test_forget(self):
        self.r.voices.save("Ann", ANN)
        self.r.voices.save("Bennett", BEN)
        self.hear("Hey Rocky, forget my voice.", ZED)                      # whose? he doesn't guess
        self.assertEqual(self.said[-1], self.line("whose"))
        self.hear("Hey Rocky, forget my voice.", BEN)
        self.assertEqual(self.said[-1], self.line("forgot", "Bennett"))
        self.assertEqual(list(self.r.voices.prints), ["Ann"])
        self.hear("Hey Rocky, forget Ann's voice.", ZED)
        self.assertEqual(self.r.voices.prints, {})

    def test_giving_up(self):
        self.hear("Hey Rocky, learn my voice, I'm Ann.", ANN)
        which = main.lesson.id
        main.lesson._until = 0.0
        asyncio.run(REAL_TIMEOUT(which + 1))                               # an older lesson's timer
        self.assertTrue(main.lesson.active)
        asyncio.run(REAL_TIMEOUT(which))
        self.assertFalse(main.lesson.active)
        self.assertEqual(self.said[-1], self.line("short"))
        self.assertEqual(self.r.voices.prints, {})


REAL_TIMEOUT = main.voice_timeout

if __name__ == "__main__":
    unittest.main()
