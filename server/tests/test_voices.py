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

from brain import main, people, personality, voices, who
from brain.ears import Ears, Segmenter
from brain.turn import VAD_CHUNK
from brain.voices import Lesson, Recognizer, Voices

ANN, BEN, ZED = np.eye(voices.SIZE, dtype=np.float32)[:3]
T0 = 1_000_000.0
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


class LearningTests(Case):
    def setUp(self):
        super().setUp()
        self.v = self.r.voices
        self.v.save("Ann", ANN)
        self.v.save("Bennett", BEN)

    def far(self, who, k, score=0.6):
        """The same person from across the room: alike, and each time a bit different."""
        rest = 0.6 * np.eye(voices.SIZE)[50] + 0.8 * np.eye(voices.SIZE)[60 + k]
        return voices._unit(score * who + np.sqrt(1 - score * score) * rest)

    def teach(self, n, first=0):
        for k in range(first, first + n):
            self.assertTrue(self.v.learn("Ann", self.far(ANN, k), T0 + k * voices.LEARN_EVERY))

    def test_examples_help_and_the_recording_stays_half(self):
        faint = self.far(ANN, 40, 0.45)
        self.assertFalse(self.v.match(faint).sure)
        self.teach(2)
        self.assertFalse(self.v.match(faint).sure)                          # one or two don't count yet
        self.teach(3, first=2)
        self.assertTrue(self.v.match(faint).sure)
        self.assertGreater(float(self.v.prints["Ann"] @ ANN), 0.7)
        np.testing.assert_array_equal(self.v.anchors["Ann"], ANN)
        again = Voices()
        again.load()
        np.testing.assert_allclose(again.prints["Ann"], self.v.prints["Ann"], atol=1e-6)

    def test_limits(self):
        self.teach(1)
        self.assertFalse(self.v.learn("Ann", self.far(ANN, 5), T0 + 1))     # too soon
        later = T0 + 99 * voices.LEARN_EVERY
        self.assertFalse(self.v.learn("Ann", self.far(ANN, 0), later))      # nothing new
        self.assertFalse(self.v.learn("Zed", ZED, later))                   # recorded nothing
        self.teach(voices.LEARN_KEEP + 3, first=1)
        self.assertEqual(len(self.v.learned["Ann"]), voices.LEARN_KEEP)
        self.assertGreater(float(self.v.prints["Ann"] @ ANN), 0.7)

    def test_what_he_learned_is_no_measure(self):
        self.teach(8)
        drifted = self.far(ANN, 41, 0.45)
        self.assertTrue(self.v.match(drifted).sure)
        self.assertFalse(self.v.is_theirs("Ann", drifted))
        self.assertTrue(self.v.is_theirs("Ann", self.far(ANN, 41)))
        self.assertFalse(self.v.is_theirs("Ann", voices._unit(ANN + 0.95 * BEN)))

    def test_forget_and_recording_again_drop_it_all(self):
        self.teach(4)
        self.v.save("Ann", ZED)
        self.assertEqual(self.v.learned.get("Ann", []), [])
        self.v.learn("Ann", self.far(ZED, 1), T0)
        self.v.forget("Ann")
        self.assertEqual([f.parent.name for f in people.PEOPLE_DIR.rglob("*.npz")], ["Bennett"])
        self.assertFalse(self.v.learn("Ann", self.far(ZED, 2), T0 * 2))
        self.assertEqual(set(self.v.prints), {"Bennett"})

    def test_saying_who_you_are_counts_only_when_repeated(self):
        faint = [self.far(ANN, k, 0.48) for k in range(3)]
        before = self.v.prints["Ann"].copy()
        self.assertFalse(self.v.vouch("Ann", faint[0], T0))
        self.assertFalse(self.v.vouch("Ann", faint[1], T0 + 5))             # the same occasion
        self.assertFalse(self.v.vouch("Ann", faint[1], T0 + voices.LEARN_EVERY))
        np.testing.assert_array_equal(self.v.prints["Ann"], before)
        self.assertTrue(self.v.vouch("Ann", faint[2], T0 + 2 * voices.LEARN_EVERY))
        self.assertEqual(len(self.v.learned["Ann"]), 3)
        for k in range(9):
            self.assertFalse(self.v.vouch("Bennett", ANN, T0 + k * voices.LEARN_EVERY))   # however often a joke is told

    def test_doubt_drops_only_what_sounds_like_them(self):
        self.teach(3)
        self.assertEqual(self.v.doubt("Ann", self.far(ANN, 1)), 1)
        self.assertEqual(self.v.doubt("Ann", ZED), 0)
        np.testing.assert_array_equal(self.v.prints["Ann"], ANN)            # the recording stays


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
        self.patch(who, "asker", who.Asker())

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
