"""Sound clips to learn from (brain/clips.py): what is kept, what never is, the limits and the delete."""

import json
import tempfile
import time
import unittest
import wave
from pathlib import Path
from unittest import mock

import numpy as np

from brain import clips
from brain.clips import Clips

T0 = time.mktime((2027, 1, 4, 19, 0, 0, 0, 0, -1))


def sound(seconds=2.0):
    return (0.1 * np.sin(np.arange(int(seconds * clips.RATE)) / 20)).astype(np.float32)


def info(at=T0, **more):
    return {"started_at": at, "ended_at": at + 2, "level": 0.02, "source": "robot", "score": 0.9,
            "written": "turn on cosy mowed", "text": "turn on cozy mode", "how": "begins", **more}


class Base(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        for p in (mock.patch.object(clips, "ENABLED", True), mock.patch("builtins.print")):
            p.start()
            self.addCleanup(p.stop)
        self.folder = Path(self.dir.name)
        self.c = Clips(self.folder, threaded=False)

    def files(self):
        return sorted(p.relative_to(self.folder / "clips").as_posix() for p in (self.folder / "clips").rglob("*.wav"))


class Keeping(Base):
    def test_nothing_is_written_until_he_is_told_to_keep_it(self):
        self.c.heard(sound(), info(), now=T0 + 2)
        self.assertFalse((self.folder / "clips").exists())
        self.assertTrue(self.c.keep(T0, "Alex", True, now=T0 + 5))
        self.assertEqual(len(self.files()), 1)
        self.assertTrue(self.files()[0].startswith("alex/20270104-190000"))
        e = self.c.index()[0]
        self.assertEqual((e["who"], e["written"], e["text"], e["meant"], e["seconds"]),
                         ("Alex", "turn on cosy mowed", "turn on cozy mode", "", 2.0))
        with wave.open(str(self.folder / "clips" / e["file"])) as f:
            self.assertEqual((f.getframerate(), f.getnchannels(), f.getnframes()), (16000, 1, 32000))

    def test_never_a_guest_an_unsure_voice_or_talk_not_for_him(self):
        for at, who, lives in ((T0, "Priya", False), (T0 + 10, None, False), (T0 + 20, "", True)):
            self.c.heard(sound(), info(at), now=at + 2)
            self.assertFalse(self.c.keep(at, who, lives, now=at + 3))
        self.c.heard(sound(), info(T0 + 30), now=T0 + 32)           # never answered: nobody says keep
        self.c.heard(sound(), info(T0 + 200), now=T0 + 202)         # (the next sentence, much later)
        self.assertNotIn(T0 + 30, self.c.waiting)
        self.assertFalse(self.c.keep(T0 + 30, "Alex", True))
        self.assertFalse((self.folder / "clips").exists())
        self.assertNotIn(T0, self.c.waiting)                        # a refused one is dropped at once, not held

    def test_not_when_it_was_only_a_guess_that_it_was_for_him(self):
        """Said right after his answer, by people who may be talking to each other. And "forget me" takes the clips too."""
        from brain import main
        with mock.patch.object(clips, "store", self.c), mock.patch.object(main.knowing.ability, "lives_here", lambda n: True), \
                mock.patch.object(main.knowing.ability, "forget", lambda n: None), \
                mock.patch.object(main.habits.store, "forget_person", lambda n: 0):
            for guessing in (True, False):
                self.c.heard(sound(), info(), now=T0 + 2)
                with mock.patch.object(main, "_guessing", guessing):
                    main.keep_clip(T0, "Alex", "did you buy the onions")
                self.assertEqual((len(self.files()), T0 in self.c.waiting), (0 if guessing else 1, False))
            main.forgot_person("Alex")
            self.assertEqual(self.files(), [])

    def test_never_health_money_or_codes(self):
        self.c.heard(sound(), info(text="remind me about the doctor"), now=T0 + 2)
        self.assertFalse(self.c.keep(T0, "Alex", True))
        self.c.heard(sound(), info(T0 + 10), now=T0 + 12)
        self.assertFalse(self.c.keep(T0 + 10, "Alex", True, text="what is my bank password"))
        self.assertFalse((self.folder / "clips").exists())

    def test_too_short_too_long_or_not_his_own_microphone(self):
        self.c.heard(sound(0.2), info(), now=T0)
        self.c.heard(sound(clips.MAX_SECONDS + 1), info(T0 + 1), now=T0)
        self.c.heard(sound(), info(T0 + 2, source="mac"), now=T0)
        self.c.heard(sound(), {"no": "start"}, now=T0)
        self.assertEqual(self.c.waiting, {})

    def test_only_a_few_wait_at_once(self):
        for i in range(clips.HOLD_MOST + 3):
            self.c.heard(sound(), info(T0 + i), now=T0 + i)
        self.assertEqual(len(self.c.waiting), clips.HOLD_MOST)
        self.assertNotIn(T0, self.c.waiting)

    def test_off_keeps_nothing(self):
        with mock.patch.object(clips, "ENABLED", False):
            self.c.heard(sound(), info(), now=T0)
            self.assertFalse(self.c.keep(T0, "Alex", True))
        self.assertEqual(self.c.waiting, {})


class WhoseItWas(Base):
    ALEX = np.array([1, 0, 0], dtype=np.float32)
    SANDRA = np.array([0, 1, 0], dtype=np.float32)

    def test_an_unsure_sentence_is_kept_once_the_same_voice_is_sure(self):
        self.c.heard(sound(), info(T0), now=T0 + 2)
        self.assertTrue(self.c.hold(T0, self.ALEX, "turn on cozy mode"))
        self.c.heard(sound(), info(T0 + 10), now=T0 + 12)
        self.assertTrue(self.c.hold(T0 + 10, self.SANDRA, "play jazz"))
        self.assertFalse((self.folder / "clips").exists())
        self.assertEqual(self.c.settle("Alex", np.array([0.9, 0.1, 0.42], dtype=np.float32), True, now=T0 + 30), 1)
        e = self.c.index()
        self.assertEqual([(x["who"], x["by"], round(x["at"] - T0)) for x in e],
                         [("Alex", "the same voice as a sure sentence", 0)])
        self.assertIn(T0 + 10, self.c.waiting)                      # hers still waits, and then goes
        self.assertEqual(self.c.settle("Alex", self.ALEX, True, now=T0 + 200), 0)
        self.assertEqual(self.c.waiting, {})

    def test_no_voice_print_nothing_to_wait_for(self):
        self.c.heard(sound(), info(T0), now=T0 + 2)
        self.assertFalse(self.c.hold(T0, None))
        self.assertEqual(self.c.waiting, {})
        self.assertFalse(self.c.hold(T0 + 5, self.ALEX))            # (never heard)

    def test_the_same_voice_as_a_guest_is_not_kept_and_sensitive_words_neither(self):
        self.c.heard(sound(), info(T0), now=T0 + 2)
        self.c.hold(T0, self.ALEX)
        self.assertEqual(self.c.settle("Priya", self.ALEX, False, now=T0 + 5), 0)
        self.c.heard(sound(), info(T0 + 10, text="x", written="x"), now=T0 + 12)
        self.c.hold(T0 + 10, self.ALEX, "what is my bank password")
        self.assertEqual(self.c.settle("Alex", self.ALEX, True, now=T0 + 15), 0)
        self.assertFalse((self.folder / "clips").exists())

    def test_how_he_knew_is_in_the_index(self):
        self.c.heard(sound(), info(T0), now=T0 + 2)
        self.c.keep(T0, "Alex", True, by="the only face in view")
        self.assertEqual(self.c.index()[0]["by"], "the only face in view")


class LabelsLimitsDelete(Base):
    def kept(self, at, who="Alex"):
        self.c.heard(sound(), info(at), now=at + 2)
        self.c.keep(at, who, True, now=at + 3)

    def test_a_correction_becomes_the_clips_true_words(self):
        self.kept(T0)
        self.assertTrue(self.c.correct(T0, "turn on cozy mode"))
        self.assertFalse(self.c.correct(T0 + 99, "something"))
        self.assertFalse(self.c.correct(T0, "my doctor said so"))
        self.assertEqual(self.c.index()[0]["meant"], "turn on cozy mode")
        self.assertEqual(self.c.status()["people"]["Alex"]["corrected"], 1)

    def test_old_clips_go_by_themselves(self):
        self.kept(T0)
        self.kept(T0 + (clips.KEEP_DAYS + 1) * 86400)
        self.assertEqual(len(self.files()), 1)
        self.assertEqual(len(self.c.index()), 1)

    def test_past_the_size_limit_the_oldest_go(self):
        with mock.patch.object(clips, "MAX_MB", 0.15):      # a 2 s clip is 0.064 MB
            for i in range(4):
                self.kept(T0 + i * 60)
        self.assertEqual(len(self.files()), 2)
        self.assertEqual([round(e["at"] - T0) for e in self.c.index()], [120, 180])

    def test_delete_one_persons_or_all(self):
        self.kept(T0)
        self.kept(T0 + 60, "Sandra")
        self.c.heard(sound(), info(T0 + 120), now=T0 + 121)
        self.assertEqual(self.c.status()["people"]["Sandra"]["clips"], 1)
        self.assertEqual(self.c.delete("Sandra"), 1)
        self.assertEqual(self.c.waiting, {})                 # what was waiting goes too
        self.assertEqual(self.files(), [f for f in self.files() if f.startswith("alex/")])
        self.assertEqual(len(self.files()), 1)
        self.assertEqual(self.c.delete("../.."), 0)
        self.assertEqual(self.c.delete(), 1)
        self.assertFalse((self.folder / "clips").exists())
        self.assertEqual(self.c.status()["people"], {})


if __name__ == "__main__":
    unittest.main()


def voice(*v):
    a = np.array(v, dtype=np.float32)
    return a / np.linalg.norm(a)


class ATryPutRight(Base):
    """A sentence he let pass is kept only when a request that works right after shows it was a try, in the same voice."""
    def setUp(self):
        super().setUp()
        self.c.heard(sound(), info(T0, written="my mom", text="my mom"), now=T0 + 2)
        self.c.hold(T0, voice(1, 0, 0), "my mom", try_=True)

    def test_kept_with_the_words_that_worked_when_sure_and_the_same_voice(self):
        self.assertTrue(self.c.fix(T0, "lamp on", "Alex", voice(0.9, 0.1, 0), True, now=T0 + 20))
        e = self.c.index()[0]
        self.assertEqual((e["who"], e["text"], e["meant"]), ("Alex", "my mom", "lamp on"))
        self.assertIn("a try", e["by"])

    def test_not_in_another_voice_not_for_a_guest_not_when_unsure(self):
        self.assertFalse(self.c.fix(T0, "lamp on", "Alex", voice(0, 1, 0), True, now=T0 + 20))
        self.assertFalse(self.c.fix(T0, "lamp on", "Priya", voice(1, 0, 0), False, now=T0 + 20))
        self.assertFalse(self.c.fix(T0, "lamp on", None, voice(1, 0, 0), False, now=T0 + 20))
        self.assertEqual(self.files() if (self.folder / "clips").exists() else [], [])

    def test_being_in_their_voice_alone_is_not_enough(self):
        self.assertEqual(self.c.settle("Alex", voice(1, 0, 0), True, now=T0 + 20), 0)   # it may not have been for him

    def test_it_goes_when_its_time_is_up(self):
        self.c.heard(sound(), info(T0 + clips.HOLD_S + 50), now=T0 + clips.HOLD_S + 52)
        self.assertFalse(self.c.fix(T0, "lamp on", "Alex", voice(1, 0, 0), True, now=T0 + clips.HOLD_S + 60))

    def test_a_kept_clip_just_gets_its_true_words(self):
        self.c.heard(sound(), info(T0 + 10), now=T0 + 12)
        self.c.keep(T0 + 10, "Alex", True, now=T0 + 13)
        self.assertTrue(self.c.fix(T0 + 10, "turn on cozy mode", None, None, False))
        self.assertEqual(self.c.index()[0]["meant"], "turn on cozy mode")
