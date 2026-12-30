"""Who is talking to him: voice, face, who spoke last and what they say about it, together; and what he learns from
it. No microphone, camera or model."""

import contextlib
import io
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from brain import config, people, voices, who
from brain.voices import Turn

DIM = voices.SIZE
ANN, BEN, ZED = np.eye(DIM, dtype=np.float32)[:3]
FACE = {n: np.eye(128, dtype=np.float32)[i] for i, n in enumerate(("Ann", "Bennett", "Zed"))}
ROSTER = {n.lower(): {"name": n, "relation": "", "home": True, "human": n == "Ann"} for n in ("Ann", "Bennett")}


def mix(voice, score, other=9):
    return voices._unit(score * voice + np.sqrt(1 - score * score) * np.eye(len(voice), dtype=np.float32)[other])


class Case(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.v, self.p = voices.Recognizer(), people.Recognizer()
        self.v.enabled = self.v.ready = True
        self.p.faces = mock.Mock(feature=lambda img, row: self.face)
        self.p.gallery = people.Gallery(self.p.faces)
        for target, name, value in ((people, "PEOPLE_DIR", Path(d.name)), (people, "roster", lambda: ROSTER),
                                    (voices, "recognizer", self.v), (people, "recognizer", self.p),
                                    (config, "LEARN_FACES", True), (config, "LEARN_VOICES", True)):
            p = mock.patch.object(target, name, value)
            p.start()
            self.addCleanup(p.stop)
        out = contextlib.redirect_stdout(io.StringIO())
        out.__enter__()
        self.addCleanup(out.__exit__, None, None, None)
        for n in ("Ann", "Bennett"):
            self.p.gallery.add(n, FACE[n])
            self.p._learned[n] = time.time() + 1e6          # (no photos saved here: that's people.py's own)
        self.v.voices.save("Ann", ANN)
        self.v.voices.save("Bennett", BEN)
        self.asker, self.now = who.Asker(), time.time()

    def look(self, *faces, at=None):
        """The camera sees these faces (numbers)."""
        rows, feats = [np.array([10, 10, 80, 80] + [0] * 11, np.float32) for _ in faces], list(faces)
        self.p.faces.feature = lambda img, row: feats.pop(0)
        self.p.see(None, rows, self.now if at is None else at)

    def say(self, voice, text="what time is it", seconds=3.0, faces=(), later=0.0):
        """Someone says something for 3 s while the camera sees `faces`, twice a second."""
        self.now += 3.0 + later
        for i in range(6 if faces else 0):
            self.look(*faces, at=self.now - 3 + i * 0.5)
        sound = voice if seconds >= voices.MIN_SECONDS else None
        self.turn = Turn(self.now - 3, self.now, seconds, sound,
                         self.v.voices.match(voice) if sound is not None else voices.NO_GUESS, True)
        return self.asker.hear(self.turn, text, now=self.now)


class AnswerTests(Case):
    def test_voice_and_face(self):
        self.assertEqual(self.say(ANN, faces=[FACE["Ann"]])[:2], ("Ann", 0.95))
        self.assertEqual(self.say(ANN, later=60)[:2], ("Ann", 0.90))

    def test_the_voice_decides_when_both_are_there(self):
        for voice, name in ((ANN, "Ann"), (BEN, "Bennett")):
            s = self.say(voice, faces=[FACE["Ann"], FACE["Bennett"]])
            self.assertEqual(s[:2], (name, 0.95))
        self.assertEqual(self.say(BEN, faces=[FACE["Ann"]], later=9)[:2], ("Bennett", 0.80))

    def test_a_likely_voice_needs_something_else(self):
        likely = mix(ANN, 0.42)
        self.assertIsNone(self.say(likely).name)
        self.assertEqual(self.say(likely, faces=[FACE["Ann"]])[:2], ("Ann", 0.70))
        self.assertIsNone(self.say(likely, faces=[FACE["Bennett"]], later=60).name)
        self.say(ANN, later=9)
        self.assertEqual(self.say(likely)[:2], ("Ann", 0.60))              # just spoke
        self.assertIsNone(self.say(likely, later=60).name)                 # that was a while ago

    def test_the_tv_is_nobody_whoever_sits_there(self):
        self.say(ANN, faces=[FACE["Ann"]])
        s = self.say(ZED, faces=[FACE["Ann"]])
        self.assertEqual((s.name, s.maybe, s.confidence), (None, None, 0.0))
        self.assertIn("can't tell", self.asker.note(s))

    def test_too_short_is_only_a_guess(self):
        self.say(ANN, faces=[FACE["Ann"]])
        s = self.say(ANN, "yes", seconds=0.3, faces=[FACE["Ann"]])
        self.assertEqual((s.name, s.maybe), (None, "Ann"))
        self.assertLess(s.confidence, who.KNOWN)

    def test_someone_who_has_not_recorded_theirs(self):
        self.v.voices.forget("Bennett")
        s = self.say(BEN, faces=[FACE["Bennett"]])
        self.assertEqual((s.name, s.maybe), (None, "Bennett"))

    def test_current_goes_stale(self):
        self.assertIsNone(self.asker.current())
        self.say(ANN)
        self.assertEqual(self.asker.current().name, "Ann")
        self.assertIsNone(self.asker.current(max_age=-10))


class CorrectionTests(Case):
    def test_what_counts_as_saying_who_you_are(self):
        for text, want in {"no i'm bennett": ("Bennett", None), "i'm bennett not ann": ("Bennett", "Ann"),
                           "i'm not ann": (None, "Ann"), "i'm not ann i'm bennett": ("Bennett", "Ann"),
                           "no it's bennett": ("Bennett", None), "no this is bennett talking": ("Bennett", None),
                           "it's bennett": None, "i'm hungry": None, "i'm not hungry": None, "no it's fine": None,
                           "i'm bennett's brother in law": None, "tell him i'm ann": None,
                           "i'm ann and i want a pizza": None}.items():
            self.assertEqual(who.claimed(text), want, text)

    def test_corrected_at_once_and_for_a_while(self):
        odd = mix(ANN, 0.6)                                                # Bennett with a cold sounds like Ann
        self.assertEqual(self.say(odd).name, "Ann")
        s = self.say(odd, "no i'm bennett", seconds=0.5)                   # too short: it's about what came before
        self.assertEqual((s.name, s.confidence), ("Bennett", 0.75))
        self.assertIn("says they are Bennett", self.asker.note(s))
        s = self.say(odd)
        self.assertEqual((s.name, s.confidence), ("Bennett", 0.60))        # but nothing personal on that word alone
        self.assertEqual(self.say(ANN).name, "Ann" if ANN @ odd < who.SAME_VOICE else "Bennett")
        self.assertEqual(self.say(BEN).confidence, 0.90)
        self.assertEqual(self.say(odd, later=who.CLAIM_S).name, "Ann")

    def test_only_who_they_are_not(self):
        odd = mix(ANN, 0.6)
        self.say(odd)
        s = self.say(odd, "i'm not ann")
        self.assertIsNone(s.name)
        self.assertIn("ask", self.asker.note(s))
        self.assertIsNone(self.say(odd).name)

    def test_one_correction_rewrites_nobody(self):
        before = {n: v.copy() for n, v in self.v.voices.prints.items()}
        self.say(ANN, "i'm bennett", faces=[FACE["Ann"]])
        for n, v in before.items():
            np.testing.assert_array_equal(self.v.voices.prints[n], v)
        self.assertEqual(self.v.voices.learned.get("Bennett", []), [])

    def test_it_takes_back_what_he_learned_wrongly(self):
        odd = mix(ANN, 0.6)
        self.v.voices.learn("Ann", odd, 0.0)
        self.say(odd, "no i'm bennett")
        self.assertEqual(self.v.voices.learned["Ann"], [])

    def test_forgotten(self):
        self.say(ZED, "i'm ann")
        self.assertEqual(self.say(ZED).name, "Ann")
        self.asker.forget("Ann")
        self.assertIsNone(self.say(ZED).name)


class LearningTests(Case):
    def learn(self, voice, faces, **k):
        s = self.say(voice, faces=faces, **k)
        return self.asker.learn(self.turn, s, self.now)

    def test_a_certain_moment_teaches_both(self):
        self.assertEqual(self.learn(mix(ANN, 0.6), [mix(FACE["Ann"], 0.45)]), ["voice", "face"])
        self.assertEqual(len(self.v.voices.learned["Ann"]), 1)
        self.assertEqual(self.p.gallery.kinds.count("learned"), 1)
        self.assertEqual(self.p.gallery.counts(), {"Ann": 1, "Bennett": 1})        # (photos, not examples)
        self.assertEqual(self.learn(mix(ANN, 0.6, 11), [mix(FACE["Ann"], 0.45, 11)]), [])   # too soon
        faint = mix(FACE["Ann"], 0.45) * 0.8 + 0.6 * np.eye(128, dtype=np.float32)[20]
        self.assertEqual(self.p.gallery.match(faint)[0], "Ann")            # known now, and not by the photo
        self.assertLess(self.p.gallery.like("Ann", faint, "given"), people.MATCH)

    def test_nothing_from_anything_less(self):
        ann, ben = FACE["Ann"], FACE["Bennett"]
        for why, voice, faces, seconds in (
                ("no face", ANN, [], 3), ("two in view", ANN, [ann, ben], 3), ("a stranger too", ANN, [ann, FACE["Zed"]], 3),
                ("someone else's face", ANN, [ben], 3), ("only a likely voice", mix(ANN, 0.45), [ann], 3),
                ("the TV", ZED, [ann], 3), ("too short", mix(ANN, 0.6), [ann], 1.0)):
            self.assertEqual(self.learn(voice, faces, seconds=seconds, later=60), [], why)
        self.assertEqual(self.learn(mix(ANN, 0.6), [ann], text="i'm bennett", later=60), [])
        self.assertFalse(list(people.PEOPLE_DIR.rglob("*learned*")))

    def test_someone_who_walked_in_halfway(self):
        s = self.say(mix(ANN, 0.6), faces=[mix(FACE["Ann"], 0.45)])
        self.look(FACE["Bennett"], at=self.now - 0.2)
        self.assertEqual(self.asker.learn(self.turn, s, self.now), [])

    def test_examples_of_faces_are_measured_by_the_photos(self):
        self.p.gallery.add("Ann", mix(FACE["Ann"], 0.2), "learned")
        near_that = mix(FACE["Ann"], 0.2)
        self.assertEqual(self.p.gallery.match(near_that)[0], "Ann")
        self.assertEqual(self.learn(mix(ANN, 0.6), [near_that]), [])

    def test_face_examples_have_a_limit_and_survive_a_restart(self):
        for k in range(people.EXAMPLES_KEEP + 3):
            self.p.gallery.learn("Ann", mix(FACE["Ann"], 0.5, 20 + k))
        self.assertEqual(self.p.gallery.kinds.count("learned"), people.EXAMPLES_KEEP)
        kept = people.Gallery._read_learned(people.PEOPLE_DIR / "Ann")
        self.assertEqual(kept.shape, (people.EXAMPLES_KEEP, 128))
        np.testing.assert_allclose(kept[-1], mix(FACE["Ann"], 0.5, 20 + people.EXAMPLES_KEEP + 2))

    def test_switched_off(self):
        with mock.patch.object(config, "LEARN_VOICES", False), mock.patch.object(config, "LEARN_FACES", False):
            self.assertEqual(self.learn(mix(ANN, 0.6), [mix(FACE["Ann"], 0.45)]), [])


if __name__ == "__main__":
    unittest.main()
