"""Who is talking to him: voice, face, who spoke last and what they say about it, together; and what he learns from
it. No microphone, camera or model."""

import asyncio
import contextlib
import io
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from brain import config, memory, people, voices, who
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

    def still(self, face, ago=5.0, total=1):
        """A sharp still just before they talk: one face turned to him that he can't name."""
        name, score = self.p.gallery.match(face)
        self.p.still([(name, score, -1.0, 50, face, True)] * total, total, self.now + 3.0 - ago)

    def test_a_likely_voice_and_a_face_that_leans_the_same_way(self):
        """2027-01-01: on the sofa his voice was 0.35 to 0.48 and his face 0.31: neither is enough."""
        voice, face = mix(ANN, 0.42), mix(FACE["Ann"], 0.31)
        self.still(face)
        s = self.say(voice)
        self.assertEqual(s[:2], ("Ann", 0.65))
        self.assertLess(s.confidence, who.SURE)
        for other in (mix(FACE["Bennett"], 0.31), mix(FACE["Ann"], 0.2)):       # someone else's, or nobody's
            self.now += 100
            self.still(other)
            self.assertIsNone(self.say(voice).name)
        self.now += 100
        self.still(face, total=2)                                               # which of the two is talking?
        self.assertIsNone(self.say(voice).name)
        self.now += 100
        self.still(face)
        self.assertIsNone(self.say(mix(ANN, 0.3)).name)                         # a voice like a show's

    def test_a_face_known_by_its_place_counts(self):
        """A sharp still showed them; in the small pictures since then their face is too small to tell."""
        self.p.placed = lambda: ["Ann"]
        self.assertEqual(self.say(mix(ANN, 0.42))[:2], ("Ann", 0.70))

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
        self.assertFalse(any(self.v.voices.learned.values()) or list(people.PEOPLE_DIR.rglob("face-learned*")))

    def still(self, *faces, room=True, px=70):
        """A sharp still, and this is how the faces in it come out."""
        self.now += 1
        g, told = self.p.gallery, []
        for f in faces:
            name, score = g.match(f)
            told.append((name, score, g.second_best(f, name) if name else -1.0, px, f, True))
        self.p.still(told, len(faces), self.now, room)
        return g.kinds.count("learned")

    def test_a_clear_face_teaches_the_voice_but_not_at_once(self):
        likely = mix(ANN, 0.45)
        for k in range(voices.VOUCH_TIMES):
            self.now += 1000
            self.still(mix(FACE["Ann"], 0.6, 12), room=False)
            s = self.say(likely, faces=[mix(FACE["Ann"], 0.6, 12)])
            self.assertEqual(s.how, "likely voice, face")
            self.assertEqual(self.asker.learn(self.turn, s, self.now), ["voice"] if k == voices.VOUCH_TIMES - 1 else [])
        self.assertTrue(self.v.voices.match(likely).sure)
        self.say(likely, "i'm not ann")                                   # ... and can be taken back
        self.assertFalse(self.v.voices.match(likely).sure)

    def test_an_unclear_face_teaches_no_voice(self):
        for k in range(voices.VOUCH_TIMES + 1):
            self.now += 1000
            self.assertEqual(self.learn(mix(ANN, 0.45), [mix(FACE["Ann"], 0.45)]), [])
        self.assertFalse(self.v.voices.said.get("Ann"))

    def test_one_clear_still_is_enough_with_a_sure_voice(self):
        self.still(mix(FACE["Ann"], 0.6), room=False)
        self.assertEqual(self.learn(mix(ANN, 0.6), [mix(FACE["Ann"], 0.3)]), ["voice", "face"])    # (too small in the others)

    def test_a_closer_look_teaches_the_face(self):
        ann = FACE["Ann"]
        for why, faces, k in (("not clear", [mix(ann, 0.5)], {}), ("two", [mix(ann, 0.6), FACE["Zed"]], {}),
                              ("small", [mix(ann, 0.6)], {"px": 45}), ("maybe a screen", [mix(ann, 0.6)], {"room": False}),
                              ("like someone else too", [people.np.float32(0.6 * ann + 0.5 * FACE["Bennett"])], {})):
            self.assertEqual(self.still(*faces, **k), 0, why)
        self.assertEqual(self.still(mix(ann, 0.6)), 1)
        self.assertEqual(self.still(mix(ann, 0.6, 12)), 1)                # too soon
        self.now += people.CLOSER_EVERY
        self.assertEqual(self.still(mix(mix(ann, 0.6), 0.9, 12)), 1)      # only like what he learned, not the photo
        self.assertEqual(self.still(mix(ann, 0.6, 12)), 2)
        self.say(ZED, "i'm not ann", faces=[mix(ann, 0.6)])               # taken back, and the photo stays
        self.assertEqual((self.p.gallery.kinds.count("learned"), self.p.gallery.counts()["Ann"]), (1, 1))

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
        kept = people.Gallery(None)._read_learned(people.PEOPLE_DIR / "Ann")
        self.assertEqual(kept.shape, (people.EXAMPLES_KEEP, 128))
        np.testing.assert_allclose(kept[-1], mix(FACE["Ann"], 0.5, 20 + people.EXAMPLES_KEEP + 2))

    def test_switched_off(self):
        with mock.patch.object(config, "LEARN_VOICES", False), mock.patch.object(config, "LEARN_FACES", False):
            self.assertEqual(self.learn(mix(ANN, 0.6), [mix(FACE["Ann"], 0.45)]), [])


class GuestTests(Case):
    """Nothing about a guest's face or voice is kept before they've said he may remember them."""

    def setUp(self):
        super().setUp()
        self.m = memory.Memory(people.PEOPLE_DIR / "memory")
        for target, name, value in ((memory, "store", self.m), (memory, "ENABLED", True),
                                    (people, "roster", lambda: {"ann": ROSTER["ann"]})):      # Bennett: a guest
            p = mock.patch.object(target, name, value)
            p.start()
            self.addCleanup(p.stop)

    def learned(self):
        s = self.say(BEN, faces=[FACE["Bennett"]], later=1000)
        self.assertEqual(s.name, "Bennett")
        near = mix(FACE["Bennett"], 0.7)
        self.p.learn_face("Bennett", near, self.now)
        return self.asker.learn(self.turn, s, self.now), self.p.gallery.kinds.count("learned")

    def test_only_after_a_yes(self):
        self.assertEqual(self.learned(), ([], 0))
        self.m.meet("Bennett", agreed=False)
        self.assertEqual(self.learned(), ([], 0))
        self.m.meet("Bennett", agreed=True)
        self.assertEqual(self.learned()[1], 1)

    def test_without_long_memory_as_before(self):
        with mock.patch.object(memory, "ENABLED", False):
            self.assertEqual(self.learned()[1], 1)

    def test_no_photos_by_himself(self):
        img, row = np.full((240, 320, 3), 128, np.uint8), np.array([10, 10, 200, 200] + [0] * 11, np.float32)
        self.p._learned.clear()
        near = mix(FACE["Bennett"], 0.65)
        self.assertFalse(self.p._learn(img, row, "Bennett", 0.65, near, self.now))
        self.m.meet("Bennett", agreed=True)
        self.assertTrue(self.p._learn(img, row, "Bennett", 0.65, near, self.now))

    def test_a_guest_with_a_yes_can_be_named(self):
        self.assertIsNone(voices.name_in("i'm charlotte"))
        self.m.meet("Charlotte", agreed=True)
        self.assertEqual(voices.name_in("i'm charlotte"), "Charlotte")

    def test_the_abilities_ask_first(self):
        from brain import main
        said, saved = [], mock.Mock(return_value=(1, 1))

        async def say(key, name="", face=""):
            said.append(key)
        self.p.enabled = True
        with mock.patch.object(main, "voice_say", say), mock.patch.object(self.p, "learn_stills", saved):
            asyncio.run(main.voice_learn("Bennett", self.turn if hasattr(self, "turn") else None))
            out = asyncio.run(main.remember_face_ability({"name": "Bennett"}))
        self.assertEqual(said, ["guest"])
        self.assertIn("Nothing saved", out[0])
        saved.assert_not_called()

    def test_forgetting_a_face_goes_from_memory_too(self):
        folder = people._folder("Bennett")
        folder.mkdir(exist_ok=True)
        (folder / "rocky-1.jpg").write_bytes(b"x")
        (folder / "relation.txt").write_text("friend")
        (people.PEOPLE_DIR / people.CACHE).write_bytes(b"x")
        self.p.gallery.learn("Bennett", FACE["Bennett"])
        with mock.patch.object(people, "Faces", lambda rec=None: mock.Mock()):
            self.assertEqual(self.p.forget_face("Bennett"), 2)
        self.assertNotIn("Bennett", self.p.gallery.names)
        self.assertEqual([f.name for f in folder.iterdir()], ["voice.npz"])


if __name__ == "__main__":
    unittest.main()
