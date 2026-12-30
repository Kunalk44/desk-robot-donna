"""Who Rocky knows: names and relationships from .env, the note for the model, and greeting someone who shows up.
No camera; the face model is only used if it's already downloaded."""

import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from brain import config, people


class FakeGallery:
    def __init__(self, answers):
        self.answers = list(answers)

    def match(self, feature):
        return self.answers.pop(0)

    def second_best(self, feature, name):
        return -1.0

    def like(self, name, feature, *kinds):
        return -1.0

    def add(self, name, feature, kind="given"):
        self.added = getattr(self, "added", []) + [name]


class FakeFaces:
    def feature(self, img, row):
        return np.zeros(128, np.float32)


def row(w=80):
    return np.array([10, 10, w, w] + [0] * 11, np.float32)


class NameTests(unittest.TestCase):
    def setUp(self):
        self.saved = config.HUMAN_NAME, config.HOUSEHOLD_RAW, config.FAMILY_RAW
        config.HUMAN_NAME = "Kunal"
        config.HOUSEHOLD_RAW = "Sonia (wife)"
        config.FAMILY_RAW = "Ashwani (dad), Anjana (mom), Rahul (big brother), Harsh (little brother)"

    def tearDown(self):
        config.HUMAN_NAME, config.HOUSEHOLD_RAW, config.FAMILY_RAW = self.saved

    def test_parse(self):
        self.assertEqual(people.parse("Ashwani (dad), Anjana (mom),Rahul, (x)"),
                         [("Ashwani", "dad"), ("Anjana", "mom"), ("Rahul", "")])
        self.assertEqual(people.parse("Priya (friend, from work)"), [("Priya", "friend, from work")])
        self.assertEqual(people.parse(""), [])

    def test_roster_and_describe(self):
        r = people.roster()
        self.assertEqual(list(r)[:2], ["kunal", "sonia"])
        self.assertTrue(r["sonia"]["home"])
        self.assertFalse(r["harsh"]["home"])
        self.assertEqual(people.describe("Kunal"), "Kunal, your human")
        self.assertEqual(people.describe("harsh"), "Harsh, Kunal's little brother")

    def test_persona(self):
        text = people.persona()
        self.assertIn("Sonia (Kunal's wife) also lives here and is crew", text)
        self.assertIn("Ashwani (Kunal's dad), Anjana (Kunal's mom), Rahul (Kunal's big brother), "
                      "Harsh (Kunal's little brother)", text)
        self.assertIn("Anyone else is a guest", text)

    def test_note_and_arrival(self):
        r = people.Recognizer()
        r.enabled = r.ready = True
        r.faces = FakeFaces()
        arrived = []
        r.on_arrival = arrived.append
        now = time.time()
        r.gallery = FakeGallery([("Sonia", 0.8), (None, 0.1)])
        r.see(None, [row(), row(), row(w=20)], now)            # the tiny face is ignored
        self.assertEqual(arrived, ["Sonia"])
        self.assertEqual(r.note(now), "(Faces your camera recognizes right now, may be wrong: Sonia, Kunal's wife, "
                                      "and one person you don't recognize.)")
        r.gallery = FakeGallery([("Sonia", 0.8)])
        r.see(None, [row()], now + 60)                          # still here a minute later: no second hello
        self.assertEqual(arrived, ["Sonia"])
        r.gallery = FakeGallery([("Sonia", 0.8)])
        r.see(None, [row()], now + 60 + config.GREET_AFTER_S)   # back after a long while: hello again
        self.assertEqual(arrived, ["Sonia", "Sonia"])
        self.assertEqual(r.note(now + 10_000), "")              # no one in view lately: nothing to say

    def test_off_says_nothing(self):
        r = people.Recognizer()
        r.enabled = False
        self.assertEqual(r.note(), "")
        self.assertFalse(r.wants_look(time.time()))


class LearnTests(unittest.TestCase):
    """He saves a fresh photo only when he's sure, the face is alone and big, it isn't a near copy, and not too often."""

    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.patch = mock.patch.object(people, "PEOPLE_DIR", Path(self.dir.name))
        self.patch.start()
        human = mock.patch.object(config, "HUMAN_NAME", "Kunal")
        human.start()
        self.addCleanup(human.stop)
        self.saved = config.LEARN_FACES
        config.LEARN_FACES = True
        self.r = people.Recognizer()
        self.r.enabled = self.r.ready = True
        self.r.faces = FakeFaces()
        self.img = np.full((240, 320, 3), 128, np.uint8)

    def tearDown(self):
        config.LEARN_FACES = self.saved
        self.patch.stop()
        self.dir.cleanup()

    def look(self, answers, rows, now):
        self.r.gallery = FakeGallery(answers)
        with mock.patch("builtins.print"):
            self.r.see(self.img, rows, now)
        return sorted(p.name for p in (Path(self.dir.name) / "Kunal").glob("auto-*.jpg"))

    def test_learns_when_sure_and_alone(self):
        now = 1_800_000_000.0
        self.assertEqual(len(self.look([("Kunal", 0.65)], [row(100)], now)), 1)
        self.assertEqual(self.r.gallery.added, ["Kunal"])
        self.assertEqual(len(self.look([("Kunal", 0.65)], [row(100)], now + 60)), 1)       # not again so soon
        self.assertEqual(len(self.look([("Kunal", 0.65)], [row(100)], now + people.LEARN_EVERY + 1)), 2)

    def test_skips_unsure_crowded_small_or_same(self):
        now = 1_800_000_000.0
        self.assertEqual(self.look([("Kunal", 0.45)], [row(100)], now), [])                # not sure enough
        self.assertEqual(self.look([("Kunal", 0.95)], [row(100)], now), [])                # nothing new in it
        self.assertEqual(self.look([("Kunal", 0.65)], [row(50)], now), [])                 # too small
        self.assertEqual(self.look([("Kunal", 0.65), ("Kunal", 0.65)], [row(100), row(100)], now), [])  # two faces
        config.LEARN_FACES = False
        self.assertEqual(self.look([("Kunal", 0.65)], [row(100)], now), [])                # turned off

    def test_keeps_only_the_newest(self):
        folder = Path(self.dir.name) / "Kunal"
        folder.mkdir()
        for i in range(people.LEARN_KEEP):
            (folder / f"auto-20260101-0000{i:02d}.jpg").write_bytes(b"x")
        (folder / "mine.jpg").write_bytes(b"x")                                           # his own photos stay
        autos = self.look([("Kunal", 0.65)], [row(100)], 1_800_000_000.0)
        self.assertEqual(len(autos), people.LEARN_KEEP)
        self.assertNotIn("auto-20260101-000000.jpg", autos)
        self.assertTrue((folder / "mine.jpg").exists())


@unittest.skipUnless((people.MODELS / people.SFACE[0]).exists(), "face model not downloaded")
class RememberTests(unittest.TestCase):
    def test_no_face_saves_nothing(self):
        import cv2
        with tempfile.TemporaryDirectory() as d, mock.patch.object(people, "PEOPLE_DIR", Path(d)):
            r = people.Recognizer()
            blank = cv2.imencode(".jpg", np.full((240, 320, 3), 128, np.uint8))[1].tobytes()
            self.assertEqual(r.remember("Harsh", [blank], "little brother"), (0, 0))
            self.assertEqual((Path(d) / "Harsh" / "relation.txt").read_text().strip(), "little brother")
            self.assertEqual(people.describe("Harsh", {}), "Harsh, little brother")


if __name__ == "__main__":
    unittest.main()
