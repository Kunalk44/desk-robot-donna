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
