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
        config.HUMAN_NAME = "Alex"
        config.HOUSEHOLD_RAW = "Sandra (wife)"
        config.FAMILY_RAW = "Walter (dad), Nora (mom), Leo (uncle), Felix (cousin)"

    def tearDown(self):
        config.HUMAN_NAME, config.HOUSEHOLD_RAW, config.FAMILY_RAW = self.saved

    def test_parse(self):
        self.assertEqual(people.parse("Walter (dad), Nora (mom),Leo, (x)"),
                         [("Walter", "dad"), ("Nora", "mom"), ("Leo", "")])
        self.assertEqual(people.parse("Priya (friend, from work)"), [("Priya", "friend, from work")])
        self.assertEqual(people.parse(""), [])

    def test_roster_and_describe(self):
        r = people.roster()
        self.assertEqual(list(r)[:2], ["alex", "sandra"])
        self.assertTrue(r["sandra"]["home"])
        self.assertFalse(r["felix"]["home"])
        self.assertEqual(people.describe("Alex"), "Alex, your human")
        self.assertEqual(people.describe("felix"), "Felix, Alex's cousin")

    def test_persona(self):
        text = people.persona()
        self.assertIn("Sandra (Alex's wife) also lives here and is crew", text)
        self.assertIn("Walter (Alex's dad), Nora (Alex's mom), Leo (Alex's uncle), "
                      "Felix (Alex's cousin)", text)
        self.assertIn("Anyone else is a guest", text)

    def test_note_and_arrival(self):
        r = people.Recognizer()
        r.enabled = r.ready = True
        r.faces = FakeFaces()
        arrived = []
        r.on_arrival = arrived.append
        now = time.time()
        r.gallery = FakeGallery([("Sandra", 0.8), (None, 0.1)])
        r.see(None, [row(), row(), row(w=20)], now)            # the tiny face is ignored
        self.assertEqual(arrived, ["Sandra"])
        self.assertEqual(r.note(now), "(Faces your camera recognizes right now, may be wrong: Sandra, Alex's wife, "
                                      "and one person you don't recognize.)")
        r.gallery = FakeGallery([("Sandra", 0.8)])
        r.see(None, [row()], now + 60)                          # still here a minute later: no second hello
        self.assertEqual(arrived, ["Sandra"])
        r.gallery = FakeGallery([("Sandra", 0.8)])
        r.see(None, [row()], now + 60 + config.GREET_AFTER_S)   # back after a long while: hello again
        self.assertEqual(arrived, ["Sandra", "Sandra"])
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
        human = mock.patch.object(config, "HUMAN_NAME", "Alex")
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
        return sorted(p.name for p in (Path(self.dir.name) / "Alex").glob("auto-*.jpg"))

    def test_learns_when_sure_and_alone(self):
        now = 1_800_000_000.0
        self.assertEqual(len(self.look([("Alex", 0.65)], [row(100)], now)), 1)
        self.assertEqual(self.r.gallery.added, ["Alex"])
        self.assertEqual(len(self.look([("Alex", 0.65)], [row(100)], now + 60)), 1)       # not again so soon
        self.assertEqual(len(self.look([("Alex", 0.65)], [row(100)], now + people.LEARN_EVERY + 1)), 2)

    def test_skips_unsure_crowded_small_or_same(self):
        now = 1_800_000_000.0
        self.assertEqual(self.look([("Alex", 0.45)], [row(100)], now), [])                # not sure enough
        self.assertEqual(self.look([("Alex", 0.95)], [row(100)], now), [])                # nothing new in it
        self.assertEqual(self.look([("Alex", 0.65)], [row(50)], now), [])                 # too small
        self.assertEqual(self.look([("Alex", 0.65), ("Alex", 0.65)], [row(100), row(100)], now), [])  # two faces
        config.LEARN_FACES = False
        self.assertEqual(self.look([("Alex", 0.65)], [row(100)], now), [])                # turned off

    def test_keeps_only_the_newest(self):
        folder = Path(self.dir.name) / "Alex"
        folder.mkdir()
        for i in range(people.LEARN_KEEP):
            (folder / f"auto-20260101-0000{i:02d}.jpg").write_bytes(b"x")
        (folder / "mine.jpg").write_bytes(b"x")                                           # his own photos stay
        autos = self.look([("Alex", 0.65)], [row(100)], 1_800_000_000.0)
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
            r.gallery = people.Gallery(None)
            self.assertEqual(r.learn_stills("Felix", [blank], "cousin"), (0, "none"))
            self.assertFalse((Path(d) / "Felix").exists())


class GalleryTests(unittest.TestCase):
    def test_a_grainy_example_needs_more(self):
        """Dim, grainy faces are all a little alike: an example from a sharp still must be more alike than a photo."""
        me, rest = np.eye(128, dtype=np.float32)[:2]
        face = 0.45 * me + np.sqrt(1 - 0.45 ** 2) * rest
        for kind, name in (("given", "Alex"), ("still", None)):
            g = people.Gallery(None)
            g.add("Alex", me, kind)
            self.assertEqual((g.match(face)[0], g.leaning(face)), (name, "Alex"))
            self.assertEqual(g.match(me)[0], "Alex")


class StrongTests(unittest.TestCase):
    """The stronger model's scores on SFace's scale, and what he can't make out. No model needed."""

    def faces(self, *answers):
        f = people.Faces.__new__(people.Faces)
        import cv2
        f.cv2, f.strong = cv2, True
        queue = [np.array(a, np.float32) for a in answers]
        f.rec = mock.Mock(feature=lambda face: queue.pop(0))
        return f

    def test_one_scale(self):
        f = self.faces()
        me = np.array([1, 0], np.float32)
        for theirs, ours in ((0.26, 0.40), (0.135, 0.28), (1.0, 1.0)):
            self.assertAlmostEqual(float(f.alike(np.array([[theirs, 0]], np.float32), me)[0]), ours, places=3)
        self.assertEqual(float(f.alike(me[None], 0 * me)[0]), people.CAN_NOT_TELL)
        self.assertFalse(people.nobody(people.CAN_NOT_TELL, 200, True))

    def test_without_the_file_the_small_one_and_no_download(self):
        import cv2
        small = object()
        with tempfile.TemporaryDirectory() as d, mock.patch.object(people, "MODELS", Path(d)), \
                mock.patch.object(people, "ensure_model", return_value="x") as get, \
                mock.patch.object(people.Strong, "missing", False), \
                mock.patch.object(cv2.FaceRecognizerSF, "create", return_value=small):
            self.assertIs(people.best_model(), small)
            self.assertTrue(people.Strong.missing)          # every part of him then uses the same one until the next start
            get.assert_called_once_with()

    def test_no_example_from_what_is_no_clear_face(self):
        cutout = np.full((112, 112, 3), 100, np.uint8)
        clear, unclear = [20.0, 0.0], [0.0, people.LEGIBLE - 1]
        self.assertFalse(self.faces(unclear).numbers([cutout]).any())
        g = people.Gallery(None)
        g.add("Alex", np.zeros(2, np.float32))
        self.assertEqual(g.names, [])
        both = self.faces(clear, unclear, [0.0, 20.0]).numbers([cutout] * 3)   # the average of those he can make out
        np.testing.assert_allclose(both, [0.7071, 0.7071], atol=1e-3)


class StillTests(unittest.TestCase):
    """Learning a face from sharp stills: only when it's clear whose it is."""
    ME, OTHER, NEW = np.eye(128, dtype=np.float32)[:3]

    def learn(self, *stills):
        """Each still: a list of (face numbers, size, turned to him). Returns the answer and the files."""
        import cv2
        queue = [list(s) for s in stills]

        class Fake:
            def sharp(self, img):
                out = []
                for k, (f, px, to) in enumerate(queue.pop(0)):
                    r = np.array([100 + 300 * k, 300, px, px, 0, 0, 40, 0, 20 if to else 45, 20, 0, 0, 0, 0, 0.9], np.float32)
                    out.append((r, f))
                return out

            def numbers(self, cutouts):
                return cutouts[0]

            def alike(self, features, feature):
                return features @ feature
        with tempfile.TemporaryDirectory() as d, mock.patch.object(people, "PEOPLE_DIR", Path(d)), \
                mock.patch.object(people, "Faces", Fake):
            r = people.Recognizer()
            r.gallery = people.Gallery(None)
            r.gallery.add("Alex", self.OTHER)
            blank = cv2.imencode(".jpg", np.full((1600, 1200, 3), 128, np.uint8))[1].tobytes()
            out = r.learn_stills("Felix", [blank] * len(stills), "cousin")
            files = sorted(p.name for p in Path(d).glob("Felix/rocky-still-*.jpg"))
            shapes = {cv2.imread(str(p)).shape[:2] for p in Path(d).glob("Felix/*.jpg")}
        self.assertEqual((len(files), r.gallery.names.count("Felix")), (out[0], out[0]))
        return out, shapes

    def test_keeps_only_the_face(self):
        out, shapes = self.learn(*[[(self.ME, 90, True)]] * 3)
        self.assertEqual(out, (3, ""))
        self.assertEqual(shapes, {(270, 270)})

    def test_someone_he_knows_next_to_them(self):
        self.assertEqual(self.learn([(self.OTHER, 120, True), (self.ME, 80, True)])[0], (1, ""))

    def test_nothing_when_it_is_not_clear(self):
        near = (0.35 * self.OTHER + 0.9 * self.NEW).astype(np.float32)
        for why, faces in (("several", [(self.ME, 90, True), (self.NEW, 90, True)]), ("none", [(self.ME, 90, False)]),
                           ("none", [(self.ME, 45, True)]), ("none", []), ("Alex", [(self.OTHER, 90, True)]),
                           ("Alex", [(near, 90, True)])):
            self.assertEqual(self.learn(faces, faces)[0], (0, why))

    def test_two_different_people_in_two_stills(self):
        self.assertEqual(self.learn([(self.ME, 90, True)], [(self.NEW, 90, True)])[0], (1, ""))


if __name__ == "__main__":
    unittest.main()
