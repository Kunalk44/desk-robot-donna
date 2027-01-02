"""Where he sees people, kept over a restart, and whether his base still stands where it stood (places.py)."""

import asyncio
import contextlib
import io
import json
import os
import tempfile
import time
import unittest
from pathlib import Path

from brain import neck
from brain.places import FADE_S, REMEMBER_S, Places
from tests.test_finder import Sim
from tests.test_neck import view

HOUR = 3600.0


def marks(pan, seed=0, light=1.0, things=140, person=None):
    img, box = view(pan, things, light, seed, person)
    return neck.landmarks(img, box)


class PlacesTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.file = Path(folder.name) / "places.json"
        self.now = time.time()

    def test_kept_over_a_restart_but_not_for_ever(self):
        p = Places(self.file)
        p.saw("Alex", -95, 15, self.now - 60)
        p.saw("Sam", 80, 10, self.now - REMEMBER_S - 60)
        p.look(0, marks(0), self.now)
        p.save(self.now)
        self.assertEqual(os.stat(self.file).st_mode & 0o777, 0o600)
        again = Places(self.file)
        self.assertEqual(list(again.last), ["Alex"])
        self.assertEqual(again.likely(None, self.now), [(-95, 15)])
        self.assertGreater(again.checks, 0)
        self.assertEqual(neck.shift(again.marks[0][2], marks(0, 1)) is not None, True)

    def test_a_broken_file_is_no_trouble(self):
        for text in ("", "{", "[]", '{"last": {"Alex": [1]}, "sights": {}, "marks": []}',
                     '{"last": {"Alex": [NaN, 1, 9e9]}, "sights": {}, "marks": []}',
                     json.dumps({"last": {}, "sights": {}, "marks": [[0, 0, [[1, 2, 3, 4]], "AAAA"]]})):
            self.file.write_text(text)
            with contextlib.redirect_stdout(io.StringIO()):
                p = Places(self.file)
            self.assertEqual((p.last, p.marks), ({}, {}), text)
            self.assertEqual(p.likely(None, self.now), [])

    def test_where_they_usually_are(self):
        p = Places()
        for i in range(6):
            p.saw("Alex", -90 + i, 15, self.now - 30 * HOUR + i * 400)
        p.saw("Alex", 40, 15, self.now - 20 * HOUR)
        for i in range(2):
            p.saw("Sam", 80, 10, self.now - 20 * HOUR + i * 400)
        self.assertLess(abs(p.usual("Alex", self.now)[0] + 87.5), 3)
        self.assertIsNone(p.usual("Sam", self.now))              # not often enough yet
        self.assertEqual(p.usual(None, self.now), p.usual("Alex", self.now))
        self.assertIsNone(p.usual(None, self.now + 5 * FADE_S))
        p.only(["Sam"])                                          # Alex's face has been forgotten
        self.assertEqual((list(p.last), list(p.sights)), (["Sam"], ["Sam"]))

    def test_notices_that_his_base_was_turned(self):
        for turned, light, person in ((0, 1.0, None), (0, 0.5, None), (0, 1.0, 380), (40, 1.0, None), (-60, 1.0, None),
                                      (90, 1.0, None), (40, 0.5, 380)):
            p = Places()
            for pan in (-90, -60, -30, 0, 30, 60, 90):
                p.look(pan, marks(pan), self.now)
            p.saw("Alex", -90, 15, self.now)
            p.recheck()
            gone = any(p.look(pan, marks(pan + turned, 5 + i, light, person=person), self.now)
                       for i, pan in enumerate((0, 0, -30, -60)))
            self.assertEqual((gone, p.last == {}), (bool(turned), bool(turned)), (turned, light, person))

    def test_a_head_that_may_not_have_come_back_isnt_a_turned_base(self):
        """2027-01-01: he woke looking at the sofa, thought he looked ahead, and forgot where he sees people."""
        for real in (-92, 0):
            sim = Sim([])
            t, f, m = sim.tracker, sim.finder, sim.finder.memory
            sim.run(2)
            for pan in (-90, -60, -30, 0, 30, 60, 90):
                m.look(pan, marks(pan), sim.now)
            m.saw("Alex", -90, 15, sim.now)
            before = set(m.marks)
            m.recheck()
            t.unsure = -95.0
            for i in range(3):
                t.view.gray, t.view.seq, t.view.still = view(real, 140, seed=20 + i)[0], t.view.seq + 1, True
                t.view.at = sim.now
                if i == 0:                   # (until it's clear, whom he sees isn't kept)
                    f.note_places()
                asyncio.run(f.notice())
            self.assertEqual((m.last["Alex"][0], set(m.marks)), (-90, before), real)
            self.assertIsNone(t.unsure, real)
            self.assertLess(abs(t.pan - real), 6, real)

    def test_says_where_his_head_points(self):
        p = Places()
        self.assertIsNone(p.where(marks(0)))
        for pan in (-90, -60, -30, 0, 30):
            p.look(pan, marks(pan), self.now)
        for pan in (-85, -42, 10):
            self.assertAlmostEqual(p.where(marks(pan, 9)), pan, delta=4)
        self.assertIsNone(p.where(marks(0, 5, things=0)))
        self.assertIsNone(p.where(None))

    def test_a_plain_wall_or_another_room_takes_nothing_away(self):
        p = Places()
        p.look(0, marks(0), self.now)
        p.saw("Alex", -90, 15, self.now)
        p.recheck()
        for seed in range(9):
            self.assertFalse(p.look(0, marks(0, seed, things=0), self.now))
        self.assertEqual((list(p.last), p.checks), (["Alex"], 0))

    def test_he_notes_what_he_sees_while_he_is_awake(self):
        sim = Sim([])
        t, f = sim.tracker, sim.finder
        sim.run(2)

        async def look(pan, name, seed=0):
            f.memory.saw(name, pan, 15, sim.now)
        t.view.gray, t.view.faces = view(0, 140)[0], []
        asyncio.run(f.notice())
        self.assertEqual(list(f.memory.marks), [0])
        f.memory.look(30, marks(30), sim.now)
        asyncio.run(look(-90, "Alex"))
        t.last_spot = (-90, 15, sim.now)
        f.memory.recheck()
        t.fails, t.stuck_until = [sim.now], sim.now + 3          # his neck failed just now: that proves nothing
        for seed in (1, 2):
            sim.run(1)
            t.view.gray, t.view.faces = view(40, 140, seed=seed)[0], []
            asyncio.run(f.notice())
        self.assertEqual(list(f.places), ["Alex"])
        sim.run(60)
        t.last_spot = (-90, 15, sim.now)
        with contextlib.redirect_stdout(io.StringIO()):
            for seed in (1, 2):
                sim.run(1)
                t.view.gray, t.view.faces = view(40, 140, seed=seed)[0], []
                asyncio.run(f.notice())
        self.assertEqual((f.places, t.last_spot), ({}, None))
        t.asleep = True
        sim.run(1)
        asyncio.run(f.notice())                                  # (his camera is off, and the head has let go)


if __name__ == "__main__":
    unittest.main()
