"""The picture of the home right now (brain/context.py), and what searches teach it about where people are."""

import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from brain import context, learning

EVENING = time.mktime((2027, 1, 4, 20, 0, 0, 0, 0, -1))     # a Monday
MORNING = time.mktime((2027, 1, 9, 9, 0, 0, 0, 0, -1))      # a Saturday


class Picture(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.tv = True
        for p in (mock.patch.object(context, "where", learning.Bandit("where_first", Path(self.dir.name), seed=1)),
                  mock.patch.object(learning, "ENABLED", True), mock.patch.dict(context.sources, {"tv": lambda: self.tv}, clear=True),
                  mock.patch.dict(context._facts, {}, clear=True), mock.patch("builtins.print")):
            p.start()
            self.addCleanup(p.stop)

    def test_the_picture_says_what_is_on_and_what_time_it_is(self):
        context.set("music", False, now=EVENING)
        p = context.now(EVENING)
        self.assertEqual((p["tv"], p["music"], p["part"], p["weekend"]), (True, False, "evening", False))
        self.assertTrue(context.now(MORNING)["weekend"])

    def test_what_someone_told_it_is_unknown_again_later(self):
        context.set("music", True, now=EVENING)
        self.assertIsNone(context.now(EVENING + context.FRESH_S + 1)["music"])

    def test_a_source_that_fails_is_just_unknown(self):
        context.sources["tv"] = lambda: 1 / 0
        self.assertIsNone(context.now(EVENING)["tv"])

    def test_it_knows_nothing_until_it_has_seen_searches(self):
        self.assertEqual(context.scores([-90, 0, 60], now_=EVENING), [])

    def test_found_there_with_the_tv_on_makes_that_side_likelier_with_the_tv_on(self):
        for _ in range(4):
            context.searched([60, 90, -90], -95, "Alex", 7.8, now_=EVENING)
        left, right = context.scores([-90, 60], now_=EVENING)
        self.assertGreater(left, 0.7)
        self.assertLess(right, 0.3)

    def test_the_tv_off_is_another_situation(self):
        for _ in range(4):
            context.searched([60], -95, "Alex", 5.0, now_=EVENING)
        self.tv = False
        self.assertEqual(context.scores([-90, 60], now_=EVENING), [])

    def test_another_time_of_day_falls_back_to_the_rougher_situation(self):
        for _ in range(4):
            context.searched([60], -95, "Alex", 5.0, now_=EVENING)
        left, right = context.scores([-90, 60], now_=MORNING)
        self.assertGreater(left, right)

    def test_nobody_found_counts_against_where_he_looked(self):
        for _ in range(3):
            context.searched([0, 30], -95, "Alex", 6.0, now_=EVENING)
        for _ in range(4):
            context.searched([0, 30], None, None, 14.0, now_=EVENING)
        self.assertTrue(all(s < 0.2 for s in context.scores([0, 30, -90], now_=EVENING)[:2]))

    def test_one_search_is_not_enough_however_many_pans_are_asked_about(self):
        context.searched([60, 90], -95, "Alex", 6.0, now_=EVENING)
        self.assertEqual(context.scores([-105, -90, -75, 45, 60, 75, 90], now_=EVENING), [])

    def test_a_face_without_a_name_teaches_nothing(self):
        for _ in range(5):
            context.searched([60], -30, None, 3.0, now_=EVENING)       # it may be a face on the TV
        self.assertEqual(context.scores([-30, 60], now_=EVENING), [])

    def test_off_means_nothing_is_counted_or_said(self):
        with mock.patch.object(learning, "ENABLED", False):
            context.searched([60], -95, "Alex", 5.0, now_=EVENING)
            self.assertEqual(context.scores([-90], now_=EVENING), [])
        self.assertEqual(context.scores([-90], now_=EVENING), [])

    def test_no_place_of_this_home_is_in_the_code(self):
        text = Path(context.__file__).read_text()
        self.assertNotIn("-95", text)
        self.assertNotIn("sofa at", text)
