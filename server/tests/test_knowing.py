"""Getting to know the people at home (brain/knowing.py), and the yearly dates and shared notes in his memory."""

import datetime
import importlib
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from brain import config, knowing, learning, memory
from brain.knowing import US, Knowing
from brain.memory import HOUSEHOLD, Abilities, Context, Memory

JAN_1 = time.mktime((2027, 1, 1, 18, 0, 0, 0, 0, -1))
ROSTER = {"alex": {"name": "Alex", "human": True}, "sandra": {"name": "Sandra", "home": True, "relation": "wife"},
          "harvey": {"name": "Harvey", "relation": "brother"}}


class Base(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        for p in (mock.patch.object(memory, "ENABLED", True), mock.patch.object(memory, "SUMMARIES", True),
                  mock.patch.object(config, "HUMAN_NAME", "Alex"),
                  mock.patch.object(importlib.import_module("brain.config"), "HUMAN_NAME", "Alex"),
                  mock.patch.object(learning.ask_today, "worth", return_value=True),     # (its own tests: test_learning)
                  mock.patch.object(learning.ask_today, "reward"),
                  mock.patch("builtins.print")):
            p.start()
            self.addCleanup(p.stop)
        self.folder = Path(self.dir.name)
        self.m = Memory(self.folder)
        self.m.load()
        self.m.seed(ROSTER)
        self.ctx = Context()
        self.remember = Abilities(self.m, self.ctx)
        self.k = Knowing(self.m, self.ctx, self.folder)
        self.k.load()

    def by(self, speaker, in_view=None):
        self.ctx.speaker, self.ctx.in_view = speaker, in_view if in_view is not None else ([speaker] if speaker else [])


class Dates(Base):
    def test_a_yearly_date_shows_when_it_comes_near(self):
        self.by("Alex")
        self.remember({"action": "remember", "fact": "Sandra's birthday is January 12", "kind": "date", "month": 1, "day": 12})
        self.remember({"action": "remember", "fact": "Harvey's birthday is June 2", "kind": "date", "month": 6, "day": 2})
        self.assertEqual(self.m.coming_up(self.ctx, JAN_1), ["Sandra's birthday is January 12 (in 11 days)."])
        self.assertIn("Dates coming up", self.m.prompt(self.ctx, JAN_1))
        self.assertIn("(today)", self.m.coming_up(self.ctx, JAN_1 + 11 * 86400)[0])
        self.assertEqual(self.m.coming_up(self.ctx, JAN_1 + 12 * 86400), [])        # next one is a year off

    def test_a_date_without_a_real_day_is_a_plain_fact(self):
        self.by("Alex")
        self.remember({"action": "remember", "fact": "The lease ends some time in spring", "kind": "date", "month": 2, "day": 31})
        self.assertEqual(self.m.notes[-1]["kind"], "fact")
        self.assertNotIn("month", self.m.notes[-1])

    def test_a_private_date_is_not_said_in_front_of_the_other(self):
        self.by("Alex")
        self.remember({"action": "remember", "fact": "Surprise dinner for Sandra on January 9", "kind": "date",
                       "month": 1, "day": 9, "private": True})
        self.assertEqual(len(self.m.coming_up(self.ctx, JAN_1)), 1)
        self.by("Sandra")
        self.assertEqual(self.m.coming_up(self.ctx, JAN_1), [])
        self.by("Alex", ["Alex", "Sandra"])
        self.assertEqual(self.m.coming_up(self.ctx, JAN_1), [])

    def test_leap_day_and_days_until(self):
        self.assertEqual(memory.days_until(2, 29, datetime.date(2027, 1, 1)), 424)
        self.assertEqual(memory.days_until(12, 31, datetime.date(2027, 1, 1)), 364)
        self.assertIsNone(memory.days_until("x", 1, datetime.date(2027, 1, 1)))

    def test_shared_goes_to_the_household_even_from_a_sure_speaker(self):
        self.by("Sandra")
        out = self.remember({"action": "remember", "fact": "Alex and Sandra met at a friend's dinner", "shared": True})[0]
        self.assertIn("for the household", out)
        self.assertEqual(self.m.notes[-1]["about"], HOUSEHOLD)
        self.remember({"action": "remember", "fact": "Sandra has a secret plan", "shared": True, "private": True})
        self.assertEqual(self.m.notes[-1]["about"], "Sandra")       # private wins: it stays hers


class GettingToKnow(Base):
    def test_only_for_those_who_live_here_and_only_when_sure(self):
        for who in (None, "Harvey", "Priya"):
            self.by(who)
            self.assertIn("Not now", self.k({"action": "next"})[0])

    def test_asks_in_order_and_ticks_off(self):
        self.by("Sandra")
        out = self.k({"action": "next"})[0]
        self.assertIn("about Sandra (11 left)", out)
        self.assertIn("[birthday]", out)
        self.assertNotIn("[food]", out)                     # three at a time
        out = self.k({"action": "answered", "subject": "birthday"})[0]
        self.assertIn("(10 left)", out)
        self.assertNotIn("[birthday]", out)
        self.assertIn("No such subject", self.k({"action": "answered", "subject": "shoe size"})[0])
        self.k({"action": "skip", "subject": "grew_up"})
        self.assertEqual(self.k.status(), {"sandra": {"done": 2, "of": 11}})
        again = Knowing(self.m, self.ctx, self.folder)
        again.load()
        self.assertNotIn("birthday", again.open("Sandra"))
        self.assertIn("birthday", again.open("Alex"))       # hers, not his

    def test_about_us_is_the_households_and_is_kept_shared(self):
        self.by("Alex")
        out = self.k({"action": "next", "about": "us"})[0]
        self.assertIn("the two of them together", out)
        self.assertIn("shared: true", out)
        self.assertIn("[met]", out)
        self.k({"action": "answered", "about": "us", "subject": "met"})
        self.by("Sandra")
        self.assertNotIn("met", self.k.open(US))            # she isn't asked the same again

    def test_the_end_of_a_list_points_to_the_other(self):
        self.by("Alex")
        for subject in knowing.PERSON:
            out = self.k({"action": "answered", "subject": subject})[0]
        self.assertIn("asked everything on your list about Alex", out)
        self.assertIn("still more to learn about them together", out)

    def test_deleting_someone_opens_their_subjects_again(self):
        self.by("Sandra")
        self.k({"action": "answered", "subject": "birthday"})
        self.k.forget("Sandra")
        self.assertIn("birthday", self.k.open("Sandra"))


class OneThingADay(Base):
    def test_a_hint_for_someone_at_home_a_few_times_a_day(self):
        self.by("Alex")
        first = self.k.hint(JAN_1)
        self.assertIn("their birthday", first)
        self.assertIn("about Alex", first)
        for _ in range(knowing.HINTS_A_DAY - 1):
            self.assertTrue(self.k.hint(JAN_1))
        self.assertEqual(self.k.hint(JAN_1), "")
        self.assertTrue(self.k.hint(JAN_1 + 86400))         # a new day

    def test_both_there_asks_about_them_together(self):
        self.by("Alex", ["Alex", "Sandra"])
        self.assertIn("about them as a couple", self.k.hint(JAN_1))

    def test_no_hint_after_an_answer_that_day_nor_for_a_guest_or_an_unsure_voice(self):
        self.by("Alex")
        with mock.patch("time.time", return_value=JAN_1):
            self.k({"action": "answered", "subject": "birthday"})
        self.assertEqual(self.k.hint(JAN_1 + 60), "")
        self.assertTrue(self.k.hint(JAN_1 + 86400))
        for who in (None, "Harvey"):
            self.by(who)
            self.assertEqual(self.k.hint(JAN_1 + 86400), "")


class ALearnedMoment(Base):
    def test_a_moment_that_never_works_is_left_alone_and_an_answer_counts_for_it(self):
        self.by("Alex")
        learning.ask_today.worth.return_value = False
        self.assertEqual(self.k.hint(JAN_1), "")
        learning.ask_today.worth.return_value = True
        self.assertTrue(self.k.hint(JAN_1))
        learning.ask_today.worth.assert_called_with("alone|evening", "ask", knowing.WORTH)
        with mock.patch("time.time", return_value=JAN_1 + 30):
            self.k({"action": "answered", "subject": "birthday"})
        learning.ask_today.reward.assert_called_once_with("alone|evening", "ask", True)

    def test_a_question_nobody_answered_counts_against_that_moment_the_next_day(self):
        self.by("Alex", ["Alex", "Sandra"])
        self.assertTrue(self.k.hint(JAN_1))
        learning.ask_today.reward.assert_not_called()
        self.k.hint(JAN_1 + 86400)
        learning.ask_today.reward.assert_called_once_with("together|evening", "ask", False)


if __name__ == "__main__":
    unittest.main()
