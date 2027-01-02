"""Learning overnight (brain/learning.py): examples and their labels, the test on held-back examples, switching only
when better, the way back, the learned choice within its allowed options, and grouping."""

import random
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from brain import learning
from brain.learning import Bandit, Groups, Logistic, Task, balanced

T0 = time.mktime((2027, 1, 4, 12, 0, 0, 0, 0, -1))
FEATURES = ["turned_share", "level_over_room", "noise"]


class Base(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        for p in (mock.patch.object(learning, "ENABLED", True), mock.patch.object(learning, "LIVE", set()),
                  mock.patch("builtins.print")):
            p.start()
            self.addCleanup(p.stop)
        self.folder = Path(self.dir.name)
        self.task = Task("for_him", FEATURES, self.folder)
        self.task.load()
        self.rng = random.Random(7)

    def fill(self, n, rule, start=T0, truth=None):
        """n sentences a minute apart. The truth: for him when they face him (or `truth`). `rule`: what the fixed
        rule says of each."""
        truth = truth or (lambda x: x["turned_share"] > 0.5)
        for i in range(n):
            x = {"turned_share": self.rng.random(), "level_over_room": 1 + 3 * self.rng.random(), "noise": self.rng.random()}
            _, key = self.task.watch(x, rule(x), now=start + i * 60)
            self.task.label(key, truth(x))


class Examples(Base):
    def test_the_rule_decides_and_the_example_waits_for_what_happens(self):
        decided, key = self.task.watch({"turned_share": 0.9}, True, now=T0)
        self.assertTrue(decided)
        self.assertEqual(self.task.examples(), [])
        self.task.outcome(True)
        e = self.task.examples()[0]
        self.assertEqual((e["rule"], e["did"], e["y"], e["p"]), (1, 1, 1, None))
        self.assertEqual(e["x"], {"turned_share": 0.9, "level_over_room": 0.0, "noise": 0.0})
        self.assertFalse(self.task.label(key, False))               # only once

    def test_let_pass_then_called_by_name_was_for_him_after_all(self):
        self.task.watch({"turned_share": 0.1}, False, now=T0)
        self.assertEqual(self.task.called(now=T0 + 5), 1)
        self.assertEqual(self.task.examples()[0]["y"], 1)

    def test_let_pass_and_nobody_called_was_not_for_him(self):
        self.task.watch({"turned_share": 0.1}, False, now=T0)
        self.assertEqual(self.task.called(now=T0 + 60), 0)          # too late to be about that sentence
        self.task.train(now=T0 + 61)
        time.sleep(0.2)
        self.assertEqual([e["y"] for e in self.task.examples()], [0])

    def test_off_keeps_nothing_and_a_bad_number_never_costs_an_answer(self):
        with mock.patch.object(learning, "ENABLED", False):
            self.assertEqual(self.task.watch({"turned_share": 1}, True), (True, None))
        self.assertEqual(self.task.watch({"turned_share": "seven"}, False, now=T0), (False, None))
        self.assertEqual(self.task.pending, {})


class TheNight(Base):
    def test_too_few_examples_no_model(self):
        self.fill(30, rule=lambda x: True)
        r = self.task.train(now=T0 + 86400)
        self.assertIn("30 of 80", r["note"])
        self.assertIsNone(self.task.model)
        self.assertIn("still collecting", learning.sentence(r))

    def test_a_model_that_beats_the_rule_takes_over_but_only_watches(self):
        self.fill(240, rule=lambda x: x["level_over_room"] > 2.5)    # a rule that goes by the wrong thing
        r = self.task.train(now=T0 + 86400)
        self.assertEqual(r["changed"], "a first model")
        self.assertLess(r["rule"], 0.65)
        self.assertGreater(r["new"], 0.9)
        self.assertEqual(r["held_back"], 60)
        self.assertIsNotNone(self.task.predict({"turned_share": 0.9}))
        self.assertFalse(self.task.live)
        decided, _ = self.task.watch({"turned_share": 0.95, "level_over_room": 1.0, "noise": 0.5}, False, now=T0 + 90000)
        self.assertFalse(decided)                                    # shadow: the rule still decides
        self.assertIn("the model only watches", learning.sentence(r))
        again = Task("for_him", FEATURES, self.folder)
        again.load()
        self.assertIsNotNone(again.model)

    def test_live_the_model_decides(self):
        self.fill(240, rule=lambda x: x["level_over_room"] > 2.5)
        self.task.train(now=T0 + 86400)
        with mock.patch.object(learning, "LIVE", {"for_him"}):
            self.assertTrue(self.task.live)
            decided, _ = self.task.watch({"turned_share": 0.95, "level_over_room": 1.0, "noise": 0.5}, False, now=T0 + 90000)
            self.assertTrue(decided)
            decided, _ = self.task.watch({"turned_share": 0.05, "level_over_room": 3.9, "noise": 0.5}, True, now=T0 + 90001)
            self.assertFalse(decided)

    def test_a_good_rule_is_not_replaced(self):
        self.fill(240, rule=lambda x: x["turned_share"] > 0.5)       # the rule is exactly right
        r = self.task.train(now=T0 + 86400)
        self.assertEqual((r["changed"], r["rule"]), ("", 1.0))
        self.assertIsNone(self.task.model)

    def test_a_model_that_falls_behind_the_rule_is_retired_and_there_is_a_way_back(self):
        self.fill(240, rule=lambda x: x["level_over_room"] > 2.5)
        self.task.train(now=T0 + 86400)
        self.assertIsNotNone(self.task.model)
        # the home changes: now it is loudness that tells, and the rule (which goes by loudness) is right
        self.fill(2000, rule=lambda x: x["level_over_room"] > 2.5, start=T0 + 2 * 86400,
                  truth=lambda x: x["level_over_room"] > 2.5)
        r = self.task.train(now=T0 + 9 * 86400)
        self.assertEqual((r["changed"], r["rule"]), ("the model fell behind the rule and was retired", 1.0))
        self.assertLess(r["model"], 0.7)
        self.assertIsNone(self.task.model)
        self.assertFalse(self.task.watch({"turned_share": 0.95, "level_over_room": 1.0}, False, now=T0 + 10 * 86400)[0])
        # the way back by hand: the retired one is the one before
        self.assertTrue(self.task.rollback())
        self.assertIsNotNone(self.task.model)
        self.assertTrue(self.task.rollback())                        # and back to the rule alone
        self.assertIsNone(self.task.model)
        self.assertFalse(Task("other", FEATURES, self.folder).rollback())

    def test_one_outcome_only_teaches_nothing(self):
        self.fill(120, rule=lambda x: True, truth=lambda x: True)
        self.assertIn("too few examples of one outcome", self.task.train(now=T0 + 86400)["note"])

    def test_changed_features_start_over(self):
        self.fill(240, rule=lambda x: x["level_over_room"] > 2.5)
        self.task.train(now=T0 + 86400)
        other = Task("for_him", FEATURES + ["new_number"], self.folder)
        other.load()
        self.assertIsNone(other.model)

    def test_the_whole_night_and_the_dashboard(self):
        with mock.patch.object(learning, "TASKS", [self.task]), mock.patch.object(learning, "BANDITS", []):
            self.fill(240, rule=lambda x: x["level_over_room"] > 2.5)
            reports = learning.night(self.folder, now=T0 + 86400)
            self.assertEqual(len(reports), 1)
            self.assertIn("Knowing when you talk to me", reports[0]["says"])
            status = learning.status(self.folder)
            self.assertEqual((status["tasks"][0]["has_model"], status["tasks"][0]["examples"]), (True, 240))
            with mock.patch.object(learning, "ENABLED", False):
                self.assertEqual(learning.night(self.folder), [])


class Numbers(unittest.TestCase):
    def test_balanced_accuracy(self):
        y = np.array([1, 1, 0, 0, 0, 0])
        self.assertEqual(balanced(np.array([0, 0, 0, 0, 0, 0]), y), 0.5)      # always no: no better than a coin
        self.assertEqual(balanced(y, y), 1.0)
        self.assertTrue(np.isnan(balanced(y[:2], y[:2])))

    def test_logistic_learns_a_simple_line_and_survives_saving(self):
        rng = random.Random(1)
        rows = [{"a": rng.random(), "b": rng.random()} for _ in range(300)]
        y = [int(r["a"] > 0.4) for r in rows]
        m = Logistic(["a", "b"]).fit(rows, y)
        got = (m.proba(rows) >= 0.5).astype(int)
        self.assertGreater((got == np.array(y)).mean(), 0.93)
        same = Logistic.load(m.dump())
        self.assertTrue(np.allclose(same.proba(rows[:5]), m.proba(rows[:5])))
        with self.assertRaises(ValueError):
            Logistic.load(dict(m.dump(), w=[1.0]))


class Choices(Base):
    def test_never_anything_but_what_is_allowed(self):
        b = Bandit("x", self.folder, seed=1)
        b.load()
        for _ in range(50):
            b.reward("evening", "switch everything off", True)
        self.assertEqual({b.choose("evening", ["offer", "wait"]) for _ in range(40)} - {"offer", "wait"}, set())
        with self.assertRaises(ValueError):
            b.choose("evening", [])

    def test_learns_what_goes_well_where_and_remembers(self):
        b = Bandit("x", self.folder, seed=2)
        b.load()
        for _ in range(40):
            b.reward("evening", "offer", True)
            b.reward("evening", "wait", False)
            b.reward("morning", "offer", False)
        picks = [b.choose("evening", ["offer", "wait"]) for _ in range(50)]
        self.assertGreater(picks.count("offer"), 45)
        self.assertGreater(sum(b.worth("evening", "offer", 0.2) for _ in range(50)), 45)
        self.assertLess(sum(b.worth("morning", "offer", 0.2) for _ in range(50)), 5)
        self.assertGreater(sum(b.worth("a new moment", "offer", 0.2) for _ in range(100)), 60)   # unknown: mostly tried
        again = Bandit("x", self.folder, seed=3)
        again.load()
        self.assertEqual(again.rate("evening", "offer"), (1.0, 40))
        self.assertEqual(again.status()["morning|offer"], {"good": 0, "bad": 40})


class AnswerLength(Base):
    def setUp(self):
        super().setUp()
        self.bandit = Bandit("answer_length", self.folder, seed=5)
        self.bandit.load()
        self.length = learning.Length(self.bandit)
        p = mock.patch.object(learning, "LIVE", {"answer_length"})
        p.start()
        self.addCleanup(p.stop)

    def answer(self, who, what, met, stopped=False, at=T0):
        self.length.asked(who, what, 9.0)
        n = self.length.limit()
        self.length.said(stopped, now=at)
        return n, self.length.then(met, now=at + 5)

    def test_never_longer_than_today_and_mostly_today_at_first(self):
        picks = [self.answer("Alex", "question", None)[0] for _ in range(60)]
        self.assertEqual(set(picks) - {4.0, 6.0, 9.0}, set())
        self.assertGreater(picks.count(9.0), 30)
        self.assertEqual(learning.lengths(9.0), ["4", "6", "9"])

    def test_talked_over_and_too_long_teach_him_shorter_for_that_person_only(self):
        for i in range(120):
            self.length.asked("Alex", "question", 9.0)
            n = self.length.limit()
            self.length.said(stopped=(n == 9 and i % 2 == 0), now=T0)
            self.length.then("okay that is too long" if n == 9 and i % 2 else "thanks", now=T0 + 5)
        picks = [self.answer("Alex", "question", "thanks")[0] for _ in range(40)]
        self.assertLess(picks.count(9.0), 6)
        others = [self.answer("Sandra", "question", "thanks")[0] for _ in range(40)]
        self.assertGreater(others.count(9.0), 15)                     # nothing was learned about her

    def test_go_on_counts_against_a_short_answer(self):
        self.assertEqual(self.answer("Alex", "chat", "tell me more")[1], "more")
        self.assertEqual(sum(v["bad"] for v in self.bandit.status().values()), 1)

    def test_what_came_next_in_one_word(self):
        self.assertEqual(learning.reaction("be quiet", False, 2), "quiet")
        self.assertEqual(learning.reaction("what about the quiet car on the train to Boston tomorrow", False, 2), "follow_up")
        self.assertEqual(learning.reaction("go on", False, 2), "more")
        self.assertEqual(learning.reaction("anything", True, 2), "cut_off")
        self.assertEqual(learning.reaction("hello", False, 300), "silence")
        self.assertEqual(learning.reaction(None, False, None), "silence")
        self.assertEqual([learning.kind("turn on the lamp", True), learning.kind("how far is the moon"),
                          learning.kind("that was a long day")], ["request", "question", "chat"])

    def test_not_live_or_off_today_s_limit_stands(self):
        with mock.patch.object(learning, "LIVE", set()):
            self.length.asked("Alex", "question", 9.0)
            self.assertIsNone(self.length.limit())
        self.length.asked("Alex", "question", 2)
        self.assertIsNone(self.length.limit())                      # nothing shorter to try
        self.assertIsNone(self.length.then("hello"))                # nothing was chosen: nothing to settle
        with self.assertRaises(ValueError):
            self.bandit.choose("x", ["1", "2"], usual="3")


class Grouping(unittest.TestCase):
    def test_alike_vectors_share_a_group(self):
        rng = np.random.default_rng(0)
        a, b = np.array([1.0, 0, 0, 0]), np.array([0, 0, 1.0, 0])
        vectors = [a + 0.1 * rng.normal(size=4) for _ in range(20)] + [b + 0.1 * rng.normal(size=4) for _ in range(20)]
        g = Groups(alike=0.6)
        labels = g.fit(vectors)
        self.assertEqual(len(g.middles), 2)
        self.assertEqual((len(set(labels[:20])), len(set(labels[20:])), g.sizes), (1, 1, [20, 20]))
        with self.assertRaises(ValueError):
            g.add([0, 0, 0, 0])

    def test_no_more_groups_than_allowed(self):
        g = Groups(alike=0.99, most=3)
        g.fit(np.eye(6))
        self.assertEqual(len(g.middles), 3)


if __name__ == "__main__":
    unittest.main()


class SayingWhatHeThinks(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.mind = learning.Opinions(Bandit("speak_mind", Path(self.dir.name), seed=3))
        for p in (mock.patch.object(learning, "LIVE", {"speak_mind"}), mock.patch.object(learning, "ENABLED", True)):
            p.start()
            self.addCleanup(p.stop)

    def answer(self, then=None, stopped=False, at=1000.0, who="Alex"):
        self.mind.asked(who, "chat")
        line = self.mind.hint(True, now=at)
        self.mind.said(stopped, now=at)
        return line, (self.mind.then(then, now=at + 5) if then is not None or stopped else None)

    def test_without_views_of_his_own_there_is_nothing_to_say(self):
        self.mind.asked("Alex", "chat")
        self.assertEqual(self.mind.hint(False), "")

    def test_one_answer_says_the_same_however_often_it_is_asked(self):
        self.mind.asked("Alex", "chat")
        self.assertEqual(len({self.mind.hint(True) for _ in range(5)}), 1)

    def test_never_two_answers_in_a_row(self):
        with mock.patch.object(self.mind.bandit, "choose", return_value="say"):
            lines = [self.answer()[0] for _ in range(10)]
        said = [i for i, line in enumerate(lines) if line == self.mind.SAY]
        self.assertEqual(said, [0, 5])
        self.assertTrue(all(line == self.mind.KEEP for i, line in enumerate(lines) if i not in said))

    def test_told_it_is_annoying_he_keeps_them_to_himself_for_a_day(self):
        with mock.patch.object(self.mind.bandit, "choose", return_value="say"):
            self.assertEqual(self.answer("Rocky, stop with the opinions")[1], "annoyed")
            for i in range(8):
                self.assertEqual(self.answer(at=2000.0 + i)[0], self.mind.KEEP)
            self.assertEqual(self.answer(at=1005.0 + self.mind.HUSH_S + 10)[0], self.mind.SAY)
        rate, n = self.mind.bandit.rate("alex|chat", "say")
        self.assertEqual((rate, n), (0.0, 3))

    def test_what_counts_as_annoyed(self):
        for said in ("that's annoying", "nobody asked you", "I didn't ask for your opinion", "enough opinions for today",
                     "keep your opinions to yourself"):
            self.assertTrue(learning._ANNOYED.search(said), said)
        for said in ("what's your opinion on jazz", "the neighbours are annoying me", "ask Sandra what she thinks"):
            self.assertFalse(learning._ANNOYED.search(said), said)

    def test_going_on_talking_counts_for_it_and_being_talked_over_against(self):
        with mock.patch.object(self.mind.bandit, "choose", return_value="say"):
            self.answer("ha, why do you think so?")
            self.assertEqual(self.mind.bandit.rate("alex|chat", "say"), (1.0, 1))
            self.mind.since = self.mind.EVERY
            self.answer(stopped=True)
        self.assertEqual(self.mind.bandit.rate("alex|chat", "say"), (0.5, 2))

    def test_off_means_no_line(self):
        with mock.patch.object(learning, "LIVE", set()):
            self.mind.asked("Alex", "chat")
            self.assertEqual(self.mind.hint(True), "")
