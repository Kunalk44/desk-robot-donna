"""His one question before a shopping search (brain/shopping.py)."""
import json
import threading
import time
import unittest
from types import SimpleNamespace as NS
from unittest import mock

from brain import online, shopping, thinking


class QuestionTests(unittest.TestCase):
    def setUp(self):
        mock.patch.multiple(shopping, WAIT_S=0.3, LONGEST_S=1.5).start()
        mock.patch("builtins.print").start()
        self.addCleanup(mock.patch.stopall)
        self.started = []
        self.q = shopping.Question(lambda task, guess: self.started.append((task, guess)))

    def test_his_question_is_the_reply(self):
        text, picture, done, line = self.q.ask("Price limit?  And what size?", "a rain jacket", "under 100 dollars")
        self.assertEqual((picture, done, line), (None, True, "Price limit? And what size?"))
        self.assertIn("go_online again", text)
        self.q.drop()

    def test_nobody_answers(self):
        self.q.ask("Price limit?", "a rain jacket", "under 100 dollars")
        time.sleep(0.9)
        self.assertEqual(self.started, [("a rain jacket", "under 100 dollars")])
        self.assertFalse(self.q.drop())

    def test_answered_or_called_off(self):
        self.q.ask("Price limit?", "a rain jacket", "")
        self.assertTrue(self.q.drop())
        time.sleep(0.9)
        self.assertEqual(self.started, [])

    def test_a_second_question_replaces_the_first(self):
        self.q.ask("Size?", "a jacket", "medium")
        self.q.ask("Color?", "a hat", "black")
        time.sleep(0.9)
        self.assertEqual(self.started, [("a hat", "black")])

    def test_he_waits_while_someone_talks_but_not_for_ever(self):
        self.q.busy = lambda: True
        self.q.ask("Size?", "a jacket", "medium")
        time.sleep(0.9)
        self.assertEqual(self.started, [])
        time.sleep(1.2)
        self.assertEqual(len(self.started), 1)


class ShopTests(unittest.TestCase):
    """The same through go_online, with a made-up search."""

    def setUp(self):
        mock.patch.multiple(shopping, WAIT_S=0.3, LONGEST_S=1.5).start()
        mock.patch.object(online, "available", return_value=True).start()
        mock.patch("builtins.print").start()
        self.addCleanup(mock.patch.stopall)
        self.ran, self.told, self.go = [], [], threading.Event()
        self.o = online.Online({k: self.look for k in online.KINDS})
        self.o.tell = self.told.append

    def look(self, task, stop, live):
        self.ran.append(task)
        self.go.wait(3)
        return online.Found("The Gray one, about 90 dollars.")

    def ask(self):
        return self.o.ability({"how": "shop", "task": "a rain jacket", "ask": "Price limit?", "guess": "under 100 dollars"})

    def until(self, what):
        end = time.time() + 3
        while not what() and time.time() < end:
            time.sleep(0.02)
        self.assertTrue(what())

    def test_answered(self):
        self.assertEqual(self.ask()[3], "Price limit?")
        self.assertEqual(self.ran, [])
        # (asking again is ignored: one question, then he looks)
        self.assertEqual(len(self.o.ability({"how": "shop", "task": "a rain jacket under 50 dollars", "ask": "Color?"})), 3)
        self.go.set()
        self.until(lambda: self.told)
        time.sleep(0.6)
        self.assertEqual(self.ran, ["a rain jacket under 50 dollars"])
        self.assertNotIn("assumed", self.told[0])

    def test_not_answered_he_says_what_he_assumed_and_a_late_answer_starts_over(self):
        self.ask()
        self.until(lambda: self.ran)
        self.assertIn("assume: under 100 dollars", self.ran[0])
        self.o.ability({"how": "shop", "task": "a red rain jacket"})
        self.until(lambda: len(self.ran) == 2)
        self.go.set()
        self.until(lambda: self.told)
        time.sleep(0.1)
        self.assertEqual(len(self.told), 1)
        self.assertIn("red", self.told[0])
        self.told.clear()
        self.ask()
        self.until(lambda: self.told)
        self.assertIn("you assumed under 100 dollars", self.told[0])

    def test_called_off_or_sent_to_sleep(self):
        self.ask()
        self.assertIn("won't look", self.o.ability({"how": "stop"})[0])
        self.ask()
        self.o.hush()
        time.sleep(0.8)
        self.assertEqual(self.ran, [])

    def test_the_question_is_all_he_says(self):
        def stream(**kw):
            call = NS(index=0, id="1", function=NS(name="go_online", arguments=json.dumps(
                {"how": "shop", "task": "a jacket", "ask": "What size, question?", "guess": "medium"})))
            s = mock.MagicMock()
            s.__iter__.return_value = iter([NS(choices=[NS(delta=NS(content=None, tool_calls=[call]))])])
            return s
        brain = thinking.RobotBrain({"go_online": self.o.ability})
        brain.client = NS(chat=NS(completions=NS(create=stream)))
        self.assertEqual(list(brain.reply("find me a jacket")), ["What size, question?"])
        self.o.stop()

    def test_what_the_search_is_told(self):
        with mock.patch.object(online, "search") as search:
            online._shop("a hat", threading.Event())
        self.assertIn("not tested", search.call_args.kwargs["extra"])
        for name in online.OFFER:
            self.assertIn(f"{name}:", search.call_args.kwargs["extra"])


if __name__ == "__main__":
    unittest.main()
