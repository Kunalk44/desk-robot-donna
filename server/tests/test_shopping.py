"""His one question before a shopping search (brain/shopping.py)."""
import time
import unittest
from unittest import mock

from brain import shopping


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


if __name__ == "__main__":
    unittest.main()
