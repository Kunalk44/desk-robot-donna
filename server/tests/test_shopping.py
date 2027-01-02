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
        text, picture, done, line, _ = self.q.ask("Price limit?  And what size?", "a rain jacket", "under 100 dollars")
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
        self.assertIn(self.o.ability({"how": "shop", "task": "a rain jacket under 50 dollars", "ask": "Color?"})[3], online.LOOKING)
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
            words = [NS(choices=[NS(delta=NS(content=t, tool_calls=None))]) for t in self.words]
            call = NS(index=0, id="1", function=NS(name="go_online", arguments=json.dumps(
                {"how": "shop", "task": "a jacket", "ask": "What size do you need?", "guess": "medium"})))
            s = mock.MagicMock()
            s.__iter__.return_value = iter(words + [NS(choices=[NS(delta=NS(content=None, tool_calls=[call]))])])
            return s
        held = set()
        brain = thinking.RobotBrain({"go_online": self.o.ability}, wordless=lambda: held)
        brain.client = NS(chat=NS(completions=NS(create=stream)))
        for self.words, held, said in (
                ([], set(), ["What size do you need?"]),
                # as the real model did on 2027-01-01: what it says beside the call isn't said
                (["Question: rain jacket, what price limit? ", "Searching now. "], {"go_online"}, ["What size do you need?"]),
                # not seen coming: then its own question is the one
                (["Rain jacket, good. ", "What size do you wear? "], set(), ["Rain jacket, good.", "What size do you wear?"])):
            self.assertEqual(list(brain.reply("find me a jacket")), said)
            self.o.stop()

    def test_one_looking_line(self):
        def stream(**kw):
            call = NS(index=0, id="1", function=NS(name="go_online", arguments='{"how": "search", "task": "news"}'))
            s = mock.MagicMock()
            s.__iter__.return_value = iter([NS(choices=[NS(delta=NS(content=t, tool_calls=None))]) for t in self.words]
                                           + [NS(choices=[NS(delta=NS(content=None, tool_calls=[call]))])])
            return s
        for self.words in (["I look it up now. ", "Searching. ", "One moment. "], ["Good question. ", "I look. "], []):
            held = set()
            brain = thinking.RobotBrain({"go_online": self.o.ability}, wordless=lambda: held)
            brain.client = NS(chat=NS(completions=NS(create=stream)))
            said = list(brain.reply("what happened today?"))
            self.assertEqual(said, {3: ["I look it up now."], 2: ["Good question.", "I look."]}.get(len(self.words), said))
            self.assertEqual(sum(s in online.LOOKING or "look" in s for s in said), 1, said)
            self.o.stop()
            held = {"go_online"}
            said = list(brain.reply("what's the news?"))
            self.assertEqual(len(said), 1)
            self.assertIn(said[0], online.LOOKING)
            self.o.stop()
        with mock.patch.object(online, "available", return_value=True):
            for q, yes in (("What's the news?", True), ("find me a rain jacket", True), ("I need a new vacuum", True),
                           ("how are you?", False), ("tell me a story", False)):
                self.assertEqual(online.may_need(q), yes, q)

    def test_codes_and_sales_need_a_proper_source(self):
        def row(site, **more):
            return {"url": f"https://www.{site}/x", "says": "x", "stance": "adds", **more}
        out, details = shopping.honest({"differ": "", "why": "", "rows": [
            row("films.example", code="ANNA10 (not tested)"), row("store.example", price="$99", shipping="free", code="SAVE5 (not tested)",
                                                                 final="$99", deal="real sale"),
            row("slickdeals.net", code="TEN (not tested)"), row("b.example", price="$161", final="$161", deal="real sale", usual="$194"),
            row("notrakuten.com", code="ZZTOP1")]}, "Gray one, $99\nCode ANNA10 takes 10% off\nSAVE5 found")
        films, store, coupons, b, fake = out["rows"]
        self.assertNotIn("code", films)
        self.assertNotIn("code", fake)
        self.assertEqual(details, "Gray one, $99\nSAVE5 found")
        self.assertEqual((store["code"], store["deal"], store["final"]), ("SAVE5 (not tested)", "not proven", "$99"))
        self.assertIn("code", coupons)
        self.assertEqual(b["deal"], "real sale")
        self.assertNotIn("final", b)
        self.assertEqual(shopping.honest(None, "x"), (None, "x"))

    def test_the_text_says_nothing_of_a_sale_and_doubtful_codes_come_last(self):
        rows = [{"url": "https://slickdeals.net/a", "says": "", "stance": "", "code": "ABCD (not tested, may not apply)"},
                {"url": "https://slickdeals.net/b", "says": "", "stance": "", "code": "EFGH (not tested)"}]
        out, details = shopping.honest({"rows": rows}, "Code ABCD: may not apply.\nCoway, $143.99; looks like a real sale against the $229.99 listing\nLevoit, $99.99")
        self.assertEqual(details, "Coway, $143.99\nLevoit, $99.99\nCode ABCD: may not apply.")
        self.assertEqual([r["url"][-1] for r in out["rows"]], ["b", "a"])
        self.assertEqual(online.split("Coway, about 144 dollars. Confirm prices.").say, "Coway, about 144 dollars.")

    def test_two_things_at_most(self):
        for said, asked in (("Price limit, and what size? Need it soon?", "Price limit, and what size?"), ("Price limit, question?", "Price limit?"),
                            ("Price limit? What size? Color?", "Price limit? What size?"), ("What size", "What size")):
            self.assertEqual(shopping.one_question(said), asked)

    def test_what_the_search_is_told(self):
        with mock.patch.object(online, "search") as search:
            search.return_value = online.Found("A hat.")
            online._shop("a hat", threading.Event())
        self.assertIn("not tested", search.call_args.kwargs["extra"])
        for name in online.OFFER:
            self.assertIn(f"{name}:", search.call_args.kwargs["extra"])


if __name__ == "__main__":
    unittest.main()
