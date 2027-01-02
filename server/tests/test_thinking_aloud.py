"""The backstop for the model thinking out loud about its instructions (thinking._thinking_aloud): those sentences
are never spoken and are left out of his memory; his own way of talking ("Question, Sam: ...") is untouched."""

import contextlib
import io
import unittest

from types import SimpleNamespace as NS
from unittest import mock

from brain import spoken, thinking
from brain.thinking import RobotBrain, _thinking_aloud, _without_thinking

LEAKED = [
    'The question is "what is this?" and the detector note says a thumbs down, but that is a gesture sign, and the '
    'question is about seeing.',
    "I should look to get a picture before describing anything.",
    "The note says one person very close.",
    "The user wants a sad face.",
    "This is a question about a physical part and polarity, which needs me to see the capacitor.",
    "The clock note in that message is just system context, so I won't repeat it.",
    "The clock note inside that message is system context, so I won't mention it.",
    "Your request is the part to act on.",
    "This is a knowledge question about a part, so I answer from what I know without looking.",
]
ROCKY = [
    "Question, Sam: is puzzle cube?", "Orange and white faces, black grid lines.", "Answer: eight legs.",
    "Good question, human.", "Let me look.", "The picture is dark, Sam.", "Note: battery low, careful.",
    "Clock line is SCL, data line is SDA.", "Your request is strange, human.", "Two days until New Year.",
    "Answer: is five oh seven PM, Wednesday.", "Okay. I remember: you like coffee black.", "I count days for you.",
    "Rename it to pin_mode, then good.",
]


class LongAnswerTests(unittest.TestCase):
    def test_what_asks_for_one(self):
        for text, size in (("Tell me a long story about a robot on a ship", "long"), ("explain rainbows in detail", "long"),
                           ("Give me a longer answer", "long"), ("tell me everything about seasons", "long"),
                           ("Tell me along story", "long"), ("tell me your longest story", "long"),
                           ("tell me the longest space story", "long"), ("explain it in more detail", "long"),
                           ("explain in great detail", "long"),
                           ("How long is the story?", ""), ("what's a long way away?", ""), ("what's the longest river?", ""),
                           ("what is the longest story ever written?", ""), ("long story short, what happened?", ""),
                           ("tell me a story", "story"), ("a story, please", "story"), ("Story time!", "story"),
                           ("another story", "story"), ("Can I have a story about a cat?", "story"),
                           ("tell me a story I never heard", "story"), ("do you know any good stories", "story"),
                           ("a story, not too long", "story"), ("tell me a story, but not too long", "story"),
                           ("let me tell you a story", ""), ("I have a story for you", ""), ("I'll tell you a long story", ""),
                           ("what's the story with this chip?", ""), ("tell me a very short story", ""),
                           ("tell me about the history of chess", ""), ("go on", ""), ("what time is it", "")):
            self.assertEqual(thinking.reply_size(text), size, text)
        self.assertEqual(thinking.reply_size("and then? go on", after_story=True), "story")
        self.assertEqual(thinking.reply_size("what time is it", after_story=True), "")

    def test_exclamations(self):
        for text, yes in (("Amaze!", True), ("[excited] Yes yes yes!", True), ("Amaze.", False), ("Fist my bump!", False)):
            self.assertEqual(thinking._exclaims(text), yes, text)

    def brain(self, count, words=None):
        self.asked = []

        def create(**kw):
            self.asked.append(kw)
            s = mock.MagicMock()
            s.__iter__.return_value = iter([NS(choices=[NS(delta=NS(content=t, tool_calls=None))])
                                            for t in words or [f"Line {i}. " for i in range(count)]])
            return s
        b = RobotBrain.__new__(RobotBrain)
        with contextlib.suppress(Exception):
            b.__init__()
        b.client = NS(chat=NS(completions=NS(create=create)))
        return b

    def test_more_sentences_only_then(self):
        config, cut = thinking.config, thinking.personality.STORY_CUT_LINE
        with mock.patch("builtins.print"):
            for text, most, end in (("tell me a story", (config.REPLY_STORY_SENTENCES + 2) * 2, cut),
                                    ("tell me a long story", (config.REPLY_LONG_SENTENCES + 2) * 2, "")):
                said = list(self.brain(30).reply(text))
                self.assertEqual(said, [f"Line {i}." for i in range(most)] + ([end] if end else []), text)
                self.assertIn("This time your human asks", self.asked[0]["messages"][0]["content"])

    def test_fragments_are_said_in_full_and_full_sentences_just_end(self):
        game = ["Wrong, human. ", "Was a kite. ", "Two of five. ", "Next one comes now. ", "Look at face!"]
        full = [f"Sentence {i} has a good ten words in it, I count. " for i in range(6)]
        with mock.patch("builtins.print"):
            self.assertEqual(list(self.brain(0, game).reply("a balloon")), [s.strip() for s in game])
            self.assertEqual(list(self.brain(0, full).reply("why is the sky blue")), [s.strip() for s in full[:2]])

    def test_an_answer_is_as_long_as_it_takes_to_say(self):
        four = ["I see a room. ", "Big window, gray sofa, two lamps, one table with cups on it. ",
                "Somebody sit there and look at small screen in hand. ", "Good place, much light, I like it here."]
        price = ["Pick this one. ", "Costs $1,189.99 now, was $1,249.99 before, so you save $60.00. ", "It hums at 23.5 decibels."]
        with mock.patch("builtins.print"):
            for words, said in ((four, 2), (price, 1), (["One long sentence that goes on " + "and on " * 30, "."], 1)):
                self.assertEqual(list(self.brain(0, words).reply("what is it")), [s.strip() for s in "".join(words).replace(". ", ".|").split("|")][:said])
        self.assertAlmostEqual(spoken.seconds("Good day, human."), 1.55)
        self.assertEqual(spoken.words("$189.99"), 8)        # a hundred eighty nine dollars ninety nine
        self.assertEqual(spoken.words("[happy] <slow>Ja</slow> 1,299 and 20%"), 10)

    def test_a_story_in_fragments_reaches_its_ending(self):
        most, cut = thinking.config.REPLY_STORY_SENTENCES + 2, thinking.personality.STORY_CUT_LINE
        short = [f"Ship {i} fly far. " for i in range(most + 4)] + ["The end."]
        full = [f"Sentence {i} has a good ten words in it, I count. " for i in range(most + 5)]
        with mock.patch("builtins.print"):
            self.assertEqual(list(self.brain(0, short).reply("tell me a story")), [s.strip() for s in short])
            self.assertEqual(list(self.brain(0, full).reply("tell me a story")), [s.strip() for s in full[:most]] + [cut])

    def test_he_may_find_that_it_was_not_for_him(self):
        with mock.patch("builtins.print"):
            for words in (["[pa", "ss]"], ["[neutral] ", "[pass]"], ["[pass] They talk to TV."]):
                b, faces = self.brain(0, words), []
                self.assertEqual(list(b.reply("the other one of", on_emotion=faces.append, may_pass=True)), [])
                self.assertTrue(b.passed)
                self.assertEqual(b.history, [])
                self.assertIn("only [pass]", str(self.asked[0]["messages"]))
            b = self.brain(0, ["[happy] ", "Good. ", "I wait."])
            self.assertEqual(list(b.reply("yes", may_pass=True)), ["Good.", "I wait."])
            self.assertFalse(b.passed)
            self.assertNotIn("[pass]", str(b.history))
            b = self.brain(0, ["[happy] Good."])
            list(b.reply("yes"))
            self.assertNotIn("[pass]", str(self.asked[0]["messages"]))

    def test_corrected_he_says_one_sentence_and_asks_nothing(self):
        for text in ("Rocky, that's not Ann.", "No, that's not me.", "That's wrong.", "I'm not Leo.", "That's not Ann, that's Nora.",
                     "No, not Ann.", "Rocky, go ahead."):
            self.assertTrue(thinking.little_to_say(text, "[happy] Hello Ann! Good day, question?"), text)
        for text in ("That's not working, can you try again?", "It's not cold in here", "Not Ann, call Leo", "That's not what I asked, play jazz",
                     "I'm not sure what to cook", "What's wrong with it?", "Go ahead and play some jazz", "It's not on", "No"):
            self.assertFalse(thinking.little_to_say(text), text)
        self.assertFalse(thinking.little_to_say("Yes, go ahead.", "[happy] I tell you a story, question?"))
        with mock.patch("builtins.print"):
            for words, said in ((["[sad] ", "Oh. ", "Sorry, not Ann. ", "Who is this, friend?"], ["Oh.", "Sorry, not Ann."]),
                                (["[sad] Sorry! ", "My eyes bad. ", "I learn. ", "Who, question?"], ["Sorry!", "My eyes bad."]),
                                (["[happy] Who is this, question?"], ["Okay."])):
                b = self.brain(0, words)
                self.assertEqual(list(b.reply("Rocky, that's not Ann.")), said)
                self.assertEqual(b.history[-1]["content"].split("] ")[1], " ".join(said))

    def test_an_answer_that_fits_gets_no_extra_words(self):
        with mock.patch("builtins.print"):
            for last in ("Three.", "Three. "):
                self.assertEqual(list(self.brain(0, ["One. ", "Two. ", last]).reply("hi")), ["One.", "Two.", "Three."])

    def test_exclamations_do_not_count(self):
        with mock.patch("builtins.print"):
            self.assertEqual(list(self.brain(0, ["Amaze! ", "One. ", "Yes yes! ", "Two. ", "Three."]).reply("hi")),
                             ["Amaze!", "One.", "Yes yes!", "Two.", "Three."])
            self.assertLess(len(list(self.brain(0, ["Amaze! "] * 40).reply("hi"))), 10)

    def test_a_line_of_his_own_stays_short_and_a_yes_to_it_goes_on_with_the_story(self):
        most = 10         # fragments of a second each
        with mock.patch("builtins.print"):
            for text in ("(Nobody said anything. They like a story: tell me a long story.)", "(Say hello.)"):
                self.assertLess(len(list(self.brain(30).reply(text))), most)
            b = self.brain(30)
            for text, long in (("tell me a story", True), ("(Nobody said anything. Pick up the last thing.)", False),
                               ("yes please", True), ("what time is it", False),
                               ("(Nobody said anything.)", False), ("yes", False)):
                self.assertEqual(len(list(b.reply(text))) > most, long, text)

    def test_stopped_midway_he_remembers_what_he_said(self):
        for stopped in (True, False):
            b = self.brain(30)
            gen = b.reply("tell me a long story")
            next(gen), next(gen)
            if stopped:
                b.stop_here()
            gen.close()
            self.assertEqual([m["role"] for m in b.history], ["user", "assistant"] if stopped else [])


class ThinkingAloudTests(unittest.TestCase):
    def test_leaks_are_not_said(self):
        with contextlib.redirect_stdout(io.StringIO()):
            for s in LEAKED:
                self.assertTrue(_thinking_aloud(s), s)
            for s in ROCKY:
                self.assertFalse(_thinking_aloud(s), s)

    def test_memory_keeps_only_what_he_would_say(self):
        text = '[curious] The question is "what is this?" and the detector note says a thumbs down. Let me look.'
        self.assertEqual(_without_thinking(text), "Let me look.")
        self.assertEqual(_without_thinking("I should look to get a picture."), "")

    def reply(self, *rounds):
        """What he says when the model writes these (text, ability or None), one per call; and his memory of it."""
        def stream(text, call):
            calls = [NS(index=0, id="c1", function=NS(name=call, arguments="{}"))] if call else None
            s = mock.MagicMock()
            s.__iter__.return_value = iter([NS(choices=[NS(delta=NS(content=text, tool_calls=calls))])])
            return s

        b = RobotBrain({"memory": lambda a: ("Kept.", None), "count_days": lambda a: ("2 days from today.", None)})
        b.client = mock.Mock()
        b.client.chat.completions.create.side_effect = [stream(*r) for r in rounds]
        with contextlib.redirect_stdout(io.StringIO()):
            return list(b.reply("hey")), str(b.history)

    def test_a_memory_request(self):
        said, kept = self.reply(
            ("[happy] The clock note in that message is just system context, so I won't repeat it. Your request is the "
             "part to act on: remember coffee black.", "memory"), ("[happy] Okay. I remember.", None))
        self.assertEqual(said, ["remember coffee black.", "Okay.", "I remember."])
        for leak in ("clock note", "Your request"):
            self.assertNotIn(leak, kept)

    def test_an_abilitys_own_line_is_all_he_says(self):
        def stream(*a, **k):
            s = mock.MagicMock()
            s.__iter__.return_value = iter([NS(choices=[NS(delta=NS(content="[happy] Welcome home! I make it cozy. ", tool_calls=[
                NS(index=0, id="c1", function=NS(name="home", arguments="{}"))]))])])
            return s
        b = RobotBrain({"home": lambda a: ("Done.", None, False, "Heat, sent.")}, wordless=lambda: {"home"})
        b.client = mock.Mock()
        b.client.chat.completions.create.side_effect = stream
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(list(b.reply("make it cozy")), ["Heat, sent."])
        self.assertEqual(b.client.chat.completions.create.call_count, 1)
        self.assertEqual([m["role"] for m in b.history], ["user", "assistant", "tool", "assistant"])
        self.assertIn("Heat, sent.", str(b.history[-1]))

    def test_the_answer_after_the_lead_in_is_said(self):
        self.assertEqual(self.reply(("[happy] Your request is the part to act on: two days, human. Amaze!", None))[0],
                         ["two days, human.", "Amaze!"])
        self.assertEqual(self.reply(("[happy] Your request is the part to act on: two days, human.", None))[0],
                         ["two days, human."])

    def test_a_count_request(self):
        said, kept = self.reply(("[curious] Question for count_days, how many days until New Year?", "count_days"),
                                ("[happy] Two days!", None))
        self.assertEqual(said, ["Two days!"])
        self.assertNotIn("Question for", kept)


if __name__ == "__main__":
    unittest.main()
