"""The backstop for the model thinking out loud about its instructions (thinking._thinking_aloud): those sentences
are never spoken and are left out of his memory; his own way of talking ("Question, Sam: ...") is untouched."""

import contextlib
import io
import unittest

from types import SimpleNamespace as NS
from unittest import mock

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
