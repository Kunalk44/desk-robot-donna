"""He knows the time: this computer's local day, date and time go out with the question being asked, fresh each time,
and are never kept in his memory or put in the system prompt (thinking.time_note)."""

import contextlib
import copy
import io
import time
import unittest
from types import SimpleNamespace as NS
from unittest import mock

from brain import personality, thinking


def at(*when) -> float:
    return time.mktime((*when, 0, 0, 0, -1))


def says(text="", call=None):
    calls = [NS(index=0, id="c1", function=NS(name=call, arguments="{}"))] if call else None
    stream = mock.MagicMock()
    stream.__iter__.return_value = iter([NS(choices=[NS(delta=NS(content=text, tool_calls=calls))])])
    return stream


class TimeTests(unittest.TestCase):
    def ask(self, brain, question, now, *streams):
        """Ask at that moment; the messages of each model call it took."""
        sent = []
        replies = iter(streams or [says("[neutral] Okay.")])

        def create(**kw):
            sent.append(copy.deepcopy(kw["messages"]))
            return next(replies)

        brain.client = mock.Mock()
        brain.client.chat.completions.create.side_effect = create
        local = time.localtime
        with mock.patch.object(thinking.time, "localtime", lambda s=None: local(now if s is None else s)), \
                contextlib.redirect_stdout(io.StringIO()):
            list(brain.reply(question))
        return sent

    def test_the_note(self):
        self.assertIn("Wednesday, December 30, 2026, 5:07 PM", thinking.time_note(at(2026, 12, 30, 17, 7)))
        self.assertIn("Friday, January 1, 2027, 12:00 AM", thinking.time_note(at(2027, 1, 1, 0, 0)))
        self.assertIn("12:30 PM", thinking.time_note(at(2027, 1, 1, 12, 30)))
        self.assertIn("9:05 AM", thinking.time_note(at(2027, 1, 1, 9, 5)))

    def test_only_the_time_with_the_question(self):
        self.assertEqual(thinking.time_note(at(2026, 12, 30, 17, 7)), "(Wednesday, December 30, 2026, 5:07 PM)")
        self.assertIn(personality.CLOCK_RULES, personality.ROCKY_PROMPT)
        self.assertIn(personality.CLOCK_RULES, personality._character_prompt({"name": "Pip", "prompt": "A bird.", "examples": ""}))

    def test_fresh_for_every_question_and_never_kept(self):
        b = thinking.RobotBrain()
        first = self.ask(b, "what time is it?", at(2026, 12, 30, 23, 59))[0]
        second = self.ask(b, "and now?", at(2026, 12, 31, 0, 1))[0]
        self.assertIn("Wednesday, December 30, 2026, 11:59 PM", str(first[-1]))
        self.assertIn("Thursday, December 31, 2026, 12:01 AM", str(second[-1]))
        self.assertEqual(str(second).count(", 2026, "), 1)         # the old time is gone
        self.assertNotIn(", 2026, ", str(b.history))
        self.assertEqual(first[0], second[0])                     # the system prompt doesn't change with the time

    def test_still_there_after_using_an_ability(self):
        b = thinking.RobotBrain({"look": lambda a: ("Head is level.", None)})
        sent = self.ask(b, "look up, then tell me the time", at(2026, 12, 30, 17, 7),
                        says("[happy] Looking.", "look"), says("[happy] Done."))
        self.assertEqual(len(sent), 2)
        for messages in sent:
            self.assertIn("5:07 PM", str(messages[1]))
            self.assertEqual(str(messages).count(", 2026, "), 1)
        self.assertNotIn(", 2026, ", str(b.history))


if __name__ == "__main__":
    unittest.main()
