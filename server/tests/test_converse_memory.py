"""A question all the way through main.converse(), to what he remembers of it afterwards: under whose name, or
nobody's. Only the model, the voice and the robot are left out."""

import asyncio
import contextlib
import io
import json
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from brain import config, main, memory, people, voices, who
from brain.voices import Turn

ANN, ZED = np.eye(voices.SIZE, dtype=np.float32)[:2]


class FakeReply:
    text, pcm, passed = "Answer: yes.", [], False

    def __init__(self, loop, tl):
        pass

    def think_and_speak(self, *args):
        FakeReply.saw = memory.context.speaker      # whose memories the reply could use
        FakeReply.meanwhile()

    async def play(self, interruptible, hold_off=True):
        return True


class ConverseTests(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.voices, self.people = voices.Recognizer(), people.Recognizer()
        self.voices.enabled = self.voices.ready = True
        self.notebook = memory.Notebook(memory.Memory(Path(d.name) / "memory"))
        FakeReply.meanwhile = staticmethod(lambda: None)

        async def nothing(*a, **k):
            return True
        for target, name, value in (
                (people, "PEOPLE_DIR", Path(d.name) / "people"), (voices, "recognizer", self.voices),
                (people, "recognizer", self.people), (who, "asker", who.Asker()), (memory, "notebook", self.notebook),
                (memory, "context", memory.Context()), (memory, "SUMMARIES", True), (main, "SpokenReply", FakeReply),
                (main, "send_to_robot", nothing), (main, "clear_drawing", nothing), (main, "body", None),
                (main, "perception", None), (main, "awake_until", 0.0), (main, "_visitors_until", 0.0), (main, "_strange_at", (0.0, 0.0)), (config, "SEND_CAMERA_TO_BRAIN", False)):
            p = mock.patch.object(target, name, value)
            p.start()
            self.addCleanup(p.stop)
        out = contextlib.redirect_stdout(io.StringIO())
        out.__enter__()
        self.addCleanup(out.__exit__, None, None, None)
        self.voices.voices.save("Ann", ANN)

    def ask(self, voice=None, text="what is a flange", score=1.0):
        """Asked aloud in this voice, or typed (None)."""
        at = None
        if voice is not None:
            at = time.time() - 3
            voice = voices._unit(score * voice + np.sqrt(1 - score ** 2) * np.eye(voices.SIZE)[9])
            self.voices._turns[at] = Turn(at, time.time(), 3.0, voice, self.voices.voices.match(voice), True)
        self.assertTrue(asyncio.run(main.converse(text, spoken_at=at)))
        return self.notebook.turns[-1]

    def test_a_sure_voice_is_remembered_by_name(self):
        self.assertEqual(self.ask(ANN), ("Ann", "what is a flange", FakeReply.text))
        self.assertEqual(FakeReply.saw, "Ann")

    def test_anyone_else_is_nobody(self):
        for why, args in {"typed": (), "only a likely voice": (ANN, "hi", 0.42)}.items():
            self.ask(ANN)                                    # (and not whoever asked before, either)
            with mock.patch.object(people, "roster", lambda: {"ann": {"name": "Ann", "relation": "", "home": True,
                                                                      "human": True}}):
                self.assertIsNone(self.ask(*args)[0], why)
            self.assertIsNone(FakeReply.saw, why)
            who.asker._claims.clear()

    def test_a_visitors_voice_leaves_nothing(self):
        for text in ("i work at a bank", "i'm ann"):
            self.ask(ANN)
            self.assertEqual(self.ask(ZED, text)[0], "Ann")          # (the newest he has is still hers)
            self.assertNotIn(text, [t[1] for t in self.notebook.turns])
            self.assertIsNone(FakeReply.saw)
            who.asker._claims.clear()

    def test_a_remark_of_his_own_meanwhile_changes_nothing(self):
        def meanwhile():
            memory.context.speaker = None
        FakeReply.meanwhile = staticmethod(meanwhile)
        self.assertEqual(self.ask(ANN)[0], "Ann")

    def test_talk_that_was_not_for_him_is_not_remembered_and_does_not_keep_him_up(self):
        with mock.patch.object(FakeReply, "passed", True), mock.patch.object(FakeReply, "text", ""), \
                mock.patch.object(main, "_unsure", True), mock.patch.object(main, "_doubts", 1):
            before = len(self.notebook.turns)
            self.assertTrue(asyncio.run(main.converse("the other one of", spoken_at=time.time() - 3)))
            self.assertEqual((len(self.notebook.turns), main.awake_until, main._doubts), (before, 0.0, 0))

    def test_half_a_request_gets_two_words_but_not_again_and_again(self):
        with mock.patch.object(FakeReply, "passed", True), mock.patch.object(FakeReply, "text", ""), \
                mock.patch.object(main, "_unsure", True), mock.patch.object(main, "_reply_until", 0.0), \
                mock.patch.object(main, "_again_at", 0.0), mock.patch.object(main, "say", mock.AsyncMock()) as say:
            for text, count in (("You can't just walk out on them, Felix.", 0), ("The car left the garage at nine.", 0),
                                ("Turn the, um, the living room", 1), ("What time does the", 1)):
                asyncio.run(main.converse(text, spoken_at=time.time() - 3))
                self.assertEqual(say.call_count, count, text)
            self.assertGreater(main._reply_until, time.time())
            main._again_at -= main.AGAIN_EVERY_S + 1
            asyncio.run(main.converse("What time does the", spoken_at=time.time() - 3))
            self.assertEqual(say.call_count, 2)

    def test_his_question_waits_for_its_answer_unless_he_was_guessing(self):
        for guessing, unsure, replies, waits in ((False, False, 0, True), (True, False, 1, True), (True, True, 1, False),
                                                 (True, False, 3, False)):
            with mock.patch.multiple(main, _guessing=guessing, _unsure=unsure, _replies=replies, _reply_until=0.0, _over_show=False), \
                    mock.patch.object(FakeReply, "text", "Good. What you cook, question?"):
                self.ask(ANN)
                self.assertEqual(main._reply_until > time.time() + 10, waits, (guessing, unsure, replies))

    def test_the_conversation_can_be_summarized(self):
        self.ask(ANN)
        self.ask()
        prompts = []

        def model(prompt):
            prompts.append(prompt)
            return json.dumps({"summary": "They talked about flanges.", "private": False, "notes": []})
        self.assertTrue(self.notebook.summarize(model)["summary"])
        self.assertIn("Ann: what is a flange", prompts[0])
        self.assertIn("Someone (not sure who): what is a flange", prompts[0])


if __name__ == "__main__":
    unittest.main()
