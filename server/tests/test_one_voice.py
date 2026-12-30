"""He says one thing at a time: a hello to someone who comes into view, and an answer to your question."""

import asyncio
import time
import unittest
from unittest import mock

from brain import main


class Robot:
    """Notes what reaches it, in order."""

    def __init__(self):
        self.got = []

    async def send(self, msg):
        if isinstance(msg, bytes):
            self.got.append(msg[1:2])
        elif "speak_end" in msg:
            main.robot_speak_done.set()
        await asyncio.sleep(0.005)


class OneVoiceTests(unittest.TestCase):
    def run_it(self, go, think=0.2):
        """`go(ask, hello)`; the hello is made of A, the answer of B, each half a second, ready after `think` s."""
        robot = Robot()

        def think_and_speak(reply, question, *a):
            async def later():
                await asyncio.sleep(think)
                if reply.cancel.is_set():
                    return
                reply.spoken.append(question)
                for _ in range(5):
                    reply.audio.put((b"A" if question.startswith("(") else b"B") * 3200)
                reply.audio.put(None)
            asyncio.ensure_future(later())

        def ask():
            now = time.time()
            main.heard.put_nowait(("Hey Rocky, where is your home?", now, now, now, 1.0))

        async def run():
            main.heard = asyncio.Queue()
            loop = asyncio.create_task(main.voice_loop())
            await go(ask, lambda: asyncio.create_task(main.person_arrived("Ann")))
            await asyncio.sleep(0.1)
            for _ in range(100):
                if not main._answering and main._hello is None:
                    break
                await asyncio.sleep(0.05)
            loop.cancel()

        with mock.patch.multiple(main, robot_socket=robot, heard=None, ears=None, brain=mock.Mock(emotion="happy"),
                                 awake_until=time.time() + 60, _greeted_at=0.0, _call_until=0.0, _called_at=0.0, _named_at=0.0,
                                 finder=None, tracker=None, body=None, perception=None, thinking=False,
                                 best_picture=mock.AsyncMock(return_value=None), speaker_out="robot"), \
                mock.patch.object(main.SpokenReply, "think_and_speak", think_and_speak), \
                mock.patch.object(main.memory.notebook, "heard"), mock.patch("builtins.print"):
            asyncio.run(run())
        return b"".join(robot.got)

    def test_a_question_before_the_hello_is_heard_drops_it(self):
        async def go(ask, hello):
            hello()
            await asyncio.sleep(0.05)
            ask()
        self.assertEqual(self.run_it(go), b"BBBBB")

    def test_a_hello_being_said_is_finished_first(self):
        async def go(ask, hello):
            hello()
            while main._hello_reply is None or not main._hello_reply.speaking:
                await asyncio.sleep(0.001)
            ask()
        self.assertEqual(self.run_it(go), b"AAAAABBBBB")

    def test_no_hello_while_he_answers(self):
        async def go(ask, hello):
            ask()
            await asyncio.sleep(0.02)
            hello()
        self.assertEqual(self.run_it(go), b"BBBBB")

    def test_no_hello_when_his_name_was_just_caught(self):
        """As it happened (2026-12-30): his name mid-sentence, a face he knows, then the question as text."""
        async def go(ask, hello):
            main.name_heard(time.time())
            hello()
            await asyncio.sleep(0.05)
            self.assertIsNone(main._hello)
            ask()
        self.assertEqual(self.run_it(go), b"BBBBB")

    def test_two_lines_at_once_take_turns(self):
        async def go(ask, hello):
            await asyncio.gather(main.converse("(a reminder)"), main.converse("typed"))
        self.assertIn(self.run_it(go), (b"AAAAABBBBB", b"BBBBBAAAAA"))


if __name__ == "__main__":
    unittest.main()
