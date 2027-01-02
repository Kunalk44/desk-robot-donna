"""The "!" on his face: up exactly while what you say is for him, and never while he can't hear you or isn't listening."""

import asyncio
import json
import time
import unittest
from collections import deque
from types import SimpleNamespace
from unittest import mock

from brain import config, faces, main


class MarkTests(unittest.TestCase):
    def setUp(self):
        self.now = time.time()
        self.ears = SimpleNamespace(source="robot", alive=True, talking=False, transcribing=False,
                                    muted=SimpleNamespace(is_set=lambda: self.speaking))
        self.speaking = False
        self.tracker = SimpleNamespace(turned=deque())
        for name, value in {"ears": self.ears, "tracker": self.tracker, "awake_until": self.now + 60, "thinking": False,
                            "_answering": False, "_waiting_for_rest": False, "_mark_turn": False, "_music_on": False,
                            "_called_at": 0.0, "_call_until": 0.0, "_stopped_him_at": 0.0, "_reply_until": 0.0,
                            "_asked_until": 0.0, "_over_show": False, "_doubts": 0}.items():
            p = mock.patch.object(main, name, value)
            p.start()
            self.addCleanup(p.stop)
        for p in (mock.patch.object(config, "FOLLOW_UPS", "signs"),
                  mock.patch.object(main.music, "controller", SimpleNamespace(wanted=lambda: True, hushed=False))):
            p.start()
            self.addCleanup(p.stop)

    def mark(self, **state):
        for k, v in state.items():
            setattr(main, k, v)
        return main.mark_now(self.now)

    def test_after_his_name(self):
        self.assertEqual(self.mark(_called_at=self.now - 3), "on")
        self.assertEqual(self.mark(_called_at=self.now - main.CALLED_S - 1), "")     # too long ago: his name again

    def test_off_asleep_talking_thinking(self):
        self.assertEqual(self.mark(_called_at=self.now - 3, awake_until=self.now - 1), "")
        main.awake_until = self.now + 60
        self.assertEqual(self.mark(thinking=True), "")
        self.assertEqual(self.mark(thinking=False, _answering=True), "")
        main._answering = False
        self.speaking = True
        self.assertEqual(self.mark(), "")
        self.speaking = False
        self.assertEqual(self.mark(), "on")

    def test_off_when_he_is_deaf(self):
        self.ears.alive = False
        self.assertEqual(self.mark(_called_at=self.now), "")
        main.ears = None
        self.assertEqual(self.mark(), "")

    def test_after_his_answer_and_his_question(self):
        self.assertEqual(self.mark(_reply_until=self.now + 2), "on")
        self.assertEqual(self.mark(_reply_until=self.now - 1), "")
        self.assertEqual(self.mark(_asked_until=self.now + 5), "on")

    def test_awake_but_nothing_says_it_is_for_him(self):
        self.assertEqual(self.mark(), "")
        self.tracker.turned.extend((self.now - 0.2 * i, 1, 1, []) for i in range(1, 5))
        self.assertEqual(self.mark(), "on")          # turned to him
        self.tracker.turned.clear()
        self.tracker.turned.extend((self.now - 0.2 * i, 1, 0, []) for i in range(1, 5))
        self.assertEqual(self.mark(), "")            # in view, looking elsewhere

    def test_hops_while_you_talk_and_stays_to_the_end_of_the_sentence(self):
        self.ears.talking = True
        self.assertEqual(self.mark(), "")                               # talk that began without it: not for him
        self.assertEqual(self.mark(_reply_until=self.now + 1), "hears")
        self.assertEqual(self.mark(_reply_until=self.now - 1), "hears")  # the time ran out mid-sentence
        self.ears.talking, self.ears.transcribing = False, True
        self.assertEqual(self.mark(), "")                               # he has it
        self.ears.transcribing = False
        self.assertEqual(self.mark(), "")

    def test_waiting_for_the_rest_of_a_sentence(self):
        self.assertEqual(self.mark(_answering=True, thinking=False, _waiting_for_rest=True), "on")

    def test_over_music_he_wants_his_name(self):
        self.assertEqual(self.mark(_reply_until=self.now + 5, _music_on=True), "")
        self.assertEqual(self.mark(_called_at=self.now), "on")

    def run_loop(self, fw, seconds=0.35):
        sent = []

        async def send(raw):
            sent.append(json.loads(raw))

        async def go():
            with mock.patch.object(main, "robot_socket", SimpleNamespace(send=send)), mock.patch.object(main, "robot_fw", fw):
                task = asyncio.create_task(main.mark_loop())
                await asyncio.sleep(seconds)
                task.cancel()
        with mock.patch.object(main, "listening_mark", ""):
            asyncio.run(go())
        return sent

    def test_sent_on_a_change_only_and_only_to_firmware_that_has_it(self):
        main._reply_until = self.now + 30
        main.music.controller.wanted = lambda: False
        self.assertEqual(self.run_loop("0.4.8"), [{"type": "listening", "on": True, "hears": False}])
        self.assertEqual(self.run_loop("0.4.7"), [])

    def test_older_firmware_gets_a_face_it_knows(self):
        sent = []

        async def send(raw):
            sent.append(json.loads(raw)["name"])
        for fw in ("0.4.7", "0.4.8"):
            with mock.patch.object(main, "robot_socket", SimpleNamespace(send=send)), mock.patch.object(main, "robot_fw", fw), \
                    mock.patch.object(main, "body", None), mock.patch.object(main, "current_emotion", "neutral"):
                asyncio.run(main.send_to_robot({"type": "emotion", "name": "amazed"}))
                self.assertEqual(main.current_emotion, "amazed")
        self.assertEqual(sent, ["surprised", "amazed"])
        self.assertLessEqual(set(faces.OLDER), set(faces.EMOTIONS))


if __name__ == "__main__":
    unittest.main()
