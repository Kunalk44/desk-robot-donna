"""Only people nearby: faraway talk is dropped unless it has "hey Rocky" in it, and after a "hey Rocky" he listens at
once, without talking over the question. No microphone, robot or model."""

import asyncio
import threading
import time
import unittest
from unittest import mock

import numpy as np

from brain import config, main, nearby
from brain.ears import Ears, Segmenter, loudness
from brain.turn import VAD_CHUNK

FLOOR, NEAR, FAR = 0.02, 0.05, 0.006


class FakeEars:
    source, talking, hearing, transcribing, muted = "robot", False, False, False, threading.Event()


class ConversationTests(unittest.TestCase):
    def setUp(self):
        self.printed, self.sent = [], []

        async def send(msg):
            self.sent.append(msg)

        self.model = mock.AsyncMock(return_value=True)
        self.say = mock.AsyncMock()
        for target, name, value in (
                (main, "converse", self.model), (main, "say", self.say), (main, "send_to_robot", send),
                (main, "ears", FakeEars()), (main, "awake_until", 0.0), (main, "_call_until", 0.0), (main, "_named_at", 0.0),
                (main, "_call_floor", 0.0), (main, "_called_at", 0.0), (main, "_greeted_at", 0.0), (config, "NEARBY_LEVEL", FLOOR)):
            p = mock.patch.object(target, name, value)
            p.start()
            self.addCleanup(p.stop)
        p = mock.patch("builtins.print", lambda *a, **k: self.printed.append(" ".join(map(str, a))))
        p.start()
        self.addCleanup(p.stop)

    def hear(self, text, level, later=0.0):
        now = time.time() + later
        with mock.patch.object(main.time, "time", lambda: now):
            asyncio.run(main._handle_heard((text, now, now, now, level)))

    def asked(self):
        return [c.args[0] for c in self.model.call_args_list]

    def test_the_kitchen_is_dropped_while_he_is_awake(self):
        self.hear("Hey Rocky, what's nine times nine?", NEAR)
        until = main.awake_until
        self.hear("Did you buy the onions?", FAR, later=20)
        self.assertEqual(self.asked(), ["what's nine times nine?"])
        self.assertEqual(main.awake_until, until)                          # and it doesn't keep him up
        self.assertNotIn("onions", " ".join(self.printed))
        self.hear("And ten times ten?", NEAR, later=30)                    # nearby still needs no name
        self.assertEqual(self.asked()[-1], "And ten times ten?")

    def test_after_his_name_alone_the_next_sentence_counts_however_soft(self):
        for wait in (0.5, 5, config.CALLED_S - 0.5):
            with self.subTest(wait=wait), mock.patch.object(main, "_background", lambda t: NEAR * 0.7), \
                    mock.patch.object(main, "_crowd_floor", 0.0):       # (people were talking when he was called)
                self.hear("Hey Rocky.", NEAR)
                self.hear("What time is it?", NEAR * 0.2, later=wait)
                self.assertEqual(self.asked()[-1], "What time is it?")
            self.model.reset_mock()
            main._called_at = main._call_until = main.awake_until = 0.0

    def test_his_name_twice_or_an_um_is_not_the_question(self):
        self.hear("Hey Rocky, hey Rocky.", NEAR)
        self.hear("Um...", NEAR, later=2)
        self.hear("Rocky?", NEAR, later=3)
        self.assertEqual(self.asked(), [])
        self.hear("What time is it?", FAR, later=8)
        self.assertEqual(self.asked(), ["What time is it?"])

    def test_questions_that_are_not_just_his_name(self):
        for said, just in (("", True), ("?", True), ("Rocky.", True), ("um", True), ("9 + 9?", False), ("कितने बजे हैं", False),
                           ("what time is it", False), ("thank you", False)):
            self.assertEqual(main._just_his_name(said), just, said)

    def test_the_screen_says_listening_until_the_question(self):
        with mock.patch.object(main, "robot_fw", "0.4.7"), mock.patch.object(main, "drawing_until", 0.0):
            self.hear("Hey Rocky.", NEAR)
            shown = [m for m in self.sent if m["type"] == "drawing"]
            self.assertEqual((len(shown), shown[0]["ms"]), (1, 12000))
            self.hear("What time is it?", NEAR, later=3)
            self.assertEqual([m for m in self.sent if m["type"] == "drawing"][-1], {"type": "drawing", "ms": 0})

    def test_his_name_works_from_far_away(self):
        self.hear("Hey Rocky, what time is it?", FAR)
        self.assertEqual(self.asked(), ["what time is it?"])

    def test_call_from_far_away_pause_then_ask(self):
        self.hear("Hey Rocky.", FAR)
        self.hear("What time is it?", FAR * 0.5, later=5)                  # a question is said softer than a call
        self.assertEqual(self.asked(), ["What time is it?"])
        self.hear("Did you buy the onions?", FAR, later=config.CALLED_S + 1)
        self.assertEqual(self.asked(), ["What time is it?"])

    def test_a_long_question_from_the_caller_counts_from_when_it_began(self):
        self.hear("Hey Rocky.", FAR)
        began = time.time() + config.CALLED_S - 2
        with mock.patch.object(main.time, "time", lambda: began + 10):
            asyncio.run(main._handle_heard(("What time is it in Delhi?", began, began + 8, began + 9, FAR)))
        self.assertEqual(self.asked(), ["What time is it in Delhi?"])

    def test_after_his_name_he_does_not_talk_but_shows_he_is_listening(self):
        self.hear("Hey Rocky.", NEAR)
        self.say.assert_not_called()       # his mic is off while he talks
        self.model.assert_not_called()
        self.assertIn({"type": "asleep", "on": False}, self.sent)
        self.assertIn({"type": "emotion", "name": "surprised"}, self.sent)
        self.assertGreater(main.awake_until, time.time() + 30)

    def test_no_hello_over_your_question(self):
        self.hear("Hey Rocky.", NEAR)
        with mock.patch.object(main, "robot_socket", object()):
            asyncio.run(main.person_arrived("Ann"))
            self.model.assert_not_called()
            with mock.patch.object(main, "_call_until", 0.0):
                asyncio.run(main.person_arrived("Ann"))
        self.model.assert_called_once()

    def test_the_rest_of_a_question_skips_faraway_talk(self):
        async def go():
            main.heard = asyncio.Queue()
            now = time.time()
            main.heard.put_nowait(("Did you buy the onions?", now, now, now, FAR))
            main.heard.put_nowait(("and ten times ten", now, now, now, NEAR))
            return await main._next_heard()
        with mock.patch.object(main, "heard", None):
            self.assertEqual(asyncio.run(go())[0], "and ten times ten")

    def test_off_or_on_the_computers_mic_everything_counts(self):
        with mock.patch.object(config, "NEARBY_LEVEL", 0.0):
            self.assertEqual(main.nearby_floor(), 0.0)
        main.ears.source = "mac"
        self.assertEqual(main.nearby_floor(), 0.0)


class ListeningBeepTests(unittest.TestCase):
    def beep(self, speaking=False, done=True):
        sent = []

        class Socket:
            async def send(self, data):
                sent.append(data)

        async def send(msg):
            sent.append(msg["type"])
            if msg["type"] == "speak_end" and done:
                main.robot_speak_done.set()
        e = Ears.__new__(Ears)
        e.source, e.recent = "robot", lambda seconds: (0.0, 0.0, speaking)

        async def go():
            await main.listening_beep()
            await main.listening_beep()          # (his name caught at the pause, then the whole turn: once is enough)
        with mock.patch.multiple(main, ears=e, robot_socket=Socket(), speaker_out="robot", send_to_robot=send, _beeped_at=0.0,
                                 robot_speak_done=asyncio.Event()):
            asyncio.run(go())
        return sent

    def test_one_very_short_beep(self):
        sent = self.beep()
        self.assertEqual((sent[0], sent[-1], sent.count("speak_begin")), ("speak_begin", "speak_end", 1))
        self.assertEqual(sum(len(d) - 1 for d in sent if isinstance(d, bytes)), 3200)      # 0.1 s

    def test_never_over_someone_speaking(self):
        self.assertEqual(self.beep(speaking=True), [])


class SegmenterTests(unittest.TestCase):
    def test_soft_speech_starts_a_turn_only_after_his_name(self):
        for called in (False, True):
            seg = Segmenter(lambda c: 0.3 if c.any() else 0.0, None)
            if called:
                seg.expect_question()
            for _ in range(30):
                seg.push(np.full(VAD_CHUNK, 0.002, dtype=np.float32))
            self.assertEqual(seg.speaking, called)
            self.assertIn("at most 0.30 (at level 0.0020" if called else "no sound", seg.since_name())

    def turn(self, level, floor):
        starts = []
        seg = Segmenter(lambda c: 0.9 if c.any() else 0.0, None, lambda: starts.append(1), floor=lambda: floor)
        for _ in range(30):
            seg.push(np.full(VAD_CHUNK, level, dtype=np.float32))
        for _ in range(seg.pause_chunks):
            seg.push(np.zeros(VAD_CHUNK, dtype=np.float32))
        return seg.level, len(starts)

    def test_faraway_talk_is_measured_and_does_not_interrupt(self):
        for level, starts in ((FAR, 0), (NEAR, 1)):
            got, n = self.turn(level, FLOOR)
            self.assertAlmostEqual(got, level, places=5)
            self.assertEqual(n, starts)
        self.assertEqual(self.turn(FAR, 0.0)[1], 1)

    def test_loudness(self):
        self.assertEqual(loudness([]), 0.0)
        self.assertEqual(loudness([0.01] * 40 + [0.9]), 0.01)              # one clatter doesn't count
        self.assertEqual(loudness([FAR] * 200 + [NEAR] * 20), NEAR)        # a short question over a far chat does


class MeasuringTests(unittest.TestCase):
    def test_two_places(self):
        looks = [(i * 0.1, NEAR) for i in range(50)] + [(20 + i * 0.1, FAR) for i in range(50)] + [(60.0, 0.5)]
        found = nearby.places(looks)
        self.assertEqual([len(p) for p in found], [50, 50])
        near, far, level = nearby.suggest(*found)
        self.assertTrue(far < level < near)
        self.assertIsNone(nearby.suggest([0.01] * 50, [0.009] * 50)[2])


if __name__ == "__main__":
    unittest.main()
