"""Only people nearby: faraway talk is dropped unless it has "hey Rocky" in it, and after a "hey Rocky" he listens at
once, without talking over the question. No microphone, robot or model."""

import asyncio
import threading
import time
from types import SimpleNamespace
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

    def test_going_on_after_a_pause_is_one_question(self):
        """"Quiet air purifiers." A breath. "Under $200." Once he waited 6 s with the rest, and answered it by itself."""
        for why, pause, loud, show, joined in (("a breath", 1.0, NEAR, False, True), ("with the Apple TV on too", 1.0, NEAR, True, True),
                                               ("the TV itself, softer", 1.0, NEAR * 0.4, True, False)):
            self.model.reset_mock()
            self.model.side_effect = [False, True]

            async def go():
                main.heard = asyncio.Queue()
                now = time.time()
                main.heard.put_nowait(("No, under $200.", now + pause, now + 3, now + 3, loud))
                await main._answer("quiet air purifiers", now, now, now - 2, True)
            with self.subTest(why), mock.patch.object(main, "heard", None), mock.patch.object(main, "_over_show", show), \
                    mock.patch.object(main, "_meant", lambda *a: ""), mock.patch.object(main, "_last_said", (time.time(), NEAR)), \
                    mock.patch.object(main, "_dropped_as_faraway", lambda *a: False):
                asyncio.run(go())
                self.assertEqual(self.asked()[-1], "quiet air purifiers" + (" No, under $200." if joined else ""))

    def test_can_you_look_waits_for_the_rest(self):
        for said, rest, asked in (("can you look?", "up the news", ["can you look? up the news"]), ("can you look?", None, ["can you look?"]),
                                  ("what time is it?", None, ["what time is it?"])):
            self.model.reset_mock()

            async def go():
                main.heard = asyncio.Queue()
                now = time.time()
                if rest:
                    main.heard.put_nowait((rest, now + 1, now + 2, now + 2, NEAR))
                await main._answer(said, now, now, now - 2, True)
            with self.subTest(said), mock.patch.object(main, "heard", None), mock.patch.object(main, "_last_said", (time.time(), NEAR)):
                asyncio.run(go())
                self.assertEqual(self.asked(), asked)
        for said, want in (("turn on the", True), ("turn it on", False), ("can you find me", True), ("can you look at me", False),
                           ("turn on the lamp and", True), ("what are you looking at", False), ("who am i", False)):
            self.assertEqual(main._UNFINISHED.search(said) is not None, want, said)

    def joined(self, then, show=True, turns=None, guessing=False, room=0.0):
        """What he's asked in the end, when sentences follow each other 1 s apart and each one holds him back if it may."""
        self.model.reset_mock()
        held, now = [], time.time()

        async def converse(question, *a, hold_off=True, **k):
            self.question = question
            if len(held) < len(then) and hold_off and (main._last_said is not None or not show):
                held.append(question)
                return False
            return True

        async def go():
            main.heard = asyncio.Queue()
            for i, (text, level) in enumerate(then):
                main.heard.put_nowait((text, now + 1 + 3 * i, now + 3 + 3 * i, now, level))
            with mock.patch.object(main, "_guessing", guessing), mock.patch.object(main, "_over_show", show):
                main._last_said = None if guessing else (now, main._more_level(NEAR, now - 2))
                await main._answer("quiet air purifiers", now, now, now - 2, True)
        with mock.patch.object(main, "heard", None), mock.patch.object(main, "converse", converse), \
                mock.patch.object(main, "_last_said", None), mock.patch.object(main, "_meant", lambda *a: ""), \
                mock.patch.object(main, "_background", lambda at: room), \
                mock.patch.object(main, "_dropped_as_faraway", lambda *a: False), \
                mock.patch.object(main.voices.recognizer, "turn", lambda at, wait=0: (turns or {}).get(round(at - now))):
            asyncio.run(go())
        return self.question, len(held)

    def test_a_show_cannot_hold_back_his_answer(self):
        talk = [("He left at nine.", NEAR), ("She never came back.", NEAR), ("Then who did it?", NEAR)] * 3
        question, held = self.joined(talk)
        self.assertEqual((question, held), ("quiet air purifiers He left at nine.", 1))
        self.assertLessEqual(self.joined(talk, show=False)[1], main.JOINS + 1)        # nor others talking on and on
        self.assertEqual(self.joined(talk, room=NEAR)[0], "quiet air purifiers")      # no louder than the show was before

    def test_a_lively_room_cannot_keep_him_from_answering(self):
        """Talk that all seems to be for him, without a pause long enough: four times and 20 s in a real one."""
        for gap, times in ((5, 2), (3, 3), (1, 8)):       # (short pieces close together: still the same question)
            held, now = [], time.time()

            async def converse(question, *a, interruptible=True, hold_off=True, **k):
                self.assertTrue(interruptible)      # a raised hand still stops him
                if hold_off and len(held) < 9:
                    held.append(question)
                    return False
                return True

            async def go():
                main.heard = asyncio.Queue()
                for i in range(9):
                    main.heard.put_nowait(("and then we went there", now + gap * i, now + gap * (i + 1), now, NEAR))
                await main._answer("what should we cook", now, now, now - 2, True)
            with self.subTest(gap), mock.patch.object(main, "heard", None), mock.patch.object(main, "converse", converse), \
                    mock.patch.object(main, "_over_show", False), mock.patch.object(main, "_last_said", (now, NEAR)), \
                    mock.patch.object(main, "_meant", lambda *a: "anything counts"), \
                    mock.patch.object(main, "_dropped_as_faraway", lambda *a: False):
                asyncio.run(go())
                self.assertEqual(len(held), times)

    def test_another_voice_is_not_more_of_the_question(self):
        said = lambda name, score, sure: main.voices.Turn(0, 0, 2, np.eye(2)[int(score < 0.2)], main.voices.Guess(name, score, sure, sure), True)
        him, tv, her = said("Alex", 0.6, True), said("Alex", 0.1, False), said("Sandra", 0.6, True)
        for show, other, joined in ((True, tv, False), (True, her, False), (False, her, False), (True, him, True), (False, tv, False),
                                  (False, tv._replace(seconds=1.0), True)):      # (too little to tell)
            question, _ = self.joined([("Under $200.", NEAR)], show, {-2: him, 1: other})
            self.assertEqual("200" in question, joined, (show, other.guess))

    def test_he_does_not_wait_long_for_the_rest_over_a_show(self):
        async def go():
            main.heard = asyncio.Queue()
            return await main._next_heard(0.6)
        with mock.patch.object(main, "heard", None), mock.patch.object(main, "ears", SimpleNamespace(talking=True)):
            t0 = time.time()
            self.assertIsNone(asyncio.run(go()))
            self.assertLess(time.time() - t0, 2.5)

    def test_he_waits_while_they_go_on(self):
        e = Ears.__new__(Ears)
        for why, turn, open_, want in (("went on, still talking", (11.0, 0.02), True, True), ("went on, done already", (11.0, 0.02), False, True),
                                       ("the same sentence", (8.0, 0.02), False, False), ("much later", (14.0, 0.02), False, False),
                                       ("a TV, softer", (11.0, 0.005), True, False)):
            e._last_turn = turn if not open_ else (8.0, 0.02)
            e._segmenter = SimpleNamespace(talking=open_, started_at=turn[0], levels=[turn[1]] * 9)
            self.assertEqual(e.goes_on(10.0, 0.02), want, why)
        e._last_turn, e._segmenter = (8.0, 0.02), SimpleNamespace(talking=False, speaking=True, started_at=11.0, levels=[0.02])
        self.assertEqual((e.goes_on(10.0, 0.02), e.goes_on(10.0, 0.02, begun=True)), (False, True))     # (one syllable so far)

    def test_off_or_on_the_computers_mic_everything_counts(self):
        with mock.patch.object(config, "NEARBY_LEVEL", 0.0):
            self.assertEqual(main.nearby_floor(), 0.0)
        main.ears.source = "mac"
        self.assertEqual(main.nearby_floor(), 0.0)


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

    def test_the_log_tells_his_motors_from_the_room(self):
        seg = Segmenter(lambda c: 0.3 if c.max() < 0.01 else 0.0, None)
        seg.expect_question()
        for level in (0.06, 0.002):
            for _ in range(20):
                seg.push(np.full(VAD_CHUNK, level, dtype=np.float32))
        turned = seg._since_name[19][0]
        said = seg.since_name(lambda at: "turning" if at <= turned else "still")
        self.assertIn("head turning 0.6 s: usually 0.0600 loud, at most 0.0600, score at most 0.00, no speech", said)
        self.assertIn("head still 0.6 s: usually 0.0020 loud, at most 0.0020, score at most 0.30, 0.6 s of speech at 0.0020", said)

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
