"""The first hello (brain/first_hello.py): it happens once, only when he's ready, only to the right person."""

import asyncio
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from brain import config, main, people
from brain.faces import EMOTIONS
from brain.first_hello import SCRIPTS, TOO_HOT_C, FirstHello
from brain.ears import normalize, strip_wake_word
from tests.test_people import FakeFaces, FakeGallery, row

THEM = [("Sandra", 0.62, 0.1)]


class Base(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        for p in (mock.patch.object(people, "PEOPLE_DIR", Path(self.dir.name)),
                  mock.patch.object(config, "HUMAN_NAME", "Alex"), mock.patch("builtins.print")):
            p.start()
            self.addCleanup(p.stop)
        self.h = FirstHello("Sandra")

    def looks(self, found, n=3, step=0.5):
        now = time.time()
        for i in range(n):
            self.h.look(found, now - (n - 1 - i) * step)
        return self.h.sure(now)


class RightPersonTests(Base):
    def test_only_when_armed(self):
        self.assertFalse(self.looks(THEM))
        self.h.arm()
        self.assertTrue(self.looks(THEM))

    def test_needs_several_good_looks_close_together(self):
        self.h.arm()
        self.assertFalse(self.looks(THEM, n=2))
        self.h.arm()
        self.assertFalse(self.looks(THEM, n=3, step=5))

    def test_misses_in_between_are_fine(self):
        self.h.arm()
        now = time.time()
        for i, found in enumerate([THEM, [(None, 0.3, -1.0)], THEM, [(None, 0.2, -1.0)], THEM]):
            self.h.look(found, now - 2 + i * 0.5)
        self.assertTrue(self.h.sure(now))

    def test_someone_else_never_sets_it_off(self):
        for found in ([("Alex", 0.8, 0.1)], [(None, 0.35, -1.0)], [("Sandra", 0.45, 0.1)],   # not sure enough
                      [("Sandra", 0.55, 0.50)],                                               # could be another
                      [("Sandra", 0.6, 0.1), ("Sandra", 0.55, 0.1)]):                          # two of them?
            self.h.arm()
            self.assertFalse(self.looks(found, n=10), found)

    def test_next_to_someone_he_knows(self):
        self.h.arm()
        self.assertTrue(self.looks([("Alex", 0.7, 0.1)] + THEM))

    def test_gone_again(self):
        self.h.arm()
        self.looks(THEM)
        self.assertFalse(self.h.sure(time.time() + 7))


class StateTests(Base):
    def test_survives_a_restart(self):
        self.h.arm()
        self.assertTrue(FirstHello("Sandra").armed)
        self.h.happened()
        again = FirstHello("Sandra")
        self.assertFalse(again.pending or again.armed or again.hides("Sandra"))
        again.arm()                       # you can set it up again
        self.assertTrue(again.pending and again.armed)

    def test_gives_up(self):
        self.h.arm()
        self.assertIsNone(self.h.tick(72.0))
        self.assertIn("hot", self.h.tick(TOO_HOT_C))
        self.assertFalse(self.h.armed)
        self.assertIsNone(self.h.tick(TOO_HOT_C))   # says so once
        self.h.arm()
        with mock.patch("time.time", return_value=time.time() + config.FIRST_HELLO_MINUTES * 60 + 1):
            self.assertEqual(self.h.tick(None), "time ran out")
        self.assertTrue(self.h.pending)   # not used up

    def test_nobody_set(self):
        h = FirstHello("")
        self.assertFalse(h.pending or h.armed or h.hides("Sandra"))
        self.assertIsNone(h.asked("meet sandra"))
        self.assertIsNone(h.status())

    def test_what_you_say(self):
        for words, what in (("get ready for sandra", "arm"), ("get ready for saundra", "arm"), ("meet sandra", "meet"),
                            ("this is my wife sandra", "meet"), ("practice for sandra", "practice"),
                            ("when you meet sandra be nice", None), ("this is sandra s cup", None),
                            ("this is not sandra", None), ("this is felix", None), ("this is sandra remember her", None),
                            ("get ready for dinner", None), ("stop waiting", None)):
            self.assertEqual(self.h.asked(words), what, words)
        self.h.arm()
        self.assertEqual(self.h.asked("stop waiting"), "cancel")
        self.h.happened()
        self.assertIsNone(self.h.asked("meet sandra"))

    def test_the_ways_it_is_heard(self):
        n = lambda t: normalize(strip_wake_word(t)[1])
        for text, what in (("Practice for Sandra.", "practice"), ("Hey Rocky, practise for Sondra!", "practice"),
                           ("Practice, for Saundra.", "practice"), ("Okay, practice for san dra", "practice"),
                           ("Practice Sandra.", "practice"), ("Let's practice for Sandra now.", "practice"),
                           ("Get ready for Sondra.", "arm"), ("Okay, get ready to meet Sandra please", "arm"),
                           ("Practice for school.", None), ("Practice for some day", None),
                           ("Get ready for some fun", None), ("Get ready for Sunday", None)):
            self.assertEqual(self.h.asked(n(text), called=False), what, text)
        for text in ("Meet Sandra.", "This is Sandra.", "Say hi to Sandra."):
            self.assertIsNone(self.h.asked(n(text), called=False), text)    # only if he was called
            self.assertEqual(self.h.asked(n(text)), "meet", text)
        for text in ("When you meet Sandra, be nice.", "I can't wait for you to meet Sandra", "Don't meet Sandra",
                     "Meet Sandra later", "Meet san dra", "Practice, then meet Sandra", "This is Sandra's gift"):
            self.assertNotEqual(self.h.asked(n(text)), "meet", text)

    def test_the_gift_is_a_secret_until_they_met(self):
        with mock.patch.object(config, "FIRST_HELLO_GIFT", "Christmas"):
            self.assertEqual(self.h.persona(), "")
            self.h.arm()
            self.assertEqual(self.h.persona(), "")
            self.h.happened()
            self.assertIn("Alex's Christmas gift to Sandra", self.h.persona())
            self.assertIn("Never claim or invent a memory", self.h.persona())
            self.h.arm()                                        # set up again: secret again
            self.assertEqual(self.h.persona(), "")
            self.assertEqual(FirstHello("").persona(), "")
        self.h.happened()
        with mock.patch.object(config, "FIRST_HELLO_GIFT", ""):
            self.assertEqual(self.h.persona(), "")              # not a gift

    def test_the_model_gets_it(self):
        from brain.thinking import RobotBrain
        extra = [""]
        b = RobotBrain(extra_prompt=lambda: extra[0])
        b.client = mock.Mock()
        b.client.chat.completions.create.side_effect = lambda **k: mock.MagicMock()   # an empty stream
        prompts = []
        for extra[0] in ("", "GIFT"):
            list(b.reply("who are you"))
            prompts.append(b.client.chat.completions.create.call_args.kwargs["messages"][0]["content"])
        self.assertNotIn("GIFT", prompts[0])
        self.assertTrue(prompts[1].endswith("GIFT"))

    def test_scripts(self):
        for name in SCRIPTS:
            with mock.patch.object(config, "FIRST_HELLO_SCRIPT", name):
                lines = self.h.lines()
            self.assertTrue(all(face in EMOTIONS for face, _ in lines))
            text = " ".join(line for _, line in lines)
            self.assertIn("beautiful", text)
            self.assertIn("Sandra", text)
            self.assertNotIn("{", text)

    def test_recognizer_feeds_it_and_keeps_quiet(self):
        r = people.Recognizer()
        r.enabled = r.ready = True
        r.faces, r.on_look, r.hides = FakeFaces(), self.h.look, self.h.hides
        self.h.arm()
        now = time.time()
        for i in range(3):
            r.gallery = FakeGallery([("Sandra", 0.6)])
            r.see(None, [row()], now - 1 + i * 0.5)
        self.assertTrue(self.h.sure(now))
        self.assertEqual(r.note(now), "")
        self.h.happened()
        self.assertIn("Sandra", r.note(now))


class BrainTests(Base):
    """The brain around it, with a made-up robot and voice."""

    def setUp(self):
        super().setUp()
        self.sent, self.said = [], []
        self.voice_works = True

        async def send(payload):
            self.sent.append(payload)
            return True

        async def say(text):
            self.said.append(text)
            if self.voice_works:
                main.robot_speak_done.set()
            return b"\0\0" if self.voice_works else b""

        self.brain = mock.Mock(history=[])
        for name, value in (("first_hello", self.h), ("send_to_robot", send), ("say", say), ("robot_socket", object()),
                            ("brain", self.brain), ("awake_until", 0.0), ("_call_until", 0.0), ("speaker_out", "robot"), ("tracker", None),
                            ("camera_rate", (0.0, "")), ("converse", mock.AsyncMock(return_value=True)),
                            ("robot_speak_done", asyncio.Event())):
            p = mock.patch.object(main, name, value)
            p.start()
            self.addCleanup(p.stop)

    def hear(self, text):
        now = time.time()
        with mock.patch.object(main, "strip_wake_word", lambda t: (t.startswith("hey rocky"), t[10:].strip())):
            asyncio.run(main._handle_heard((text, now, now, now, 1.0)))

    def run_loop(self, seconds=0.6):
        async def go():
            task = asyncio.create_task(main.first_hello_loop())
            await asyncio.sleep(seconds)
            task.cancel()
        asyncio.run(go())

    def test_the_reveal(self):
        with mock.patch.object(main, "first_hello_blocked", mock.AsyncMock(return_value="")):
            self.hear("hey rocky get ready for sandra")
        self.assertTrue(self.h.armed)
        self.assertEqual(self.said, ["Okay! I get ready."])
        self.assertLess(main.awake_until, time.time())          # back to sleep: talk nearby gets no answer
        self.assertEqual(self.sent[-1], {"type": "asleep", "on": True})
        asyncio.run(main.send_camera_rate())                    # but the camera is on
        self.assertEqual(self.sent[-1], {"type": "stream", "on": True, "fps": config.FIRST_HELLO_FPS, "size": "vga",
                                         "ages": True})
        self.said.clear()
        self.run_loop()
        self.assertEqual(self.said, [])                         # nobody there yet
        self.looks(THEM)
        self.run_loop()
        self.assertEqual(self.said, [line for _, line in self.h.lines()])
        self.assertIn({"type": "asleep", "on": False}, self.sent)
        self.assertFalse(self.h.pending)
        self.assertGreater(main.awake_until, time.time() + 30)  # they can answer him
        self.assertEqual(len(self.brain.history), 2)
        self.looks(THEM)
        self.run_loop()
        self.assertEqual(len(self.said), len(self.h.lines()))   # once
        asyncio.run(main.send_camera_rate())
        self.assertEqual(self.sent[-1]["size"], config.CAMERA_STREAM_SIZE)

    def test_arming_forgets_what_was_said_before(self):
        self.brain.history.append({"role": "user", "content": "you are a gift for Sandra, don't tell"})
        self.hear("hey rocky get ready for sandra")
        self.assertEqual(self.brain.history, [])

    def test_no_ordinary_hello_before(self):
        with mock.patch.object(main, "awake_until", time.time() + 60):
            asyncio.run(main.person_arrived("Sandra"))
            main.converse.assert_not_called()
            asyncio.run(main.person_arrived("Alex"))
            main.converse.assert_called_once()

    def test_a_wave_while_watching(self):
        self.h.arm()
        asyncio.run(main.gesture_seen("wave"))
        self.assertEqual(self.said, [])

    def test_on_your_word(self):
        self.h.arm()
        self.hear("hey rocky meet sandra")
        self.assertEqual(len(self.said), len(self.h.lines()))
        self.assertFalse(self.h.pending)
        self.hear("hey rocky meet sandra")                       # from then on, an ordinary question
        main.converse.assert_called_once()

    def test_get_ready_says_so_only_if_he_can(self):
        for why, line in (("", "arm"), ("no pictures from his camera", "not_ready")):
            self.said.clear()
            with mock.patch.object(main, "first_hello_blocked", mock.AsyncMock(return_value=why)), \
                    mock.patch.object(main, "fall_asleep", mock.AsyncMock()):
                self.hear("hey rocky get ready for sandra")
            self.assertEqual(self.h.armed, not why)
            self.assertEqual(self.said, [main.personality.HELLO_LINES[line]])
            self.assertNotIn("sandra", self.said[0].lower())

    def test_what_blocks_him(self):
        r = mock.Mock(enabled=True, ready=True)
        eyes = mock.Mock(frame_at=time.time() + 60)
        check = lambda: asyncio.run(main.first_hello_blocked(wait=0.2))
        with mock.patch.object(main.people, "recognizer", r), mock.patch.object(main, "eyes", eyes):
            r.gallery.names = ["Alex", "Sandra"]
            self.assertEqual(check(), "")
            eyes.frame_at = time.time() - 60
            self.assertIn("camera", check())
            r.gallery.names = ["Alex"]
            self.assertIn("photos", check())
            r.ready = False
            self.assertIn("recognition", check())

    def test_practice_keeps_it(self):
        self.hear("hey rocky practice for sandra")
        self.assertEqual(len(self.said), len(self.h.lines()))
        self.assertTrue(self.h.pending)
        self.assertEqual(self.brain.history, [])

    def test_no_voice_does_not_use_it_up(self):
        self.h.arm()
        self.looks(THEM)
        self.voice_works = False
        self.run_loop()
        self.assertEqual(len(self.said), 1)
        self.assertTrue(self.h.armed)
        self.assertFalse(self.h.sure())                         # waits a little before trying again

    def test_gasps_are_not_questions(self):
        self.h.began()
        now = time.time() + 0.01
        self.h.ended()
        self.h._window = (now - 5, now + 5)
        self.hear("oh my god")
        main.converse.assert_not_called()

    def test_dashboard(self):
        asyncio.run(main._console_command("first_hello", {"do": "arm"}))
        self.assertTrue(self.h.armed and main.console_state()["first_hello"]["armed"])
        self.assertEqual(self.said, [])                         # silent
        asyncio.run(main._console_command("first_hello", {"do": "cancel"}))
        self.assertFalse(self.h.armed)
        with self.assertRaises(ValueError):
            asyncio.run(main._console_command("first_hello", {"do": "x"}))


if __name__ == "__main__":
    unittest.main()
