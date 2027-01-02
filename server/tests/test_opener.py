"""Openers (brain/opener.py): a two-second look starts a conversation, and everything that holds him back."""

import asyncio
import contextlib
import datetime
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from brain import config, main, memory, opener, people, settings
from brain.first_hello import FirstHello
from brain.opener import Opener, at_night, gaze, idea_for, name_at
from tests.test_one_voice import Robot

T = 1_000_000.0


def stare(o, start, seconds, fps=5, looking=True):
    n = int(seconds * fps) + 1
    for i in range(n):
        o.look(looking if isinstance(looking, bool) else looking(i), start + i / fps)
    return start + (n - 1) / fps


class LookTests(unittest.TestCase):
    def test_two_seconds_and_not_less(self):
        o = Opener()
        self.assertFalse(o.ready(stare(o, T, 1.6)))
        self.assertTrue(o.ready(stare(o, T + 1.8, 0.4)))

    def test_a_blink_is_fine_a_glance_around_is_not(self):
        o = Opener()
        self.assertTrue(o.ready(stare(o, T, 2.4, looking=lambda i: i != 5)))
        o = Opener()
        self.assertFalse(o.ready(stare(o, T, 4, looking=lambda i: i % 2 == 0)))

    def test_looked_away(self):
        o = Opener()
        t = stare(o, T, 1.6)
        t = stare(o, t + 0.2, 1.4, looking=False)
        self.assertFalse(o.ready(stare(o, t + 0.2, 1.0)))

    def test_slow_pictures(self):
        o = Opener()
        self.assertTrue(o.ready(stare(o, T, 2.5, fps=2)))


class HoldBackTests(unittest.TestCase):
    def opened(self, o, t):
        o.began(t)
        o.ended(t + 3)
        return t + 3

    def test_quiet_after_talk(self):
        o = Opener()
        o.sound(T)
        self.assertFalse(o.ready(stare(o, T + 5, 3)))
        self.assertTrue(o.ready(stare(o, T + 40, 3)))

    def test_five_minutes_after_a_talk_with_him(self):
        o = Opener()
        o.talking(T)                                        # (he can't tell with whom, so nothing to go on with)
        self.assertFalse(o.ready(stare(o, T + 100, 3)))
        self.assertFalse(o.ready(stare(o, T + 290, 3)))
        self.assertFalse(o.peek(T + 290, 60.0))             # nor does he look
        self.assertTrue(o.ready(stare(o, T + 302, 3)))

    def test_sooner_only_to_go_on_with_that_talk(self):
        def ready(looking, after, stranger=0.0):
            o = Opener()
            o.talked(T, "Ann")
            for i in range(12):
                o.look(True, T + after + i / 5, looking)
            with mock.patch.object(people.recognizer, "strangers_at", stranger):
                yes = o.ready(T + after + 2.2)
                return yes, yes and "minutes ago" in o.began(T + after + 2.2)
        self.assertEqual(ready("Ann", 41), (False, False))     # she was waiting for more of the story
        self.assertEqual(ready("Ann", 95), (True, True))
        self.assertEqual(ready("Ben", 95), (False, False))     # not his talk
        self.assertEqual(ready("", 95), (False, False))
        self.assertEqual(ready("Ann", 95, T + 95), (False, False))   # someone he doesn't know is near

    def test_gap_doubles_until_answered(self):
        o = Opener()
        t = self.opened(o, T)
        for gap in (600, 1200, 2400, 4800, 7200, 7200):
            if gap == 600:
                o.heard(t + 5, by_name=False)            # answered: the normal gap
            stare(o, t + 50, 2, looking=False)
            self.assertFalse(o.ready(stare(o, t + gap - 10, 3)), gap)
            stare(o, t + gap, 2, looking=False)
            now = stare(o, t + gap + 3, 3)
            self.assertTrue(o.ready(now), gap)
            t = self.opened(o, now)

    def test_look_away_first(self):
        o = Opener()
        t = self.opened(o, T)
        o.heard(t + 5, by_name=False)
        self.assertFalse(o.ready(stare(o, t + 700, 5)))   # still the same stare, seen after a camera pause
        t = stare(o, t + 706, 1, looking=False)
        self.assertTrue(o.ready(stare(o, t + 0.2, 3)))

    def test_told_to_be_quiet(self):
        o = Opener()
        o.hush(T)
        self.assertFalse(o.ready(stare(o, T + 3000, 3)))
        self.assertTrue(o.ready(stare(o, T + 3700, 3)))

    def test_told_to_sleep_until_his_name(self):
        o = Opener()
        o.hush(T, float("inf"))
        self.assertFalse(o.ready(stare(o, T + 90000, 3)))
        o.heard(T + 90010, by_name=True)
        self.assertTrue(o.ready(stare(o, T + 90400, 3)))

    def test_night(self):
        s = settings.defaults()["screen"]
        at = lambda h, m=0: datetime.datetime(2026, 12, 30, h, m).timestamp()
        self.assertEqual([at_night(s, at(*x)) for x in ((23,), (2,), (6, 59), (7,), (15,), (22, 59))],
                         [True, True, True, False, False, False])


class PeekTests(unittest.TestCase):
    def share(self, o, start, temp=60.0, seconds=120):
        ticks = [start + i / 4 for i in range(seconds * 4)]
        return sum(o.peek(t, temp) for t in ticks) / len(ticks)

    def test_a_little_of_the_time(self):
        self.assertAlmostEqual(self.share(Opener(), T), opener.PEEK_FOR / opener.PEEK_EVERY, places=2)

    def test_stays_on_while_someone_looks_back_but_not_forever(self):
        o = Opener()
        t0 = (T // opener.PEEK_EVERY) * opener.PEEK_EVERY
        on = []
        for i in range(48):
            t = t0 + i / 4
            on.append(o.peek(t, 60.0))
            if on[-1]:
                o.look(True, t)
        self.assertGreaterEqual(sum(on) / 4, 3)
        self.assertLessEqual(sum(on) / 4, opener.PEEK_MOST + 1)

    def test_never_when_warm_or_resting(self):
        o = Opener()
        self.assertEqual(self.share(o, T, temp=None), 0)    # no thermometer, no peeking
        self.assertEqual(self.share(o, T, temp=71), 0)
        self.assertEqual(self.share(o, T, temp=68), 0)      # not until he has cooled down
        self.assertGreater(self.share(o, T, temp=66), 0)
        o.hush(T)
        self.assertEqual(self.share(o, T), 0)


class GazeTests(unittest.TestCase):
    @staticmethod
    def turned(yaw, pitch=0.0):
        a, b = np.radians(yaw), np.radians(pitch)
        m = np.eye(4)
        m[:3, 2] = [np.sin(a) * np.cos(b), np.sin(b), np.cos(a) * np.cos(b)]
        return m

    def test_head_and_eyes_add_up(self):
        self.assertAlmostEqual(gaze(self.turned(20, -10), {}, True)[0], 20)
        self.assertAlmostEqual(gaze(self.turned(20, -10), {}, True)[1], -10)
        back = {"eyeLookInLeft": 0.6, "eyeLookOutRight": 0.6, "eyeLookUpLeft": 0.3, "eyeLookUpRight": 0.3}
        yaw, pitch = gaze(self.turned(20, -10), back, True)     # head turned away, eyes back on him
        self.assertLess(abs(yaw), 3)
        self.assertLess(abs(pitch), 3)
        self.assertAlmostEqual(gaze(self.turned(20), back, False)[0], 20)   # too far off to trust the eyes

    def test_looking_near_him_is_not_looking_at_him(self):
        for yaw, pitch, side, at in ((0, 0, 0, True), (7, -6, 0, True), (-12, -6, 0, False), (9, 9, 0, False),
                                     (8, 0, 0.1, True), (8, 0, 0.9, False), (5, 3, 1.0, True)):
            self.assertEqual(opener.at_him(yaw, pitch, side), at, (yaw, pitch, side))

    def test_nobody_there(self):
        self.assertIsNone(opener.Gaze().looking(np.zeros((640, 480, 3), np.uint8), None))


class MainTests(unittest.TestCase):
    """Wired up: opener_loop, the camera, and what you say, with the robot, the model and his voice faked."""

    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.sent, self.said, self.asked = [], [], []

        async def send(payload):
            self.sent.append(payload)
            return True

        async def say(text):
            self.said.append(text)
            return b"x"

        async def converse(q, *a, **k):
            self.asked.append(q)
            return True

        day = settings.defaults()
        day["screen"].update(night_start="00:00", night_end="00:00")   # no night: the tests run at any hour
        self.o = Opener()
        self.save = mock.Mock()
        for name, value in dict(opener=self.o, first_hello=FirstHello(""), robot_socket=object(), ears=None,
                                send_to_robot=send, say=say, converse=converse, awake_until=time.time() + 60,
                                current_settings=day, persist=self.save, thinking=False, drawing_until=0.0,
                                camera_rate=(0.0, ""), heard=None, finder=None, tracker=None, body=None,
                                perception=None, _hello=None, _greeted_at=0.0, _call_until=0.0, _called_at=0.0, _named_at=0.0,
                                _answering=False, _naming=None, update_offer=main.updates.Offer()).items():
            self.patch(mock.patch.object(main, name, value))
        for name, value in dict(OPENERS=True, OPENERS_ASLEEP=False, PERCEPTION=True, HUMAN_NAME="Ben").items():
            self.patch(mock.patch.object(config, name, value))
        self.patch(mock.patch.object(people, "PEOPLE_DIR", Path(self.dir.name)))
        self.patch(mock.patch.object(main.eyes, "temperature", 60.0))
        self.patch(mock.patch.object(main.music.controller, "is_playing", lambda: self.music))
        self.patch(mock.patch.object(people.recognizer, "strangers_at", 0.0))
        self.music = False
        self.patch(mock.patch("builtins.print"))

    def patch(self, p):
        p.start()
        self.addCleanup(p.stop)

    def run_loop(self):
        async def go():
            with contextlib.suppress(asyncio.TimeoutError):
                await asyncio.wait_for(main.opener_loop(), 0.6)
        stare(self.o, time.time() - 2.4, 2.4)
        asyncio.run(go())

    def hear(self, text):
        now = time.time()
        asyncio.run(main._handle_heard((text, now, now, now, 1.0)))

    def test_he_starts(self):
        self.run_loop()
        self.assertEqual(len(self.asked), 1)      # once, though the look goes on
        self.assertIn("start the conversation", self.asked[0])

    def test_what_he_is_told_does_not_ask_for_a_sharp_picture(self):
        for idea in [*opener.IDEAS, opener.TOPIC, opener.FOLLOW_UP, opener.LIKE, opener.NEW, opener.STRANGER]:
            for names in ([], ["Ben"]):
                self.assertFalse(main.wants_camera(opener.note(idea, names)), idea)

    def test_a_pause_after_a_story_is_no_invitation(self):
        with mock.patch.object(main, "speaking_now", lambda: True):
            self.run_loop()                        # he's telling it
        self.o._sound_at -= 41
        self.o._talk_at -= 41
        self.run_loop()
        self.assertEqual(self.asked, [])
        self.o._talk_at -= 300
        self.run_loop()
        self.assertEqual(len(self.asked), 1)

    def test_never_before_the_first_hello(self):
        for armed in (False, True):
            main.first_hello = FirstHello("Ann")
            if armed:
                main.first_hello.arm()
            config.OPENERS_ASLEEP = True
            for main.awake_until in (time.time() + 60, 0.0):
                self.run_loop()
                self.assertFalse(main.opener_allowed())
                main.camera_rate = (0.0, "")
                asyncio.run(main.send_camera_rate())
                self.assertNotEqual(self.sent[-1]["fps"], opener.PEEK_FPS)
        self.assertEqual(self.asked, [])
        main.first_hello.happened()
        self.run_loop()
        self.assertEqual(len(self.asked), 1)

    def test_not_while_busy_or_off(self):
        busy = [mock.patch.object(main.focus, "active", True), mock.patch.object(main.watcher, "active", True),
                mock.patch.object(main, "game", mock.Mock(playing=True)), mock.patch.object(main, "thinking", True),
                mock.patch.object(main, "robot_socket", None), mock.patch.object(config, "OPENERS", False),
                mock.patch.object(main.camera_pace, "hot", True), mock.patch.object(main, "speaking_now", lambda: True),
                mock.patch.object(main, "ears", mock.Mock(hearing=True)),
                mock.patch.object(main, "_answering", True), mock.patch.object(main, "_naming", (None, time.time() + 20)),
                mock.patch.object(main, "_call_until", time.time() + 9), mock.patch.object(main, "_named_at", time.time()),
                mock.patch.object(main, "finder", mock.Mock(active=True)),
                mock.patch.object(main, "tracker", mock.Mock(walking=True, judging=True)),
                mock.patch.object(main.eyes, "temperature", 74.0), mock.patch.object(self, "music", True),
                mock.patch.object(main, "at_night", lambda s: True)]
        for p in busy:
            with p:
                self.run_loop()
            self.assertEqual(self.asked, [], p.attribute)
            self.o._sound_at = self.o._talk_at = 0.0

    def test_asleep_only_if_allowed(self):
        main.awake_until = 0.0
        self.run_loop()
        self.assertEqual(self.asked, [])
        config.OPENERS_ASLEEP = True
        self.run_loop()
        self.assertEqual(len(self.asked), 1)
        self.assertIn({"type": "asleep", "on": False}, self.sent)
        self.assertLess(main.awake_until, time.time() + opener.LISTEN_S + 1)   # and soon back to sleep

    def test_up_past_his_time_because_he_faces_someone(self):
        """He stays up while facing someone he knows (facing_someone), though he'd need his name to answer: a look
        works then too, also with the peeks off, and he listens as long as ever."""
        main.awake_until = time.time() - 5
        main.tracker = mock.Mock(attending=True, tracking=True, walking=False, judging=True, known_at=time.time())
        self.run_loop()
        self.assertEqual(len(self.asked), 1)
        self.assertGreater(main.awake_until, time.time() + opener.LISTEN_S + 5)

    def test_he_waits_while_following_a_walk(self):
        main.tracker = mock.Mock(attending=True, tracking=True, walking=True, judging=True, known_at=time.time())
        self.run_loop()
        self.assertEqual(self.asked, [])
        main.tracker.walking = False
        self.run_loop()
        self.assertEqual(len(self.asked), 1)

    def test_peeking_is_off_until_switched_on(self):
        self.assertFalse(settings.defaults()["rocky"]["openers_asleep"])

    def test_asleep_the_camera_only_peeks(self):
        main.awake_until = 0.0
        for allowed, wanted in ((False, 0), (True, opener.PEEK_FPS)):
            config.OPENERS_ASLEEP = allowed
            with mock.patch.object(self.o, "peek", return_value=True):
                asyncio.run(main.send_camera_rate())
            self.assertEqual((self.sent[-1]["fps"], self.sent[-1]["on"]), (wanted, wanted > 0))

    def test_told_to_be_quiet(self):
        self.hear("Can you be quiet please")
        self.o._sound_at = self.o._talk_at = 0.0
        self.run_loop()
        self.assertEqual(len(self.asked), 0)       # no answer to that either

    def test_switching_by_voice(self):
        self.hear("Hey Rocky, stop starting conversations.")
        self.assertFalse(config.OPENERS)
        self.save.assert_called_with("rocky", "openers", False)
        self.hear("Hey Rocky, you can start conversations.")
        self.assertTrue(config.OPENERS)
        self.assertEqual(len(self.said), 2)
        self.assertEqual(self.asked, [])

    def test_talk_nearby_holds_him_back(self):
        main.awake_until = 0.0
        self.hear("so I told her about the meeting")   # not to him
        config.OPENERS_ASLEEP = True
        self.run_loop()
        self.assertEqual(self.asked, [])

    def test_an_update_he_offered_comes_first(self):
        main.update_offer.make("abc")
        self.run_loop()
        self.assertEqual(self.asked, [])

    def test_an_answer_keeps_him_up_without_his_name(self):
        main.awake_until = 0.0
        config.OPENERS_ASLEEP = True
        self.run_loop()
        self.hear("the printer again")
        self.assertGreater(main.awake_until, time.time() + config.AWAKE_SECONDS - 2)
        self.assertEqual(self.o.misses, 0)
        main.awake_until = time.time() + 5
        self.hear("somebody on the radio")            # the answer was given: this one needs his name
        self.assertLess(main.awake_until, time.time() + 6)

    def test_put_to_sleep_meanwhile_he_stays_asleep(self):
        async def converse(q, *a, **k):
            main.times_put_to_sleep += 1
            main.awake_until = 0.0
            return True
        main.awake_until = 0.0
        config.OPENERS_ASLEEP = True
        with mock.patch.object(main, "converse", converse), mock.patch.object(main, "times_put_to_sleep", 0):
            self.run_loop()
            self.assertEqual(main.awake_until, 0.0)

    def test_who_is_looking(self):
        known = people.recognizer
        now = time.time()
        with mock.patch.object(known, "labels", [((100, 100, 60, 80), "Ann"), ((300, 100, 60, 80), "?")]), \
                mock.patch.object(known, "_last_look", now):
            main.on_gaze(((130.0, 140.0), 0.12), now)
            self.assertEqual(self.o.who(), ["Ann"])
            main.on_gaze(((330.0, 140.0), 0.12), now + 3)
            self.assertEqual(self.o.who(), [])
            main.on_gaze(None, now + 3.2)


class ProfileTests(unittest.TestCase):
    """What he opens with, by who it is."""

    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.m = memory.Memory(Path(self.dir.name))
        for p in (mock.patch.object(memory, "store", self.m), mock.patch.object(memory, "ENABLED", True),
                  mock.patch.object(people, "PEOPLE_DIR", Path(self.dir.name)),
                  mock.patch.object(people.recognizer, "strangers_at", 0.0)):
            p.start()
            self.addCleanup(p.stop)
        self.m.seed({"ann": {"name": "Ann", "human": False, "home": True, "relation": "wife"},
                     "cal": {"name": "Cal", "human": False, "home": False, "relation": "brother"}}, now=T)

    def test_a_follow_up_then_a_like_each_once(self):
        self.m.add("Ann likes tulips", "Ann", kind="like", now=T)
        self.m.add("Ann has a recital on Friday", "Ann", kind="follow_up", now=T)
        self.m.add("Ann plans a surprise", "Ann", private=True, kind="follow_up", now=T)
        raised = set()
        got = [idea_for(["Ann"], False, raised, T + 60) for _ in range(3)]
        self.assertIn("recital", got[0])
        self.assertIn("tulips", got[1])
        self.assertIsNone(got[2])                     # the private one stays private

    def test_nothing_personal_around_others(self):
        self.m.add("Ann likes tulips", "Ann", kind="like", now=T)
        self.assertIsNone(idea_for(["Ann"], True, set(), T))
        self.assertIsNone(idea_for(["Ann", "Cal"], False, set(), T))

    def test_picks_up_the_last_talk_with_that_person(self):
        self.m.add("Ann likes tulips", "Ann", kind="like", now=T)

        def opens(talked_with, looking, after=360.0, stranger=0.0):
            o = Opener()
            o.talked(T, talked_with)
            for i in range(12):
                o.look(True, T + after + i / 5, looking)
            with mock.patch.object(people.recognizer, "strangers_at", stranger):
                return o, o.began(T + after + 3)
        o, said = opens("Ann", "Ann")
        self.assertIn("about 6 minutes ago", said)
        self.assertNotIn("tulips", said)
        self.assertNotIn("minutes ago", o.began(T + 1000))          # once
        for case in (("Ben", "Ann"), ("", "Ann"), ("Ann", "Ben"), ("", ""), ("Ann", "Ann", 2000),
                     ("Ann", "Ann", 360, T + 360)):                 # someone else's talk, too long ago, or a stranger near
            self.assertNotIn("minutes ago", opens(*case)[1], case)

    def test_family_he_has_not_talked_with(self):
        self.assertEqual(idea_for(["Cal"], False, set(), T), opener.NEW)

    def test_by_name(self):
        o = Opener()
        for i in range(12):
            o.look(True, T + i / 5, "Ann" if i % 2 else "", 0.09)   # recognized in half the pictures
        self.assertTrue(o.ready(T + 11 / 5))
        self.assertIn("Ann", o.began(T + 3))

    def test_a_stranger_only_up_close_and_never_asked_who_they_are(self):
        for width, talks in ((0.07, False), (0.12, True)):
            o = Opener()
            for i in range(12):
                o.look(True, T + i / 5, "", width)
            self.assertEqual(o.ready(T + 11 / 5), talks)
        said = o.began(T + 3)
        self.assertIn("Someone turned to you", said)
        self.assertIn("Don't ask for their name", said)

    def test_name_at(self):
        labels = [((100, 100, 50, 50), "Ann"), ((200, 100, 50, 50), "?")]
        self.assertEqual([name_at(p, labels) for p in ((120, 120), (220, 120), (400, 120))], ["Ann", "", ""])


class OneVoiceTests(unittest.TestCase):
    """The real converse() and the real voice loop: his opener and your question never overlap."""

    def run_it(self, when):
        robot, o = Robot(), Opener()

        def think_and_speak(reply, question, *a):
            async def later():
                await asyncio.sleep(0.2)
                if reply.cancel.is_set():
                    return
                reply.spoken.append(question)
                for _ in range(5):
                    reply.audio.put((b"A" if question.startswith("(") else b"B") * 3200)
                reply.audio.put(None)
            asyncio.ensure_future(later())

        async def hand():
            opening = asyncio.create_task(main.open_conversation())
            while main.talking_reply is None or len(robot.got) < 1:
                await asyncio.sleep(0.001)
            await main.gesture_seen("stop")
            await opening
            self.assertTrue(o._waiting)              # nobody answered: a longer wait before the next

        async def run():
            if when == "hand":
                return await hand()
            main.heard = asyncio.Queue()
            loop = asyncio.create_task(main.voice_loop())
            opening = asyncio.create_task(main.open_conversation())
            if when == "before":
                await asyncio.sleep(0.05)
            else:
                while main._hello_reply is None or not main._hello_reply.speaking:
                    await asyncio.sleep(0.001)
            now = time.time()
            main.heard.put_nowait(("Hey Rocky, where is your home?", now, now, now, 1.0))
            await opening
            await asyncio.sleep(0.1)
            while main._answering:
                await asyncio.sleep(0.02)
            loop.cancel()

        with mock.patch.multiple(main, opener=o, robot_socket=robot, heard=None, ears=None, brain=mock.Mock(emotion="happy"),
                                 awake_until=0.0, _greeted_at=0.0, _call_until=0.0, _called_at=0.0, _named_at=0.0,
                                 finder=None, tracker=None, body=None, perception=None, thinking=False,
                                 best_picture=mock.AsyncMock(return_value=None), speaker_out="robot"), \
                mock.patch.object(main.SpokenReply, "think_and_speak", think_and_speak), \
                mock.patch.object(main.memory.notebook, "heard"), mock.patch("builtins.print"):
            asyncio.run(asyncio.wait_for(run(), 15))
            if when != "hand":
                self.assertGreater(main.awake_until, time.time() + 30)   # the question keeps him up, not LISTEN_S
        return b"".join(robot.got)

    def test_a_question_drops_an_opener_not_yet_heard(self):
        self.assertEqual(self.run_it("before"), b"BBBBB")

    def test_a_raised_hand_stops_an_opener(self):
        self.assertLess(len(self.run_it("hand")), 5)

    def test_an_opener_being_said_is_finished_first(self):
        self.assertEqual(self.run_it("during"), b"AAAAABBBBB")


if __name__ == "__main__":
    unittest.main()
