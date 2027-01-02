"""He cools himself down: when he says so and rests, what still wakes him meanwhile, and when it's over."""

import asyncio
import time
import types
import unittest
from unittest import mock

from brain import config, main, personality
from brain.cooling import Cooling
from brain.pace import CameraPace

HOT, COOL = config.COOL_HOT_C + 0.7, config.COOL_DONE_C - 0.3


class WhenTests(unittest.TestCase):
    def hot(self, at=1000.0):
        c = Cooling()
        c.reading(HOT, at - 10)
        self.assertEqual(c.reading(HOT, at), "due")
        return c

    def test_one_odd_reading_is_not_enough(self):
        c = Cooling()
        self.assertEqual([c.reading(t, i * 10) for i, t in enumerate((60, 90, 60, 90))], ["", "", "", ""])
        self.assertFalse(c.due)

    def test_warm_first_and_quietly(self):
        c = Cooling()
        self.assertEqual(c.reading(config.COOL_WARM_C, 0), "")
        self.assertTrue(c.warm and not c.due)
        c.reading(config.COOL_WARM_C - 1, 10)
        self.assertTrue(c.warm)                    # no flapping
        c.reading(config.COOL_WARM_C - 3, 20)
        self.assertFalse(c.warm)

    def test_never_into_talk_but_a_tv_only_holds_it_up_for_a_while(self):
        c = self.hot()
        self.assertFalse(c.may_start(1500, talking=True, sound=False, busy=False))
        self.assertFalse(c.may_start(1010, talking=False, sound=True, busy=False))
        self.assertTrue(c.may_start(1010, talking=False, sound=False, busy=False))
        self.assertTrue(c.may_start(1000 + config.COOL_WAIT_S, talking=False, sound=True, busy=False))

    def test_what_he_was_asked_to_watch_goes_on_until_its_urgent(self):
        c = self.hot()
        self.assertFalse(c.may_start(2000, False, False, busy=True))
        c.reading(config.COOL_URGENT_C, 2010)
        self.assertTrue(c.may_start(2010, False, False, busy=True))
        self.assertFalse(c.may_start(2010, True, False, busy=True))

    def test_cooled_by_himself_before_the_pause(self):
        c = self.hot()
        c.reading(config.COOL_HOT_C - 2.5, 1010)
        self.assertFalse(c.due)

    def test_over_when_cool_not_before_its_least_time_nor_never(self):
        c = self.hot()
        c.start(1000)
        self.assertEqual(c.reading(COOL, 1030), "")
        self.assertEqual(c.reading(COOL, 1000 + config.COOL_MIN_S), "done")
        self.assertFalse(c.active)
        c = self.hot()                             # a hot day: he settles above COOL_DONE_C
        c.start(1000)
        self.assertEqual(c.reading(config.COOL_DONE_C + 2, 1500), "")
        self.assertEqual(c.reading(config.COOL_DONE_C + 2, 1000 + config.COOL_MAX_S), "done")
        c = self.hot()                             # his temperature no longer comes
        c.start(1000)
        self.assertFalse(c.stale(1500))
        self.assertTrue(c.stale(1000 + config.COOL_MAX_S))

    def test_the_whole_line_only_once_in_a_while(self):
        c = Cooling()
        t = time.time()
        self.assertEqual([c.announce(t), c.announce(t + 300), c.announce(t + 300 + config.COOL_TELL_AGAIN_S)],
                         ["full", "again", "full"])

    def test_off(self):
        with mock.patch.object(config, "COOL_DOWN", False):
            c = Cooling()
            self.assertEqual([c.reading(90, 0), c.reading(90, 10), c.reading(90, 20)], ["", "", ""])
            self.assertFalse(c.due)

    def test_camera(self):
        p = CameraPace()
        self.assertEqual(p.fps(True, True, 60, resting=True), 0)
        self.assertEqual(p.fps(True, True, 60, resting=True, watching=True), config.CAMERA_FPS_HOT)
        self.assertEqual((p.fps(True, False, 68, warm=True), p.fps(True, True, 68, warm=True)), config.CAMERA_FPS_WARM)


class Base(unittest.TestCase):
    def setUp(self):
        self.sent, self.said = [], []
        self.ears = types.SimpleNamespace(hearing=False, transcribing=False, talking=False, muted=mock.Mock())
        self.ears.muted.is_set.return_value = False

        async def send(payload, sure=False):
            self.sent.append(payload)
            return True

        async def say(text):
            self.said.append(text)
            return b""
        for p in (mock.patch.multiple(
                main, cooling=Cooling(), robot_socket=mock.Mock(), heard=asyncio.Queue(), ears=self.ears, tracker=None,
                finder=None, dancer=None, body=None, thinking=False, _answering=False, _attended_at=0.0, _call_until=0.0,
                _named_at=0.0, _called_at=0.0, _asked_until=0.0, drawing_until=0.0, _chip_logged=(0.0, 0.0),
                awake_until=time.time() + 50, send_to_robot=send, say=say),
                mock.patch("builtins.print")):
            p.start()
            self.addCleanup(p.stop)
        self.addCleanup(setattr, main.watcher, "active", False)

    def heat(self, c=HOT):
        main.chip_reading(c)
        main.chip_reading(c)

    def step(self, at=None):
        asyncio.run(main.cool_step(at or time.time()))


class RestTests(Base):
    def test_he_says_it_and_rests(self):
        self.heat()
        self.step()
        self.assertEqual(self.said, [personality.COOL_LINES["full"]])
        self.assertTrue(main.cooling.active)
        self.assertEqual(main.awake_until, 0.0)
        self.step()
        self.assertEqual(len(self.said), 1)        # once

    def test_not_while_someone_talks_or_he_does(self):
        self.heat()
        for what in ("hearing", "transcribing"):
            setattr(self.ears, what, True)
            self.step()
            setattr(self.ears, what, False)
        for name in ("thinking", "_answering"):
            with mock.patch.object(main, name, True):
                self.step()
        self.ears.muted.is_set.return_value = True
        self.step()
        self.ears.muted.is_set.return_value = False
        self.step()                                # just now: they may be about to go on
        self.assertEqual(self.said, [])
        self.step(time.time() + 4)
        self.assertEqual(len(self.said), 1)

    def test_asleep_he_rests_without_a_word(self):
        main.awake_until = 0.0
        self.heat()
        self.step()
        self.assertEqual(self.said, [])
        self.assertTrue(main.cooling.active)

    def test_called_while_he_says_it_he_stays(self):
        async def say(text):
            main._named_at = time.time() + 0.01
        self.heat()
        main.say = say
        self.step()
        self.assertGreater(main.awake_until, time.time())

    def test_his_name_gets_an_answer_and_then_he_rests_on(self):
        main.cooling.start(time.time())
        main.cooling.last = HOT
        with mock.patch.object(main, "thinking", True):
            self.step()
        self.assertGreater(main.awake_until, time.time() + 40)      # not cut off while he answers
        self.step()
        self.assertLessEqual(main.awake_until, time.time() + config.COOL_AWAKE_S)
        self.ears.hearing = True                   # a TV doesn't keep him up
        main.awake_until = time.time() + 60
        self.step(time.time() + 3 * config.COOL_AWAKE_S)
        self.assertLessEqual(main.awake_until, time.time() + config.COOL_AWAKE_S)
        self.assertIn("one short sentence", main.cooling.prompt())
        self.assertIn("163 degrees Fahrenheit", main.cooling.prompt())

    def test_watching_something_goes_on_until_its_urgent(self):
        main.watcher.active = True
        self.heat()
        self.step()
        self.assertEqual(self.said, [])
        self.heat(config.COOL_URGENT_C)
        self.step()
        self.assertTrue(self.said[0].endswith(personality.COOL_LINES["stops"]))
        self.assertFalse(main.watcher.active)


class NameTests(Base):
    """What he hears while he rests (_handle_heard)."""

    def hear(self, text, c):
        main.cooling.start(time.time())
        main.cooling.last = c
        main.awake_until = 0.0
        now = time.time()
        self.answered = mock.AsyncMock()
        with mock.patch.multiple(main, _answer=self.answered, look_at_tv=mock.AsyncMock(return_value=False),
                                 home_look_first=mock.AsyncMock(), _maybe_a_call=mock.AsyncMock()):
            asyncio.run(main._handle_heard((text, now, now, now, 1.0)))

    def test_answered(self):
        self.hear("Hey Rocky, what time is it?", 70)
        self.answered.assert_awaited_once()

    def test_near_his_limit_only_the_house(self):
        self.hear("Hey Rocky, what time is it?", config.COOL_URGENT_C)
        self.answered.assert_not_awaited()
        self.assertEqual(self.said, [personality.COOL_LINES["too hot"]])
        self.hear("Hey Rocky, turn the lamp off", config.COOL_URGENT_C)
        self.answered.assert_awaited_once()


if __name__ == "__main__":
    unittest.main()
