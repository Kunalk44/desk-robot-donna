"""Leaving his head alone when it doesn't tilt (main.py, neck.py): what still reaches the robot, and how it ends."""

import asyncio
import contextlib
import io
import json
import unittest
from unittest import mock

from brain import config, main, neck
from brain.body import Body
from brain.tracker import Tracker, View


async def no_rest(_):
    pass


class Socket:
    def __init__(self):
        self.got = []

    async def send(self, text):
        self.got.append(json.loads(text))

    def moves(self):
        return [(m["type"], m["deg"]) for m in self.got if m["type"] in ("pan", "tilt")]


class TiltLockTests(unittest.TestCase):
    def setUp(self):
        for name in ("TRACK_PAN_MIN", "TRACK_PAN_MAX"):          # (settings change them, live)
            self.addCleanup(setattr, config, name, getattr(config, name))
        self.socket, self.tracker, self.saved = Socket(), Tracker(None, lambda *a: None), []
        for name, value in {"robot_socket": self.socket, "tracker": self.tracker, "body": None, "finder": None,
                            "dancer": mock.Mock(), "eyes": mock.Mock(tracking_info={}), "awake_until": 0.0,
                            "persist": lambda *a: self.saved.append(a)}.items():
            p = mock.patch.object(main, name, value)
            p.start()
            self.addCleanup(p.stop)

    def send(self, axis, deg):
        return asyncio.run(main.send_to_robot({"type": axis, "deg": deg}))

    def test_nothing_goes_past_the_limits(self):
        self.assertEqual((main.settings.defaults()["vision"]["tilt_up"], main.settings.defaults()["vision"]["tilt_down"]),
                         (config.TRACK_TILT_MAX, -config.TRACK_TILT_MIN))
        for axis, deg in (("tilt", 57), ("tilt", -85), ("pan", 200)):
            self.send(axis, deg)
        self.assertEqual(self.socket.moves(), [("tilt", 40.0), ("tilt", -57.0), ("pan", 95.0)])
        self.socket.got.clear()
        s = main.settings.defaults()
        s["vision"].update(tilt_up=40.0, tilt_down=50.0)
        self.addCleanup(main.apply_settings, main.settings.defaults())
        main.apply_settings(s)
        for deg in (57, -85, 20):
            self.send("tilt", deg)
        self.assertEqual(self.socket.moves(), [("tilt", 40.0), ("tilt", -50.0), ("tilt", 20)])
        self.socket.got.clear()
        s["vision"].update(tilt_up=70.0, tilt_down=85.0)       # more is one setting away
        main.apply_settings(s)
        for deg in (85, -85):
            self.send("tilt", deg)
        self.assertEqual(self.socket.moves(), [("tilt", 70.0), ("tilt", -85.0)])

    def test_asleep_from_high_up_level_once_more(self):
        """The robot centers its head when it goes to sleep, but coming from high up that may not have worked."""
        for start, stays, levels in ((0.0, 0, 1), (35.0, 0, 2), (35.0, 3, 3), (35.0, 9, 3)):
            self.socket.got.clear()
            t = self.tracker = main.tracker = Tracker(None, lambda *a: None)
            t.motion["tilt"].pos = t.motion["tilt"].target = start
            t.view.still, t.view.gray = True, start
            seen = [stays]

            async def sleep(seconds):
                t.view.at = main.time.time() + 9
                seen[0] -= 1

            def drop(before, up, gray):
                self.assertEqual((before, up), (start, start))
                return 0.0 if seen[0] > 0 else up

            async def go():
                with mock.patch.object(main.asyncio, "sleep", sleep), mock.patch.object(t, "drop_seen", drop), \
                        mock.patch.object(main, "watcher", mock.Mock(active=False, reminding=False)), \
                        mock.patch.object(main, "stop_pictionary", mock.AsyncMock()), \
                        mock.patch.object(main, "clear_drawing", mock.AsyncMock()), \
                        mock.patch.object(main, "_dozing", None):
                    await main.fall_asleep()
                    if main._dozing is not None:
                        await main._dozing
            asyncio.run(go())
            self.assertEqual(self.socket.moves().count(("tilt", 0)), levels, (start, stays))

    def asleep_from(self, start=-91.0, age=0.4, fresh=True, lost=0, wakes=False, moving=0.0):
        """What the log says when he goes to sleep. age: of each picture as it arrives."""
        self.socket.got.clear()
        now, out = [1000.0], io.StringIO()
        t = Tracker(None, lambda *a: None)
        t.clock = lambda: now[0]
        t.motion["pan"].t = t.motion["tilt"].t = now[0]
        t.put(start)
        t.same = lambda a, b: abs(a - b) < 2
        t.clearly = lambda a, b, people: (b - a, 0.0)
        t.arrival_in = lambda: Tracker.arrival_in(t, now[0])
        self.slept = t

        def look():
            there = self.socket.moves().count(("pan", 0)) > lost and now[0] - age >= 1000.0 + 0.9 + moving
            t.view = View(t.view.seq + 1, now[0], now[0] >= 1000.0 + moving, gray=0.0 if there else start,
                          taken=now[0] - age)

        real_sleep = asyncio.sleep

        async def sleep(seconds):
            await real_sleep(0)                      # (whoever else is at work gets a turn)
            now[0] += seconds
            if fresh:
                look()                           # (else his camera sends nothing)
            main._wakes += wakes
        look()
        if not fresh:
            t.view.at -= 15

        async def go():
            with mock.patch.object(main, "tracker", t), mock.patch.object(main.asyncio, "sleep", sleep), \
                    mock.patch.object(main, "time", mock.Mock(time=lambda: now[0])), \
                    mock.patch.object(main, "watcher", mock.Mock(active=False, reminding=False)), \
                    mock.patch.object(main, "stop_pictionary", mock.AsyncMock()), \
                    mock.patch.object(main, "clear_drawing", mock.AsyncMock()), \
                    mock.patch.object(main, "send_camera_rate", mock.AsyncMock()), \
                    mock.patch.object(main, "_dozing", None), contextlib.redirect_stdout(out):
                await main.fall_asleep()
                if main._dozing is not None:
                    await main._dozing
        asyncio.run(go())
        return out.getvalue()

    def test_the_log_always_says_how_the_check_ended(self):
        for case, says in (({}, "came back to the middle from about -91\n"),
                           ({"lost": 1}, "from about -91, sent again after 4.5 s of rest"),
                           ({"lost": 9}, "giving up"),
                           ({"start": 5.0}, "near the middle already (5)"),
                           ({"fresh": False}, "can't check that his head comes back from about -91: his last picture is too old"),
                           ({"wakes": True}, "awake again before it was clear")):
            self.assertIn(says, self.asleep_from(**case), case)

    def test_told_to_sleep_he_goes_to_sleep_once(self):
        """2027-01-01, 20:55: doze_loop() put him to sleep a second time while his head was still on its way."""
        asleep = main.fall_asleep

        async def twice():
            await asleep()
            await asyncio.gather(asleep(), asleep())
        with mock.patch.object(main, "fall_asleep", twice):
            said = self.asleep_from()
        self.assertEqual(said.count("first his head back"), 1, said)
        self.assertEqual([m["type"] for m in self.socket.got if m["type"] in ("pan", "asleep")], ["pan", "asleep"])
        self.assertIsNone(self.slept.unsure)

    def test_a_turn_under_way_ends_before_he_looks_where_he_is(self):
        self.assertIn("came back to the middle from about -91\n", self.asleep_from(moving=1.5))

    def test_late_pictures_of_the_old_view_dont_count(self):
        """They arrive after he's back, but were taken before: that's no reason to say that he's stuck."""
        said = self.asleep_from(age=2.0)
        self.assertIn("came back to the middle from about -91\n", said)
        self.assertNotIn("still at", said)
        said = self.asleep_from(age=4.5)
        self.assertIn("no picture shows whether", said)
        self.assertIn("came too late", said)
        self.assertEqual(self.socket.moves().count(("pan", 0)), 3)           # (twice more, to be sure)

    def test_his_head_comes_back_before_he_sleeps(self):
        """2027-01-01: sent to the middle and put to sleep at once, he stayed turned to the sofa."""
        def order():
            return [(m["type"], m.get("deg", m.get("on"))) for m in self.socket.got if m["type"] in ("pan", "asleep")]
        self.asleep_from()
        self.assertEqual(order(), [("pan", 0), ("asleep", True)])
        self.assertIsNone(self.slept.unsure)
        self.asleep_from(lost=1)
        self.assertEqual(order(), [("pan", 0), ("pan", 0), ("asleep", True)])
        for case in ({"lost": 9}, {"fresh": False}):             # still away, or unknown: he sleeps, then tries again
            self.asleep_from(**case)
            again = order()[order().index(("asleep", True)) + 1:]
            self.assertEqual(again, [("pan", 0)] * (1 + len(main.HOME_RESTS) if "lost" in case else 2), case)
            self.assertEqual(round(self.slept.unsure), -91)      # (so he won't learn places by a wrong angle)
        self.assertIn("sent again after 15.0 s of rest", self.asleep_from(lost=4))
        self.assertIsNone(self.slept.unsure)
        self.asleep_from(wakes=True)                             # called meanwhile: he stays awake
        self.assertEqual(order(), [("pan", 0)])
        self.asleep_from(start=5.0)
        self.assertEqual(order(), [("pan", 0), ("asleep", True)])

    def test_back_to_the_middle_to_sleep_is_checked(self):
        """2026-12-30: his neck missed that turn, no one noticed, and he woke up believing he looked straight ahead."""
        for start, lost, sends, wakes_at in ((-60.0, 0, 1, 0.0), (-60.0, 1, 2, 0.0), (-60.0, 9, 6, -60.0), (10.0, 9, 1, 0.0)):
            self.socket.got.clear()
            now = [1000.0]
            t = Tracker(None, lambda *a: None)
            t.clock = lambda: now[0]
            t.motion["pan"].t = t.motion["tilt"].t = now[0]
            t.put(start)
            t.same = lambda a, b: None if a is None or b is None else abs(a - b) < 2
            t.measure = lambda a, b: b - a
            t.clearly = lambda a, b, people: (b - a, 0.0)

            def look():
                tries = self.socket.moves().count(("pan", 0))
                t.view = View(t.view.seq + 1, now[0], True, gray=0.0 if tries > lost else start, taken=now[0] - 0.4)

            async def sleep(seconds):
                now[0] += seconds
                look()
            look()

            async def go():
                with mock.patch.object(main, "tracker", t), mock.patch.object(main.asyncio, "sleep", sleep), \
                        mock.patch.object(main, "time", mock.Mock(time=lambda: now[0])), \
                        mock.patch.object(main, "watcher", mock.Mock(active=False, reminding=False)), \
                        mock.patch.object(main, "stop_pictionary", mock.AsyncMock()), \
                        mock.patch.object(main, "clear_drawing", mock.AsyncMock()), \
                        mock.patch.object(main, "_dozing", None):
                    await main.fall_asleep()
                    if main._dozing is not None:
                        self.assertGreater(main._camera_on_until, now[0])     # (his camera stays on meanwhile)
                        await main._dozing
            asyncio.run(go())
            self.assertEqual(self.socket.moves().count(("pan", 0)), sends, (start, lost))
            self.assertEqual((main._camera_on_until, t.pan), (0.0, 0.0))
            self.assertLess(now[0], 1012 if lost < 9 else 1080)
            t.asleep = False                     # he wakes
            now[0] += 60
            for _ in range(5):                   # (the first pictures after a gap may be old ones)
                now[0] += 0.2
                t.observe([], 480, 640, t.view.gray, now[0], now[0], True)
            self.assertEqual(t.pan, wakes_at, (start, lost))
            self.assertLess(abs(t.motion["pan"].head - wakes_at), 5)     # (the play)

    def test_the_check_says_when_he_came_down_only_the_second_time(self):
        at, tries = [0.0], [0]

        async def go(deg):
            tries[0] += deg == 0.0 and at[0] == 30.0
            if not (deg == 0.0 and at[0] == 30.0 and tries[0] == 1):
                at[0] = deg
            return at[0]
        with mock.patch.object(neck, "moved", lambda a, b: (0.0, b - a)):
            result = asyncio.run(neck.measure_tilt(go, 30.0, 30.0, no_rest))
        self.assertEqual((result["ok"], result["again"]), (True, 1))

    def test_locked_level_once_and_then_nothing(self):
        self.tracker.tilt_locked = True
        asyncio.run(main.tilt_lock(True))
        self.assertEqual(self.socket.moves(), [("tilt", 0.0)])
        self.assertEqual(self.saved, [("rocky", "tilt_locked", True)])
        for axis, deg in (("tilt", 0), ("tilt", 10), ("pan", 20)):
            self.assertFalse(self.send(axis, deg))
        text = asyncio.run(main.look({"direction": "up"}))[0]
        self.assertIn("did not move", text)
        for action in ("head", "center"):
            with self.assertRaises(ValueError):
                asyncio.run(main._console_command(action, {"pan": 5, "tilt": 5}))
        self.assertEqual(self.socket.moves(), [("tilt", 0.0)] * 2)      # (the Center button: level, and only that)

    def test_resting_only_the_tilt_waits(self):
        self.tracker._tilt_rest = self.tracker.clock() + 5
        self.assertFalse(self.send("tilt", 8))
        with self.assertRaises(ValueError):
            asyncio.run(main._console_command("head", {"pan": 5, "tilt": 8}))
        self.assertTrue(self.send("tilt", 0))                  # level always
        self.assertTrue(self.send("pan", 10))
        self.assertEqual(main.eyes.tracking_info, {"tilt": 0, "pan": 10})      # what was really sent

    def gesture(self, tilt=0.0, phrase=("amaze", 2)):
        """He says a catchphrase with his head there: what the robot is sent, and the log."""
        self.tracker.tilt = tilt
        self.tracker.motion["tilt"].set_target(tilt, self.tracker.clock())
        self.socket.got.clear()
        out = io.StringIO()

        async def go():
            b = Body(main.send_to_robot, self.tracker)
            b.allowed, b.why = lambda: not main.head_off(), lambda: main.head_off() or ""
            b.speaking("neutral", mock.Mock(phrases=[1], sounding_for=lambda s: True,
                                            next_phrase=lambda n: (0.0, *phrase) if n == 0 else None))
            await asyncio.sleep(1.3)
            b.quiet()
            await asyncio.sleep(0.1)
        with contextlib.redirect_stdout(out):
            asyncio.run(go())
        return self.socket.moves(), out.getvalue()

    def test_gestures_keep_to_the_limits_the_rest_and_the_lock(self):
        moves, log = self.gesture()
        self.assertEqual(moves, [("tilt", 8.0), ("tilt", 0.0)] * 2)
        moves, log = self.gesture(tilt=36.0)
        self.assertEqual(moves, [("tilt", 28.0), ("tilt", 36.0)] * 2)       # (up there, hops go down)
        moves, log = self.gesture(tilt=-55.0, phrase=("bad", 1))
        self.assertEqual(moves, [("tilt", -57.0), ("tilt", -52.0), ("tilt", -55.0)])
        self.tracker._tilt_rest = self.tracker.clock() + 60
        moves, log = self.gesture()
        self.assertEqual(moves, [])
        self.assertIn("0 of 4 moves (tilt is resting after a failed one)", log)
        self.tracker._tilt_rest = 0.0
        self.tracker.tilt_locked = True
        moves, log = self.gesture()
        self.assertEqual(moves, [])
        self.assertIn("keeping still while he talks: tilt is locked", log)

    def check(self, follows):
        """A tilt check on a head that follows (or doesn't); the pictures are just its angle."""
        at = [0.0]

        def go(axis):
            async def to(deg):
                await main.send_to_robot({"type": axis, "deg": deg})
                self.tracker.note_pose(tilt=deg)
                at[0] = deg if follows else 0.0
                return at[0]
            return to
        self.tracker.checking = True
        with mock.patch.object(main, "_neck_go", go), mock.patch.object(neck, "moved", lambda a, b: (0.0, b - a)), \
                mock.patch.object(neck, "LOOK_AGAIN_S", 0.0):
            asyncio.run(main._neck_task(main.neck_check(30.0, "tilt")))

    def test_a_passed_check_ends_it(self):
        self.tracker.tilt_locked = True
        self.check(True)
        self.assertFalse(self.tracker.tilt_locked or self.tracker.checking)
        self.assertEqual(self.saved, [("rocky", "tilt_locked", False)])
        self.assertTrue(self.send("tilt", 10))

    def test_a_failed_check_stops_at_once_and_locks(self):
        for locked in (True, False):
            self.socket.got.clear()
            self.tracker.tilt_locked = locked
            self.check(False)
            self.assertTrue(self.tracker.tilt_locked)
            self.assertFalse(self.tracker.checking)
            self.assertEqual([d for _, d in self.socket.moves()][:4], [0.0, -15.0, -15.0, 0.0])   # (it looks twice)
            self.assertLessEqual(len(self.socket.moves()), 5)

    def test_measures_how_far_he_can_go_and_come_back(self):
        """The head gets stuck when it's sent past 50 up."""
        at, sent, stuck = [0.0], [], [False]

        async def go(deg):
            sent.append(deg)
            stuck[0] = stuck[0] or deg > 50
            if not stuck[0] or deg > at[0]:
                at[0] = deg
            return at[0]
        with mock.patch.object(neck, "moved", lambda a, b: (0.0, b - a)):
            result = asyncio.run(neck.measure_tilt(go, 85.0, 85.0, no_rest))
        self.assertFalse(result["ok"])
        self.assertEqual(result["down"], 85.0)
        self.assertLess(result["up"], 50)
        self.assertGreater(result["up"], 40)
        self.assertLess(max(sent), 60)                      # it went no further once he didn't come back
        self.assertEqual(sent[-1], 0.0)                     # and level is the last thing it was told

    def test_someone_moving_close_does_not_lock_him(self):
        """An odd reading once: looked at again. Odd all the time, at level: no lock, but no pass either."""
        for odd, ok in ((1, True), (99, False)):
            at, left = [0.0], [odd]

            async def go(deg):
                at[0] = deg
                return deg

            def moved(a, b):
                if a == b == 0.0 and left[0]:
                    left[0] -= 1
                    return (0.0, 9.0)
                return (0.0, b - a)
            with mock.patch.object(neck, "moved", moved):
                result = asyncio.run(neck.measure_tilt(go, 30.0, 30.0, no_rest))
            self.assertEqual(result["ok"], ok)
            self.assertIsNot(result.get("moved"), False)

    def test_recovery_is_slow_small_and_leaves_it_locked(self):
        self.tracker.tilt_locked = self.tracker.checking = True

        def go(axis):
            async def to(deg):
                await main.send_to_robot({"type": axis, "deg": deg})
                self.tracker.note_pose(tilt=deg)
                return deg
            return to

        async def no_wait(_):
            pass
        for moved, moves in ((lambda a, b: (0.0, 0.0), 7), (lambda a, b: (0.0, b - a), 3)):
            self.socket.got.clear()
            self.tracker.checking = True
            with mock.patch.object(main, "_neck_go", go), mock.patch.object(neck, "moved", moved), \
                    mock.patch.object(main.asyncio, "sleep", no_wait):
                asyncio.run(main._neck_task(main.tilt_free()))
            tilts = [d for a, d in self.socket.moves()]
            self.assertEqual(len(tilts), moves)
            self.assertTrue(all(-15 <= d <= 0 for d in tilts))
            speeds = [m["speed"] for m in self.socket.got if m["type"] == "motion"]
            self.assertEqual(speeds, [neck.FREE_SPEED, config.TRACK_TILT_SPEED])
            self.assertTrue(self.tracker.tilt_locked)
            self.assertFalse(self.tracker.checking)

    def test_no_roaming_by_itself_while_locked_or_past_the_setting(self):
        s = main.settings.defaults()
        s["screen"]["idle_screen"] = "roam"
        with mock.patch.object(main, "current_settings", s):
            self.assertEqual(main.robot_settings()["idle"], "clock")      # it goes 42 up, more than he may by default
            p = mock.patch.object(config, "TRACK_TILT_MAX", 45.0)
            p.start()
            self.addCleanup(p.stop)
            self.assertEqual(main.robot_settings()["idle"], "roam")
            self.tracker.tilt_locked = True
            self.assertEqual(main.robot_settings()["idle"], "clock")


if __name__ == "__main__":
    unittest.main()
