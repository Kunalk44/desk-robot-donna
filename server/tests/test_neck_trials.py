"""Which turns fail, and why: the order or the motor (brain/neck_trials.py). No hardware, simulated time."""

import asyncio
import contextlib
import io
import unittest
from unittest import mock

from brain import main, neck_trials
from brain.neck_trials import Orders
from tests.test_finder import Person, Sim


class OrdersTests(unittest.TestCase):
    def test_says_whether_the_robot_had_the_order(self):
        for reports, word in (([], "hasn't reported"), ([(98, -95)], "hasn't reported"), ([(103, 95)], "motor"),
                              ([(103, -95)], "didn't arrive"), ([(100.8, 10)], "had the order"), ([(103, -60)], "had the order")):
            orders = Orders()
            for when, pan in reports:
                orders.reported(pan, when)
            self.assertIn(word, orders.verdict(100.0, -95, 95), reports)

    def test_takes_only_angles(self):
        orders = Orders()
        for bad in (None, "95", float("nan"), 1e9):
            orders.reported(bad, 1.0)
        self.assertEqual(len(orders.reports), 0)

    def test_big_turns_get_a_line_in_the_log_with_the_orders_and_the_robots_angle(self):
        for stuck, word in ((None, ": turned;"), (5, "signal, power, motor or gears")):
            sim = Sim([Person(None, 0)], stuck_at=stuck)
            turn = sim.turn

            def turn_and_note(kind, deg):
                sim.tracker.orders.sent(kind, deg, sim.now)
                turn(kind, deg)
            sim.turn = turn_and_note
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                sim.run(3)
                sim.turn("pan", 60)
                sim.tracker.note_pose(pan=60)
                sim.run(1.2)
                sim.tracker.orders.reported(60.0, sim.now)
                sim.run(6)
            line = next(x for x in out.getvalue().splitlines() if "orders:" in x)
            self.assertIn(word, line)
            self.assertIn("pan 60 at +0.0 s", line)
            if stuck:
                self.assertIn("the robot's own angle: 60 at", line)


class Head:
    """A head that turns, or doesn't; its picture is just its angle."""

    def __init__(self, fails=lambda a, b: False, lost=False):
        self.now, self.at, self.own, self.fails, self.lost = 0.0, 0.0, 0.0, fails, lost
        self.orders, self.next = Orders(), 5.0

    async def sleep(self, seconds):
        end = self.now + seconds
        while self.now < end:
            self.now += 0.05
            if self.now >= self.next:
                self.next += 5.0
                self.orders.reported(self.own, self.now)
        await asyncio.sleep(0)

    async def go(self, pan):
        self.orders.sent("pan", pan, self.now)
        failed = self.fails(self.at, pan)
        if not (failed and self.lost):
            self.own = pan
        if not failed:
            self.at = pan
        for _ in range(20):
            await self.sleep(0.1)
        return self.at

    def run(self, rounds=2, **kw):
        def followed(a, b, want):
            return abs((b - a) - want) < 10, b - a
        with mock.patch.object(neck_trials, "followed", followed):
            return asyncio.run(neck_trials.trials(self.go, self.orders, rounds, clock=lambda: self.now, sleep=self.sleep,
                                                  tell=lambda line: None, order=lambda ways: ways, **kw))


class TrialsTests(unittest.TestCase):
    def test_a_good_neck_passes_and_never_leaves_its_range(self):
        head = Head()
        made = head.run()
        self.assertTrue(made and all(t["ok"] for t in made))
        self.assertEqual({t["way"] for t in made}, {"to the start", *neck_trials.WAYS})
        self.assertTrue(all(abs(deg) <= 95 for _, _, deg in head.orders.orders))
        self.assertLess(head.now / 2, 90)                     # a round takes less than that

    def test_tells_a_lost_order_from_a_motor_that_does_nothing(self):
        for lost, word in ((False, "motor"), (True, "didn't arrive")):
            count = [0]

            def now_and_then(a, b):                           # every other big turn to his right
                count[0] += b - a > 90
                return b - a > 90 and count[0] % 2 == 1
            made = Head(now_and_then, lost).run()
            bad = [t for t in made if not t["ok"]]
            self.assertTrue(bad)
            self.assertTrue(all(word in t["why"] for t in bad), bad)
            lines = "\n".join(neck_trials.report(made))
            self.assertRegex(lines, r"all to his left: 0 of \d+ failed")
            self.assertRegex(lines, r"far left to far right in steps: 0 of \d+ failed")

    def test_stops_when_it_goes_on_failing_or_he_is_warm_or_needed(self):
        self.assertLessEqual(len(Head(lambda a, b: a < -50 and b > a).run()), 4)
        for why in ("warm", "stop"):
            head = Head()
            self.assertLess(len(head.run(**{why: lambda: head.now > 20})), 8)

    def test_asked_for_over_the_dashboard(self):
        with mock.patch.object(main, "tracker", None), self.assertRaises(ValueError):
            asyncio.run(main._console_command("neck_trials", {"rounds": 2}))
