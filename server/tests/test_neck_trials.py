"""Which turns fail, and why: the order or the motor (brain/neck_trials.py). No hardware, simulated time."""

import asyncio
import contextlib
import io
import types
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
        for stuck, word in ((None, ": turned ("), (5, "signal, power, motor or gears")):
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


class RestTests(unittest.TestCase):
    def test_the_motor_is_off_for_three_seconds_before_the_second_try(self):
        """It was sent back first and held there: after a big turn hardly a second was left (2027-01-01, 19:35)."""
        sim = Sim([Person(None, 0)], stuck_at=5)
        with contextlib.redirect_stdout(io.StringIO()):
            sim.run(3)
            sim.tracker.note_pose(pan=-95)
            sim.turn("pan", -95)
            sim.stuck_at = None
            sim.run(8)
            sim.tracker.fails, sim.tracker.stuck_until = [], 0.0
            sim.real["pan"].head = -87.0
            stays = mock.patch.object(Sim, "head", lambda self, axis="pan": -87.0 if axis == "pan" else 0.0)
            with stays:
                sim.turn("pan", 95)
                sim.tracker.note_pose(pan=95)
                sim.run(20)
        moves = [(at, deg) for at, kind, deg in sim.sent if kind == "pan"]
        back = next(at for at, deg in moves[2:] if deg < -80)
        again = next(at for at, deg in moves if at > back and deg > 90)
        self.assertGreater(again - back, 1.6 + 1.5 + 3.0)
        self.assertLess(again - back, 7.5)


class OldPicturesTests(unittest.TestCase):
    """The robot says how old a picture was when it sent it, not how long the WiFi then held it back."""

    def turn(self, held, stuck=None, proof=True):
        sim = Sim([], lag=held, stuck_at=stuck)
        t, answers = sim.tracker, []
        observe = t.observe

        def dated(boxes, w, h, gray, now, seen_at, looked, img=None):
            while answers and now >= answers[0] + held:
                t.proof = (answers.pop(0), now)
            return observe(boxes, w, h, gray, now, seen_at, looked, img, taken_at=now - 0.1)
        t.observe = dated
        t.ask_proof = (lambda: answers.append(sim.now)) if proof else None
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            sim.run(held + 3)
            sim.turn("pan", 60)
            t.note_pose(pan=60)
            sim.run(12)
        return len(t.fails), out.getvalue()

    def test_old_pictures_are_no_proof_that_he_did_not_turn(self):
        self.assertEqual(self.turn(4.0, proof=False)[0], 1)          # (what would happen without it)
        fails, said = self.turn(4.0)
        self.assertEqual(fails, 0, said)
        self.assertEqual(self.turn(0.2)[0], 0)

    def test_an_order_that_comes_late_is_no_failure(self):
        """The WiFi can hold up the order, too: then the first pictures show him where he was, or on his way."""
        sim = Sim([], lag=0.2)
        t, answers, orders = sim.tracker, [], []
        observe, held = t.observe, 3.0

        def dated(boxes, w, h, gray, now, seen_at, looked, img=None):
            while orders and now >= orders[0]:
                orders.pop(0)
                sim.turn("pan", 60)
            while answers and now >= answers[0] + held:
                t.proof = (answers.pop(0), now)
            return observe(boxes, w, h, gray, now, seen_at, looked, img, taken_at=now - 0.1)
        t.observe, t.ask_proof = dated, lambda: answers.append(sim.now)
        with contextlib.redirect_stdout(io.StringIO()):
            sim.run(3)
            orders.append(sim.now + held)
            t.note_pose(pan=60)
            sim.run(12)
        self.assertEqual(t.fails, [])

    def test_if_the_room_says_he_is_there_it_is_no_failure(self):
        for where, fails in ((56.0, 0), (2.0, 1), (None, 1)):
            sim = Sim([], stuck_at=5)
            sim.tracker.where = lambda gray: where
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                sim.run(3)
                sim.turn("pan", 60)
                sim.tracker.note_pose(pan=60)
                sim.run(5)
            self.assertEqual(len(sim.tracker.fails), fails, out.getvalue())

    def test_a_head_that_stays_is_still_noticed(self):
        for held in (0.2, 1.5):
            self.assertGreaterEqual(self.turn(held, stuck=5)[0], 1, held)


class FreshLookTests(unittest.TestCase):
    def test_only_pictures_sent_after_the_answer_count(self):
        t = mock.Mock(proof=(0.0, 0.0), view=mock.Mock(still=True, gray="old"))
        t.view.at = t.view.taken = main.time.time() - 1

        async def go():
            async def ping():
                async def answer():
                    await asyncio.sleep(0.1)
                    asyncio.get_running_loop().call_later(0.1, new)
                return asyncio.ensure_future(answer())

            def new():
                t.view = mock.Mock(still=True, gray="new", at=main.time.time(), taken=main.time.time() - 0.05)
            with mock.patch.object(main, "tracker", t), mock.patch.object(main, "robot_socket", mock.Mock(ping=ping)):
                return await main._fresh_look()
        self.assertEqual(asyncio.run(go()), "new")
        with mock.patch.object(main, "robot_socket", None):
            self.assertIsNone(asyncio.run(main._fresh_look()))


class NameTests(unittest.TestCase):
    def test_his_name_again_and_again_still_leaves_the_motor_its_break(self):
        """Each time after a failure its signal is off for 3 s, however often he's called."""
        sim = Sim([], stuck_at=5)
        t, f = sim.tracker, sim.finder
        f.memory.last["Alex"] = (80.0, 15.0, sim.now)
        with contextlib.redirect_stdout(io.StringIO()):
            sim.run(3)
            for _ in range(6):
                t.called()
                sim.find()
        tries = [at for at, kind, deg in sim.sent if kind == "pan" and abs(deg) > 30]
        backs = [(at, deg) for at, kind, deg in sim.sent if kind == "pan" and abs(deg) <= 30]
        self.assertGreater(len(tries), 4)
        for at in tries[1:]:
            back, deg = max(b for b in backs if b[0] < at)
            self.assertGreater(at - back, (84 - deg) / 150 + 150 / 450 + 1.5 + 2.95, sim.sent)

    def test_told_to_turn_waits_for_it(self):
        t = types.SimpleNamespace(stuck_until=main.time.time() + 0.3, pan=0.0, tilt=0.0, asleep=False,
                                  called=lambda: True, note_pose=lambda **kw: None)
        sent = []

        async def send(message):
            sent.append(main.time.time())

        async def worked(turned):
            return ""
        with mock.patch.object(main, "tracker", t), mock.patch.object(main, "send_to_robot", send), \
                mock.patch.object(main, "head_held", True), mock.patch.object(main, "_told", 1), \
                mock.patch.object(main, "body", None), mock.patch.object(main, "_turn_failed", worked), \
                mock.patch.object(main, "head_off", lambda: None), \
                mock.patch.object(main, "watcher", mock.Mock(active=False)):
            asyncio.run(main._turn_as_told(1, -75.0, None, False))
        self.assertEqual(len(sent), 1)
        self.assertGreaterEqual(sent[0], t.stuck_until - 0.01)


class NeverCameBackTests(unittest.TestCase):
    """2027-01-01, 19:47: he slept with his head still at the far left, no picture showed it, and he woke believing that he
    looked ahead. Sent to the far left, nothing moved: "the head didn't turn", and he recognized nobody."""

    def asleep_at_the_far_left(self, people, tells):
        sim = Sim(people)
        with contextlib.redirect_stdout(io.StringIO()):
            sim.turn("pan", -95)
            sim.tracker.note_pose(pan=-95)
            sim.run(4)
        t = sim.tracker
        before, start = t.view.gray, t.motion["pan"].head
        t.put(0.0)
        t.unsure, t.home_from = start, (before, start) if tells else None
        return sim

    def test_finds_out_where_his_head_is(self):
        for tells in (True, False):
            sim = self.asleep_at_the_far_left([Person("Alex", -60)] if tells else [Person("Alex", -95)], tells)
            sim.finder.memory.last["Alex"] = (-95.0, 15.0, sim.now - 300)
            found, _ = sim.find()
            self.assertEqual(found, "Alex", tells)
            self.assertEqual(sim.tracker.fails, [], tells)
            self.assertIsNone(sim.tracker.unsure, tells)
            self.assertLess(abs(sim.tracker.motion["pan"].head - sim.head()), 8, tells)

    def test_nor_if_he_did_come_back_after_all(self):
        sim = self.asleep_at_the_far_left([Person("Alex", 20)], False)
        with contextlib.redirect_stdout(io.StringIO()):
            sim.turn("pan", 0)
            sim.run(3)
        found, took = sim.find()
        self.assertEqual(found, "Alex")
        self.assertLess(took, 9)
        self.assertLess(abs(sim.tracker.motion["pan"].head - sim.head()), 8)

    def test_told_to_turn_there_he_is_there_already(self):
        sim = self.asleep_at_the_far_left([], False)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            sim.run(2)
            sim.tracker._seen_it = True
            sim.turn("pan", -95)
            sim.tracker.note_pose(pan=-95)
            sim.run(7)
        self.assertIn("he was at about -91 already", out.getvalue())
        self.assertEqual((sim.tracker.fails, sim.tracker.pan, sim.tracker.unsure), ([], -95, None))


class TrialsTests(unittest.TestCase):
    def test_a_good_neck_passes_and_never_leaves_its_range(self):
        head = Head()
        made = head.run()
        self.assertTrue(made and all(t["ok"] for t in made))
        self.assertEqual({t["way"] for t in made}, {"to the start", *neck_trials.WAYS})
        self.assertTrue(all(abs(deg) <= 95 for _, _, deg in head.orders.orders))
        self.assertLess(head.now / 2, 200)                    # a round takes less than that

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
            self.assertRegex(lines, r"\nfar left to far right in steps: 0 of \d+ failed")

    def test_stops_when_it_goes_on_failing_or_he_is_warm_or_needed(self):
        self.assertLessEqual(len(Head(lambda a, b: a < -50 and b > a).run()), 4)
        for why in ("warm", "stop"):
            head = Head()
            self.assertLess(len(head.run(**{why: lambda: head.now > 20})), 8)

    def test_keeps_the_motor_on_or_gives_it_a_break(self):
        """A motor that only follows after a break."""
        head, on = Head(), [False]

        async def nod(seconds):
            await head.sleep(seconds)
            on[0] = head.now

        head.fails = lambda a, b: on[0] and head.now - on[0] < 3 and b - a > 90
        lines = "\n".join(neck_trials.report(head.run(nod=nod)))
        self.assertIn("motor kept on, then far left to far right: 2 of 2 failed", lines)
        self.assertIn("motor kept on, a break, then far left to far right: 0 of 2 failed", lines)

    def test_one_old_picture_is_no_failure(self):
        head = Head()
        go, late, was = head.go, [0], [0.0]

        async def turn(pan):
            was[0] = head.at
            return await go(pan)

        async def look():                                 # every third picture still shows the old view
            late[0] += 1
            return was[0] if late[0] % 3 == 0 else head.at
        head.go, head.orders.look = turn, look
        self.assertTrue(all(t["ok"] for t in head.run()))

    def test_a_wrong_landmark_hides_no_failure(self):
        head = Head(lambda a, b: b - a > 90)
        head.orders.where = lambda picture: 95.0
        made = head.run(1)
        self.assertTrue(any(t["ok"] is False for t in made))
        self.assertRegex("\n".join(neck_trials.report(made)), r"[1-9] of the failures in doubt")

    def test_asked_for_over_the_dashboard(self):
        with mock.patch.object(main, "tracker", None), self.assertRaises(ValueError):
            asyncio.run(main._console_command("neck_trials", {"rounds": 2}))
