"""When his head doesn't turn: did the order get lost, did another one replace it, or did the motor not follow?

Two witnesses besides the camera: every order that was sent (Orders.sent), and the angle the robot itself has worked out
for its head, which it reports every 5 seconds (Orders.reported). If the robot says it is at 95 and the camera shows the
head still at -95, the order arrived and wasn't replaced: what comes after it (signal, power, motor, gears) is to blame.
If the robot never left -95, the order is. The robot's angle is a calculation, not a measurement.

tracker.py puts these lines under every big turn in the log (tell()). trials() turns him on purpose, in different ways,
and counts:  curl -X POST -H "X-Rocky-Console: 1" -H "Content-Type: application/json" -d '{"rounds": 3}' \\
                  http://127.0.0.1:<the dashboard's port>/api/neck_trials
"""

from __future__ import annotations

import asyncio
import random
import time
from collections import deque
from collections.abc import Awaitable, Callable

from . import neck

REPORT_S = 5.0        # the robot reports this often (firmware main.cpp, nextStateMs)
NEAR_DEG = 5.0
END = 95.0
BUSY_S = 30.0         # so long he nods a little, which keeps the pan motor on
# A way: pan angles one after the other, how long the pan motor is kept on at the first of them, and how long it's left
# alone then (the robot lets go 1.5 s after it has arrived)
WAYS = {"far left to far right": ((-END, END), 0.0, 5.0),
        "far left to far right in steps": ((-END, -50.0, 0.0, 50.0, END), 0.0, 5.0),
        "motor kept on, then far left to far right": ((-END, END), BUSY_S, 0.0),
        "motor kept on, a break, then far left to far right": ((-END, END), BUSY_S, 5.0),
        "far right to far left": ((END, -END), 0.0, 5.0)}
BREAKS = (2.0, 6.0)   # before a second try, in turn: the motor is hardly off, or off for more than 3 s


class Orders:
    """The last orders to the neck, and what the robot said about its head."""

    def __init__(self) -> None:
        self.orders: deque[tuple[float, str, float]] = deque(maxlen=60)
        self.look: Callable[[], Awaitable[object]] | None = None     # main.py: a picture surely taken from now on
        self.where: Callable[[object], float | None] = lambda gray: None     # main.py: the head by the room he remembers
        self.reports: deque[tuple[float, float]] = deque(maxlen=30)

    def sent(self, axis: str, deg: float, now: float) -> None:
        self.orders.append((now, axis, deg))

    def reported(self, pan: object, now: float) -> None:
        if isinstance(pan, (int, float)) and -180 <= pan <= 180:
            self.reports.append((now, float(pan)))

    def verdict(self, at: float, start: float, want: float) -> str:
        """Of a turn from `start` to `want`, ordered at `at`, that the camera didn't see."""
        later = [pan for when, pan in list(self.reports) if when > at + 0.5]       # (on its way by then)
        if not later:
            return "the robot hasn't reported since"
        if any(abs(pan - want) <= NEAR_DEG for pan in later):
            return "the robot had the order and thinks its head got there: signal, power, motor or gears"
        if abs(later[-1] - start) > NEAR_DEG:
            return f"the robot had the order: its own angle was {later[-1]:.0f} at the last report"
        return f"the robot says its head is still meant to be at {later[-1]:.0f}: the order didn't arrive, or another one " \
            "replaced it"

    def tell(self, at: float) -> str:
        """Everything since just before `at`, when a turn was ordered (times count from there)."""
        orders = [f"{axis} {deg:.0f} at {when - at:+.1f} s" for when, axis, deg in list(self.orders) if when > at - 1.0]
        reports = [f"{pan:.0f} at {when - at:+.1f} s" for when, pan in list(self.reports) if when > at - REPORT_S]
        return f"orders: {', '.join(orders) or 'none'}; the robot's own angle: {', '.join(reports) or 'not reported'}"


def followed(before, after, want: float) -> tuple[bool | None, float | None]:
    """Did the head make that turn, going by the two pictures? None: can't tell. And how far it turned, if they overlap."""
    if before is None or after is None:
        return None, None
    real = neck.moved_clearly(before, after)
    if real is not None:
        return not neck.stuck(want, real[0]), real[0]
    if neck.elsewhere(before, after):
        return True, None
    return None, None


async def trials(go: Callable[[float], Awaitable[object]], orders: Orders, rounds: int = 3, nod: Callable[[float], Awaitable[object]] | None = None,
                 level: Callable[[], float] = lambda: 0.0, warm: Callable[[], bool] = lambda: False,
                 stop: Callable[[], bool] = lambda: False, clock=time.time, sleep=asyncio.sleep, tell=print,
                 order: Callable[[list], list] | None = None) -> list[dict]:
    """go(pan) turns there and returns the picture once he's still (None: none came); orders.look()
    returns one that was surely taken after that: only two pictures that show the old view make a failure. Every turn counts, also those to where
    a way begins. After a failure it waits for the robot's next report, then sends him back to where he is, lets the motor
    rest and tries that turn once more. Three failures in a row, or a warm chip, end it."""
    mix = order or (lambda ways: random.sample(ways, len(ways)))
    made: list[dict] = []
    look = orders.look
    at, picture, bad, pause = 0.0, await go(0.0), 0, 0.0

    async def turn(way: str, to: float, again: bool = False) -> bool:
        nonlocal at, picture, bad, pause
        before, began, loud, over = picture, clock(), [], False
        quiet = level()

        async def listen() -> None:
            while not over and clock() - began < 2.0:          # (the motor's hum, while it should be turning)
                loud.append(level())
                await sleep(0.1)
        hum = asyncio.ensure_future(listen())
        after = await go(to)
        if look is not None and after is not None:
            after = await look()
        over = True
        await hum
        ok, real = followed(before, after, to - at)
        if ok is False and look is not None:
            await sleep(1.0)
            second = await look()
            if followed(before, second, to - at)[0] is not False:
                ok, real = followed(before, second, to - at)
                after = second
                tell("neck trials: (the first picture was an old one)")
        got = {"way": way, "from": at, "to": to, "ok": ok, "turned": real, "again": pause if again else 0.0, "room": None, "quiet": quiet,
               "loud": sorted(loud)[len(loud) // 2] if loud else 0.0, "why": ""}
        if ok is False:
            while clock() - began < REPORT_S + 2 and not any(when > began + 2.0 for when, _ in orders.reports):
                await sleep(0.1)
            got["why"], got["room"] = orders.verdict(began, at, to), orders.where(after)
        made.append(got)
        tell(f"neck trials: {way}{f', again after {pause:.0f} s' if again else ''}: {at:.0f} to {to:.0f}: "
             + ("can't tell" if ok is None else "turned" if ok else f"DID NOT TURN ({real:.0f})")
             + f", mic {got['quiet']:.4f} before, {got['loud']:.4f} during; {orders.tell(began)}"
             + (f". So {got['why']}" if got["why"] else "")
             + ("" if got["room"] is None else f". By the room he remembers he's at {got['room']:.0f}"))
        if ok is not False:
            at, picture, bad = to, after, 0
            return True
        bad += 1
        picture = await go(at)                 # where he is: nothing pushes
        pause = BREAKS[sum(not t["ok"] and not t["again"] for t in made) % len(BREAKS)]
        await sleep(pause)
        return False

    async def one(way: str) -> bool:
        path, busy, rest = WAYS[way]
        for n, pan in enumerate(path):
            if stop() or warm() or bad >= 3:
                return False
            if abs(pan - at) < 1:
                continue
            kind = way if n else "to the start"
            if n == 1:
                if busy and nod is not None:
                    await nod(busy)
                await sleep(rest)
            if not await turn(kind, pan) and (bad >= 3 or not await turn(kind, pan, again=True)):
                return bad < 3                 # (on with the next way)
        return True

    for _ in range(rounds):
        for way in mix(list(WAYS)):
            if not await one(way) and (stop() or warm() or bad >= 3):
                tell("neck trials: stopped early: " + ("he's needed" if stop() else "his chip is warm" if warm() else
                                                       "three turns in a row failed"))
                return made
    return made


def report(made: list[dict]) -> list[str]:
    def line(name: str, some: list[dict]) -> str:
        known = [t for t in some if t["ok"] is not None]
        unknown = len(some) - len(known)
        return f"{name}: {sum(not t['ok'] for t in known)} of {len(known)} failed" + (f", {unknown} unclear" if unknown else "")
    first = [t for t in made if not t["again"]]
    out = [line(way, [t for t in first if t["way"] == way]) for way in ("to the start", *WAYS)]
    out.append(line("all to his right", [t for t in first if t["to"] > t["from"]]))
    out.append(line("all to his left", [t for t in first if t["to"] < t["from"]]))
    out += [line(f"second tries after {s:.0f} s", [t for t in made if t["again"] == s]) for s in BREAKS]
    for ok, name in ((True, "turned"), (False, "did not turn")):
        some = sorted(t["loud"] for t in made if t["ok"] is ok)
        if some:
            out.append(f"microphone while he {name}: usually {some[len(some) // 2]:.4f}")
    doubt = sum(t["room"] is not None and abs(t["room"] - t["to"]) < 15 for t in made)
    if doubt:        # (counted as failures all the same: a wrong landmark must not hide one)
        out.append(f"{doubt} of the failures in doubt: the pictures show no turn, but the room he remembers says he's there")
    why: dict[str, int] = {}
    for t in made:
        if t["ok"] is False:
            why[t["why"]] = why.get(t["why"], 0) + 1
    out += [f"{n}x: {w}" for w, n in why.items()]
    return out
