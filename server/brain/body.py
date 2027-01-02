"""Body language: small, quick head moves that go with what Rocky says and feels while he talks.

When his voice starts, the reply's emotion plays a short gesture (a happy bounce, a surprised pull-back, a sad
droop). A catchphrase gets its own move, on the word (catchphrases.py): "amaze amaze" two hops, "yes yes yes" three
nods, "bad bad bad" a droop deeper each time. In between he keeps making small nods and lifts, every few seconds, until
he stops talking. While a reply is being worked out he glances up, as if thinking.

It's all nodding, no turning: the pan gear has about 14 degrees of play, so a small turn doesn't show, and it can leave
the head beside where it was. Down comes with a little overshoot on the way back up, because the head comes to rest true
from above and a few degrees low from below.

Looking up high, the motor hardly brings the head down again (measured 2026-12-30: told to come down 10 degrees it came
7 at 20 up, 4 at 30, 1 at 50). A hop from there would leave the head higher each time, so above HIGH_DEG the hops go
down and back up instead. They show less the higher he looks.

His microphone sits next to the motors, and between his sentences he listens for someone who wants to come in
(interrupt.py). So a move only starts if it will be over before his voice pauses (SpeechTrack.sounding_for); otherwise it
waits until he talks on. A catchphrase that ends a sentence leaves the head up through the pause. Its move also waits
when the head is just turning toward someone.

The firmware only lets a servo go limp 1.5 s after its last move, and the head tracker needs pictures taken at rest: the
small moves leave longer than that between them.

Everything is an offset from the head's resting pose (the tracker's pan / tilt: where he was last told to look), so
he always comes back to it. The moves are fed to the tracker's copy of the firmware's motion, so a `look` that cuts
in still knows when the head will have stopped.

He holds still:
  - asleep, or with the sleepy face (allowed() says no);
  - while face tracking is on: the tracker owns the head then;
  - while he looks round for whoever is talking (hold(looked=False)); once he's facing them he moves again;
  - for as long as the tracker is turning after the person he's talking to (tracker.lean() says no): it follows them
    while he talks, and the moves here ride on top of where it aims;
  - while a `look` is turning the head and taking its picture (hold()), and for the rest of that answer: he turned to
    look at something, so he keeps looking at it while he talks about it, servos quiet;
  - when someone moves the head by hand, or he falls asleep (stop());
  - but for the catchphrases and feelings, while his chip is hot (hot()).
"""

from __future__ import annotations

import asyncio
import contextlib
import math
import random
import time
from collections.abc import Awaitable, Callable

from . import config
from .tracker import say

# Offsets in head degrees (pan + = Rocky's right, tilt + = up) and how long to hold each before the next. A move
# of 8 degrees takes the neck about 0.25 s (firmware speed and acceleration limits). Each ends at (0, 0).
Moves = list[tuple[float, float, float]]
GESTURES: dict[str, Moves] = {
    "happy":     [(0, 7, 0.26), (0, 0, 0.24), (0, 6, 0.24), (0, 0, 0.2)],           # a little bounce
    "excited":   [(0, 8, 0.26), (0, 1, 0.24), (0, 8, 0.26), (0, 0, 0.24)],          # a bigger one
    "surprised": [(0, 8, 0.7), (0, 0, 0.2)],                                         # pulls back
    "sad":       [(0, -8, 1.2), (0, 3, 0.26), (0, 0, 0.1)],                          # droops
    "curious":   [(0, 7, 0.9), (0, 0, 0.2)],                                         # head up: tell me
    "skeptical": [(0, -6, 0.9), (0, 2, 0.24), (0, 0, 0.1)],                          # from under his brow
    "confused":  [(0, 6, 0.45), (0, -4, 0.45), (0, 2, 0.24), (0, 0, 0.1)],           # up, down: what?
    "angry":     [(0, -7, 0.24), (0, 1, 0.22), (0, -7, 0.24), (0, 2, 0.24), (0, 0, 0.1)],   # two short jabs
    "love":      [(0, 6, 0.8), (0, 0, 0.2)],                                         # a slow lift
    "amazed":    [(0, 8, 0.9), (0, 0, 0.2)],                                         # up, and stays there a moment
    "laughing":  [(0, 6, 0.24), (0, 0, 0.22), (0, 6, 0.24), (0, 0, 0.22), (0, 5, 0.24), (0, 0, 0.2)],   # ha ha ha
    "playful":   [(0, 6, 0.3), (0, 0, 0.2)],                                         # a quick lift with the wink
    "proud":     [(0, 7, 1.1), (0, 0, 0.2)],                                         # chin up
    "worried":   [(0, -6, 1.0), (0, 2, 0.24), (0, 0, 0.1)],                          # shrinks a little
}
# The small moves in between: (size, pause between them) relative to neutral. None = none.
STYLE: dict[str, tuple[float, float] | None] = {
    "excited": (1.3, 0.7), "happy": (1.2, 0.8), "love": (0.9, 1.2), "sad": (0.8, 1.5), "angry": (1.1, 0.8),
    "amazed": (1.2, 0.8), "laughing": (1.3, 0.7), "playful": (1.1, 0.9), "worried": (0.8, 1.3),
    "sleepy": None,
}
SMALL: list[Moves] = [
    [(0, -5, 0.24), (0, 2, 0.24), (0, 0, 0.1)],       # a nod
    [(0, 5, 0.3), (0, 0, 0.2)],                       # a lift
    [(0, 6, 0.9), (0, 0, 0.2)],                       # head up a moment
]
PONDER = (0.0, 7.0)        # glance up while working out a reply
SWAY_EVERY = (2.2, 4.0)    # s between the small moves (times the emotion's pace)
SWAY_REST = 1.9            # s at least between them: the firmware lets a servo go quiet 1.5 s after it stops
HIGH_DEG = 12.0            # aimed higher than this, moves go down from there, not up (_fit)
MOST_DEG = 8.0             # no offset is bigger
TICK = 0.04                # s between looks at how far he is in what he's saying
LEAD_S = 0.1               # a catchphrase's move is sent this long before the word: WiFi and the servo take a moment
LATE_S = 0.8               # ... and is dropped if it couldn't start by this long after it
TURN_WAIT_S = 3.0          # ... or this long, if it was the head's turn toward someone that held it up
KEEP_FOR_S = 1.2           # no other move this shortly before a catchphrase


def phrase_moves(kind: str, times: int) -> Moves:
    """The moves for a catchphrase said `times` times in a row, one for each time."""
    if kind in ("amaze", "joy"):                      # hop, hop
        return [(0, 8, 0.27), (0, 0, 0.27)] * times
    if kind == "yes":                                 # nod, nod, nod
        return [(0, -7, 0.24), (0, 2, 0.26)] * times + [(0, 0, 0.1)]
    if kind == "bad":                                 # sinks a bit more with each
        return [(0, -8.0 * (i + 1) / times, 0.45) for i in range(times)] + [(0, 3, 0.28), (0, 0, 0.1)]
    if kind == "bump":                                # winds up, and bumps
        return [(0, 6, 0.4), (0, -7, 0.3), (0, 2, 0.26), (0, 0, 0.1)]
    return [(0, 6, 0.5), (0, 0, 0.2)]                 # "Question": head up


TURNING = "the head was turning after someone"
MOVING_FOR = 0.6           # s after a move that the head counts as moving (perception holds off)


class Body:
    def __init__(self, send: Callable[[dict], Awaitable[object]], tracker=None) -> None:
        self.send = send                     # main.send_to_robot
        self.tracker = tracker               # resting pose + the motion copy (None: rest is straight ahead)
        self.allowed: Callable[[], bool] = lambda: True   # main.py: awake, robot connected, not tracking
        self.why: Callable[[], str] = lambda: ""            # main.py: why allowed() says no, for the log
        self.hot: Callable[[], bool] = lambda: False        # main.py: his chip is hot
        self.listening: Callable[[], bool] = lambda: False  # main.py: someone is talking
        self.talking = False
        self._emotion = "neutral"
        self._track = None                   # what he's saying, and how far he is (main.SpeechTrack)
        self._phrases = 0                    # catchphrases in it that are over
        self._felt = False                   # the emotion's gesture has been played
        self._began = 0.0                    # when he started this answer
        self.count = {"made": 0, "partly": 0, "skipped": 0, "nods": 0}   # its gestures, and the moves in them
        self._still = ""                     # why he's keeping still, as last logged
        self._task: asyncio.Task | None = None
        self._holds = 0
        self._sent: tuple[float, float] | None = None   # the last pose we sent (None: the head is at rest)
        self._moved_at = 0.0
        self._made = 0                       # moves sent of the gesture he's making
        self._looked = False                 # a look turned the head this turn: keep still until he's done talking

    # ── what main.py calls ──────────────────────────────────────────────────

    def ponder(self) -> None:
        """A reply is being worked out (the question's picture is already in hand). A new turn."""
        if self.talking:
            return
        self._looked = False
        self._start(self._ponder())

    def speaking(self, emotion: str, track=None) -> None:
        """His voice just started: this emotion's gesture, then small moves, and one with each catchphrase in `track`,
        until quiet()."""
        self.talking, self._emotion = True, emotion
        self._track, self._phrases, self._felt = track, 0, False
        self._began, self._still = time.time(), ""
        self.count = dict.fromkeys(self.count, 0)       # (a new one: the last answer's is still being summed up)
        self._start(self._perform())

    def feel(self, emotion: str) -> None:
        """His face changed. Mid-reply (he can start talking before a look, then the real emotion arrives with the
        rest of the reply): play the new emotion's gesture and move its way from now on."""
        if self.talking and emotion != self._emotion:
            self._emotion, self._felt = emotion, False

    def quiet(self) -> None:
        """Done talking (or the reply was dropped): back to rest."""
        if self.talking:
            self._cancel()
            asyncio.get_running_loop().call_soon(       # (once the gesture that was cut short has been counted)
                self._sum_up, self.count, time.time() - self._began,
                len(self._track.phrases) if self._track is not None else 0, self._phrases)
        self.talking = False
        self._looked = False
        self._track = None
        if self._sent is not None and not self._holds:
            self._start(self._settle())
        else:
            self._cancel()

    def stop(self) -> None:
        """Someone else is moving the head (by hand, tracking, sleep): stop at once, send nothing more."""
        self.talking = False
        self._cancel()
        self._sent = None
        if self.tracker is not None:
            self.tracker.offset = (0.0, 0.0)

    @contextlib.asynccontextmanager
    async def hold(self, looked: bool = True):
        """Keep still while a look turns the head and takes its picture, and until he has finished talking about it
        (looked=False: only while it lasts).
        The look sets the new rest pose, but only on the axes it turns, so first take our offset off both (a
        thinking glance tilts the head up, and above level the tilt servo can never rest)."""
        self._cancel()
        if self._sent is not None:
            await self._go(0.0, 0.0, home=True)
        self._holds += 1
        self._looked = self._looked or looked
        self._sent = None
        try:
            yield
        finally:
            self._holds -= 1
            if self.talking and not self._holds and not self._looked:
                self._start(self._perform())         # (it was stopped above)

    def moving(self) -> bool:
        return self._sent is not None or time.time() - self._moved_at < MOVING_FOR

    def test(self, emotion: str) -> None:
        """Play one emotion's gesture and a few seconds of its sway (dashboard / console), then rest."""
        async def run():
            self.speaking(emotion)
            await asyncio.sleep(3.0)
            if self._emotion == emotion:
                self.quiet()
        asyncio.ensure_future(run())

    # ── moves ───────────────────────────────────────────────────────────────

    def _start(self, coro) -> None:
        self._cancel()
        self._task = asyncio.ensure_future(coro)

    def _cancel(self) -> None:
        if self._task is not None and not self._task.done():
            self._task.cancel()
        self._task = None

    def _ok(self) -> bool:
        return config.BODY_LANGUAGE and not self._holds and self.allowed()

    def _rest_pose(self) -> tuple[float, float]:
        t = self.tracker
        return (t.pan, t.tilt) if t is not None else (0.0, 0.0)

    async def _go(self, dpan: float, dtilt: float, home: bool = False) -> bool:
        """Head to rest + offset. False (nothing sent) when he should hold still. home: the way back to rest, which
        only a look's hold stops (asleep or tracking, stop() has already forgotten the offset; switched off mid-move,
        he should still come back)."""
        if self._holds or not (home or self._ok()):
            return False
        rp, rt = self._rest_pose()
        t = self.tracker
        last = (t.motion["pan"].target, t.motion["tilt"].target) if t is not None else self._sent or (rp, rt)
        now = time.time()
        if t is not None:
            pose = t.lean(dpan, dtilt, home)
            if pose is None:
                return True              # skipped: he's turning after the person he's talking to
            pan, tilt = pose
        else:
            pan = round(config.pan_in(rp + dpan), 1)
            tilt = round(max(config.TRACK_TILT_MIN, min(config.TRACK_TILT_MAX, rt + dtilt)), 1)
        if pan != last[0]:
            await self.send({"type": "pan", "deg": pan})
        if tilt != last[1]:
            await self.send({"type": "tilt", "deg": tilt})
        self._sent = (pan, tilt) if (dpan or dtilt) else None
        if (pan, tilt) != last:          # (at the end of its range, or resting: nothing was sent)
            self._moved_at = now
        return True

    async def _rest(self) -> None:
        if self._sent is not None:
            await self._go(0.0, 0.0, home=True)
        self._sent = None

    async def _settle(self) -> None:
        """Back to rest once he's done, but not into the first words of someone answering him (the servos hum)."""
        for _ in range(int(2.0 / TICK)):
            if not self.listening():
                break
            await asyncio.sleep(TICK)
        await self._rest()

    async def _ponder(self) -> None:
        await asyncio.sleep(0.25)
        await self._go(PONDER[0], self._fit(PONDER[1]))

    def _fit(self, dtilt: float) -> float:
        """The offset, no bigger than MOST_DEG; never upward when he's looking up already."""
        dtilt = max(-MOST_DEG, min(MOST_DEG, dtilt))
        if dtilt <= 0 or self._rest_pose()[1] <= HIGH_DEG:
            return dtilt
        return -dtilt if dtilt > 3.5 else 0.0      # (less than that is only the way back from a nod)

    def _not_sent(self, dtilt: float) -> str:
        """Why _go() sent nothing."""
        t = self.tracker
        if t is None:
            return "already there"
        return ("tilt is locked" if t.tilt_locked else "tilt is resting after a failed one" if not t.may_tilt()
                else "already there" if t.offset[1] == dtilt else TURNING)

    def _sounding(self, seconds: float) -> bool:
        return self._track is None or self._track.sounding_for(seconds)

    def _travel(self, dpan: float, dtilt: float) -> float:
        """How long the head takes to get there from where it is, with a margin for the way to the robot."""
        rp, rt = self._rest_pose()
        m = self.tracker.motion if self.tracker is not None else None
        pan, tilt = (m["pan"].target, m["tilt"].target) if m is not None else self._sent or (rp, rt)
        far, accel = max((abs(rp + dpan - pan), config.TRACK_PAN_ACCEL), (abs(rt + dtilt - tilt), config.TRACK_TILT_ACCEL))
        return 2 * math.sqrt(far / accel) + 0.12

    @staticmethod
    def _sum_up(count: dict, seconds: float, phrases: int, reached: int) -> None:
        say(f"head: answer of {seconds:.1f} s: {count['nods']} moves; gestures: {count['made']} made, {count['partly']} "
            f"partly, {count['skipped']} skipped; {phrases} catchphrases"
            + (f", {phrases - reached} not reached" if phrases > reached else ""))

    def _why_still(self) -> str:
        return ("tilt is locked" if self.tracker is not None and self.tracker.tilt_locked
                else "body language is switched off" if not config.BODY_LANGUAGE else "looking for someone, or at something"
                if self._holds or self._looked else "" if self.allowed() else self.why() or "not allowed now")

    async def _play(self, moves: Moves, patience: float, name: str, turn_wait: float = 0.0) -> None:
        """_moves(), with a line in the log: what he did, or why not."""
        n, at = len(moves), time.time() - self._began
        why, self._made = "he stopped talking", 0
        try:
            _, why = await self._moves(moves, patience, turn_wait)
        finally:                                     # (cancelled: the answer ended, or a look began)
            how = "made" if not why else "partly" if self._made else "skipped"
            self.count[how] += 1
            self.count["nods"] += self._made
            say(f"head: {name} at {at:.1f} s: {how}, {self._made} of {n} moves" + (f" ({why})" if why else ""))

    async def _moves(self, moves: Moves, patience: float, turn_wait: float = 0.0) -> tuple[int, str]:
        """These moves one after the other, each only when it will be over before he pauses. patience: give up if the
        first can't start within this many seconds; turn_wait: or within this many, when the head is turning after
        someone just then. How many were sent, and why not all ("" = all)."""
        began, why = time.time(), ""
        self._made = 0
        for i, (dpan, up, wait) in enumerate(moves):
            dpan = max(-MOST_DEG, min(MOST_DEG, dpan))
            while True:
                dtilt, before = self._fit(up), self._moved_at      # (after a turn he may be looking higher)
                if not self._sounding(self._travel(dpan, dtilt)):
                    if i == 0 and time.time() - began > patience:
                        return 0, "it would have run into a pause"
                elif not await self._go(dpan, dtilt):
                    return self._made, self._why_still()
                elif i or self._moved_at != before or self._not_sent(dtilt) != TURNING or (
                        time.time() - began > turn_wait):
                    break
                else:
                    patience = max(patience, turn_wait)
                await asyncio.sleep(TICK)
            if self._moved_at == before:
                why = why or self._not_sent(dtilt)
                if turn_wait and not i and why == TURNING:
                    return 0, why                                  # (too late for it now)
            else:
                self._made += 1
            await asyncio.sleep(wait)
        return self._made, why

    async def _perform(self) -> None:
        def pause() -> float:
            pace = (STYLE.get(self._emotion, (1.0, 1.0)) or (1.0, 1.0))[1]
            return time.time() + max(SWAY_REST, random.uniform(*SWAY_EVERY) * pace)
        small_at = pause()
        while self.talking:
            await asyncio.sleep(TICK)
            if self._looked or not self._ok():
                if (why := self._why_still()) != self._still:
                    self._still = why
                    say(f"head: keeping still while he talks: {why}")
                continue
            self._still = ""
            phrase = self._track.next_phrase(self._phrases) if self._track is not None else None
            if phrase is not None and phrase[0] <= LEAD_S:
                self._phrases += 1
                if phrase[0] > -LATE_S:
                    self._felt = True                    # (it says it better than the emotion's own gesture)
                    await self._play(phrase_moves(*phrase[1:]), LATE_S, f"\"{phrase[1]}\" x{phrase[2]}", TURN_WAIT_S)
                    small_at = pause()
                else:
                    self.count["skipped"] += 1
                    say(f"head: \"{phrase[1]}\" x{phrase[2]} skipped: {-phrase[0]:.1f} s too late")
                continue
            if phrase is not None and phrase[0] < KEEP_FOR_S:
                continue
            if not self._felt:
                moves = GESTURES.get(self._emotion)
                if moves is None or self._sounding(self._travel(*moves[0][:2])):
                    self._felt = True
                    if moves is not None:
                        await self._play(moves, 0.0, self._emotion)
                        small_at = pause()
                continue
            if self._sent is not None and self._sounding(self._travel(0.0, 0.0)):
                await self._go(0.0, 0.0)     # the way back was skipped: the tracker was turning after someone just then
                continue
            style = STYLE.get(self._emotion, (1.0, 1.0))
            if style is None or self.hot() or time.time() < small_at:
                continue
            await self._play([(p * style[0], t * style[0], w) for p, t, w in random.choice(SMALL)], LATE_S, "small move")
            small_at = pause()
