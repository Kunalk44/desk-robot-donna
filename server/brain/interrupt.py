"""Stopping him while he talks: hear a person over his own voice.

His speaker and his microphone sit in the same head, so while he talks the microphone hears mostly him. The computer
knows exactly what he is saying (it made the sound), so it learns how that sounds at the microphone and takes it away
(Echo). What is left is his voice's leftovers, the room, a TV, and you. Listener then decides whether that is someone
talking to him: clearly louder than his leftovers have been, clearly louder than the room was before he began, about as
loud as whoever last said his name, speech, and going on for config.INTERRUPT_S.

On the real robot his leftovers are louder than a person across the desk (measured 2026-12-30: 13 dB can be taken away,
and 25 would be needed). So he also leaves config.INTERRUPT_PAUSE_S of quiet between his sentences, where anyone talking
is plain to hear, and stops there.

Needs firmware 0.4.7 (it sends the microphone while he talks, with where his voice was at that moment). Off until
config.INTERRUPT is on, because how much of his voice can be taken away depends on the head:

    python -m brain.interrupt         (with the brain running)  what the last answers showed, for setting it up
"""

from __future__ import annotations

import sys
import threading
import time
from collections import deque

import numpy as np

from . import config

RATE = 16_000
BLOCK = 512              # samples per step: 32 ms, the speech detector's step
PARTS = 5                # the echo is modelled this many blocks long (160 ms: the head, the desk, the near walls)
SEARCH = 4096            # how late his voice may reach the microphone after it was handed to the amp, in samples
NEAR = 600               # his voice reaches the microphone as late as the last time, give or take this many samples
TRUST_DB = 5.0           # less of his voice than this taken away: something is out of line, so believe nothing
TAIL_DB, TAIL_S = 18.0, 0.5     # the room's share of his voice, once he is quiet: this much softer, and 60 dB down after TAIL_S
FRAME = 480              # the robot leaves out whole frames of this many samples, when its link is slow
JUMPS = 2                # messages in a row (0.18 s) that say the same new place, before he believes it
WORDS_S = 4.0            # of what they said over him, at most this much goes to the ears
ROOM_S = 180.0           # how long what his pauses sounded like counts
SEEN_MS = 96             # a quiet moment shorter than this isn't worth a line in the log
LEARN_S = 0.8            # nothing counts before he has talked this long: the echo is still being learned


class Echo:
    """Takes his own voice out of the microphone's sound: an adaptive filter in the frequency domain (partitioned
    block NLMS), which keeps learning as he talks. Feed blocks of BLOCK samples; get what's left."""

    def __init__(self) -> None:
        self.w = np.zeros((PARTS, BLOCK + 1), dtype=np.complex64)
        self.x = np.zeros((PARTS, BLOCK + 1), dtype=np.complex64)
        self.power = np.full(BLOCK + 1, 1e-3, dtype=np.float32)
        self.last = np.zeros(BLOCK, dtype=np.float32)
        self.delay: int | None = None    # how late his voice reached the microphone when that worked well ...
        self.good = self.w.copy()        # ... and the filter then
        self.room: tuple[float, float] | None = None     # when his last pauses were, and how loud the room was in them
        self.gain = 4.0 / config.MIC_GAIN    # how loud his voice is at the microphone, against the sound sent to him

    def works(self, delay: int) -> None:
        self.delay = delay
        self.good[:] = self.w

    def back(self) -> None:
        """It learned from sound that was out of line with his voice: as it was when it last worked."""
        self.w[:] = self.good

    def fresh(self) -> None:
        """A new line of his: the filter is kept (it's the same head), the sound isn't."""
        self.x[:] = 0
        self.last[:] = 0

    def seek(self, voice: np.ndarray) -> None:
        """Sound was left out: the next block comes after `voice`, the PARTS + 1 blocks of his before it."""
        for p in range(PARTS):
            a = (PARTS - 1 - p) * BLOCK
            self.x[p] = np.fft.rfft(voice[a:a + 2 * BLOCK])
        self.last = voice[-BLOCK:].copy()

    def left(self, mic: np.ndarray, voice: np.ndarray) -> float:
        """How much of `mic` would be left (its energy) if it belonged where `voice` ends (PARTS + 1 blocks more than
        `mic` has), without learning anything from it."""
        n, e = len(mic) // BLOCK, 0.0
        for i in range(n):
            x = np.stack([np.fft.rfft(voice[a:a + 2 * BLOCK]) for a in ((i + PARTS - p) * BLOCK for p in range(PARTS))])
            e += float(np.sum((mic[i * BLOCK:(i + 1) * BLOCK] - np.fft.irfft((self.w * x).sum(axis=0))[BLOCK:]) ** 2))
        return e

    def block(self, mic: np.ndarray, voice: np.ndarray, learn: bool = True) -> tuple[np.ndarray, np.ndarray]:
        """(what's left, his voice as it reached the microphone)"""
        self.x = np.roll(self.x, 1, axis=0)
        self.x[0] = np.fft.rfft(np.concatenate([self.last, voice]))
        self.last = voice.copy()
        echo = np.fft.irfft((self.w * self.x).sum(axis=0))[BLOCK:].astype(np.float32)
        left = mic - echo
        now = (np.abs(self.x) ** 2).sum(axis=0)
        self.power = np.maximum(0.8 * self.power + 0.2 * now, now * 0.5)
        if learn:
            err = np.fft.rfft(np.concatenate([np.zeros(BLOCK, dtype=np.float32), left]))
            step = 0.5 * np.conj(self.x) * err / (self.power + 1e-2)
            grad = np.fft.irfft(step, axis=1)
            grad[:, BLOCK:] = 0
            self.w += np.fft.rfft(grad, axis=1).astype(np.complex64)
        return left, echo


def find_delay(mic: np.ndarray, voice: np.ndarray, usual: int | None = None) -> int:
    """How many samples `mic` runs behind `voice` (0..SEARCH), by where they match best. `voice` starts SEARCH samples
    before `mic`. usual: what it was before. It hardly changes, so another one has to match clearly better."""
    n = 1 << int(np.ceil(np.log2(len(mic) + len(voice))))
    cross = np.fft.rfft(voice, n) * np.conj(np.fft.rfft(mic, n))
    match = np.fft.irfft(cross / (np.abs(cross) + 1e-6), n)[:SEARCH + 1]   # (only the phase counts: a sharp peak)
    match = np.abs(match)[::-1]             # by delay
    best = int(np.argmax(match))
    if usual is not None:
        a = max(0, usual - NEAR)
        near = a + int(np.argmax(match[a:usual + NEAR]))
        if match[near] > 0.5 * match[best]:
            return near
    return best


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(x * x)) + 1e-9)


class Pauses:
    """Hears people in his pauses by loudness and speech alone, so also right after sound was lost, when Listener can't
    take his voice away yet. It only has to know when he is quiet: from what he was sent, how late that reaches the
    microphone, and how a room fades."""

    def __init__(self, echo: Echo, vad, floor: float, least: float = 0.0) -> None:
        """floor: how loud talk has to be; least: ... however quiet the room turns out to be."""
        self.echo, self.vad, self.floor, self.least = echo, vad, floor, least
        self.next: int | None = None      # where in his voice the next microphone sample belongs, as the robot counts it
        self.rest = np.zeros(0, dtype=np.float32)
        self.gains: deque[float] = deque(maxlen=int(3 * RATE / BLOCK))
        self.kept: list[np.ndarray] = []  # this pause, as heard
        self.run = self.longest = 0       # blocks of someone talking: now, and at most
        self.loudest = self.speech = self.needed = 0.0
        self.levels: list[float] = []     # how loud it was in his pauses, block by block
        self.shift = 0                    # how much further on the sound may be: the robot's last count says so
        self.before: tuple[int, int] = (-1 << 40, 0)    # the last pause: when it ended, and its longest run
        self.talk_from: int | None = None
        self.talk_at: int | None = None   # when someone last seemed to talk in one
        self.log: list[dict] = []

    def hear(self, at: int, mic: np.ndarray, voice: np.ndarray, trusted: bool, shift: int = 0) -> bool:
        """`at`: where in `voice` (what he was sent) `mic` was captured, or `shift` samples from there: not known yet.
        True: someone is talking to him."""
        if self.next is None or abs(at - self.next) > 1000:
            self.next, self.rest = at, self.rest[:0]
        elif abs(at - self.next) > 350:
            self.next = at
        self.shift = shift
        self.rest = np.concatenate([self.rest, mic])
        self.next += len(mic)
        fired = False
        while len(self.rest) >= BLOCK and not fired:
            fired = self._block(self.next - len(self.rest), self.rest[:BLOCK], voice, trusted)
            self.rest = self.rest[BLOCK:]
        return fired

    def someone(self) -> bool:
        """Someone seemed to talk in his last pause: the next one had better be longer."""
        return self.talk_at is not None and self.next - self.talk_at < config.INTERRUPT_AGAIN_S * RATE

    def _his(self, at: int, voice: np.ndarray) -> float:
        """How loud what he said lately can still be at the microphone, over echo.gain."""
        early, late = (0, SEARCH) if self.echo.delay is None else (max(0, self.echo.delay - NEAR), self.echo.delay + NEAR + 200)
        end = at + BLOCK - early
        a = max(0, end - BLOCK - (late - early) - int(TAIL_S * RATE))
        v = voice[a:max(a, min(end, len(voice)))]
        n = len(v) // 256
        if n == 0:
            return 0.0
        loud = np.sqrt(np.mean(v[:n * 256].reshape(n, 256) ** 2, axis=1))
        ago = at - late - (a + 256 * np.arange(1, n + 1))        # samples since it reached the microphone
        return float(np.max(np.where(ago <= 0, loud, loud * 10 ** (-(TAIL_DB + 60 * np.maximum(ago, 0) / (TAIL_S * RATE)) / 20))))

    def _block(self, at: int, mic: np.ndarray, voice: np.ndarray, trusted: bool) -> bool:
        his, level = self._his(at, voice), rms(mic)
        if self.shift:
            his = max(his, self._his(at + self.shift, voice))
        elif his > 0.05 and self.echo.delay is not None:
            self.gains.append(level / his)
            if len(self.gains) >= 10:
                self.echo.gain = max(0.15, float(np.quantile(self.gains, 0.9)))
        needed = max(self.floor, config.INTERRUPT_OVER_SELF * his * self.echo.gain)
        if needed > max(2 * self.floor, 0.02 / config.MIC_GAIN):    # he's talking, or it still rings
            self._over(trusted)
            return False
        if not self.kept:
            self.vad.reset()
        speech = self.vad(np.clip(mic * config.MIC_GAIN, -1, 1))
        self.kept.append(mic)
        self.levels.append(level)
        self.loudest, self.speech, self.needed = max(self.loudest, level), max(self.speech, speech), needed
        if level > needed and speech > config.VAD_THRESHOLD:
            self.run += 1
        else:
            self.run = max(0, self.run - 1)
        self.longest = max(self.longest, self.run)
        if self.run >= 2:
            if self.talk_from is None or at - self.talk_at > 2 * config.INTERRUPT_AGAIN_S * RATE:
                self.talk_from = at
            self.talk_at = at
        enough = config.INTERRUPT_PAUSE_TALK_S * RATE
        ended, talked = self.before
        # Someone who talks on through his next sentence is in two pauses in a row: then less of each is enough.
        if self.run * BLOCK >= enough or (self.run * BLOCK >= enough / 2 and talked * BLOCK >= enough / 2
                                          and at - ended < config.INTERRUPT_AGAIN_S * RATE):
            self._over(trusted, "counted")
            return True
        return False

    def _over(self, trusted: bool, why: str = "") -> None:
        """This pause is over: how it went, for the log."""
        if len(self.kept) * BLOCK * 1000 >= SEEN_MS * RATE:
            if not why:
                why = ("nothing loud enough" if self.loudest <= self.needed else
                       "not speech" if self.speech <= config.VAD_THRESHOLD else "too short")
            self.log.append({"at_s": round((self.next - SEARCH - BLOCK) / RATE, 1), "ms": len(self.kept) * BLOCK * 1000 // RATE,
                             "loudest": round(self.loudest * config.MIC_GAIN, 4),
                             "needed": round(self.needed * config.MIC_GAIN, 4), "speech": round(self.speech, 2),
                             "talk_ms": self.longest * BLOCK * 1000 // RATE, "lined_up": bool(trusted), "why": why})
            self.before = (self.next, self.longest)
            if len(self.levels) >= 10:       # what his pauses really sound like: the room, a TV too, but not his own tail
                room = float(np.quantile(self.levels, 0.75))
                self.echo.room = (time.time(), room)
                self.floor = min(self.floor, max(config.INTERRUPT_OVER_ROOM * room, self.least))
        if why != "counted":
            self.kept = []
        self.run = self.longest = 0
        self.loudest = self.speech = 0.0


class Listener:
    """One of his answers, from its first sound. `say()` takes his voice as it's sent to the robot, `hear()` the
    microphone; it returns True once, when someone is talking over him."""

    def __init__(self, echo: Echo, vad, background: float, caller: float, pause_vad=None) -> None:
        """background: how loud the room was before he began. caller: how loud whoever last said his name was (0 = not
        known). Both as the ears measure it: with the microphone's normal gain (config.MIC_GAIN)."""
        self.echo, self.vad = echo, vad
        echo.fresh()
        # The room before he was asked may have had the end of his own voice in it, or theirs. His last pauses know better.
        if echo.room is not None and time.time() - echo.room[0] < ROOM_S:
            background = min(background, echo.room[1] * config.MIC_GAIN)
        self.room = background / config.MIC_GAIN
        self.floor = max(config.INTERRUPT_OVER_ROOM * background, 0.4 * caller, config.INTERRUPT_MIN) / config.MIC_GAIN
        self.pauses = Pauses(echo, pause_vad or vad,
                             max(config.INTERRUPT_OVER_ROOM * background, 0.35 * caller, config.INTERRUPT_PAUSE_MIN)
                             / config.MIC_GAIN, max(0.35 * caller, config.INTERRUPT_PAUSE_MIN) / config.MIC_GAIN)
        self.jumps: list[tuple[float, int, bool]] = []   # when the robot's count jumped, by how much, and if it stayed so
        self.over_from: int | None = None                # block at which someone began to talk over him ...
        self.over_at = 0                                 # ... and last did
        self.stopped_at: float | None = None
        self.in_pause = False             # they were heard in a pause
        self.trusted = False
        self.voice = np.zeros(SEARCH + BLOCK, dtype=np.float32)       # his voice; it starts SEARCH + BLOCK in
        self.mic = np.zeros(0, dtype=np.float32)
        self.start: int | None = None     # where in his voice (self.voice) the first microphone sample belongs
        self.stamp = 0                    # that, as the robot counts it, plus the samples heard since
        self.at = 0                       # samples of self.mic done
        self.delay: int | None = None
        self.ratios: deque[float] = deque(maxlen=int(3 * RATE / BLOCK))   # leftovers against his voice, when only he talks
        self.run = 0                      # blocks of someone talking, lately
        self.wait = int(LEARN_S * RATE / BLOCK)      # blocks to go before anything counts
        self.off: deque[int] = deque(maxlen=5)       # how far the last few messages were from where they should be
        self.taken: deque[tuple[float, float]] = deque(maxlen=int(1.2 * RATE / BLOCK))   # lately, while he's heard: mic, left
        self.fired = False
        self.amiss = 0                    # blocks lately in which taking his voice away didn't help
        self.unsure = False               # the robot's count is off just now
        self.kept: deque[tuple[np.ndarray, bool]] = deque(maxlen=int(WORDS_S * RATE / BLOCK))   # what's left, and if that's them
        self.seen: list[tuple[float, float, float, float]] = []   # per block: microphone, his voice, left, speech
        self.lock = threading.Lock()

    def say(self, pcm: bytes) -> None:
        with self.lock:
            self.voice = np.concatenate([self.voice, np.frombuffer(pcm[:len(pcm) // 2 * 2], np.int16) / 32768.0],
                                        dtype=np.float32)

    def hear(self, played: int, pcm: bytes) -> bool:
        """`played`: samples of his voice handed to the amp when the first 30 ms of `pcm` had been captured."""
        got = np.frombuffer(pcm, np.int16).astype(np.float32) / 32768.0
        with self.lock:
            stamp = played - 480
            if self.start is None:
                self.start = self.stamp = stamp
            self.off.append(stamp - self.stamp)
            # The positions jump about by a few hundred samples, and when the robot is busy one or two messages can be
            # far off with no sound missing. When his voice ran dry or sound was lost, they stay off: then move there.
            lately = list(self.off)[-JUMPS:]
            shift = 0
            if abs(lately[-1]) > 1000 and (by := self._gap(lately[-1], got)) is not None:
                self._jump(by)
            elif abs(lately[-1]) > 1000:
                shift = lately[-1]
                if len(lately) == JUMPS and max(lately) - min(lately) < 700:
                    self._move(int(np.median(lately)))
                    shift = 0
                elif len(lately) < 2 or abs(lately[-2]) <= 1000:
                    self.jumps.append((round(self.stamp / RATE, 1), shift, False))
            elif len(self.off) == 5 and abs(sorted(self.off)[2]) > 350:
                self._move(sorted(self.off)[2])
            last = list(self.off)[-2:]      # (a smaller step: out of line as well, and his leftovers sound like a person)
            self.unsure = shift != 0 or (len(last) == 2 and (min(last) > 250 or max(last) < -250))
            stamp = self.stamp
            self.stamp += len(got)
            self.mic = np.concatenate([self.mic, got])
            offset = SEARCH + BLOCK
            if not self.fired and self.pauses.hear(stamp + offset, got, self.voice, self.trusted, shift):
                self.fired = self.in_pause = True
                self.stopped_at = stamp / RATE
                return True
            return self._work()

    def _gap(self, by: int, got: np.ndarray) -> int | None:
        """Whole frames were left out, about `by` samples of them: how many exactly (0: the count is off, and nothing is
        missing)? Where taking his voice away works on the new sound, there it belongs. None: that doesn't tell."""
        if self.delay is None or not self.trusted or by < 0 or len(got) < 2 * BLOCK:
            return None
        n, left = len(got) // BLOCK * BLOCK, {}
        sound = float(np.sum(got[:n] ** 2))
        for k in (0, *range(round(by / FRAME) - 2, round(by / FRAME) + 3)):
            voice = self._voice_at(len(self.mic) + k * FRAME - self.delay - (PARTS + 1) * BLOCK, n + (PARTS + 1) * BLOCK)
            if voice is not None and k >= 0:
                left[k] = self.echo.left(got[:n], voice)
        if len(left) < 2:
            return None
        best, second = sorted(left, key=left.get)[:2]
        return best * FRAME if left[best] < 0.3 * sound and left[best] < 0.6 * left[second] else None

    def _jump(self, by: int) -> None:
        """Go on after the sound that was left out, with all that was learned. Called before the new sound is added."""
        self.off.clear()
        if by == 0:
            return
        self.jumps.append((round(self.stamp / RATE, 1), by, True))
        self.start += by
        self.stamp += by
        self.at = len(self.mic)     # (less than a block was still to be done)
        self.echo.seek(self._voice_at(self.at - self.delay - (PARTS + 1) * BLOCK, (PARTS + 1) * BLOCK))

    def _move(self, by: int) -> None:
        """The sound belongs `by` samples further on than thought."""
        if abs(by) > 1000 and self.jumps:
            self.jumps[-1] = (*self.jumps[-1][:2], True)
        self.start += by
        self.stamp += by
        self._line_up()

    def _line_up(self) -> None:
        self.delay = None
        self.run = self.amiss = 0
        self.trusted = False
        self.wait = int(LEARN_S * RATE / BLOCK)
        self.off.clear()
        self.taken.clear()
        self.ratios.clear()

    def _trusted(self) -> bool:
        """Whether his own voice is being taken away as it should. If not, for long enough: line up again."""
        if len(self.taken) < self.taken.maxlen // 2:
            return False
        mic, left = np.median(np.array(self.taken), axis=0)
        db = 20 * np.log10(mic / left)
        if db >= TRUST_DB + 2 and len(self.taken) == self.taken.maxlen:
            self.echo.works(self.delay + 32)
        elif db < TRUST_DB and len(self.taken) == self.taken.maxlen:
            self.echo.back()
            self._line_up()
        return db >= TRUST_DB

    def _voice_at(self, mic_at: int, n: int) -> np.ndarray | None:
        a = SEARCH + BLOCK + self.start + mic_at
        return self.voice[a:a + n] if a >= 0 and a + n <= len(self.voice) else None

    def _work(self) -> bool:
        if self.delay is None:
            n = RATE // 2
            if len(self.mic) - self.at < n:
                return False
            voice = self._voice_at(self.at - SEARCH, n + SEARCH)
            if voice is None or rms(voice) < 0.01:       # not enough of his voice in it yet
                self.at += BLOCK
                return False
            self.delay = max(0, find_delay(self.mic[self.at:self.at + n], voice, self.echo.delay) - 32)   # (a little early: never late)
        fired = False
        while len(self.mic) - self.at >= BLOCK and self.delay is not None:
            voice = self._voice_at(self.at - self.delay, BLOCK)
            if voice is None:
                if self.start + self.at - self.delay + SEARCH + BLOCK < 0:
                    self.at += BLOCK
                    continue
                break
            fired |= self._block(self.mic[self.at:self.at + BLOCK], voice)
            self.at += BLOCK
        return fired

    def _block(self, mic: np.ndarray, voice: np.ndarray) -> bool:
        left, echo = self.echo.block(mic, voice, learn=self.run < 3 and not self.unsure)   # (someone talking over him isn't echo to learn)
        speech = self.vad(np.clip(left * config.MIC_GAIN, -1, 1))
        l, e = rms(left), rms(echo)
        self.seen.append((rms(mic), e, l, speech))
        usual = float(np.median(self.ratios)) if len(self.ratios) >= 10 else 1.0
        expected = usual * e
        # Taking his voice away left as much as there was: that's not a person, it's his voice out of line.
        m2, e2, l2 = (np.square(self.seen[-6:]).sum(axis=0))[:3]
        amiss = e2 > 0.25 * m2 and l2 > 0.4 * m2 and m2 > (0.02 / config.MIC_GAIN) ** 2
        self.amiss = self.amiss + 1 if amiss else max(0, self.amiss - 1)
        over = not self.amiss and l > config.INTERRUPT_OVER_SELF * expected and l > self.floor and speech > config.VAD_THRESHOLD
        self.run = self.run + 1 if over else max(0, self.run - 1)
        self.kept.append((left, over))
        if self.run >= 2:
            if self.over_from is None or len(self.seen) - self.over_at > RATE / BLOCK:
                self.over_from = len(self.seen) - 2
            self.over_at = len(self.seen)
        if not over and e > 1e-4:
            self.ratios.append(max(l * l - self.room ** 2, 0.0) ** 0.5 / e)    # (a TV's share isn't his)
        if rms(voice) > 0.02:
            self.taken.append((rms(mic), l))
        trusted = self.trusted = self._trusted()
        if trusted and self.amiss * BLOCK > 0.25 * RATE:
            self.echo.back()
            self._line_up()
            return False
        self.wait -= 1
        if self.wait > 0 or self.unsure:
            self.run = 0
        if self.fired or not trusted or self.run * BLOCK < config.INTERRUPT_S * RATE:
            return False
        self.fired = True
        self.stopped_at = (self.start + self.at) / RATE
        return True

    def words(self) -> np.ndarray:
        """What was said over him, his voice taken out, at the ears' usual level."""
        if self.in_pause:
            kept = self.pauses.kept      # (before that pause it's mostly his own voice)
        else:
            # From where they began, and a little before. Where it's mostly his leftovers, softly: or he hears himself.
            got = list(self.kept)[-(len(self.seen) - (self.over_from or 0) + 8):]
            kept = [left if any(them for _, them in got[max(0, i - 2):i + 3]) else 0.15 * left for i, (left, _) in enumerate(got)]
        return np.concatenate(kept) * config.MIC_GAIN if kept else np.zeros(0, dtype=np.float32)

    def _talk_from(self) -> float | None:
        """When someone first seemed to talk over him, in seconds of his answer."""
        got = [x for x in ((self.pauses.talk_from - SEARCH - BLOCK) / RATE if self.pauses.talk_from is not None else None,
                           ((self.start or 0) + self.over_from * BLOCK) / RATE if self.over_from is not None else None)
               if x is not None]
        return round(min(got), 1) if got else None

    def report(self) -> dict:
        """How well it went, in numbers only."""
        s = np.array(self.seen[int(LEARN_S * RATE / BLOCK):]) if self.seen else np.zeros((0, 4))
        loud = s[s[:, 1] > np.median(s[:, 1])] if len(s) else s
        if not len(loud):
            return {}
        db = lambda a, b: round(20 * float(np.log10(np.median(a) / np.median(b))), 1)
        return {"seconds": round(len(self.seen) * BLOCK / RATE, 1), "delay_ms": round((self.delay or 0) / 16, 1),
                "mic_level": round(float(np.median(loud[:, 0])) * config.MIC_GAIN, 4),
                "mic_peak": round(float(np.abs(self.mic).max()), 3),
                "left_level": round(float(np.median(loud[:, 2])) * config.MIC_GAIN, 4),
                "left_loudest": round(float(np.quantile(loud[:, 2], 0.95)) * config.MIC_GAIN, 4),
                "removed_db": db(loud[:, 0], loud[:, 2]), "needed_level": round(self.floor * config.MIC_GAIN, 4),
                "stopped": self.fired, "by": ("pause" if self.in_pause else "voice") if self.fired else None,
                "stopped_at_s": self.stopped_at and round(self.stopped_at, 1), "talk_from_s": self._talk_from(),
                "jumps": self.jumps[-24:], "pauses": self.pauses.log[-24:]}


def main() -> None:
    import json
    import urllib.request
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{config.LIVE_VIEW_PORT}/status", timeout=3) as r:
            answers = json.load(r).get("interrupt") or []
    except OSError as e:
        sys.exit(f"the brain doesn't answer ({e}): start it first")
    if not answers:
        sys.exit("nothing yet: he needs firmware 0.4.7 and INTERRUPT set to \"measure\" or \"on\", and has to say "
                 "something longer than a second")
    for a in answers:
        print(json.dumps(a))


if __name__ == "__main__":
    main()
