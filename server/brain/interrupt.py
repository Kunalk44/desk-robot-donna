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
from collections import deque

import numpy as np

from . import config

RATE = 16_000
BLOCK = 512              # samples per step: 32 ms, the speech detector's step
PARTS = 5                # the echo is modelled this many blocks long (160 ms: the head, the desk, the near walls)
SEARCH = 4096            # how late his voice may reach the microphone after it was handed to the amp, in samples
NEAR = 600               # his voice reaches the microphone as late as the last time, give or take this many samples
TRUST_DB = 5.0           # less of his voice than this taken away: something is out of line, so believe nothing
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


class Listener:
    """One of his answers, from its first sound. `say()` takes his voice as it's sent to the robot, `hear()` the
    microphone; it returns True once, when someone is talking over him."""

    def __init__(self, echo: Echo, vad, background: float, caller: float) -> None:
        """background: how loud the room was before he began. caller: how loud whoever last said his name was (0 = not
        known). Both as the ears measure it: with the microphone's normal gain (config.MIC_GAIN)."""
        self.echo, self.vad = echo, vad
        echo.fresh()
        self.room = background / config.MIC_GAIN
        self.floor = max(config.INTERRUPT_OVER_ROOM * background, 0.4 * caller, config.INTERRUPT_MIN) / config.MIC_GAIN
        self.pause_floor = max(config.INTERRUPT_OVER_ROOM * background, config.INTERRUPT_PAUSE_MIN) / config.MIC_GAIN
        self.voice = np.zeros(SEARCH + BLOCK, dtype=np.float32)       # his voice; it starts SEARCH + BLOCK in
        self.mic = np.zeros(0, dtype=np.float32)
        self.start: int | None = None     # where in his voice (self.voice) the first microphone sample belongs
        self.stamp = 0                    # that, as the robot counts it, plus the samples heard since
        self.at = 0                       # samples of self.mic done
        self.delay: int | None = None
        self.ratios: deque[float] = deque(maxlen=int(3 * RATE / BLOCK))   # leftovers against his voice, when only he talks
        self.run = 0                      # blocks of someone talking, lately
        self.in_pause = 0                 # ... and in this pause of his
        self.quiet = 0                    # how long this pause has been
        self.wait = int(LEARN_S * RATE / BLOCK)      # blocks to go before anything counts
        self.off: deque[int] = deque(maxlen=5)       # how far the last few messages were from where they should be
        self.taken: deque[tuple[float, float]] = deque(maxlen=int(1.2 * RATE / BLOCK))   # lately, while he's heard: mic, left
        self.fired = False
        self.kept: deque[np.ndarray] = deque(maxlen=int(0.9 * RATE / BLOCK))   # what's left, lately: how their words began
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
            # His voice ran dry, or sound was lost on the way: line up again. (The positions jump about by a few
            # hundred samples; a smaller gap shows when they stay off.)
            if abs(stamp - self.stamp) > 1000 or (len(self.off) == 5 and abs(sorted(self.off)[2]) > 350):
                self.mic = self.mic[:self.at]        # (what waited there belongs to before the gap)
                self.start, self.stamp = stamp - self.at, stamp
                self._line_up()
            self.stamp += len(got)
            self.mic = np.concatenate([self.mic, got])
            return self._work()

    def _line_up(self) -> None:
        self.delay = None
        self.run = self.in_pause = 0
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
        left, echo = self.echo.block(mic, voice, learn=self.run < 3)   # (someone talking over him isn't echo to learn)
        self.kept.append(left)
        speech = self.vad(np.clip(left * config.MIC_GAIN, -1, 1))
        l, e = rms(left), rms(echo)
        self.seen.append((rms(mic), e, l, speech))
        usual = float(np.median(self.ratios)) if len(self.ratios) >= 10 else 1.0
        expected = usual * e
        over = l > config.INTERRUPT_OVER_SELF * expected and l > self.floor and speech > config.VAD_THRESHOLD
        self.run = self.run + 1 if over else max(0, self.run - 1)
        # Between his sentences there's nothing of his to be mistaken for them, so less is enough.
        self.quiet += 1
        if e >= self.pause_floor:
            self.in_pause = self.quiet = 0
        elif l > max(self.pause_floor, config.INTERRUPT_OVER_SELF * expected) and speech > config.VAD_THRESHOLD:
            self.in_pause += 1
        else:
            self.in_pause = max(0, self.in_pause - 1)
        if not over and e > 1e-4:
            self.ratios.append(max(l * l - self.room ** 2, 0.0) ** 0.5 / e)    # (a TV's share isn't his)
        if rms(voice) > 0.02:
            self.taken.append((rms(mic), l))
        trusted = self._trusted()
        self.wait -= 1
        if self.wait > 0:
            self.run = self.in_pause = 0
        if self.fired or not trusted or (self.run * BLOCK < config.INTERRUPT_S * RATE
                          and self.in_pause * BLOCK < config.INTERRUPT_PAUSE_TALK_S * RATE):
            return False
        self.fired = True
        return True

    def words(self) -> np.ndarray:
        """What was said over him, his voice taken out, at the ears' usual level."""
        kept = list(self.kept)
        if self.quiet and self.in_pause * BLOCK >= config.INTERRUPT_PAUSE_TALK_S * RATE:
            kept = kept[-self.quiet:]        # heard in a pause: what came before is mostly his own leftovers
        return np.concatenate(kept) * config.MIC_GAIN if kept else np.zeros(0, dtype=np.float32)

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
                "stopped": self.fired}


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
