"""Ears: listen on a microphone, cut the sound into turns, turn each one
into text.

Two possible microphones feed the same pipeline: the Mac's (sounddevice
stream) or the robot's PDM mic, whose frames arrive over the WebSocket and
are handed in through push_audio(). `source` picks which one is live.

Pipeline:  mic blocks → Segmenter (Silero VAD + Smart Turn, see turn.py) →
Transcriber (faster-whisper, local, no cloud) → on_utterance(text, ...)

Where a turn ends is decided the way people do it, not by a fixed silence:
a 0.2 s pause makes the Smart Turn model listen to the whole sentence and
judge whether you sound finished. If you do, Rocky answers right away; if
you sound mid-thought he keeps listening.
"""

from __future__ import annotations

import contextlib
import itertools
import queue
import re
import sys
import threading
import time
import traceback
from collections import deque
from collections.abc import Callable
from difflib import SequenceMatcher

import numpy as np

from . import commands, config, phrases
from .turn import VAD_CHUNK, SileroVAD, SmartTurn

SAMPLE_RATE = 16_000
BLOCK_SECONDS = 0.03  # 30 ms per mic block
BLOCK_SAMPLES = int(SAMPLE_RATE * BLOCK_SECONDS)
CHUNK_SECONDS = VAD_CHUNK / SAMPLE_RATE  # 32 ms: the VAD's step
# Listening for his name inside sound that doesn't stop (a TV, music): see Ears._listen_for_name.
NAME_WINDOW_S = 2.5      # each look hears this much
NAME_EVERY_S = 0.6       # a look this often...
NAME_BUSY = 0.25         # ...or less often, so looks never take more than this share of the time
WEAK_NAME = 0.007        # softer than this, his name alone isn't enough to wake him (real calls were 0.012 and up)
QUIET_NAME = 0.006       # ... and in a quiet room (the false wakes were 0.005 and softer, a real call once 0.0064)
GOES_ON_S = 3.5          # what begins this long after a turn is more of it, if he hasn't said anything yet
GOES_ON_LEVEL = 0.6      # ... if it's this much of its level, or louder
MORE_S = 2.0             # this long after a turn speech begins at config.CALLED_VAD already
NAME_HOLD_S = 0.75      # after his name and nothing else, this much quiet before the turn ends (at the next check: 0.8 s)
NAME_ALONE_S = 1.2      # ... if no more was said than this
COMMAND_S = 5.0         # a longer turn than this isn't one of his everyday requests (commands.py)
BUMP = 2.0               # a sound this many times louder than the room stands out (Segmenter.missed)
NAME_AFTER_S = 1.5       # only in a turn already this long: a shorter one ends by itself and is heard whole
CALL_MAX_S = 2.5         # a pause this early in a turn: "hey Rocky", and then the question? See Ears._called_already
NAMED_MAX_S = 8.0        # after his name, a question over a TV that won't go quiet is taken as finished by now


class HighPass:
    """One-pole high-pass (~120 Hz). The PDM mic puts out a DC offset and a lot
    of sub-150 Hz rumble that swamps the noise floor; speech doesn't live there."""

    def __init__(self, cutoff_hz: float = 120.0) -> None:
        self.a = 1.0 / (1.0 + 2.0 * np.pi * cutoff_hz / SAMPLE_RATE)
        self.prev_x = 0.0
        self.prev_y = 0.0

    def process(self, block: np.ndarray) -> np.ndarray:
        out = np.empty_like(block)
        px, py, a = self.prev_x, self.prev_y, self.a
        for i, x in enumerate(block):
            py = a * (py + x - px)
            px = x
            out[i] = py
        self.prev_x, self.prev_y = px, py
        return out


class Brighten:
    """The treble up, for the speech detector only. Rocky's microphone sits inside his case: against a normal one, a voice
    comes out with far too much at 600-800 Hz and too little above 1300 Hz. The speech model reads that well, but Silero
    took it for noise: seven clear sentences from the sofa scored 0.08 to 0.36, and 0.91 to 1.00 with this (Jan 1 2027).
    A high shelf: +12 dB above 1500 Hz (Audio EQ Cookbook, slope 1). Loudness, the speech model and the voices he knows
    stay on the sound as it is."""

    def __init__(self, hz: float = 1500.0, db: float = 12.0) -> None:
        a, w = 10 ** (db / 40), 2 * np.pi * hz / SAMPLE_RATE
        cos, root = np.cos(w), 2 * np.sqrt(a) * np.sin(w) / np.sqrt(2)
        a0 = (a + 1) - (a - 1) * cos + root
        self.b0 = float(a * ((a + 1) + (a - 1) * cos + root) / a0)
        self.b1 = float(-2 * a * ((a - 1) + (a + 1) * cos) / a0)
        self.b2 = float(a * ((a + 1) + (a - 1) * cos - root) / a0)
        self.a1 = float(2 * ((a - 1) - (a + 1) * cos) / a0)
        self.a2 = float(((a + 1) - (a - 1) * cos - root) / a0)
        self.reset()

    def reset(self) -> None:
        self._z1 = self._z2 = 0.0

    def process(self, sound: np.ndarray) -> np.ndarray:
        b0, b1, b2, a1, a2, z1, z2 = self.b0, self.b1, self.b2, self.a1, self.a2, self._z1, self._z2
        out = []
        for x in sound.tolist():
            y = b0 * x + z1
            z1 = b1 * x - a1 * y + z2
            z2 = b2 * x - a2 * y
            out.append(y)
        self._z1, self._z2 = z1, z2
        return np.clip(np.array(out, dtype=np.float32), -1.0, 1.0)


class BrightVAD:
    """The speech detector for sound from the robot's own microphone: see Brighten."""

    def __init__(self) -> None:
        self.vad, self.treble = SileroVAD(), Brighten()

    def reset(self) -> None:
        self.vad.reset()
        self.treble.reset()

    def __call__(self, chunk: np.ndarray) -> float:
        return self.vad(self.treble.process(chunk))


def loudness(levels: list[float]) -> float:
    """How loud a turn is, from the levels of its chunks with speech: what its loudest half second reaches (of a
    short one, its loudest quarter), so pauses, soft syllables and one clatter don't decide it."""
    if not levels:
        return 0.0
    return sorted(levels, reverse=True)[min(int(0.5 / CHUNK_SECONDS) - 1, len(levels) // 4)]


def crowd_gate(call: float, background: float) -> float:
    """Someone said his name, `call` loud, over sound that was already `background` loud (a TV, music): how loud talk
    has to be to be theirs and not the background's: in between, and never much over half of their own level, which goes
    up and down. 0 when it was quiet enough not to matter."""
    if background < call / 4:
        return 0.0
    return min((call * background) ** 0.5, 0.6 * call)


def clock(at: float) -> str:
    """16:38:04.6, for the log."""
    return time.strftime("%H:%M:%S", time.localtime(at)) + f".{int(at * 10) % 10}"


class Segmenter:
    """Feed float32 audio in (any block size); get whole turns (numpy arrays) out.

    Every 32 ms chunk goes through the VAD. A turn starts on the first speech
    chunk (a short pre-roll is kept so the first syllable isn't clipped) and
    ends when you sound finished: after TURN_PAUSE_SECONDS of quiet the Smart
    Turn model judges the whole turn. Complete → the turn ends now. Incomplete
    → keep listening and re-judge every TURN_RECHECK_SECONDS, giving up after
    TURN_MAX_SILENCE of quiet. `on_speech_start` fires once per turn after
    CANCEL_MIN_SPEECH of speech, so the brain can stop a reply in progress.
    """

    def __init__(
        self,
        vad: SileroVAD,
        judge: SmartTurn | None,
        on_speech_start: Callable[[], None] | None = None,
        pre_roll: float = 0.3,
        min_length: float = 0.4,
        max_length: float = 15.0,
        floor: Callable[[], float] | None = None,
    ) -> None:
        self.vad = vad
        self.dull = False                # the sound comes from the robot's own microphone: see Brighten
        self._brighten = Brighten()
        self.judge = judge
        self.on_speech_start = on_speech_start
        self.floor = floor or (lambda: 0.0)   # quieter than this, right now, is faraway talk (config.NEARBY_LEVEL)
        self.pre_roll: deque[np.ndarray] = deque(maxlen=max(1, int(pre_roll / CHUNK_SECONDS)))
        self.min_chunks = int(min_length / CHUNK_SECONDS)
        self.max_chunks = int(max_length / CHUNK_SECONDS)
        self.apply_config()
        self._pending = np.zeros(0, dtype=np.float32)  # samples not yet a full VAD chunk
        self._last_push = 0.0
        self._heard: deque[float] = deque(maxlen=int(10 / CHUNK_SECONDS))   # the level of each chunk, last 10 s
        self.newest: deque[np.ndarray] = deque(maxlen=int(NAME_WINDOW_S / CHUNK_SECONDS))   # the last seconds of sound
        self.ran_on = False      # the last turn was cut at its limit, not ended: this one is more of the same
        self.background = 0.0    # how loud the room already was when this turn began
        self.only_name: Callable[[np.ndarray], bool] | None = None    # is that just his name? (Ears sets it)
        self.gate = 0.0          # in a turn cut out by named(): quieter than this is the TV or music, not them
        self._limit = self.max_chunks
        self.current: list[np.ndarray] = []
        self.quiet_run = 0
        self.levels: list[float] = []   # of this turn's chunks with speech
        self.level = 0.0                # how loud the finished turn was (loudness())
        self.speaking = False
        self.announced = False   # on_speech_start fired for this turn
        self.started_at = 0.0    # wall-clock time the current turn began
        self.ended_at = 0.0      # wall-clock time of the last speech in the finished turn
        self._last_loud_at = 0.0
        self._next_check = 0
        self.speech_prob = 0.0   # VAD output for the latest chunk (for `mic`)
        self.last_decision = ""  # why the last turn ended (for logs)
        # The last ~2 s, chunk by chunk: (time, level, VAD score, counted as voice), for the dashboard's strip, which
        # shows one bar per look (5 a second): the latest 32 ms chunk alone was often a gap between syllables.
        self._recent: deque[tuple[float, float, float, bool]] = deque(maxlen=64)
        self._recent_lock = threading.Lock()
        self.score = 0.0         # the highest speech score of this turn
        self.missed: list[tuple[float, float, float, float]] = []   # sounds that stood out, but weren't taken for words:
        #                                                             seconds, level, background, speech score
        self._bump: list[tuple[float, float]] = []                  # (level, speech score) of the one going on
        self._bump_room = 0.0
        self._more_until = 0.0                      # the last turn just ended: they may go on, softer
        self._eager_until = 0.0                     # he was just called: the question may come softly
        self._since_name: list[tuple[float, float, float]] = []   # (time, speech score, level) of each chunk since

    def drop_turn(self) -> None:
        """Forget what was going on, and listen for the next turn."""
        self.speaking = self.announced = self.ran_on = False
        self.gate, self.quiet_run = 0.0, 0
        self.current, self.levels, self.missed, self._bump = [], [], [], []
        self._pending = np.zeros(0, dtype=np.float32)
        self.pre_roll.clear()
        self.newest.clear()
        self._brighten.reset()
        if hasattr(self.vad, "reset"):
            self.vad.reset()

    def expect_question(self, still: float | None = None) -> None:
        """Someone said his name and nothing else yet. still: that holds for this many seconds more."""
        if still is None:
            self._since_name = []
        self._eager_until = max(self._eager_until, time.time() + (config.CALLED_S if still is None else still))

    def since_name(self, head: Callable[[float], str] | None = None) -> str:
        """What the microphone brought in that time, in numbers, for the log: why was a question not heard?
        head: what his head was doing at a time ("turning", ...), to tell the hum of his motors from the room."""
        got = self._since_name[:]
        if not got:
            return "no sound came from the microphone"
        best = max(got, key=lambda g: g[1])
        by_second: dict[int, float] = {}
        for at, prob, _ in got:
            second = int(at - got[0][0])
            by_second[second] = max(by_second.get(second, 0.0), prob)
        return (f"from {clock(got[0][0])}, {len(got) * CHUNK_SECONDS:.1f} s of sound, speech score at most {best[1]:.2f} (at level {best[2]:.4f}; "
                f"{config.CALLED_VAD} starts a turn), loudest {max(g[2] for g in got):.4f}, score by second "
                + " ".join(f"{p:.2f}" for p in by_second.values()) + self._by_head(got, head))

    @staticmethod
    def _by_head(got: list[tuple[float, float, float]], head: Callable[[float], str] | None) -> str:
        if head is None:
            return ""
        parts: dict[str, list[tuple[float, float]]] = {}
        for at, prob, level in got:
            parts.setdefault(head(at), []).append((prob, level))
        usual = lambda levels: float(np.median(levels))
        out = ""
        for how, p in parts.items():
            said = [level for prob, level in p if prob >= config.CALLED_VAD]
            out += (f"; head {how} {len(p) * CHUNK_SECONDS:.1f} s: usually {usual([x[1] for x in p]):.4f} loud, at most "
                    f"{max(x[1] for x in p):.4f}, score at most {max(x[0] for x in p):.2f}, "
                    + (f"{len(said) * CHUNK_SECONDS:.1f} s of speech at {usual(said):.4f}" if said else "no speech"))
        return out

    def apply_config(self) -> None:
        """Re-read the timing knobs from config (they can change at runtime)."""
        self.pause_chunks = max(1, int(config.TURN_PAUSE_SECONDS / CHUNK_SECONDS))
        self.recheck_chunks = max(1, int(config.TURN_RECHECK_SECONDS / CHUNK_SECONDS))
        self.max_quiet_chunks = max(self.pause_chunks, int(config.TURN_MAX_SILENCE / CHUNK_SECONDS))
        self.confirm_chunks = max(1, int(config.CANCEL_MIN_SPEECH / CHUNK_SECONDS))

    @property
    def talking(self) -> bool:
        """Someone has been speaking for at least CANCEL_MIN_SPEECH."""
        return self.speaking and self.announced

    def recent(self, seconds: float) -> tuple[float, float, bool]:
        """Over the last `seconds`: the loudest level, the highest speech score, and whether any of it counted as
        voice (with the softer cutoff that holds once someone has started talking, as the turn itself uses)."""
        since = time.time() - seconds
        with self._recent_lock:
            got = [r for r in self._recent if r[0] >= since]
        if not got:
            return 0.0, 0.0, False
        return max(r[1] for r in got), max(r[2] for r in got), any(r[3] for r in got)

    def push(self, block: np.ndarray) -> np.ndarray | None:
        now = time.time()
        if now - self._last_push > 1.0:
            # A gap in the audio means we were muted (Rocky was talking):
            # don't glue stale pre-roll onto whatever comes next.
            self._pending = np.zeros(0, dtype=np.float32)
            self.pre_roll.clear()
            self.newest.clear()
            self._brighten.reset()
            self.ran_on = False
        self._last_push = now
        block = np.asarray(block, dtype=np.float32)
        self._pending = np.concatenate([self._pending, block]) if len(self._pending) else block
        result = None
        while len(self._pending) >= VAD_CHUNK:
            chunk, self._pending = self._pending[:VAD_CHUNK], self._pending[VAD_CHUNK:]
            got = self._step(chunk)
            if got is not None and result is None:
                result = got
        return result

    def _step(self, chunk: np.ndarray) -> np.ndarray | None:
        prob = self.vad(self._brighten.process(chunk) if self.dull else chunk)
        self.speech_prob = prob
        # Match Silero's separate start/stop cutoffs: once a voice has started,
        # keep its softer syllables instead of treating them as a turn-ending
        # pause. Derive from the live setting so console tuning affects both.
        threshold = config.VAD_THRESHOLD
        if self.speaking:
            threshold = max(0.01, threshold - 0.15)
        elif time.time() < max(self._eager_until, self._more_until):
            threshold = min(threshold, config.CALLED_VAD)
        loud = prob > threshold
        level = float(np.sqrt(np.mean(chunk * chunk)))
        self._heard.append(level)
        self.newest.append(chunk)
        if loud and self.gate:   # (the last 0.16 s: a soft syllable between loud ones is still theirs)
            loud = max(list(self._heard)[-5:]) >= self.gate
        with self._recent_lock:
            self._recent.append((time.time(), level, prob, loud))
        if time.time() < self._eager_until:
            self._since_name.append((time.time(), prob, level))
        if not self.speaking:
            self.pre_roll.append(chunk)
            self._note(level, prob, loud)
            if loud:
                self.score = prob
                self.speaking = True
                self.announced = False
                self.started_at = time.time()
                self._last_loud_at = self.started_at
                self.current = list(self.pre_roll)
                self.quiet_run = 0
                self.levels = [level]
                self._next_check = self.pause_chunks
                self.background = self._room(len(self.pre_roll))
                self._limit = self.max_chunks
            return None

        self.current.append(chunk)
        self.score = max(self.score, prob)
        if loud:
            self.quiet_run = 0
            self.levels.append(level)
            self._last_loud_at = time.time()
            self._next_check = self.pause_chunks
            # (faraway talk isn't announced: it mustn't cut off a reply)
            if not self.announced and len(self.levels) >= self.confirm_chunks and loudness(self.levels) >= self.floor():
                self.announced = True
                if self.on_speech_start is not None:
                    self.on_speech_start()
            if len(self.current) >= self._limit:
                return self._finish("max length reached")
            return None

        self.quiet_run += 1
        if self.quiet_run >= self.max_quiet_chunks:
            return self._finish(f"{self.quiet_run * CHUNK_SECONDS:.1f}s of quiet")
        if self.quiet_run >= self._next_check:
            self._next_check = self.quiet_run + self.recheck_chunks
            pause = self.quiet_run * CHUNK_SECONDS
            if self.judge is None:
                return self._finish(f"{pause:.1f}s pause")
            p = self.judge.complete_probability(np.concatenate(self.current))
            if config.TURN_THRESHOLD < p < config.TURN_SURE and pause < NAME_HOLD_S:
                print(f"  (turn: maybe finished, p={p:.2f} after {pause:.1f}s pause — still listening)")
            elif p > config.TURN_THRESHOLD and self._just_called(pause):
                print("  (turn: his name and nothing else yet — still listening)")
            elif p > config.TURN_THRESHOLD:
                return self._finish(f"sounds finished, p={p:.2f} after {pause:.1f}s pause, {self.judge.last_ms:.0f} ms")
            else:
                print(f"  (turn: not finished, p={p:.2f} after {pause:.1f}s pause — still listening)")
        return None

    def _just_called(self, pause: float) -> bool:
        """"Rocky." and a breath, before the request: 0.2 s of quiet sounds finished, and cut the two apart."""
        if pause >= NAME_HOLD_S or self.only_name is None or self.gate or len(self.levels) * CHUNK_SECONDS > NAME_ALONE_S:
            return False
        return self.only_name(np.concatenate(self.current))

    def _note(self, level: float, prob: float, taken: bool) -> None:
        """Between turns: a sound clearly louder than the room, as long as a call, that didn't count as speech."""
        if taken:
            self._bump = []
            return
        if not self._bump or len(self._bump) * CHUNK_SECONDS > 1.5:    # (something that stays is the room)
            self._bump_room = self._room(1)
        if level > max(BUMP * self._bump_room, 0.008):
            self._bump.append((level, prob))
        elif self._bump:
            seconds = len(self._bump) * CHUNK_SECONDS
            if 0.2 <= seconds <= 1.5:
                self.missed.append((seconds, loudness([b[0] for b in self._bump]), self._bump_room, max(b[1] for b in self._bump)))
            self._bump = []

    def _room(self, skip: int) -> float:
        """How loud it was before the last `skip` chunks (the level its louder quarter reached, so a TV's pauses
        between sentences don't count as quiet)."""
        before = sorted(list(self._heard)[:-skip])
        return before[int(0.75 * len(before))] if before else 0.0

    def named(self) -> None:
        """His name was just said in the `newest` seconds of a turn that was going on already, because of a TV or
        music: their turn starts here. What came before is dropped, and from now on only talk about as loud as
        theirs keeps the turn open, so it can end while the TV goes on."""
        chunks = len(self.newest)
        self.current = list(self.newest)
        self.background = self._room(chunks)
        self.levels = list(self._heard)[-chunks:]
        call = loudness(self.levels)
        # (in a quiet room there's nothing to keep out: a question is often said much softer than the call before it)
        crowd = crowd_gate(call, self.background)
        self.gate = max(call / 3, crowd) if crowd else 0.0
        self.started_at = time.time() - len(self.current) * CHUNK_SECONDS
        self._limit = len(self.current) + int(NAMED_MAX_S / CHUNK_SECONDS)
        self.announced = True
        if self.on_speech_start is not None:
            self.on_speech_start()

    def _finish(self, why: str) -> np.ndarray | None:
        turn = self.current
        self.speaking = False
        self.announced = False
        self.gate = 0.0
        self.ended_at = self._last_loud_at
        self.current = []
        self.pre_roll.clear()
        self.last_decision = why
        self.ran_on = why == "max length reached"
        if self.score >= config.VAD_THRESHOLD and len(turn) - self.quiet_run >= self.min_chunks:
            self._more_until = time.time() + MORE_S     # (a soft one that began that way doesn't buy another)
        self.level = loudness(self.levels)
        if len(turn) - self.quiet_run < self.min_chunks:
            self.missed.append((len(self.levels) * CHUNK_SECONDS, self.level, self.background, self.score))
            return None  # a click or a cough, not words
        return np.concatenate(turn)


class Transcriber:
    """Local speech-to-text. The first run downloads the model (~150 MB for
    base.en) into ~/.cache; after that it's offline."""

    def __init__(self, model_name: str = config.STT_MODEL) -> None:
        from faster_whisper import WhisperModel  # slow import, keep it lazy

        self.multilingual = not model_name.endswith(".en")
        revision = config.STT_REVISIONS.get(model_name)
        self.model = None
        if self.multilingual and sys.platform == "darwin":
            # The multilingual model is about three times slower than base.en on the CPU; an Apple Silicon GPU
            # brings it back near a second. The library calls that backend experimental, so the CPU is the fallback.
            try:
                self.model = WhisperModel(model_name, device="mps", compute_type="float16", revision=revision)
            except Exception as e:
                print(f"(speech model: the Mac's GPU didn't work, using the CPU: {e})")
        if self.model is None:
            self.model = WhisperModel(
                model_name, device="cpu", compute_type="int8", cpu_threads=config.STT_THREADS, revision=revision,
            )
        self._glance_prompt: tuple[list[int], list[int]] | None = None   # without and with the hint
        self._glance_whole = False
        self.dull = False      # the sound comes from the robot's own microphone: see Brighten
        self.language = "en"   # what the last utterance was in: "en" or "hi" (Hindi, and Punjabi written like it)

    def transcribe(self, audio: np.ndarray) -> str:
        """The words of a whole turn. Taken for Hindi or Punjabi, his name can come out as something else: then it's looked
        for in English too, and "Rocky, " put in front. Not sure about the language: his name in English decides it."""
        language, sure = self.detect(audio) if self.multilingual else ("en", True)
        text = self._words(audio, language)
        if language != "en" and not (strip_wake_word(text)[0] or addressed(text)[0]):
            start = audio[:int(3 * SAMPLE_RATE)]
            if called_by_name(self.glance(start)) and his_name_in(self.glance(start, hint=False)):
                print("  (his name was in it, in English)")
                text = f"{config.ROBOT_NAME}, {text}" if sure else self._words(audio, "en")
        return text

    def _words(self, audio: np.ndarray, language: str) -> str:
        self.language = language
        if self.dull:
            # (the library leaves out what isn't speech by the same detector, so it needs the same help to hear it)
            from faster_whisper.vad import VadOptions, get_speech_timestamps
            spans = get_speech_timestamps(Brighten().process(audio), VadOptions(min_silence_duration_ms=2000))
            if not spans:
                return ""
            audio = np.concatenate([audio[s["start"]:s["end"]] for s in spans])
        segments, _ = self.model.transcribe(
            audio,
            language=language,
            beam_size=1,
            vad_filter=not self.dull,
            # Tells the model the name to expect; without this "Rocky" comes
            # out as "right" / "righty" about half the time.
            initial_prompt=config.STT_PROMPT if language == "en" else config.STT_PROMPT_HI,
            # Unclear sound (a show in the background) can set the model repeating itself. The library then tries up to five
            # more times, and that took 7 s, with a call waiting behind it: one more try, and no more words than fit.
            temperature=(0.0, 0.4),
            max_new_tokens=min(160, 40 + int(20 * len(audio) / SAMPLE_RATE)),
        )
        return " ".join(s.text.strip() for s in segments).strip()

    def glance(self, audio: np.ndarray, hint: bool = True) -> str:
        """The words in a few seconds of sound, quickly and in English only: just to look for his name. The model is
        given only those seconds, not the 30 it normally pads to, which is most of the work. hint: tell it to expect
        his name; it then finds it in more noise, but now and then also where nobody said it."""
        import ctranslate2
        from faster_whisper.audio import pad_or_trim
        if self._glance_prompt is None:
            words = self.model.hf_tokenizer.encode(" " + config.STT_PROMPT, add_special_tokens=False).ids
            ids = ["<|startofprev|>"], ["<|startoftranscript|>"] + (
                ["<|en|>", "<|transcribe|>"] if self.multilingual else []) + ["<|notimestamps|>"]
            special = [[self.model.hf_tokenizer.token_to_id(t) for t in part] for part in ids]
            self._glance_prompt = special[1], special[0] + words + special[1]
        features = self.model.feature_extractor(audio)
        want = int(len(audio) / SAMPLE_RATE * 100) + 100   # 10 ms frames, and a second of silence after
        if not self._glance_whole:
            try:
                encoded = self.model.encode(pad_or_trim(features, want - want % 2))
            except (ValueError, RuntimeError) as e:
                print(f"(looking for his name: this speech model wants its full 30 s: {e})")
                self._glance_whole = True
        if self._glance_whole:
            encoded = self.model.encode(pad_or_trim(features, 3000))
        prompt = self._glance_prompt[hint]
        out = self.model.model.generate(encoded, [prompt], beam_size=1, max_length=len(prompt) + 24)
        return self.model.hf_tokenizer.decode(out[0].sequences_ids[0]).strip()

    def command(self, audio: np.ndarray, written: str) -> tuple[str, float] | None:
        """One of his everyday requests (commands.py), when that's what the sound is most like. written: what transcribe()
        made of it, without his name."""
        from faster_whisper.audio import pad_or_trim
        tokens = self.model.hf_tokenizer
        want = int(len(audio) / SAMPLE_RATE * 100) + 100
        want = 3000 if self._glance_whole else want - want % 2
        encoded = self.model.encode(pad_or_trim(self.model.feature_extractor(audio), want))
        special = lambda *names: [tokens.token_to_id(n) for n in names]
        prompt = (special("<|startofprev|>") + self._ids(config.STT_PROMPT) + special("<|startoftranscript|>")
                  + (special("<|en|>", "<|transcribe|>") if self.multilingual else []))

        def fits(sentence: str) -> float:
            ids = self._ids(f"{config.ROBOT_NAME}, {sentence.rstrip('.,!? ')}.")
            return float(np.log(np.maximum(self.model.model.align(encoded, prompt, [ids], want // 2)[0].text_token_probs, 1e-12)).sum())

        return commands.match(fits, written)

    def _ids(self, text: str) -> list[int]:
        """Tokens, word by word: this model's tokenizer file lacks one rule, and cuts "turn" and "to" in two."""
        tokens, ids = self.model.hf_tokenizer, []
        for word in text.split():
            bare = re.match(r"\w*", word)[0]
            whole = tokens.token_to_id("\u0120" + bare) if bare else None
            rest = word if whole is None else word[len(bare):]
            ids += [whole] if whole is not None else []
            ids += tokens.encode((" " if whole is None else "") + rest, add_special_tokens=False).ids if rest else []
        return ids

    def detect(self, audio: np.ndarray) -> tuple[str, bool]:
        """English, or Hindi / Punjabi ("hi")? And whether that's clear. Judged on what comes after the first second, because an English "hey
        Rocky" at the start would otherwise make every sentence look English. Only these languages count: Hindi
        is often taken for Urdu (the same spoken language), and Punjabi is written down best as Hindi."""
        tail = audio[SAMPLE_RATE:] if len(audio) > 2.5 * SAMPLE_RATE else audio
        try:
            _, _, probs = self.model.detect_language(tail)
        except Exception as e:  # never lose the utterance over this
            print(f"(language detection failed, hearing English: {e})")
            return "en", False
        language = pick_language(probs := dict(probs))
        return language, language == "en" or probs.get("en", 0.0) < 0.15


def pick_language(probs: dict[str, float]) -> str:
    """The speech model's guess, narrowed to what he speaks: "en", or "hi" for Hindi (Urdu is the same spoken
    language) and Punjabi."""
    indic = probs.get("hi", 0.0) + probs.get("ur", 0.0) + probs.get("pa", 0.0)
    return "hi" if indic > probs.get("en", 0.0) else "en"


_WAKE_CLEAN = re.compile(r"[^a-z' ]+")


def normalize(text: str) -> str:
    return " ".join(_WAKE_CLEAN.sub(" ", text.lower()).split())


def _wake_pattern() -> re.Pattern:
    # "hey rocky" -> matches "Hey, Rocky!" etc.: any punctuation/space between
    # the words, case-insensitive, and swallows the punctuation after it.
    alts = "|".join(r"\W+".join(map(re.escape, p.split())) for p in config.WAKE_PHRASES)
    pattern = rf"\b(?:{alts})\b"
    if config.MULTILINGUAL and config.WAKE_PHRASES_HI:
        # The same in Devanagari / Gurmukhi. \b doesn't work there (vowel signs aren't word characters to it), so
        # the name just mustn't run on into more letters.
        hi = "|".join(r"[\s,.!?।]+".join(map(re.escape, p.split())) for p in config.WAKE_PHRASES_HI)
        pattern = rf"(?:{pattern}|(?<![\w\u0900-\u0963\u0966-\u0a7f])(?:{hi})(?![\w\u0900-\u0963\u0966-\u0a7f]))"
    return re.compile(rf"{pattern}[\s,.!?:;।-]*", re.IGNORECASE)


_WAKE_RE = _wake_pattern()


# "If you say hey Rocky, he wakes up", "just say, hey Rocky": his name told to someone else. ("I said hey Rocky" is a call again.)
_TOLD = re.compile(r"(?:\b(?:if|when|whenever|once|until|unless|after|before|every time|each time|how)\b[^.!?]*\b(?:say|says|said|saying|yell|call|shout)|"
                   r"\b(?:you|just|to|can|could|must|should|don't|she|he|they|people|and|then|or) (?:just |only |always )?(?:say|says|saying|yell|shout)|^\W*(?:say|saying)|"
                   r"\b(?:the )?(?:words?|phrase)(?: is| are)?)\W*$", re.IGNORECASE)


def _told(before: str) -> bool:
    return _TOLD.search(before) is not None and not re.search(r"\b(?:what|did|does) [^.!?]*$", before, re.IGNORECASE)


def told_to_others(text: str) -> bool:
    """His name is in it, but only as what someone else should say."""
    return not strip_wake_word(text)[0] and not addressed(text)[0] and any(
        _told(text[:m.start()]) for m in itertools.chain(_WAKE_RE.finditer(text), _NAME_RE.finditer(text)))


def strip_wake_word(text: str) -> tuple[bool, str]:
    """('Hey Rocky, what's 9 times 16?') -> (True, "what's 9 times 16?").
    The question keeps its digits, punctuation and case — the brain needs
    them. Returns (False, text) when no wake phrase is present."""
    for m in _WAKE_RE.finditer(text):
        # ("a rocky" is often "hey Rocky", but not in "we had a rocky start")
        if _told(text[:m.start()]):
            continue
        if normalize(m.group()) != "a rocky" or (not text[:m.start()].strip() and not _NOT_HIM.match(normalize(text[m.end():]))):
            return True, text[m.end():].strip()
    return False, text.strip()


# "Rocky, ..." without the "hey". A comma after his name says it's a call; without one (the speech model often leaves it
# out) it takes a word that begins a request, because "Rocky is asleep" and "Rocky paused the music" are about him.
_LEAD = r"(?:(?:hey|hi|hello|ok|okay|oh|so|well|um|uh|yo|and|but|please|now|no|yes|yeah|alright|all right|listen|wait|sorry|thanks|thank you|good morning)\W+){0,2}"
_ASK = (r"(?:what|whats|what's|when|where|where's|who|who's|why|how|how's|which|(?:is|does|did|was) (?:it|there|that|this|anyone|she|he)|are (?:you|we|there|they)|"
        r"(?:can|could|will|would|do|did|should|have) (?:you|we|i|they)|(?:i|i'm|i'll|i'd|we|we're|let's|please|don't|it's|there's)|"
        r"play|pause|paws|stop|resume|continue|skip|next|turn|switch|shut|set|put|make|tell|say|sing|dance|show|open|close|start|go|come|look|find|follow|"
        r"call|give|get|bring|wake|remind|remember|forget|read|search|check|change|add|help|watch|listen|be quiet|quiet|louder|softer|quieter|volume|"
        r"lower|raise|mute|unmute|good (?:morning|night|evening|job|boy)|thanks|thank you|hello|hi|bye|goodbye|never mind|sleep|restart|update)\b")
_MISHEARD = r"(?:plays|paused|pauses|turns|turned|stops|stopped)\b"      # how "Rocky, play some jazz" can come out
_NOT_HIM = re.compile(r"(?:start|road|roads|mountain|mountains|relationship|marriage|patch|path|terrain|shore|beach|coast|ground|ride|year|horror|"
                      r"film|films|movie|movies|balboa|time|times|one|the)\b")
_ABOUT = re.compile(r"(?:\b(?:a|an|the|this|that|of|in|called|named|name is|about|with|mr|is|was|my|our|your|very|too|so|pretty)\W+)$", re.IGNORECASE)


def _name_patterns() -> tuple[re.Pattern, re.Pattern, re.Pattern, re.Pattern]:
    name = r"rock(?:y|ie|ey|i)" if config.ROBOT_NAME == "Rocky" else re.escape(config.ROBOT_NAME.lower())
    alone = rf"{_LEAD}{name}"
    hi = r"(?:रॉकी|राकी|रोकी|रॉकि|ਰੌਕੀ|ਰਾਕੀ)"
    return (re.compile(rf"(?:^|(?<=[.!?…।])\s*|\n){alone}(?:\s*[,:;!?.…।-]+\s*|\s+(?={_ASK}|{_MISHEARD})|\s*$)", re.IGNORECASE),
            re.compile(rf"\b{name}\s*,?\s+(?={_ASK})", re.IGNORECASE),
            re.compile(rf"\S\s*,\s*{name}[\s.!?…।]*$", re.IGNORECASE),
            re.compile(rf"^\W*(?:(?:हे|हेय|ओके|ओ|अरे|सुनो|ਹੇ|ਓਕੇ|ਓਏ|ਸੁਣੋ)[\s,.!?।]+)?{hi}(?![\w\u0900-\u0963\u0a00-\u0a7f])"
                       r"(?![\s,.!?।]*(?:है|हैं|था|थी|ने|को|का|की|के|से|भी|और|में|पर|ਹੈ|ਸੀ|ਨੇ|ਨੂੰ|ਦਾ|ਦੀ|ਦੇ|ਤੇ|ਵੀ|ਅਤੇ)(?:\s|$))[\s,.!?।]*"))


_BEGINS, _INSIDE, _ENDS, _BEGINS_HI = _name_patterns()


# "Go to sleep" is for him when it's what he's asked, not when it's mentioned ("... and then I'm going to go to sleep").
_SLEEP = (rf"(?:{'|'.join(map(re.escape, sorted(config.SLEEP_PHRASES, key=len, reverse=True)))}|go back to sleep)")
_LIGHTS_OFF = (r"(?:(?:turn|switch|shut) (?:it|everything|all|the lights?)(?: all)? off|"
               r"(?:turn|switch|shut) off (?:everything|it all|the lights?))")
_SLEEP_HIM = rf"(?:{re.escape(normalize(config.ROBOT_NAME))}|buddy|my friend)"
_SLEEP_LEAD = (rf"(?:(?:{_SLEEP_HIM}|hey|hi|ok|okay|alright|all right|well|so|no|yes|yeah|oh|and|now|then|just|please|thanks|thank you|"
               rf"that ?'?s (?:all|it|enough)|we ?'?re done|never ?mind|nothing|forget it|it ?'?s (?:fine|okay|ok|nothing)|sorry|just|enough|{_LIGHTS_OFF}|(?:can|could|will|would) you|i said) )*")
_SLEEP_TAIL = (rf"(?: (?:{_SLEEP_HIM}|{_LIGHTS_OFF}|now|please|then|again|for now|for tonight|tonight|everyone|thanks|thank you|okay|ok|"
               r"sleep well|see you tomorrow|time for bed|(?:i ?'?m|we ?'?re) going to (?:bed|sleep)))*")
_ASKS_SLEEP = re.compile(rf"{_SLEEP_LEAD}{_SLEEP}{_SLEEP_TAIL}")
_ASKS_SLEEP_NAMED = re.compile(rf"{_SLEEP_LEAD}(?:(?:you (?:can|should|may)|(?:it ?'?s )?time to|say) )?(?:{_SLEEP}|sleep){_SLEEP_TAIL}")
_CLAUSE = re.compile(r"[.!?;:,]+(?:\s+|$)")


def asks_sleep(text: str, named: bool) -> bool:
    """He's told to go to sleep. `named`: they were talking to him by name, so it may come anywhere in what they say."""
    norm = normalize(text)
    if not any(p in norm for p in config.SLEEP_PHRASES) and not (named and re.search(r"\bsleep\b", norm)):
        return False
    if (_ASKS_SLEEP_NAMED if named else _ASKS_SLEEP).fullmatch(norm):
        return True
    clauses = [normalize(c) for c in _CLAUSE.split(text) if c.strip()]
    if clauses and _ASKS_SLEEP.fullmatch(clauses[-1]):
        return True              # ("Not you. Go to sleep.")
    return named and any(_ASKS_SLEEP_NAMED.fullmatch(normalize(c)) for c in _CLAUSE.split(text) if c.strip())


_REQUEST = re.compile(rf"(?:^|[.!?,।]\s*){_LEAD}(?!(?:i|i'm|i'll|i'd|we|we're|it's|there's|thanks|thank you|hello|hi|bye|goodbye|sleep)\b){_ASK}"
                      r"|\bi(?:'m| am) home\b|\bi(?:'d like| want| need)\b|\?", re.IGNORECASE)


def clear_request(text: str) -> bool:
    """Whether it asks for something by its form: a question, or a word that begins a request. In Hindi or Punjabi nothing
    here can tell, so that counts."""
    return _REQUEST.search(text) is not None or any(c.isalpha() and ord(c) > 0x900 for c in text)


_QUIET = (rf"(?:{'|'.join(map(re.escape, sorted(config.HUSH_PHRASES, key=len, reverse=True)))}|stay quiet|"
          r"keep quiet|stop (?:speaking|answering))")
# ... or that nobody was talking to him
_NOT_YOU = (r"(?:(?:that|it|this) ?(?:'?s|is|was) (?:just |only )?(?:the |a |our )?(?:tv|t v|television|telly|show|movie)(?: talking)?|"
            r"(?:you ?'?re|you are|you were) (?:just )?(?:listening to|hearing|answering) (?:the )?(?:tv|t v|television|show|movie)|"
            r"(?:(?:i|we)(?: ?'?m| ?'?re| am| are| was| were) |i said )?not talking to you|"
            r"(?:nobody|no one)(?: ?'?s| is| was)? (?:talking to|called|asked) you|(?:i|we) did(?:n't| not|nt| n t) (?:call|ask|say) (?:you|anything))")
_ONLY_LEAD = re.compile(_SLEEP_LEAD)
_ASKS_QUIET = re.compile(rf"{_SLEEP_LEAD}(?:just )?{_QUIET}{_SLEEP_TAIL}")
_ASKS_QUIET_NAMED = re.compile(rf"{_SLEEP_LEAD}(?:just )?(?:{_QUIET}|{_NOT_YOU}|nothing|never ?mind|forget it|(?:please )?(?:quiet|silence|hush|enough|stop it|go away|that ?'?s enough)){_SLEEP_TAIL}")


def asks_quiet(text: str, named: bool) -> bool:
    """He's told to be quiet, or that it wasn't for him, the same way."""
    if (_ASKS_QUIET_NAMED if named else _ASKS_QUIET).fullmatch(normalize(text)):
        return True
    clauses = [normalize(c) for c in _CLAUSE.split(text) if normalize(c)]
    if not named or not clauses:
        return False
    # ("Never mind. What time is it?" isn't; "That's not me. Stop talking." is)
    return _ASKS_QUIET.fullmatch(clauses[-1]) is not None or (
        any(_ASKS_QUIET_NAMED.fullmatch(c) for c in clauses)
        and all(_ASKS_QUIET_NAMED.fullmatch(c) or _ONLY_LEAD.fullmatch(c + " ") for c in clauses))


def addressed(text: str) -> tuple[str, str]:
    """"Rocky, pause the TV" -> ("begins", "pause the TV"); "pause the TV, Rocky" -> ("ends", the whole of it); "Rocky." ->
    ("begins", ""). "I'm Alex. Rocky." -> ("after", all of it): his name alone after something else. ("", text) when he's only talked about: "Rocky is asleep", "a rocky start", "the Rocky films"."""
    text = text.strip()
    m = _BEGINS.search(text) or (_BEGINS_HI.search(text) if config.MULTILINGUAL and config.ROBOT_NAME == "Rocky" else None)
    if m is None:
        m = next((m for m in _INSIDE.finditer(text) if not _ABOUT.search(text[:m.start()]) and not _told(text[:m.start()])), None)
    if m is not None:
        rest = text[m.end():].strip()
        return ("after", text) if not rest and text[:m.start()].strip() else ("begins", rest)
    return "ends" if (m := _ENDS.search(text)) and not _told(text[:m.start() + 1]) else "", text


def called_by_name(text: str) -> bool:
    """Whether a glance() has a call to him in it. Stricter than strip_wake_word: TV talk gets many more of these
    looks, and "a rocky start" or "hey, rocket..." shouldn't wake him."""
    return (any(normalize(m.group()) not in ("a rocky", "hey rocket", "hey rocking")
                and not _told(text[:m.start()]) for m in _WAKE_RE.finditer(text))
            or addressed(text)[0] in ("begins", "after"))


_NAME_RE = re.compile(r"\b(?:" + "|".join(sorted({re.escape(p.split()[-1]) for p in config.WAKE_PHRASES
                                                  if called_by_name(p)}) or ["(?!)"]) + r")\b", re.IGNORECASE)


def his_name_in(text: str) -> bool:
    return _NAME_RE.search(text) is not None


# A call the speech model wrote down as something else. With music on it's often one of these, and nothing more: "K. Rocky",
# "A rockie", "They're Rocky", "Aroccis" (tests with 30 voices over jazz).
_ALMOST_RE = re.compile(r"(?:(?:hey|hay|hei|he|hi|a|ay|eh|k|kay|okay|the|they|theyre|their|there|and|it) (?:r[ao]c?k(?:y|ie|ies|ey|i)|ricky|rockywood)"
                        r"|(?:h?[ae]i?)r[ao](?:ck|cc|ch|k|q)(?:y|i|is|ie|ies)|hierarchy)")


def almost_his_name(text: str) -> bool:
    """Whether that's all of `text`: only for something short, where it can't be part of a sentence."""
    return config.ROBOT_NAME == "Rocky" and _ALMOST_RE.fullmatch(normalize(text.replace("'", "").replace("-", " "))) is not None


def like_his_name(text: str) -> bool:
    """Whether something short reads a good deal like "hey Rocky" ("He's Rockywood", "They rock"): maybe a call, maybe not.
    Of 108 other short sentences over music none did."""
    said = normalize(text)
    letters = re.sub(r"[^a-z]", "", said)
    if "r" not in letters or len(said.split()) > 4:
        return False
    if " " in said and said in normalize(config.STT_PROMPT):
        return True         # it wrote down its own hint: there was a voice, but too faint to read
    name = re.sub(r"[^a-z]", "", config.ROBOT_NAME.lower())
    return max(SequenceMatcher(None, letters, "hey" + name).ratio(),
               SequenceMatcher(None, letters, name).ratio() if len(letters) <= len(name) + 3 else 0.0) >= 0.57


def _save_wav(audio: np.ndarray, path: str) -> None:
    """Keep the last utterance on disk so mic quality can be inspected."""
    import os
    import wave

    try:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with wave.open(path, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(SAMPLE_RATE)
            w.writeframes((np.clip(audio, -1, 1) * 32767).astype(np.int16).tobytes())
    except OSError:
        pass


_HIS_NAME_FIRST = re.compile(rf"\W*{config.ROBOT_NAME}\b(?:'s\b)?\W*", re.IGNORECASE)


class Ears:
    """Owns the microphone stream and a worker thread. Calls
    on_utterance(text, started_at, ended_at, level) from the worker thread for
    every turn heard: started_at is when the person began talking, ended_at
    when their last word ended, level how loud they were (loudness()).
    on_speech_start() is called (same thread) once a new turn has lasted
    CANCEL_MIN_SPEECH and is at least as loud as floor() says."""

    source = "mac"                  # whose audio is live
    on_clip: Callable[[np.ndarray, dict], None] | None = None   # gets the sound of each turn and its words: see _hear
    _last_turn = (0.0, 0.0)         # when it began, and how loud it was
    _faint: float | None = None     # the last turn (started_at) whose name is in doubt: see name_in_doubt

    def __init__(
        self,
        on_utterance: Callable[[str, float, float, float], None],
        on_speech_start: Callable[[], None] | None = None,
        device: int | str | None = None,
        on_turn_end: Callable[[], None] | None = None,
        floor: Callable[[], float] | None = None,
        on_name: Callable[[float], None] | None = None,
        voices=None,
        mac_allowed: bool = True,
    ) -> None:
        self.on_utterance = on_utterance
        self.on_name = on_name              # his name, caught while the TV or music plays on: (the turn's started_at)
        self._look_at = 0.0                 # when to look for it next
        self._paused_in = 0.0               # the turn whose first pause was looked at (its started_at)
        self._named_in = 0.0                # the turn his name was heard in already (its started_at)
        self._maybe = False                 # the last look thought it heard it, but wasn't sure
        self._rooms: deque[tuple[float, float]] = deque(maxlen=8)   # (started_at, background) of the last turns
        self._talk: deque[tuple[float, float, float]] = deque(maxlen=8)     # (started_at, seconds of speech, speech score)
        self.on_missed: Callable[[tuple], None] | None = None       # a sound that may have been a call (Segmenter.missed)
        self.on_turn_end = on_turn_end      # the moment a turn ends, before it's transcribed
        self.transcribing = False           # a turn is being turned into text right now
        self.voices = voices                # tells who is talking (voices.Recognizer); None: nobody does
        self.device = device
        self.device_name = "?"
        self.mac_error: str | None = None  # why the Mac mic could not be opened, if it couldn't
        self.device_missing: str | None = None  # the input asked for, when it isn't there (the default is open instead)
        self.muted = threading.Event()  # set while Rocky is talking (no echo cancel)
        self.mac_allowed = mac_allowed  # False: he listens only through the robot, and this computer's mic is never opened
        self.source = "mac" if mac_allowed else "robot"     # whose audio is live
        self.level = 0.0                # RMS of the latest live block (for `mic`)
        self._blocks: queue.Queue[np.ndarray | None] = queue.Queue()
        self._shown = (0.0, 0.0)        # the turn last handed to `voices` unfinished, and how much speech it had
        self._stream = None
        self._worker: threading.Thread | None = None
        self._stopping = False
        self.errors = 0                 # rounds of listening that failed (the log has the first of each 10 s)
        self.restarts = 0               # times the listening thread had ended and was started again (revive)
        self._error_at = 0.0            # when one was last logged
        self._highpass = HighPass()
        self._segmenter = Segmenter(SileroVAD(), SmartTurn(), on_speech_start, floor=floor)
        self._segmenter.only_name = self._only_name
        self.transcriber = Transcriber()
        self.set_source(self.source)

    def set_source(self, source: str) -> None:
        """Switch between the Mac mic and the robot mic."""
        self.source = source
        self._segmenter.dull = self.transcriber.dull = source == "robot"

    @property
    def speech_prob(self) -> float:
        return self._segmenter.speech_prob

    def apply_config(self) -> None:
        """Pick up changed listening knobs from config without restarting."""
        self._segmenter.apply_config()

    @property
    def hearing(self) -> bool:
        """Speech is going on right now (a turn is open)."""
        return self._segmenter.speaking

    def expect_question(self, still: float | None = None) -> None:
        self._segmenter.expect_question(still)

    def since_name(self, head: Callable[[float], str] | None = None) -> str:
        return self._segmenter.since_name(head)

    def recent(self, seconds: float = 0.25) -> tuple[float, float, bool]:
        """(loudest level, highest speech score, any of it voice) over the last `seconds` (the dashboard's strip)."""
        return self._segmenter.recent(seconds)

    @property
    def talking(self) -> bool:
        """Speech has been going on for at least CANCEL_MIN_SPEECH."""
        return self._segmenter.talking

    @property
    def talking_since(self) -> float:
        """When the turn began that's being said now (or the last one)."""
        return self._segmenter.started_at

    def push_audio(self, pcm16: bytes) -> None:
        """Robot mic frame (16 kHz mono s16le) from the WebSocket."""
        if self.source != "robot" or self.muted.is_set():
            return
        block = np.frombuffer(pcm16, dtype=np.int16).astype(np.float32) / 32768.0
        block = self._highpass.process(block)
        self.level = float(np.sqrt(np.mean(block * block)))
        self._blocks.put(block)

    def push_words(self, sound: np.ndarray) -> None:
        """What someone said over him (interrupt.py), ahead of what the microphone brings next."""
        if len(sound) and self.source == "robot":
            self._blocks.put(self._highpass.process(sound.astype(np.float32)))

    def start(self) -> str:
        """Start the worker and try to open the Mac mic. A missing Mac mic
        (interface unplugged, wrong MIC_DEVICE) must not stop the robot's own
        mic from working: it only means there is no Mac fallback, so the
        failure is recorded in mac_error and start() still succeeds. If the
        input asked for isn't there, the system default opens instead and
        device_missing says which one was wanted. With mac_allowed off the
        Mac mic isn't touched at all."""
        self._start_worker()
        self._open_wanted()
        return self.device_name

    def _start_worker(self) -> None:
        self._worker = threading.Thread(target=self._run, daemon=True)
        self._worker.start()

    @property
    def alive(self) -> bool:
        """The listening thread is running. Without it he's deaf, however good the microphone."""
        return self._worker is not None and self._worker.is_alive()

    def revive(self) -> bool:
        """Start the listening thread again if it ended by itself. True if it had."""
        if self._worker is None or self._stopping or self.alive:
            return False
        with contextlib.suppress(queue.Empty):      # (what was said meanwhile is old by now)
            while True:
                self._blocks.get_nowait()
        self._segmenter.drop_turn()
        self.transcribing = False
        self.restarts += 1
        self._start_worker()
        return True

    def set_device(self, device: str | None) -> str:
        """Switch to another input on this computer (None = the system default), live."""
        self.device = device
        self._close()
        if not self.mac_allowed:
            self._open_wanted()     # (opens nothing)
            return self.device_name
        try:
            import sounddevice as sd
            sd._terminate()   # PortAudio lists the devices once, when it starts: look again, for one plugged in since
            sd._initialize()
        except Exception:
            pass
        self._open_wanted()
        return self.device_name

    def allow_mac(self, on: bool) -> None:
        """Whether this computer's mic may be open at all. Off closes it at once; on opens the one asked for."""
        self.mac_allowed = on
        self.set_device(self.device)

    def _open_wanted(self) -> None:
        self.device_missing = self.mac_error = None
        if not self.mac_allowed:
            self.device_name = "no Mac mic"
            return
        if not self._open(self.device) and self.device is not None:
            self.device_missing = str(self.device)
            self._open(None)

    def _open(self, device) -> bool:
        stream = None
        try:
            import sounddevice as sd

            # Open every input the device has (a USB interface often has two) and mix them,
            # so it doesn't matter which jack the mic is plugged into.
            channels = max(1, int(sd.query_devices(device, "input")["max_input_channels"]))
            stream = sd.InputStream(
                samplerate=SAMPLE_RATE,
                channels=channels,
                dtype="float32",
                blocksize=BLOCK_SAMPLES,
                device=device,
                callback=self._on_audio,
            )
            stream.start()
            name = sd.query_devices(stream.device)["name"]
        except Exception as e:
            if stream is not None:
                with contextlib.suppress(Exception):
                    stream.close()
            if self._stream is None:
                self.device_name = "no Mac mic"
            self.mac_error = str(e)
            return False
        self._stream, self.device_name, self.mac_error = stream, name, None   # together: the status never sees half
        return True

    def _close(self) -> None:
        if self._stream is not None:
            with contextlib.suppress(Exception):
                self._stream.stop()
                self._stream.close()
            self._stream = None

    @property
    def has_mac_mic(self) -> bool:
        return self._stream is not None

    def stop(self) -> None:
        self._stopping = True
        self._close()
        self._blocks.put(None)

    def _on_audio(self, indata, frames, time_info, status) -> None:
        if self.source == "mac" and not self.muted.is_set():
            block = np.clip(indata.sum(axis=1), -1.0, 1.0)
            self.level = float(np.sqrt(np.mean(block * block)))
            self._blocks.put(block)

    def background(self, started_at: float) -> float:
        """How loud the room already was when the turn that began at `started_at` began."""
        return next((b for t, b in reversed(self._rooms) if t == started_at), 0.0)

    def talk(self, started_at: float) -> tuple[float, float]:
        """Seconds of speech in the turn that began at `started_at`, and its highest speech score."""
        return next((t[1:] for t in reversed(self._talk) if t[0] == started_at), (0.0, 0.0))

    def goes_on(self, ended_at: float, level: float, begun: bool = False) -> bool:
        """Whether whoever stopped talking at `ended_at`, `level` loud, went on right after: a pause inside a sentence can
        sound finished. Someone clearly softer (a TV) isn't them. begun: a first syllable counts too."""
        seg = self._segmenter
        last = (seg.started_at, loudness(seg.levels)) if (seg.speaking if begun else seg.talking) else self._last_turn
        return 0 <= last[0] - ended_at < GOES_ON_S and last[1] >= GOES_ON_LEVEL * level

    def name_in_doubt(self, started_at: float) -> bool:
        """In the turn that began at `started_at` his name was faint, and a second look didn't find it."""
        return started_at == self._faint

    def _check_faint(self, text: str, sound: np.ndarray) -> None:
        """His name in a faint sound may be the speech model's own hint coming back ("Rocky, Sam." out of noise, or a TV next
        door): look again without the hint. Not for louder calls: that look misses half of the short ones."""
        seg = self._segmenter
        if self.source != "robot" or seg.started_at == self._named_in:
            return
        if seg.level >= (QUIET_NAME if seg.background < seg.level / 4 else WEAK_NAME):
            return
        called, rest = strip_wake_word(text)
        if not called:
            called, rest = addressed(text)
        if not (called or almost_his_name(text)):
            return
        if called and len(rest.split()) >= 3 and clear_request(rest):
            return      # (the hint holds no request: this was said)
        try:
            plain = self.transcriber.glance(sound[:int(6 * SAMPLE_RATE)], hint=False)
        except Exception as e:      # (then it counts as his name)
            print(f"(looking at a faint name again failed: {e})")
            return
        if not (his_name_in(plain) or almost_his_name(plain)):
            self._faint = seg.started_at

    def _command(self, sound: np.ndarray, text: str) -> str | None:
        """An everyday request that was written down wrong: only after his name, and only a short sentence."""
        if not commands.ENABLED:
            return None
        called, rest = strip_wake_word(text)
        if not called:
            called, rest = (m := _HIS_NAME_FIRST.match(text)) is not None, text[m.end():] if m else ""
        if not called or not rest or self.source != "robot" or self.transcriber.language != "en" or len(sound) > COMMAND_S * SAMPLE_RATE:
            return None
        t0 = time.time()
        try:
            got = self.transcriber.command(sound, rest)
        except Exception as e:      # (then it's what was written)
            print(f"(comparing with his everyday requests failed: {e})")
            return None
        if (took := time.time() - t0) > 1:
            print(f"  (comparing with his everyday requests took {took:.1f}s)")
        return f"{config.ROBOT_NAME}, {got[0]}." if got else None

    def _only_name(self, sound: np.ndarray) -> bool:
        try:
            text = self.transcriber.glance(sound * min(0.9 / max(float(np.abs(sound).max()), 1e-4), 20.0))
        except Exception as e:
            print(f"(looking for his name at a pause failed: {e})")
            return False
        return called_by_name(text) and set(normalize(text).split()) <= {"hey", "hi", config.ROBOT_NAME.lower()}

    def _listen_for_name(self) -> None:
        """A TV or music with singing is speech that doesn't stop, so "hey Rocky" said over it sat inside a "turn"
        that was only looked at when it hit its 15 s limit. While such a turn is going on, look for his name in the
        newest seconds of it every so often, and start their turn there."""
        seg, now = self._segmenter, time.monotonic()
        if (self.on_name is None or not config.NAME_IN_NOISE or not seg.speaking or seg.gate or now < self._look_at
                or seg.started_at == self._named_in
                or (len(seg.current) * CHUNK_SECONDS < NAME_AFTER_S and not seg.ran_on)
                or not seg.newest):     # (a turn still open from before he spoke, and no whole step of sound since)
            return
        audio = np.concatenate(seg.newest)
        audio = audio * min(0.9 / max(float(np.abs(audio).max()), 1e-4), 20.0)
        try:
            maybe = called_by_name(self.transcriber.glance(audio))
            # Sure when the model also writes his name without being told to expect it, or on the next look too.
            sure = maybe and (self._maybe or his_name_in(self.transcriber.glance(audio, hint=False)))
        except Exception as e:
            print(f"(looking for his name failed, trying again in a minute: {e})")
            self._look_at = now + 60
            return
        took = time.monotonic() - now
        self._look_at = now + max(NAME_EVERY_S, took / NAME_BUSY)
        self._maybe = maybe and not sure
        if sure:
            seg.named()
            self._named_in = seg.started_at
            print(f"  (heard his name over other sound, in {took:.2f}s: level {loudness(seg.levels):.4f}, "
                  f"background {seg.background:.4f})")
            self.on_name(seg.started_at)

    def _called_already(self) -> None:
        """"Hey Rocky", a pause: the turn may stay open for seconds, because a call sounds unfinished. Look for his name
        at that first pause, so he shows right away that he's listening. The turn itself goes on as it was."""
        seg = self._segmenter
        if (self.on_name is None or not seg.speaking or seg.gate or seg.quiet_run < seg.pause_chunks
                or seg.started_at == self._paused_in or len(seg.current) * CHUNK_SECONDS > CALL_MAX_S):
            return
        self._paused_in = seg.started_at
        audio = np.concatenate(seg.current)
        audio = audio * min(0.9 / max(float(np.abs(audio).max()), 1e-4), 20.0)
        try:
            if (called_by_name(self.transcriber.glance(audio))
                    and (his_name_in(plain := self.transcriber.glance(audio, hint=False)) or almost_his_name(plain))):
                print("  (heard his name: listening)")
                self._named_in = seg.started_at
                self.on_name(seg.started_at)
        except Exception as e:      # he hears it when the turn ends
            print(f"(looking for his name at a pause failed: {e})")

    def _show_voice(self, utterance: np.ndarray | None) -> None:
        """Hand the voice to whoever tells who it is: the finished turn, and every second of speech before that, so
        he can know who it is while they're still talking."""
        s = self._segmenter
        if self.voices is None or not self.voices.wanted:
            return
        seconds = len(s.levels) * CHUNK_SECONDS
        if utterance is not None:
            speech = utterance[:len(utterance) - max(0, s.quiet_run - 3) * VAD_CHUNK]   # without the silence after it
            self.voices.hear(speech, s.started_at, seconds, True)
        elif s.speaking and s.quiet_run == 0:
            if s.started_at != self._shown[0]:
                self._shown = (s.started_at, 0.0)
            if seconds - self._shown[1] >= 1.0:
                self._shown = (s.started_at, seconds)
                self.voices.hear(np.concatenate(s.current), s.started_at, seconds, False)

    def _run(self) -> None:
        """The listening thread. An error costs him the sentence it came in, never his hearing: each round takes the next
        piece of sound, so errors can't come faster than sound does."""
        while True:
            block = self._blocks.get()
            if block is None:
                return
            try:
                self._hear(block)
            except Exception as e:
                self.errors += 1
                if time.time() - self._error_at > 10 or self._error_at > time.time():
                    self._error_at = time.time()
                    print(f"(listening: an error, dropping that sentence and listening on; {self.errors} so far: {e!r})")
                    traceback.print_exc()
                self._segmenter.drop_turn()

    def _hear(self, block: np.ndarray) -> None:
        segmenter = self._segmenter
        utterance = segmenter.push(block)
        self._show_voice(utterance)
        while segmenter.missed:
            sound = segmenter.missed.pop(0)
            if self.on_missed is not None:
                self.on_missed(sound)
        if utterance is None:
            self._called_already()
            self._listen_for_name()
            return
        self._rooms.append((segmenter.started_at, segmenter.background))
        self._last_turn = (segmenter.started_at, segmenter.level)
        self._talk.append((segmenter.started_at, len(segmenter.levels) * CHUNK_SECONDS, segmenter.score))
        if self.on_turn_end is not None:
            self.on_turn_end()
        # Bring quiet speech up to a healthy level for the model.
        sound = utterance
        peak = float(np.abs(utterance).max())
        if peak > 0.001:
            utterance = utterance * min(0.9 / peak, 20.0)
        if config.DEBUG_SAVE_UTTERANCE:
            _save_wav(utterance, config.DEBUG_SAVE_UTTERANCE)
        t0 = time.time()
        self.transcribing = True
        try:
            text = self.transcriber.transcribe(utterance)
        finally:
            self.transcribing = False
        heard_in = " in Hindi/Punjabi" if self.transcriber.language != "en" else ""
        print(f"  (turn: {segmenter.last_decision}; transcribed{heard_in} in {time.time() - t0:.2f}s; "
              f"level {segmenter.level:.4f})")
        self._check_faint(text, utterance)
        written, how = text, ""
        if (said := phrases.fix(text)) != text:
            print(f"  (written down as \"{text}\": that's \"{said}\")")
            text, how = said, "phrases"
        if command := self._command(utterance, text):
            print(f"  (written down as \"{text}\": most like \"{command}\")")
            text, how = command, "commands"
        if self.on_clip is not None and text:
            try:    # (only to be put aside there: this thread is the one that listens)
                self.on_clip(sound, {"started_at": segmenter.started_at, "ended_at": segmenter.ended_at, "source": self.source,
                                     "level": segmenter.level, "score": segmenter.score, "written": written, "text": text, "how": how})
            except Exception as e:
                print(f"(putting that sound aside failed: {e})")
        if strip_wake_word(text)[0]:
            segmenter.newest.clear()     # heard already: not again by _listen_for_name
        if text:
            self.on_utterance(text, segmenter.started_at, segmenter.ended_at, segmenter.level)
        else:
            print("  (no words in that)")
