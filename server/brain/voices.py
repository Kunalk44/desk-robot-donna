"""Voices: who is talking, by the sound of their voice. All on this computer, like the faces (people.py).

Each person records their own, once, by asking: "Hey Rocky, learn my voice, I'm Sonia." He then listens for about
twenty seconds of them talking about anything. "Hey Rocky, forget my voice" deletes it. Also, from the server folder:

    python -m brain.voices list
    python -m brain.voices forget Sonia

How it works: a speaker model (WeSpeaker's ResNet34-LM, trained on VoxCeleb, CC BY 4.0; downloaded once, pinned and
checksummed) turns a stretch of speech into 256 numbers that come out alike for the same person. What is kept is only
those numbers, in server/people/<name>/voice.npz (git-ignored): never the sound, and never the words. Of all this only
a name goes to the language model ("the voice asking sounds like Sonia").

A voice counts as someone's only if it is clearly alike (SURE) and clearly more alike than anyone else's (MARGIN).
In between (MAYBE), it counts only if the camera sees that same person. Anything else is nobody: no guessing.

A voice is not a lock: a recording or a good imitation can pass, and so can a relative. Nothing private or
irreversible may depend on it alone (who may install an update still goes by face: main.update_allowed).

For the rest of the brain:
    recognizer.speaking()            name of whoever is talking or just did (None: not sure), as spelled in people/
    recognizer.who(started_at, ...)  the same for one turn, with the camera's help
"""

from __future__ import annotations

import difflib
import queue
import re
import sys
import threading
import time
from collections import OrderedDict
from typing import NamedTuple

import numpy as np

from . import config, people
from .turn import _fetch, _session

SAMPLE_RATE = 16_000
MODEL = ("wespeaker_en_voxceleb_resnet34_LM.onnx",
         "https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/"
         "wespeaker_en_voxceleb_resnet34_LM.onnx",
         "ce2c5db3fb2c438f1d58de35577c951bc27ea0d41ef74968de4a480a1a59e39b")
SIZE = 256
FILE = "voice.npz"      # in server/people/<name>/

# Cosine similarity to a person's voice. Measured on 84 speakers (AN4) with a simulated room, music and TV talk: at
# 0.50 a voice he doesn't know passed for one of two he does in under 1% of turns, and he never mixed those two up
# unless the TV was as loud as they were. Not measured on your voices or this robot's mic: the log shows each score.
SURE = 0.50
MARGIN = 0.10
MAYBE = 0.35
NOBODY = 0.25           # less alike than this to everyone: it isn't anyone he knows
MIN_SECONDS = 0.8       # less speech than this says nothing about who it is
MAX_SECONDS = 8.0       # more than this adds time, not certainty
RECENT = 15.0           # s after someone stops talking that speaking() still means them


# ── Sound to numbers ────────────────────────────────────────────────────────

_WINDOW, _HOP, _FFT, _MELS = 400, 160, 512, 80


def _mel_bank() -> np.ndarray:
    mel = lambda f: 1127.0 * np.log(1.0 + f / 700.0)
    low, high = mel(20.0), mel(SAMPLE_RATE / 2)
    step = (high - low) / (_MELS + 1)
    at = mel(np.arange(_FFT // 2) * SAMPLE_RATE / _FFT)
    bank = np.zeros((_MELS, _FFT // 2 + 1))
    for b in range(_MELS):
        left = low + b * step
        bank[b, :-1] = np.maximum(0, np.minimum((at - left) / step, (left + 2 * step - at) / step))
    return bank.T


_BANK = _mel_bank()
_HAMMING = 0.54 - 0.46 * np.cos(2 * np.pi * np.arange(_WINDOW) / (_WINDOW - 1))


def fbank(audio: np.ndarray) -> np.ndarray:
    """Kaldi's 80 log-mel features (no dither), minus their mean: what the model was trained on."""
    x = np.asarray(audio, np.float64) * 32768
    frames = np.lib.stride_tricks.sliding_window_view(x, _WINDOW)[::_HOP].copy()
    frames -= frames.mean(1, keepdims=True)
    frames[:, 1:] -= 0.97 * frames[:, :-1].copy()
    frames[:, 0] *= 0.03
    power = np.abs(np.fft.rfft(frames * _HAMMING, _FFT)) ** 2
    out = np.log(np.maximum(power @ _BANK, 1.1920929e-7))
    return (out - out.mean(0)).astype(np.float32)


class Model:
    def __init__(self) -> None:
        name, url, sha = MODEL
        self.session = _session(_fetch(url, name, sha))
        self(np.zeros(SAMPLE_RATE, np.float32))   # warm up

    def __call__(self, audio: np.ndarray) -> np.ndarray:
        out = self.session.run(None, {"feats": fbank(audio[:int(MAX_SECONDS * SAMPLE_RATE)])[None]})[0][0]
        return _unit(out)


def _unit(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, np.float32)
    return v / (float(np.linalg.norm(v)) or 1.0)


# ── The voices he knows ─────────────────────────────────────────────────────

class Guess(NamedTuple):
    name: str | None      # the most alike person he knows (None: he knows no voices)
    score: float          # how alike
    sure: bool            # enough to call them by name


class Turn(NamedTuple):
    """One stretch of someone talking (so far, if they haven't finished)."""
    started_at: float
    ended_at: float
    seconds: float        # of speech
    print: np.ndarray | None
    guess: Guess
    final: bool


NO_GUESS = Guess(None, 0.0, False)


class Voices:
    """The voices in server/people/*/voice.npz."""

    def __init__(self) -> None:
        self.prints: dict[str, np.ndarray] = {}   # folder name -> one unit vector
        self.lock = threading.Lock()

    def load(self) -> None:
        found = {}
        for f in sorted(people.PEOPLE_DIR.glob(f"*/{FILE}")):
            try:
                with np.load(f) as z:
                    if str(z["model"]) == MODEL[2] and z["voice"].shape == (SIZE,):
                        found[f.parent.name] = _unit(z["voice"])
                    else:
                        print(f"voices: {f.parent.name}'s was made with another model: record it again")
            except Exception as e:   # a damaged file (np.load raises all sorts): the others still count
                print(f"voices: couldn't read {f.parent.name}'s ({e})")
        with self.lock:
            self.prints = found

    def save(self, name: str, voice: np.ndarray) -> str:
        folder = people._folder(name)
        folder.mkdir(parents=True, exist_ok=True)
        tmp = folder / ".voice.part.npz"
        np.savez(tmp, voice=_unit(voice), model=MODEL[2])
        tmp.replace(folder / FILE)
        with self.lock:
            self.prints[folder.name] = _unit(voice)
        return folder.name

    def forget(self, name: str) -> bool:
        folder = people._folder(name)
        had = (folder / FILE).exists()
        (folder / FILE).unlink(missing_ok=True)
        with self.lock:
            self.prints.pop(folder.name, None)
        return had

    def match(self, voice: np.ndarray) -> Guess:
        with self.lock:
            scores = sorted(((float(p @ voice), n) for n, p in self.prints.items()), reverse=True)
        if not scores:
            return NO_GUESS
        score, name = scores[0]
        clear = len(scores) == 1 or score - scores[1][0] >= MARGIN
        return Guess(name, score, score >= SURE and clear)

    def like(self, name: str, voice: np.ndarray) -> float | None:
        with self.lock:
            mine = next((p for n, p in self.prints.items() if n.lower() == name.lower()), None)
        return None if mine is None else float(mine @ voice)


class Recognizer:
    """Who is talking. The ears hand it speech; it works in its own thread, so listening never waits for it."""

    def __init__(self) -> None:
        self.enabled = config.VOICE_RECOGNITION
        self.ready = False
        self.model = None
        self.voices = Voices()
        self._work: queue.Queue = queue.Queue()
        self._turns: OrderedDict[float, Turn] = OrderedDict()   # by when they began, the last few
        self._done = threading.Condition()

    def start(self) -> None:
        if self.enabled:
            threading.Thread(target=self._run, name="voices", daemon=True).start()

    def _run(self) -> None:
        try:
            self.voices.load()
            self.model = Model()
            self.ready = True
            print("voice recognition: knows " + (", ".join(self.voices.prints) or
                                                 "no one yet (say \"learn my voice\")"))
        except Exception as e:   # a nice-to-have, like the faces: never take the brain down
            print(f"voice recognition off: {e}")
            self.enabled = False
            return
        while True:
            job = self._work.get()
            if not job[-1] and not self._work.empty():
                continue             # a look at someone still talking, and there's newer sound already
            try:
                self._look(*job)
            except Exception as e:
                print(f"voices: {e}")

    # ── from the ears ──
    @property
    def wanted(self) -> bool:
        """Worth handing it sound. Also while he knows nobody: "learn my voice" is itself a sample (Lesson)."""
        return self.ready

    def hear(self, audio: np.ndarray, started_at: float, seconds: float, final: bool) -> None:
        """A turn, or as much of one as there is so far; `seconds` of it is speech."""
        if self.wanted and (final or self.voices.prints):
            self._work.put((audio, started_at, time.time(), seconds, final))

    def _look(self, audio, started_at: float, ended_at: float, seconds: float, final: bool) -> None:
        voice, guess = None, NO_GUESS
        if seconds >= MIN_SECONDS and len(audio) >= _WINDOW:
            voice = self.model(audio)
            guess = self.voices.match(voice)
        turn = Turn(started_at, ended_at, seconds, voice, guess, final)
        with self._done:
            self._turns[started_at] = turn
            while len(self._turns) > 20:
                self._turns.popitem(last=False)
            self._done.notify_all()
        if final and guess.name:
            print(f"  (voice: {guess.name if guess.sure else 'not sure'}, {guess.score:.2f} like {guess.name}, "
                  f"{seconds:.1f}s)")

    # ── for the rest of the brain ──
    def turn(self, started_at: float, wait: float = 0.5) -> Turn | None:
        """The finished turn that began then. Blocks up to `wait` s (it's normally done long before the words are)."""
        if not self.wanted:
            return None
        done = lambda: started_at in self._turns and self._turns[started_at].final
        with self._done:
            self._done.wait_for(done, timeout=wait)
            return self._turns[started_at] if done() else None

    def _last(self) -> Turn | None:
        """The newest turn long enough to tell anything ("yes" after a question doesn't undo who asked it)."""
        with self._done:
            return next((t for t in reversed(self._turns.values()) if t.print is not None), None)

    def speaking(self, max_age: float = RECENT) -> str | None:
        """Whoever is talking right now or was the last to, if he's sure. Never blocks."""
        last = self._last()
        if last is None or not last.guess.sure or time.time() - last.ended_at > max_age \
                or last.guess.name not in self.voices.prints:
            return None
        return last.guess.name

    def who(self, turn: Turn | None, in_view: list[str]) -> str | None:
        """Whose turn it was: a sure voice, or a likely one whose face the camera sees too."""
        if turn is None or turn.guess.name is None:
            return None
        g = turn.guess
        return g.name if g.sure or (g.score >= MAYBE and g.name in in_view) else None

    def note(self, turn: Turn | None, in_view: list[str]) -> str:
        """For the model, with a question: whose voice it was."""
        if turn is None or turn.print is None or turn.guess.name is None:
            return ""
        name = self.who(turn, in_view)
        if name:
            if people.recognizer.hides(name):
                return ""
            return f"(The voice asking sounds like {people.describe(name)}. It may be wrong.)"
        if turn.guess.score < NOBODY:
            return "(The voice asking doesn't sound like anyone whose voice you know: maybe not the person in view.)"
        return "(You can't tell whose voice is asking.)"

    def status(self) -> dict:
        last = self._last()
        return {"on": self.enabled and self.ready, "knows": list(self.voices.prints), "speaking": self.speaking(),
                "last": None if last is None or last.guess.name is None else {
                    "like": last.guess.name, "score": round(last.guess.score, 2), "sure": last.guess.sure,
                    "seconds": round(last.seconds, 1), "ago": round(time.time() - last.ended_at, 1)}}


recognizer = Recognizer()


# ── Learning a voice ────────────────────────────────────────────────────────

class Lesson:
    """Someone is recording their voice: he collects their talk until there's enough of it that is one person.

    It starts from the turn in which they asked, so talk from the TV or someone else in the room is left out: it
    doesn't sound like whoever asked."""

    ENOUGH = 20.0        # s of speech
    TURNS = 3            # in at least this many turns: more than one tone of voice
    TIME = 120.0         # s until he gives up
    ALIKE = 0.40         # as alike as this to what he has so far: the same person, for now
    FITS = 0.50          # and in the end each piece must be this alike to the whole

    def __init__(self) -> None:
        self.name: str | None = None
        self.id = 0.0        # which lesson: when the turn that asked for it began
        self._until = 0.0
        self._kept: list[tuple[np.ndarray, float]] = []

    @property
    def active(self) -> bool:
        return self.name is not None

    @property
    def left(self) -> float:
        return self._until - time.time()

    @property
    def seconds(self) -> float:
        return sum(s for _, s in self._core())

    def begin(self, name: str, asked: Turn) -> None:
        self.name, self.id, self._until = name, asked.started_at, time.time() + self.TIME
        self._kept = [(asked.print, asked.seconds)]

    @staticmethod
    def _middle(kept) -> np.ndarray:
        return _unit(sum(v * min(s, MAX_SECONDS) for v, s in kept))

    def _core(self) -> list[tuple[np.ndarray, float]]:
        """What he has, without what turned out not to fit: with more of the voice, he hears better who isn't it."""
        kept = self._kept
        for _ in range(3):
            middle = self._middle(kept)
            fits = [(v, s) for v, s in self._kept if float(v @ middle) >= self.FITS]
            if not fits or len(fits) == len(kept):
                break
            kept = fits
        return kept

    def voice(self) -> np.ndarray:
        return self._middle(self._core())

    def add(self, turn: Turn | None) -> bool:
        """One more turn: was it them?"""
        if turn is None or turn.print is None or float(turn.print @ self.voice()) < self.ALIKE:
            return False
        self._kept.append((turn.print, turn.seconds))
        return True

    @property
    def enough(self) -> bool:
        return self.seconds >= self.ENOUGH and len(self._core()) >= self.TURNS

    def end(self) -> None:
        self.name, self._kept = None, []


# ── What you say about it ───────────────────────────────────────────────────

_ABOUT = re.compile(r"\b(learn|remember|memori[sz]e|record|save|forget|delete|erase|remove)\b((?: [\w']+){1,3}?) voices?\b"
                    r"(?! (?:memo|note|message|mail))")
_QUESTION = re.compile(r"^(?:do|did|does|have|has|why|how|what|when|who|are|is|if|don't|dont)\b")
STOP = re.compile(r"^(?:(?:hey )?\w+ )?(?:stop|cancel|never ?mind|forget it)(?: it| that| please| now)?$")


def asked(norm: str) -> tuple[str, bool] | None:
    """What a normalized sentence asks for: ("learn" or "forget", about their own voice?), or None."""
    m = _ABOUT.search(norm)
    if not m or _QUESTION.match(norm):
        return None
    what = "forget" if m[1] in ("forget", "delete", "erase", "remove") else "learn"
    whose = m[2].split()
    if "my" not in whose and "our" not in whose and not any(w.endswith(("'s", "s'")) for w in whose) and not name_in(m[2]):
        return None                # "save your voice", "record a voice"
    return what, "my" in whose


def name_in(norm: str) -> str | None:
    """The one person he knows of who is named in a normalized sentence, allowing for a misheard spelling. None if
    nobody is, or more than one."""
    known = {p["name"].lower().split()[0]: p["name"] for p in people.roster().values()}
    known.update({d.name.lower().split()[0]: d.name for d in people.PEOPLE_DIR.glob("*") if d.is_dir()})
    known.pop("friend", None)      # nobody has set HUMAN_NAME
    found = set()
    for word in norm.split():
        word = re.sub(r"'s?$", "", word)
        near = difflib.get_close_matches(word, known, 1, 0.8) if len(word) >= 4 else [word] if word in known else []
        found.update(known[n] for n in near)
    return found.pop() if len(found) == 1 else None


# ── Command line ────────────────────────────────────────────────────────────

def _cli(argv: list[str]) -> None:
    voices = Voices()
    voices.load()
    if argv[:1] == ["list"]:
        print("\n".join(f"  {people.describe(n)}" for n in voices.prints) or "  no voices yet")
    elif argv[:1] == ["forget"] and len(argv) == 2:
        print("deleted (restart the brain if it's running)" if voices.forget(argv[1]) else f"no voice for {argv[1]}")
    else:
        print(__doc__)


if __name__ == "__main__":
    _cli(sys.argv[1:])
