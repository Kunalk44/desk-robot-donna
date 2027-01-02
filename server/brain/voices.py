"""Voices: who is talking, by the sound of their voice. All on this computer, like the faces (people.py).

Each person records their own, once, by asking: "Hey Rocky, learn my voice, I'm Sandra." He then listens for about
twenty seconds of them talking about anything. "Hey Rocky, forget my voice" deletes it. Also, from the server folder:

    python -m brain.voices list
    python -m brain.voices forget Sandra

How it works: a speaker model (WeSpeaker's ResNet34-LM, trained on VoxCeleb, CC BY 4.0; downloaded once, pinned and
checksummed) turns a stretch of speech into 256 numbers that come out alike for the same person. What is kept is only
those numbers, in server/people/<name>/voice.npz (git-ignored): never the sound, and never the words. Of all this only
a name goes to the language model ("the voice asking sounds like Sandra").

A voice counts as someone's only if it is clearly alike (SURE) and clearly more alike than anyone else's (MARGIN).
In between (MAYBE), it takes more than the voice: who.py puts it together with the faces in view. Anything else is
nobody: no guessing.

He gets better with time (who.py, Voices.learn): moments when he is certain who is talking become examples, at most
LEARN_KEEP a person, in voice-learned.npz next to it. "Forget my voice" deletes those too.

A voice is not a lock: a recording or a good imitation can pass, and so can a relative. Nothing private or
irreversible may depend on it alone (who may install an update still goes by face: main.update_allowed).

For the rest of the brain:
    recognizer.speaking()            name of whoever is talking or just did (None: not sure), as spelled in people/
    who.asker.current()              who asked him something last, with everything he can tell it by, and how sure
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

from . import config, memory, people
from .turn import _fetch, _session

SAMPLE_RATE = 16_000
MODEL = ("wespeaker_en_voxceleb_resnet34_LM.onnx",
         "https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/"
         "wespeaker_en_voxceleb_resnet34_LM.onnx",
         "ce2c5db3fb2c438f1d58de35577c951bc27ea0d41ef74968de4a480a1a59e39b")
SIZE = 256
FILE = "voice.npz"      # in server/people/<name>/
LEARNED = "voice-learned.npz"

# Cosine similarity to a person's voice. Measured on 84 speakers (AN4) with a simulated room, music and TV talk: at
# 0.50 a voice he doesn't know passed for one of two he does in under 1% of turns, and he never mixed those two up
# unless the TV was as loud as they were. Not measured on your voices or this robot's mic: the log shows each score.
SURE = 0.50
MARGIN = 0.10
MAYBE = 0.35
MIN_SECONDS = 0.8       # less speech than this says nothing about who it is
MAX_SECONDS = 8.0       # more than this adds time, not certainty

# Getting better. Measured on the same speakers, recorded close by and then heard from across a room with TV on:
# what he learned took "named right" from 40% to 55%, and strangers taken for one of two people from 0.2% to 0.9%. One
# or two examples didn't help. Of 14,400 turns of TV talk with only one of them in view, 6 were taken for an example.
LEARN_SURE = 0.55       # by what they recorded: stricter than SURE, because a wrong example would stay
LEARN_SECONDS = 2.0     # an example is at least this much speech
LEARN_EVERY = 10 * 60   # s between examples of the same person: other moments, other places
LEARN_KEEP = 12         # examples per person
LEARN_SAME = 0.85       # more alike than this to one he has: it teaches nothing
LEARN_FROM = 3          # this many before they count
VOUCH_TIMES = 3         # "I'm Sandra" said on this many occasions, in the same voice, counts as examples
DOUBT = 0.70            # an example this alike to a voice that says it isn't theirs goes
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
    clear: bool = False   # and clearly more alike than anyone else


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
    """The voices in server/people/: voice.npz is what each person recorded, voice-learned.npz the examples he added
    since (who.py decides which). Their profile is half the one, half the middle of the other, so however much he
    learns, half of it stays what they gave him."""

    def __init__(self) -> None:
        self.anchors: dict[str, np.ndarray] = {}    # folder name -> what they recorded, as one unit vector
        self.learned: dict[str, list[tuple[np.ndarray, float]]] = {}   # examples since, and when
        self.said: dict[str, list[tuple[np.ndarray, float]]] = {}      # the voices that said "I'm <name>", and when
        self.prints: dict[str, np.ndarray] = {}     # the profile: what a voice is compared with
        self.lock = threading.Lock()

    # ── on disk ──
    @staticmethod
    def _read(path) -> dict | None:
        try:
            with np.load(path) as z:
                if str(z["model"]) == MODEL[2]:
                    return {k: z[k] for k in z.files}
                print(f"voices: {path.parent.name}'s {path.name} was made with another model, so it isn't used")
        except FileNotFoundError:
            pass
        except Exception as e:   # a damaged file (np.load raises all sorts): the others still count
            print(f"voices: couldn't read {path.parent.name}'s {path.name} ({e})")
        return None

    @staticmethod
    def _write(path, **data) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".part.npz")
        np.savez(tmp, model=MODEL[2], **data)
        tmp.replace(path)

    def load(self) -> None:
        anchors, learned, said = {}, {}, {}
        for f in sorted(people.PEOPLE_DIR.glob(f"*/{FILE}")):
            name, got = f.parent.name, self._read(f)
            if got is None or got.get("voice", np.zeros(0)).shape != (SIZE,):
                continue
            anchors[name] = _unit(got["voice"])
            more = self._read(f.parent / LEARNED) or {}
            for into, key in ((learned, "learned"), (said, "said")):
                v, at = more.get(key, np.zeros((0, SIZE))), more.get(key + "_at", np.zeros(0))
                if v.ndim == 2 and v.shape == (len(at), SIZE):
                    into[name] = [(_unit(x), float(t)) for x, t in zip(v, at)]
        with self.lock:
            self.anchors, self.learned, self.said = anchors, learned, said
            self.prints = {n: self._profile(n) for n in anchors}

    def _save_learned(self, name: str) -> None:
        data = {}
        for key, have in (("learned", self.learned), ("said", self.said)):
            data[key] = np.array([v for v, _ in have.get(name, [])], np.float32).reshape(-1, SIZE)
            data[key + "_at"] = np.array([t for _, t in have.get(name, [])], np.float64)
        try:
            self._write(people._folder(name) / LEARNED, **data)
        except OSError as e:
            print(f"voices: couldn't save what he learned of {name}'s ({e})")

    def _profile(self, name: str) -> np.ndarray:
        since = self.learned.get(name, [])
        if len(since) < LEARN_FROM:
            return self.anchors[name]
        return _unit(self.anchors[name] + _unit(sum(v for v, _ in since)))

    def save(self, name: str, voice: np.ndarray) -> str:
        """What they recorded themselves. It starts them afresh: what he had learned belonged to the one before."""
        folder = people._folder(name)
        self._write(folder / FILE, voice=_unit(voice))
        (folder / LEARNED).unlink(missing_ok=True)
        with self.lock:
            self.anchors[folder.name] = self.prints[folder.name] = _unit(voice)
            self.learned.pop(folder.name, None)
            self.said.pop(folder.name, None)
        return folder.name

    def forget(self, name: str) -> bool:
        folder = people._folder(name)
        had = (folder / FILE).exists()
        with self.lock:                 # (all of it, and nothing he learns meanwhile can bring it back)
            for f in (FILE, LEARNED):
                (folder / f).unlink(missing_ok=True)
            for have in (self.anchors, self.learned, self.said, self.prints):
                have.pop(folder.name, None)
        return had

    # ── comparing ──
    def match(self, voice: np.ndarray) -> Guess:
        with self.lock:
            scores = sorted(((float(p @ voice), n) for n, p in self.prints.items()), reverse=True)
        if not scores:
            return NO_GUESS
        score, name = scores[0]
        clear = len(scores) == 1 or score - scores[1][0] >= MARGIN
        return Guess(name, score, score >= SURE and clear, clear)

    def like(self, name: str, voice: np.ndarray) -> float | None:
        """How alike this is to what they recorded."""
        with self.lock:
            mine = next((p for n, p in self.anchors.items() if n.lower() == name.lower()), None)
        return None if mine is None else float(mine @ voice)

    def is_theirs(self, name: str, voice: np.ndarray, least: float = LEARN_SURE) -> bool:
        """Surely their voice, by what they recorded alone, and clearly nobody else's by anything he has."""
        with self.lock:
            if name not in self.anchors:
                return False
            mine = float(self.anchors[name] @ voice)
            rest = max((float(v @ voice) for have in (self.anchors, self.prints) for n, v in have.items() if n != name),
                       default=-1.0)
        return mine >= least and mine - rest >= MARGIN

    # ── getting better (who.py) ──
    def learn(self, name: str, voice: np.ndarray, now: float) -> bool:
        """One more example of how they sound, if it isn't too soon after the last or the same as one he has."""
        with self.lock:
            since = self.learned.setdefault(name, []) if name in self.anchors else None
            if since is None or (since and now - max(t for _, t in since) < LEARN_EVERY) or \
                    any(float(v @ voice) >= LEARN_SAME for v, _ in [(self.anchors[name], 0), *since]):
                return False
            self._add(name, voice, now)
            self._save_learned(name)
        return True

    def _add(self, name: str, voice: np.ndarray, now: float) -> None:
        since = self.learned.setdefault(name, [])
        since.append((voice, now))
        if len(since) > LEARN_KEEP:     # full: of the two most alike, the older goes, so the rest stay varied
            all_ = np.array([v for v, _ in since])
            alike = np.triu(all_ @ all_.T, 1) - np.tril(np.full((len(since),) * 2, 9.0))
            pair = np.unravel_index(np.argmax(alike), alike.shape)
            del since[min(pair, key=lambda i: since[i][1])]
        self.prints[name] = self._profile(name)

    def vouch(self, name: str, voice: np.ndarray, now: float) -> bool:
        """Someone who sounds like this said "I'm <name>", or had <name>'s face (who.py). Once proves nothing (a joke, a misheard name); VOUCH_TIMES
        on different occasions, sounding like one person and not unlike what <name> recorded, he learns from."""
        with self.lock:
            if name not in self.anchors or float(self.anchors[name] @ voice) < MAYBE:
                return False
            said = self.said.setdefault(name, [])
            if said and now - said[-1][1] < LEARN_EVERY:
                return False
            said.append((voice, now))
            del said[:-LEARN_KEEP]
            alike = [(v, t) for v, t in said if float(v @ voice) >= SURE]
            learned = len(alike) >= VOUCH_TIMES
            if learned:
                for v, t in alike:
                    self._add(name, v, t)
                self.said[name] = []
            self._save_learned(name)
        return learned

    def doubt(self, name: str, voice: np.ndarray) -> int:
        """Someone who sounds like this said they are not <name>: drop the examples that sound just like it. What
        <name> recorded stays."""
        with self.lock:
            since, said = self.learned.get(name, []), self.said.get(name, [])
            keep = [(v, t) for v, t in since if float(v @ voice) < DOUBT]
            self.said[name] = [(v, t) for v, t in said if float(v @ voice) < DOUBT]       # (what was still to prove itself)
            if len(keep) < len(since) or len(self.said[name]) < len(said):
                self.learned[name] = keep
                self.prints[name] = self._profile(name)
                self._save_learned(name)
        return len(since) - len(keep)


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
            if final and len(audio) > 1.5 * MAX_SECONDS * SAMPLE_RATE:   # a long one: its end as well
                voice = _unit(voice + self.model(audio[-int(MAX_SECONDS * SAMPLE_RATE):]))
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

    def so_far(self, started_at: float) -> Turn | None:
        """The same for a turn that may still go on: what its voice tells by now."""
        with self._done:
            return self._turns.get(started_at)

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

    def status(self) -> dict:
        last = self._last()
        return {"on": self.enabled and self.ready, "knows": list(self.voices.prints),
                "learned": {n: len(v) for n, v in self.voices.learned.items()}, "speaking": self.speaking(),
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
        return _unit(sum(v * min(s, 2 * MAX_SECONDS) for v, s in kept))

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
    if memory.ENABLED:             # guests who said he may remember them
        known.update({p["name"].lower().split()[0]: p["name"] for p in list(memory.store.profiles.values())})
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
        print("\n".join(f"  {people.describe(n)} ({len(voices.learned.get(n, []))} examples learned since)"
                        for n in voices.prints) or "  no voices yet")
    elif argv[:1] == ["forget"] and len(argv) == 2:
        print("deleted (restart the brain if it's running)" if voices.forget(argv[1]) else f"no voice for {argv[1]}")
    else:
        print(__doc__)


if __name__ == "__main__":
    _cli(sys.argv[1:])
