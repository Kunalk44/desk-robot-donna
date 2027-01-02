"""Who is talking to him: one answer from the voice (voices.py), the faces in view (people.py), who spoke last and what
people say about it themselves ("no, I'm Sandra"), with how sure he is.

    speaker = asker.current()       # None, or: name, confidence, maybe, how, started_at

    confidence   what it takes
    0.95         a sure voice, and that person's face in view
    0.90         a sure voice, nobody known in view
    0.80         a sure voice while someone else is in view: the voice decides (with two people there, only one talks)
    0.75         they said who they are, and the voice doesn't say otherwise
    0.70         a likely voice, and that person's face
    0.65         a likely voice, and a face too small or dim to tell that looks most like the same person
    0.60         a likely voice of whoever spoke a moment ago; or they said who they are, but it sounds like someone else
    below 0.60   he doesn't know: name is None, and `maybe` is his guess, if he has one

Anything personal should ask for SURE (0.8) or more, which always takes a sure voice.

He also gets better at it (learn()). When a voice is clearly someone's going by what they recorded themselves, and at
the same moment their face, and no other, is in view, that is one more example of how they sound from there and look
from there. A voice that's only likely theirs counts too if their face was clear and alone meanwhile, but like "I'm Sandra"
only once it has happened on three occasions, in the same voice (voices.vouch). What they gave him stays the measure: an example is only ever compared with that, never with other
examples, so he can't drift. Nothing is learned from a guess, while two people are in view, or from the TV: it would have
to sound surely like the one person sitting there (measured: 6 in 14,400 times). All of it is numbers, on this computer, in server/people/<name>/.
"""

from __future__ import annotations

import re
import time
from typing import NamedTuple

import numpy as np

from . import config, memory, people, voices
from .voices import NO_GUESS, Guess, Turn

KNOWN = 0.60          # from here up he calls them by name
SURE = 0.80
JUST_NOW = 30.0       # s after someone spoke that a likely voice is probably still them
LIKELY = 0.40         # a voice this alike is likely someone's, if they spoke just now (with their face: voices.MAYBE)
CLAIM_S = 15 * 60     # s he goes by what someone said about who they are
SAME_VOICE = 0.50     # as alike as this to the voice that said it: the same person


class Speaker(NamedTuple):
    name: str | None      # as spelled in server/people/; None: he doesn't know
    confidence: float     # 0 to 1
    maybe: str | None     # his guess, when name is None
    how: str              # what it goes by
    started_at: float     # when the turn began
    ended_at: float
    guess: Guess = NO_GUESS   # what the voice alone says


class Claim(NamedTuple):
    name: str | None      # who they said they are (None: only who they aren't)
    denied: str | None    # who they said they aren't, or whom he had taken them for
    voice: np.ndarray | None
    at: float


_NAME = r"([a-z][a-z'-]*)"
_IM = re.compile(rf"^(?:(?:no|nope|hey|wait|sorry|actually|rocky) )*(?:i'?m|i am|my name is) (not )?{_NAME}"
                 rf"(?: (?:and )?not {_NAME})?(?: (?:actually|rocky|by the way))*$")
_ITS = re.compile(rf"^(?:(?:hey|wait|sorry|actually|rocky) )*(?:no|nope|not {_NAME}|wrong) (?:(?:no|rocky) )*"
                  rf"(?:it'?s|it is|this is|that was|that's) {_NAME}(?: (?:not {_NAME}|talking|speaking|here))*$")

_SWAP = re.compile(rf"^(?:(?:no|nope|hey|wait|sorry|actually|rocky) )*(?:(?:i'?m|i am|it'?s|this is) )?not {_NAME} "
                   rf"(?:i'?m|i am|it'?s|this is) {_NAME}$")


def claimed(norm: str) -> tuple[str | None, str | None] | None:
    """(who they say they are, who they say they aren't) from a normalized sentence, or None. Only a whole sentence
    about that counts, with a name he has: "I'm hungry" and "it's Sandra" (at the door) don't."""
    if m := _SWAP.match(norm):
        is_, isnt = m[2], m[1]
    elif m := _IM.match(norm):
        is_, isnt = (None, m[2]) if m[1] else (m[2], m[3])
    elif m := _ITS.match(norm):
        is_, isnt = m[2], m[1] or m[3]
    else:
        return None
    name = lambda w: voices.name_in(w) if w else None
    is_name, isnt_name = name(is_), name(isnt)
    return (is_name, isnt_name) if is_name or (isnt_name and not is_) else None


class Asker:
    def __init__(self) -> None:
        self.last: Speaker | None = None       # the newest answer, sure or not
        self._known: Speaker | None = None     # the newest with a name
        self._voice: tuple[np.ndarray, float] | None = None   # how the last one to say enough sounded, and when
        self._claims: list[Claim] = []

    def current(self, max_age: float = 60.0) -> Speaker | None:
        """Whoever asked him something last."""
        s = self.last
        return s if s is not None and time.time() - s.ended_at <= max_age else None

    def forget(self, name: str) -> None:
        """Their voice is deleted: also what he had in mind of it."""
        self._claims = [c for c in self._claims if name not in (c.name, c.denied)]
        self._voice = None

    # ── the answer ──
    def hear(self, turn: Turn | None, norm: str = "", started_at: float = 0.0, now: float | None = None) -> Speaker:
        """Someone said something to him: who was it? `turn` is how it sounded (None: no idea), `norm` the words."""
        now = now or time.time()
        started_at = turn.started_at if turn else started_at or now
        claim = claimed(norm)
        if claim:
            self._claim(claim, turn, now)
        name, confidence, how = self._judge(turn, bool(claim), started_at, now)
        s = Speaker(name if confidence >= KNOWN else None, confidence, None if confidence >= KNOWN else name, how,
                    started_at, turn.ended_at if turn else now, turn.guess if turn else NO_GUESS)
        self.last = s
        if s.name:
            self._known = s
        if turn is not None and turn.print is not None:
            self._voice = (turn.print, now)
        return s

    def _judge(self, turn: Turn | None, claiming: bool, started_at: float, now: float):
        view, strangers = people.recognizer.during(started_at, turn.ended_at if turn else now)
        only = view[0] if len(view) == 1 and not strangers else None
        g = turn.guess if turn else voices.NO_GUESS
        sound = turn.print if turn else None
        before = self._known.name if self._known and started_at - self._known.ended_at <= JUST_NOW else None

        claim = self._claims[-1] if claiming else next(
            (c for c in reversed(self._claims) if now - c.at <= CLAIM_S and c.voice is not None and sound is not None
             and float(c.voice @ sound) >= SAME_VOICE), None)
        if claim is not None and claim.name:
            other = g.sure and g.name != claim.name
            if not (g.sure and not other):                  # (the voice says so too: that's better, see below)
                return claim.name, 0.60 if other else 0.75, "said so" + (", another voice" if other else "")
        if claim is not None and claim.denied and g.name == claim.denied:
            return None, 0.0, f"said not {claim.denied}"

        if g.sure:
            if g.name in view:
                return g.name, 0.95, "voice, face"
            return (g.name, 0.80, "voice, another face") if view else (g.name, 0.90, "voice")
        if g.name and g.score >= voices.MAYBE and g.clear:
            if g.name in view:
                return g.name, 0.70, "likely voice, face"
            if not view and people.recognizer.leaning(started_at, turn.ended_at) == g.name:
                return g.name, 0.65, "likely voice, likely face"     # (two weak signs that agree, and have nothing to do with each other)
            if g.name == before and g.score >= LIKELY:
                return g.name, 0.60, "likely voice, just spoke"
        if sound is None:               # too short to tell ("yes"), or no voice recognition
            if only:
                return only, 0.55 if only == before else 0.50, "face"
            return before, 0.45 if before else 0.0, "just spoke" if before else ""
        if only and only not in voices.recognizer.voices.prints:
            return only, 0.50, "face, voice not learned"
        return None, 0.0, "a voice he can't place"

    def _claim(self, claim, turn: Turn | None, now: float) -> None:
        name, denied = claim
        sound = turn.print if turn else None
        if sound is None and self._voice and now - self._voice[1] <= 60:
            sound = self._voice[0]      # "I'm Sandra" is short: it's about what they said just before
        if sound is None:
            took = None
        else:
            took = voices.recognizer.voices.match(sound)
            took = took.name if took.sure and took.name != name else None
        self._claims = [c for c in self._claims if now - c.at <= CLAIM_S and not (
            c.voice is not None and sound is not None and float(c.voice @ sound) >= SAME_VOICE)][-4:]
        self._claims.append(Claim(name, denied or took, sound, now))
        if denied and denied != name:
            people.recognizer.doubt(denied, now)
        if sound is None or not config.LEARN_VOICES:
            return
        for wrong in {denied, took} - {None, name}:
            voices.recognizer.voices.doubt(wrong, sound)
        if name and memory.store.may_keep(name):
            voices.recognizer.voices.vouch(name, sound, now)

    # ── for the model ──
    def note(self, s: Speaker) -> str:
        """For the model, with the question: who is asking."""
        if not voices.recognizer.voices.prints and not s.how.startswith("said"):
            return ""
        who = s.name or s.maybe
        if who and people.recognizer.hides(who):
            return ""
        if s.name and s.how.startswith("said"):
            return f"(The one talking says they are {people.describe(s.name)}: go by that.)"
        if s.how.startswith("said not"):
            return f"(The one talking says they are {s.how[5:]}. You don't know who they are: ask.)"
        if s.name:
            return f"(The one talking {'is' if s.confidence >= SURE else 'is probably'} {people.describe(s.name)}, by " \
                   "their voice. It may be wrong.)"
        if s.how == "a voice he can't place":
            return "(You can't tell whose voice is asking: maybe not the person in view.)"
        return ""

    # ── getting better ──
    def learn(self, turn: Turn | None, s: Speaker, now: float | None = None) -> list[str]:
        """Take this moment as an example, if it's certain who it was. Returns what he learned ("voice", "face")."""
        now = now or time.time()
        if turn is None or turn.print is None or s.how not in ("voice, face", "likely voice, face") or \
                turn.seconds < voices.LEARN_SECONDS or not memory.store.may_keep(s.name):
            return []
        if s.how == "likely voice, face":
            if config.LEARN_VOICES and voices.recognizer.voices.is_theirs(s.name, turn.print, LIKELY) and \
                    people.recognizer.clearly(s.name, turn.started_at, turn.ended_at) is not None and \
                    voices.recognizer.voices.vouch(s.name, turn.print, now):
                print(f"  (who: more examples of {s.name}'s voice: their face was clear each time)")
                return ["voice"]
            return []
        if not voices.recognizer.voices.is_theirs(s.name, turn.print):
            return []                  # sure only thanks to what he learned since: not a measure
        face = people.recognizer.alone(s.name, turn.started_at, turn.ended_at)
        if face is None:
            face = people.recognizer.clearly(s.name, turn.started_at, turn.ended_at)
        if face is None:
            return []
        got = []
        if config.LEARN_VOICES and voices.recognizer.voices.learn(s.name, turn.print, now):
            got.append("voice")
        if config.LEARN_FACES and people.recognizer.learn_face(s.name, face, now):
            got.append("face")
        if got:
            print(f"  (who: one more example of {s.name}'s {' and '.join(got)})")
        return got

    def status(self) -> dict | None:
        s = self.current()
        return None if s is None else {"name": s.name, "maybe": s.maybe, "confidence": s.confidence, "how": s.how,
                                       "ago": round(time.time() - s.ended_at, 1)}


asker = Asker()
