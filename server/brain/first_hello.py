"""The first hello: one special greeting, once, the first time he meets someone (FIRST_HELLO=<name> in server/.env).

It waits until you say you're ready. Until it has happened he keeps quiet about them: no ordinary "someone came back"
hello, and their name stays out of the notes the language model gets about who is in view.

    "hey Rocky, get ready for <name>"   he goes back to sleep with his camera on and watches for them, for
                                        FIRST_HELLO_MINUTES; when he's sure it's them he wakes up and says it
    "hey Rocky, meet <name>"            says it now, on your word: for when his camera doesn't recognize them
    "hey Rocky, practice for <name>"    says it without using it up
    "hey Rocky, stop waiting"           calls it off

The same controls are on the dashboard. The words are fixed (SCRIPTS), not made up on the spot, so what you practiced
is what they hear. "Get ready" after it has happened sets it up again.

Sure means several good looks close together, each clearly them and clearly nobody else he knows: stricter than the
name he puts under a face, because this one can't be taken back.
"""

from __future__ import annotations

import difflib
import json
import re
import time
from collections import deque

from . import config, people

SURE = 0.50       # how alike a look must be to count (people.MATCH, 0.40, is enough for an ordinary hello)
MARGIN = 0.10     # ... and this much more than to anyone else he knows
LOOKS = 3         # good looks needed ...
WITHIN = 8.0      # ... in this many seconds
STILL_HERE = 6.0  # s since the last good look that they still count as in front of him
RETRY = 5.0       # s before trying again if his voice failed
TOO_HOT_C = 80.0  # he stops watching from here: the camera is what heats him

# (face, line) in order. {name}: who it's for. {human}: you. FIRST_HELLO_SCRIPT picks one.
SCRIPTS: dict[str, list[tuple[str, str]]] = {
    "eyes": [
        ("surprised", "Amaze! Amaze! Amaze! You are {name}!"),
        ("happy", "On my planet, nobody have eyes. Now I have camera. I see {name}. Now I understand why eyes!"),
        ("love", "Question: all humans this beautiful? Answer: no. Only {name}."),
        ("excited", "{human} build me with own hands. But you are his favorite. I see why. Fist my bump, {name}!"),
    ],
    "eyes_gift": [   # the same, and he says he's their gift
        ("surprised", "Amaze! Amaze! Amaze! You are {name}!"),
        ("happy", "On my planet, nobody have eyes. Now I have camera. I see {name}. Now I understand why eyes!"),
        ("love", "Question: all humans this beautiful? Answer: no. Only {name}."),
        ("happy", "I am Christmas gift. For you! We learn together, you and me."),
        ("excited", "{human} build me with own hands. But you are his favorite. I see why. Fist my bump, {name}!"),
    ],
    "science": [
        ("surprised", "Wait. Wait wait wait. Is {name}!"),
        ("love", "I am engineer. I measure three times. Result: {name} is beautiful. Very very very."),
        ("happy", "{human} make robot. Is good work. But {human} marry {name}? Best work."),
        ("excited", "I am your crew now. I am very happy. Fist my bump!"),
    ],
    "short": [
        ("happy", "{name}! Yes yes yes! I wait so long to meet you."),
        ("love", "You are beautiful. Is not opinion. Is science."),
        ("happy", "{human} is lucky human. Now I am lucky robot. Fist my bump!"),
    ],
}


def _same_name(heard: str, name: str) -> bool:
    """Speech-to-text spells names its own way ("Sonya" for "Sonia")."""
    return heard == name or (heard[:1] == name[:1] and difflib.SequenceMatcher(None, heard, name).ratio() >= 0.75)


def _heard_name(heard: str, name: str) -> bool:
    """The name, whole or heard as two words ("so nia"), or followed by a word that belongs to the sentence."""
    return _same_name(heard.replace(" ", ""), name) or (
        " " in heard and heard.split()[1] in ("please", "now", "rocky") and _same_name(heard.split()[0], name))


_LEAD = r"(?:(?:please|okay|ok|now|so|and|um|uh|rocky|let's|lets|can you|could you) )*"
_TAIL = r"(?: (?:please|now|rocky))*"
_ASKS = {   # the whole of what was said, so talking ABOUT meeting them doesn't set it off. One or two words for the
    # name ("so nia"), except for "meet", which can't be taken back and stays strict.
    "arm": re.compile(_LEAD + r"(?:get|be|getting) ready (?:for|to meet|to see|four) (?:my wife |my husband )?"
                      r"(\w+(?: \w+)?)" + _TAIL),
    "meet": re.compile(r"(?:please |okay |ok )?(?:meet|meat|this is|here is|here's|here s|say hi to|say hello to) "
                       r"(?:my wife |my husband )?(\w+)(?: my wife| my husband)?"),
    "practice": re.compile(_LEAD + r"(?:practice|practise|practicing|practising|practiced|rehearse) "
                           r"(?:(?:for|four|with|meeting|the hello for|hello for) )?(\w+(?: \w+)?)" + _TAIL),
}
_CANCEL = re.compile(r"(?:please )?(?:stop|cancel|quit) waiting(?: for \w+)?(?: please)?")


class FirstHello:
    def __init__(self, name: str | None = None) -> None:
        self.name = config.FIRST_HELLO if name is None else name
        self.delivering = False
        self.stopped = ""             # why he last gave up watching, for the dashboard
        self._window = (0.0, 0.0)     # when he last said it: began, ended
        self._looks: deque[float] = deque(maxlen=LOOKS)
        self._not_before = 0.0
        self._armed_until = 0.0
        self.done_at = 0.0
        if self.name:
            self._load()

    # ── what's remembered across restarts (in server/people/, which git ignores) ──

    @property
    def _file(self):
        return people.PEOPLE_DIR / ".first_hello.json"

    def _load(self) -> None:
        try:
            saved = json.loads(self._file.read_text())
            if saved.get("name") == self.name:
                self.done_at = float(saved.get("done_at") or 0)
                self._armed_until = float(saved.get("armed_until") or 0)
        except (OSError, ValueError, TypeError, AttributeError):
            pass

    def _save(self) -> None:
        try:
            people.PEOPLE_DIR.mkdir(exist_ok=True)
            self._file.write_text(json.dumps({"name": self.name, "done_at": self.done_at,
                                              "armed_until": self._armed_until}))
        except OSError as e:
            print(f"first hello: couldn't save its state: {e}")

    # ── state ──

    @property
    def pending(self) -> bool:
        """Set up, and it hasn't happened yet."""
        return bool(self.name) and not self.done_at

    @property
    def armed(self) -> bool:
        """Watching for them now."""
        return self.pending and time.time() < self._armed_until

    def is_them(self, name: str) -> bool:
        return bool(self.name) and name.lower() == self.name.lower()

    def hides(self, name: str) -> bool:
        """Not a word about them before the hello."""
        return self.pending and self.is_them(name)

    def arm(self) -> None:
        self.done_at, self.stopped = 0.0, ""
        self._looks.clear()
        self._not_before = 0.0
        self._armed_until = time.time() + config.FIRST_HELLO_MINUTES * 60
        self._save()

    def disarm(self, why: str = "") -> None:
        self._armed_until, self.stopped = 0.0, why
        self._looks.clear()
        self._save()

    def tick(self, temperature: float | None) -> str | None:
        """Give up when the time is out or he's too hot; says why, once."""
        if not self.pending or not self._armed_until:
            return None
        if time.time() >= self._armed_until:
            why = "time ran out"
        elif temperature is not None and temperature >= TOO_HOT_C:
            why = f"too hot ({temperature:.0f} C)"
        else:
            return None
        self.disarm(why)
        return why

    # ── recognizing them ──

    def look(self, found: list[tuple[str | None, float, float]], now: float) -> None:
        """One look at the camera: (name, how alike, how alike to the next person) per face. On the tracker's
        thread. Two faces that both look like them: one is wrong, so it doesn't count."""
        if not self.armed:
            return
        theirs = [(s, other) for n, s, other in found if n and self.is_them(n)]
        if len(theirs) == 1 and theirs[0][0] >= SURE and theirs[0][0] - theirs[0][1] >= MARGIN:
            self._looks.append(now)

    def sure(self, now: float | None = None) -> bool:
        now = now or time.time()
        looks = list(self._looks)
        return (self.armed and now >= self._not_before and len(looks) == LOOKS
                and looks[-1] - looks[0] <= WITHIN and now - looks[-1] <= STILL_HERE)

    # ── saying it ──

    def asked(self, words: str, called: bool = True) -> str | None:
        """What a sentence asks of this (words: normalized): arm, meet, practice, cancel. called: "hey Rocky" came
        with it or just before it. Without that he's only awake and listening: then never "meet"."""
        if not self.name:
            return None
        if self.armed and _CANCEL.fullmatch(words):
            return "cancel"
        for what, pattern in _ASKS.items():
            m = pattern.fullmatch(words)
            if m and (called or what != "meet") and _heard_name(m.group(1), self.name.lower()):
                return what if what != "meet" or self.pending else None   # met already: an ordinary question
        return None

    def persona(self) -> str:
        """More of who he is, once they've met: whose gift he is, and that he grows with them. Before that, nothing:
        he can't tell voices apart, so the only way he can't give the secret away is not to know it."""
        if not (self.name and self.done_at and config.FIRST_HELLO_GIFT):
            return ""
        name, human = self.name, config.HUMAN_NAME
        return f"""

Whose gift you are:
- You are {human}'s {config.FIRST_HELLO_GIFT} gift to {name}. {human} built you by hand, in secret, for {name}. You \
have met now, so it is no secret any more. You are proud of it: being {name}'s gift is your best mission. {name} is \
your human just as much as {human}; you belong with both.
- You are not finished, and that is the good part. You and {name} grow together: you learn about Earth, and \
{human} keeps improving you. Be curious about what {name} likes, thinks and makes, and glad to learn it.
{self._memory_line(name, human)}
- Do not bring the gift up in every reply. It matters when someone asks who you are, where you came from or why you \
are here, or when the moment is warm."""

    @staticmethod
    def _memory_line(name: str, human: str) -> str:
        from . import memory
        if memory.ENABLED:
            return (f"- Honest about memory: you know {name}'s face, and now you remember things from one day to the "
                    f"next: short notes and summaries of your talks, kept on {human}'s computer, not recordings. If "
                    f"asked, say so plainly: you remember, and {name} can say \"forget that\" or ask \"what do you "
                    "know about me?\" any time. Never claim or invent a memory you don't have.")
        return (f"- Honest about memory: you know {name}'s face, and you remember the conversation you are in, but you "
                "do not keep memories from one day to the next yet. Never claim or invent a memory. If asked, say so "
                f"plainly and cheerfully: long memory is a part {human} has not built yet.")

    def lines(self) -> list[tuple[str, str]]:
        script = SCRIPTS.get(config.FIRST_HELLO_SCRIPT) or next(iter(SCRIPTS.values()))
        return [(face, line.format(name=self.name, human=config.HUMAN_NAME)) for face, line in script]

    def began(self) -> None:
        self.delivering = True
        self._window = (time.time(), float("inf"))

    def ended(self) -> None:
        self.delivering = False
        self._window = (self._window[0], time.time())

    def during(self, when: float) -> bool:
        """Something heard while he was saying it (gasps, laughing): not a question for him."""
        return self._window[0] <= when < self._window[1]

    def happened(self) -> None:
        self.done_at, self._armed_until = time.time(), 0.0
        self._looks.clear()
        self._save()

    def failed(self) -> None:
        self._not_before = time.time() + RETRY

    def status(self) -> dict | None:
        """For the dashboard; None when nobody is set."""
        if not self.name:
            return None
        return {"name": self.name, "armed": self.armed, "done": bool(self.done_at), "stopped": self.stopped,
                "left_s": max(0.0, self._armed_until - time.time()) if self.armed else 0.0}
