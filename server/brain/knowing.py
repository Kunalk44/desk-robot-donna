"""Getting to know the people at home: what he doesn't know yet about each of them, and about them together.

"Rocky, get to know me" (or "get to know us") starts a short talk: he asks one thing at a time from the lists below,
keeps each answer with his `memory` ability (so every rule there holds: nothing about health or money, a sure speaker
for anything personal), and ticks the subject off here. Outside such a talk he may ask one thing a day, at a calm
moment (`hint`, in his prompt).

Only for the people who live here (the owner and the household in the settings). Nothing here is about a guest.

Kept in server/memory/knowing.json on this computer (never committed): which subjects are done or skipped, per person
and for the household, and when he last asked. The answers themselves are ordinary memory notes.
"""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path

from . import learning, memory

FILE = "knowing.json"
US = memory.HOUSEHOLD
AT_A_TIME = 3             # subjects handed to him per call: he asks them one by one
HINTS_A_DAY = 4           # his prompt carries the "one thing you could ask" line this many replies a day, per person
WORTH = 0.2               # he asks in a situation while about one time in five or more it gets an answer there


def situation(alone: bool, now: float) -> str:
    """The moment, as the learned choice sees it (learning.ask_today): who is there and the part of the day."""
    hour = time.localtime(now).tm_hour
    return ("alone" if alone else "together") + "|" + (
        "morning" if 5 <= hour < 12 else "afternoon" if hour < 17 else "evening" if 17 <= hour < 22 else "night")

# subject -> what he's finding out (he words the question himself, in character)
PERSON = {
    "birthday": "their birthday (keep it with kind date, month and day)",
    "grew_up": "where they grew up",
    "work": "what they do for work, in plain words, and what a normal work day looks like",
    "food": "food and drink they love, and anything they can't stand",
    "music": "music they love, and what they put on for which mood",
    "unwind": "how they like to unwind after a long day",
    "mornings": "how their mornings usually go, and whether they want to be talked to early",
    "languages": "which languages they speak, and which one feels most like home",
    "looking_forward": "what they are looking forward to this year",
    "help": "the one thing they most wish you would do for them",
    "never": "anything they would rather you never do or never bring up",
}
TOGETHER = {
    "met": "how the two of them met",
    "anniversary": "their wedding anniversary (keep it with kind date, month and day)",
    "festivals": "the festivals and holidays they keep, one at a time (each with kind date if it has a fixed day)",
    "traditions": "little traditions they have together: a weekly dinner, a show, a walk",
    "places": "their favorite places to eat or go out nearby",
    "evenings": "how an evening at home usually goes",
    "weekend": "what a perfect weekend looks like for them",
    "trips": "a trip they are planning or dreaming about",
    "this_year": "what they hope for together this year",
    "family_dates": "family birthdays on both sides they want help remembering (each with kind date)",
}


class Knowing:
    def __init__(self, store: memory.Memory, ctx: memory.Context, folder: Path | None = None) -> None:
        self.store, self.ctx, self.folder = store, ctx, folder
        self.lock = threading.Lock()
        self.done: dict[str, dict[str, dict]] = {}     # who (lowercase, or "household") -> subject -> {at, how}
        self.hinted: dict[str, list] = {}              # who -> [date, times shown today]
        self.asked: dict[str, tuple[str, str]] = {}    # who -> (date, situation) of a hint not yet answered
        self.loaded = False

    def _path(self) -> Path:
        return (self.folder or memory.MEMORY_DIR) / FILE

    def load(self) -> None:
        try:
            data = json.loads(self._path().read_text())
        except (OSError, json.JSONDecodeError):
            data = {}
        with self.lock:
            done = data.get("done") if isinstance(data, dict) else None
            self.done = {k: v for k, v in (done or {}).items() if isinstance(v, dict)}
            self.loaded = True

    def _save(self) -> None:
        try:
            path = self._path()
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".part")
            tmp.write_text(json.dumps({"done": self.done}, indent=1))
            tmp.replace(path)
        except OSError as e:
            print(f"(knowing: couldn't save: {type(e).__name__})")

    # ── who and what ───────────────────────────────────────────────────────
    def lives_here(self, name: str | None) -> bool:
        p = self.store.profile(name)
        return bool(p) and p.get("kind") in ("owner", "household")

    def open(self, who: str) -> dict[str, str]:
        """The subjects still open for a person (by name) or for the household (US), in order."""
        subjects = TOGETHER if who == US else PERSON
        with self.lock:
            done = self.done.get(who.lower(), {})
            return {k: v for k, v in subjects.items() if k not in done}

    def mark(self, who: str, subject: str, how: str = "answered", now: float | None = None) -> bool:
        subjects = TOGETHER if who == US else PERSON
        if subject not in subjects:
            return False
        with self.lock:
            self.done.setdefault(who.lower(), {})[subject] = {"at": now or time.time(), "how": how}
            self._save()
        return True

    def forget(self, who: str) -> None:
        """Their profile was deleted, or they said "forget everything about me": the subjects are open again."""
        with self.lock:
            if self.done.pop(who.lower(), None) is not None:
                self._save()

    # ── the ability ────────────────────────────────────────────────────────
    def __call__(self, args: dict) -> tuple[str, None]:
        if not memory.ENABLED:
            return "Your long memory is switched off, so there is nowhere to keep what you would learn.", None
        speaker = self.ctx.speaker
        if not self.lives_here(speaker):
            return ("Not now: you aren't sure who is talking, or they don't live here. Getting to know someone is for "
                    "the people who live here, once you know their voice or see their face. Say so kindly."), None
        who = US if str(args.get("about") or "") == "us" else speaker
        action = args.get("action")
        if action in ("answered", "skip"):
            if not self.mark(who, str(args.get("subject") or ""), "answered" if action == "answered" else "skipped"):
                return "No such subject. Use a subject name exactly as you were given it.", None
            asked = self.asked.pop(speaker.lower(), None)      # his own question at this moment: did it go well?
            if asked is not None:
                learning.ask_today.reward(asked[1], "ask", action == "answered")
        elif action != "next":
            return "Unknown action.", None
        left = self.open(who)
        if not left:
            other = self.open(speaker if who == US else US)
            return ("You have asked everything on your list about " + ("them together" if who == US else speaker) + ". "
                    + ("There is still more to learn about " + ("them together" if who != US else speaker)
                       + ": offer it. " if other else "") + "Thank them warmly, in a line."), None
        few = list(left.items())[:AT_A_TIME]
        about = "the two of them together" if who == US else speaker
        return (f"Still to learn about {about} ({len(left)} left). Ask ONE short question now, in your own words, about "
                f"the first; then listen. When they answer: keep it with `memory` remember "
                + ("(shared: true) " if who == US else "")
                + "and call this with action answered and its subject. If they would rather not say, or it touches "
                "health or money: action skip, no fuss, and go on. Stop as soon as they have had enough. "
                + " ".join(f"[{k}] {v}." for k, v in few)), None

    # ── one thing a day ────────────────────────────────────────────────────
    def hint(self, now: float | None = None) -> str:
        """A line for his prompt: one thing he could ask today, if the moment is calm. At most HINTS_A_DAY replies a
        day carry it, and none once something was answered or skipped that day."""
        speaker = self.ctx.speaker
        if not memory.ENABLED or not self.loaded or not self.lives_here(speaker):
            return ""
        now = now or time.time()
        today = time.strftime("%Y-%m-%d", time.localtime(now))
        key = speaker.lower()
        with self.lock:
            for who in (key, US):
                if any(time.strftime("%Y-%m-%d", time.localtime(d.get("at", 0))) == today
                       for d in self.done.get(who, {}).values()):
                    return ""
            seen = self.hinted.get(key)
            if not seen or seen[0] != today:
                seen = self.hinted[key] = [today, 0]
            if seen[1] >= HINTS_A_DAY:
                return ""
            asked = self.asked.get(key)
        alone = all(n.lower() == key for n in self.ctx.in_view)
        if asked is not None and asked[0] != today:            # yesterday's question got no answer: it went badly
            self.asked.pop(key, None)
            learning.ask_today.reward(asked[1], "ask", False)
            asked = None
        where = situation(alone, now)
        if asked is None and "ask_today" in learning.LIVE and not learning.ask_today.worth(where, "ask", WORTH):
            return ""                                          # not a moment that has worked so far
        with self.lock:
            seen[1] += 1
        self.asked.setdefault(key, (today, where))
        for who in ((key, US) if alone else (US, key)):   # both of them there: something about them together first
            left = self.open(who if who == US else speaker)
            if left:
                subject, what = next(iter(left.items()))
                about = "them as a couple" if who == US else speaker
                return (f"\n- Getting to know them: you don't know yet {what} (about {about}). If the talk is relaxed "
                        f"and it fits, you may ask this one thing today, once, after answering what they asked. Never "
                        f"in the middle of a task. If they answer, keep it with `memory` and call `get_to_know` with "
                        f"action answered, subject {subject}" + (", about us" if who == US else "") + ".")
        return ""

    def status(self) -> dict:
        with self.lock:
            return {who: {"done": len(d), "of": len(TOGETHER if who == US else PERSON)} for who, d in self.done.items()}


TOOL = {
    "type": "function",
    "function": {
        "name": "get_to_know",
        "description": (
            "Get to know the people who live here. Call it with action next when someone says \"get to know me\", "
            "\"get to know us\", \"ask me about myself\", or asks what you still want to know about them; it gives you "
            "what to ask. about: \"me\" for the one talking, \"us\" for them together as a couple or household. After "
            "each answer call it again with action answered and the subject; with skip if they would rather not say."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["next", "answered", "skip"]},
                "about": {"type": "string", "enum": ["me", "us"]},
                "subject": {"type": "string", "description": "With answered or skip: the subject's name, as given."},
            },
            "required": ["action"],
        },
    },
}

ability = Knowing(memory.store, memory.context)
