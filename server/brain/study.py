"""The nightly study session: he looks back at his own day and learns from what went wrong.

During the day (`Day`), in server/memory/study/day-<date>.json on this computer (never committed):
- Per answer, numbers only (`turns`): how many words and seconds it had, how long after the person's last word his
  first sound came, the sentence limit it was given, and what came next (cut_off, quiet, more, follow_up, silence).
- Counts, no words: how many times he woke, how many of those nobody then said anything (a wake by mistake), how many
  requests he answered, how many he let pass as senseless, how often he was sure who spoke, how often he was cut off.
- Trouble: the few exchanges that went wrong, with their words, because that's what there is to learn from: someone
  corrected him ("no, I said..."), asked the same thing again right away, or he said he didn't understand. At most
  MAX_TROUBLE a day, never anything `memory.sensitive` (health, money, codes), and only with MEMORY=full. They're deleted
  as soon as the night's study has read them, and after KEEP_DAYS in any case.

At night (`Study.run`, from STUDY_HOUR on, or the next time the brain is up after that): one call to the model
(STUDY_MODEL, or his everyday one) with the day's counts and trouble and the lessons he already has. It answers with
- a score line for the day, in plain words,
- lessons: short rules for himself ("When asked for cozy mode, use the home ability"), at most MAX_LESSONS kept,
- heard_as: words he keeps mishearing and what was meant ("cosy mowed" -> "cozy mode"),
- suggestions: settings a person might want to change. These are only listed. He never changes a setting himself.
The lessons and the heard-as pairs go into his prompt (`prompt`). Every one is on the dashboard with a delete button.

What goes to the AI service, once a night: the counts, that day's trouble exchanges (none with MEMORY=asked), and his
lessons. No audio, no pictures, no names beyond the ones in those exchanges.
"""

from __future__ import annotations

import datetime
import json
import os
import difflib
import re
import threading
import time
import uuid
from pathlib import Path

from . import config, memory

FOLDER = "study"
LESSONS = "lessons.json"
STUDY_HOUR = 3            # local time: the day before is studied from this hour on
MAX_TROUBLE = 40          # exchanges with words kept per day
MAX_LESSONS = 20          # oldest go first past this
MAX_HEARD_AS = 30
MAX_REPORTS = 30          # one per day studied
KEEP_DAYS = 7             # a day's counts are deleted after this long, studied or not
REPEAT_S = 45             # the same thing asked again within this long: he got it wrong the first time
MAX_CHARS = 160           # of one side of a trouble exchange
MAX_TURNS = 400           # answers a day whose numbers are kept (length, time to first sound, what came next)
PROMPT_LESSONS = 12
SELF_A_NIGHT = 2          # lines about himself he may add or change in one night: he grows slowly
SELF_CHARS = 160
MAX_QUESTIONS = 6         # things he wants to ask the people at home, to get better; oldest go first
ASK_DAYS = 2              # a question is offered on this many days, then dropped: he doesn't nag
ASK_A_DAY = 3             # answers a day that may carry one
TRY_S = 120               # tries this close before a request that worked were tries at the same thing
MAX_RETRIES = 15          # such chains kept per day, with their words
MAX_WORKED = 60           # ways of asking that worked, kept per day; and WORKED_KEEP of them for good
WORKED_KEEP = 150
WORKED_WORDS = 8          # only short requests: "lamp on", never a conversation
PROMPT_WORKED = 10
WHY_FIRST = ("not_heard", "written_wrong", "not_for_him", "too_slow", "wrong_action", "unclear")

ENABLED = memory.ENABLED and (os.environ.get("STUDY") or "").strip().lower() not in ("off", "0", "false", "no")

# Who he becomes (the "who I am" page, memory notes of kind "self"): SELF=off in server/.env keeps him as he is.
SELF = ENABLED and (os.environ.get("SELF") or "").strip().lower() not in ("off", "0", "false", "no")
# Never a line about the people as a couple, or taking a side between them. The prompt says so; this is the backstop.
_BETWEEN_THEM = re.compile(
    r"\b(?:wife|husband|spouse|partner|marriage|married|relationship|couple|argu\w*|fight\w*|quarrel\w*|"
    r"(?:is|was|are|were) (?:right|wrong)|should (?:listen|apologi[sz]e)|takes? (?:his|her|their) side)\b", re.IGNORECASE)

_HIS_NAME = re.compile(r"^\s*(?:hey\s+)?" + re.escape(config.ROBOT_NAME) + r"\b[\s,.!?]*", re.IGNORECASE)
# What switches things off or sends the home to bed is never done on a likeness: he must be sure.
_OFF = re.compile(r"\b(?:off|good ?night|sleep|stop|quiet|lock)\b", re.IGNORECASE)

_CORRECTION = re.compile(
    r"^(?:no+|nope|not that|that'?s not|that is not|wrong|i said|i meant|i didn'?t say|i did not say|"
    r"not what i (?:said|asked|meant)|you misheard|you heard (?:me )?wrong)\b", re.IGNORECASE)
_NOT_UNDERSTOOD = re.compile(
    r"\b(?:not understand|no understand|don'?t understand|didn'?t (?:catch|hear|get) that|say (?:that )?again|"
    r"can you repeat|not sure what you (?:mean|said)|makes? no sense)\b", re.IGNORECASE)
# What he missed, as far as anyone can tell: numbers only, told by the part that noticed (Day.missed). Never sound,
# pictures or words.
MISSED = {
    "speech_almost": "times the speech detector nearly took a sound for speech and didn't",
    "faint_name": "times his name was heard too faintly to count",
    "unknown_face": "times a face he couldn't name was where someone he knows was then recognized",
    "said_ignored": "times someone said he hadn't answered or wasn't listening",
    "no_answer": "times he was spoken to while awake and gave no answer",
}
_IGNORED = re.compile(
    r"\b(?:you (?:didn'?t|did not|never|don'?t) (?:answer|respond|reply|hear|listen)|(?:are|were) you (?:even )?listening|"
    r"can you hear me|did you hear (?:me|that)|why (?:didn'?t|aren'?t|don'?t) you (?:answer|respond|listen)|"
    r"i (?:just )?(?:told|asked) you|you ignored|hello\?+\s*$)", re.IGNORECASE)

COUNTS = ("wakes", "empty_wakes", "requests", "passed", "cut_off", "sure_who", "unsure_who",
          "corrections", "repeats", "not_understood", "repaired", "retried", "worked", "passed_before")
# What an ability is given in someone's own words, not a word to look for in what was heard
_FREE_TEXT = {"fact", "text", "query", "question", "what", "message", "note", "prompt", "name", "relation", "subject",
              "search", "url", "title", "say", "reason"}


def repaired(question: str, calls: list) -> str:
    """He did something with a word nobody was heard to say: "make the lamp boil", and the lamp was given "blue". The
    speech model wrote a wrong word down and his own understanding put it right. Returns what he did, as
    "home(color=blue)", or "" when every such word was heard. Only short values count (a color, a mode, a room),
    never free text, numbers or yes/no."""
    heard = memory._words(question) | set(memory._norm(question).split())
    found = []
    for name, args in calls or []:
        for key, value in (args or {}).items() if isinstance(args, dict) else []:
            if key in _FREE_TEXT or not isinstance(value, str) or not 0 < len(value.split()) <= 2:
                continue
            words = [w for w in memory._norm(value.replace("_", " ")).split() if len(w) > 2 and not w.isdigit()]
            # (heard "lights", given "light": the same word)
            missing = [w for w in words if not any(h.startswith(w[:4]) or w.startswith(h[:4]) for h in heard if len(h) > 2)]
            if words and len(missing) == len(words):
                found.append(f"{name}({key}={value})")
    return ", ".join(found[:3])



def did(calls: list) -> str:
    """What he did, in short: "home(device=lamp, power=on)". Only short values, never free text."""
    out = []
    for call in calls or []:
        try:
            name, args = call
        except (TypeError, ValueError):
            continue
        short = [f"{k}={v}" for k, v in (args or {}).items()
                 if k not in _FREE_TEXT and isinstance(v, (str, int, float, bool)) and len(str(v).split()) <= 2] \
            if isinstance(args, dict) else []
        out.append(f"{name}({', '.join(short[:3])})")
    return ", ".join(out[:3])


ALIKE = 0.45     # letters in common, 0 to 1: from here two sentences may be the same thing said twice


def alike(a: str, b: str) -> float:
    """How much two written sentences look like one another, by their letters (0 to 1). The recognizer's mistakes
    keep some of the sound, so a retry looks a little like its first try; two different questions mostly don't."""
    strip = lambda t: "".join(ch for ch in memory._norm(_HIS_NAME.sub("", t)) if ch.isalnum())
    a, b = strip(a), strip(b)
    return difflib.SequenceMatcher(None, a, b).ratio() if a and b else 0.0


def _date(now: float | None = None) -> str:
    return time.strftime("%Y-%m-%d", time.localtime(now or time.time()))


def trouble_kind(question: str, reply: str, previous: tuple[float, str] | None, now: float) -> str | None:
    """Why this exchange is one to learn from, or None: "correction", "repeat" or "not_understood"."""
    if _CORRECTION.match(question.strip()):
        return "correction"
    if previous is not None and now - previous[0] <= REPEAT_S:
        a, b = memory._words(question), memory._words(previous[1])
        if len(a) >= 2 and len(a & b) / max(1, min(len(a), len(b))) >= 0.6:
            return "repeat"
    if _NOT_UNDERSTOOD.search(reply):
        return "not_understood"
    return None


class Day:
    """Today's record. Every method is cheap and never raises: a full disk must not stop him answering."""

    def __init__(self, folder: Path | None = None, keep_words: bool | None = None) -> None:
        self.folder = folder
        self.keep_words = memory.SUMMARIES if keep_words is None else keep_words
        self.lock = threading.Lock()
        self.date = ""
        self.data: dict = {}
        self.awake = False
        self.spoke_since_wake = False
        self.previous: tuple[float, str] | None = None   # (when, what was asked): in RAM only
        self.tries: list[tuple] = []     # (when, what was written down, why nothing came of it, when it was spoken)
        self.fixes: list[tuple] = []     # (when a try was spoken, what they had really said): for the clip store

    def _dir(self) -> Path:
        return (self.folder or memory.MEMORY_DIR) / FOLDER

    def _file(self, date: str) -> Path:
        return self._dir() / f"day-{date}.json"

    def _open(self, now: float) -> None:
        date = _date(now)
        if date == self.date:
            return
        self.date = date
        try:
            data = json.loads(self._file(date).read_text())   # (a restart in the middle of the day)
        except (OSError, json.JSONDecodeError):
            data = {}
        self.data = {"date": date, "counts": {k: 0 for k in COUNTS}, "by_hour": {}, "trouble": [], "turns": []}
        if isinstance(data, dict):
            self.data["counts"].update({k: int(v) for k, v in (data.get("counts") or {}).items() if k in COUNTS})
            self.data["by_hour"] = dict(data.get("by_hour") or {})
            self.data["trouble"] = [t for t in data.get("trouble") or [] if isinstance(t, dict)]
            self.data["turns"] = [t for t in data.get("turns") or [] if isinstance(t, dict)]
            for key in ("missed", "worked"):
                if isinstance(data.get(key), dict):
                    self.data[key] = data[key]
            self.data["retries"] = [t for t in data.get("retries") or [] if isinstance(t, dict)]

    def _save(self) -> None:
        try:
            self._dir().mkdir(parents=True, exist_ok=True)
            tmp = self._file(self.date).with_suffix(".part")
            tmp.write_text(json.dumps(self.data, indent=1, ensure_ascii=False))
            tmp.replace(self._file(self.date))
        except OSError as e:
            print(f"(study: couldn't save today's record: {type(e).__name__})")

    def _add(self, key: str, now: float) -> None:
        self._open(now)
        self.data["counts"][key] += 1

    def _tried(self, question: str, kind: str | None, calls: list, before, now: float, spoken_at) -> None:
        """What worked, and what it took. A request he acted on is remembered as a way of asking that works. If
        tries came just before it that led to nothing (let pass, not understood, answered with nothing done, or the
        wrong thing done and then corrected), they were tries at this: the chain is kept for the night, and each
        try's true words are what finally worked (fixed())."""
        done = did(calls)
        safe = self.keep_words and not memory.sensitive(question)
        if not done or kind == "not_understood":
            if kind == "not_understood" or len(question.split()) <= WORKED_WORDS:
                self.tries.append((now, question, "not understood" if kind == "not_understood"
                                   else "answered, but nothing done", spoken_at))
            return
        # A sentence he let pass is a try only if it was said to him by name or looks like what worked; one he
        # didn't understand gets the new words only if it looks like them. The rest is counted, never kept.
        let_pass = lambda t: len(t) > 4 and t[4]
        tries = [t for t in self.tries
                 if not let_pass(t) or _HIS_NAME.match(t[1]) or alike(t[1], question) >= ALIKE]
        uncounted = len(self.tries) - len(tries)
        if kind == "correction" and before is not None and now - before[0] <= TRY_S and not tries:
            tries = [(before[0], before[1], "the wrong thing done, then corrected", None)]
        self.tries = []
        if uncounted and not tries:
            self._add("passed_before", now)     # something was let pass just before a request: only the number
        if tries:
            self._add("retried", now)
            # (a short question he simply answered may have been just that: the night's study may judge it a try,
            # but its clip isn't relabelled on a guess)
            self.fixes += [(t[3], question) for t in tries if t[3] is not None and safe
                           and not t[2].startswith("answered") and alike(t[1], question) >= ALIKE]
            del self.fixes[:-20]
            if safe and len(self.data.setdefault("retries", [])) < MAX_RETRIES:
                self.data["retries"].append({
                    "at": time.strftime("%H:%M", time.localtime(now)), "worked": question[:MAX_CHARS], "did": done[:MAX_CHARS],
                    "tries": [{"said": t[1][:MAX_CHARS], "why": t[2]} for t in tries[-4:] if not memory.sensitive(t[1])]})
        if kind in (None, "repeat", "correction") and safe and len(question.split()) <= WORKED_WORDS:
            self._add("worked", now)
            worked = self.data.setdefault("worked", {})
            key = memory._norm(_CORRECTION.sub("", question).strip(" ,.")) or memory._norm(question)
            if key in worked or len(worked) < MAX_WORKED:
                worked[key] = {"did": done[:MAX_CHARS], "n": int((worked.get(key) or {}).get("n", 0)) + 1}

    def fixed(self) -> list[tuple]:
        """(when a sentence was spoken, what they had really said), once each: tries that a later request put right.
        main.py gives them to the clip store, so the sound of a misheard sentence gets its true words."""
        with self.lock:
            out, self.fixes = self.fixes, []
        return out

    def missed(self, kind: str, n: int = 1, now: float | None = None) -> None:
        """Something he missed, from the part that noticed: one of MISSED. A number for the night's study, by the
        hour, and nothing else. Never raises."""
        if not ENABLED or kind not in MISSED or n <= 0:
            return
        try:
            now = now or time.time()
            with self.lock:
                self._open(now)
                hours = self.data.setdefault("missed", {}).setdefault(kind, {})
                hour = str(time.localtime(now).tm_hour)
                hours[hour] = int(hours.get(hour, 0)) + int(n)
                if sum(hours.values()) % 10 == 1 or kind in ("said_ignored", "unknown_face"):
                    self._save()        # (the frequent kinds are written every tenth time, and with the next turn)
        except Exception:
            pass

    def woke(self, now: float | None = None) -> None:
        if not ENABLED:
            return
        now = now or time.time()
        with self.lock:
            if self.awake:
                return
            self.awake, self.spoke_since_wake = True, False
            self._add("wakes", now)
            self._save()

    def slept(self, now: float | None = None) -> None:
        """Asleep again. Nothing asked since he woke: he woke by mistake."""
        if not ENABLED:
            return
        now = now or time.time()
        with self.lock:
            if not self.awake:
                return
            self.awake = False
            if not self.spoke_since_wake:
                self._add("empty_wakes", now)
                self._save()

    def then(self, what: str | None) -> None:
        """What the last answer met with (learning.reaction): onto its numbers."""
        if not ENABLED or not what:
            return
        with self.lock:
            turns = self.data.get("turns") or []
            if turns and "then" not in turns[-1]:
                turns[-1]["then"] = what
                self._save()

    def turn(self, speaker: str | None, question: str, reply: str, passed: bool = False, cut_off: bool = False,
             now: float | None = None, numbers: dict | None = None, calls: list | None = None,
             spoken_at: float | None = None, words: bool = True) -> str | None:
        """One thing said to him and what came of it. Returns the kind of trouble it was, if any. words=False (it may be a
        visitor's): only the counts."""
        if not ENABLED or not (question or "").strip() or question.lstrip().startswith("("):
            return None   # (a note from the brain itself: not something said to him)
        now = now or time.time()
        question, reply = " ".join(question.split()), " ".join((reply or "").split())
        with self.lock:
            self._open(now)
            self.spoke_since_wake = True
            if _IGNORED.search(question) and len(question.split()) <= 12:
                hours = self.data.setdefault("missed", {}).setdefault("said_ignored", {})
                hours[str(time.localtime(now).tm_hour)] = hours.get(str(time.localtime(now).tm_hour), 0) + 1
            self.tries = [t for t in self.tries if now - t[0] <= TRY_S]
            if passed:
                self._add("passed", now)
                # (mostly the TV or people talking to each other: whether it was a try shows only in what follows)
                if words:
                    self.tries.append((now, question, "taken as not for him, or as senseless", spoken_at, True))
                self._save()
                return None
            self._add("requests", now)
            self._add("sure_who" if speaker else "unsure_who", now)
            hour = str(time.localtime(now).tm_hour)
            self.data["by_hour"][hour] = self.data["by_hour"].get(hour, 0) + 1
            if cut_off:
                self._add("cut_off", now)
            if numbers is not None and len(self.data["turns"]) < MAX_TURNS:
                self.data["turns"].append({"h": int(hour), "sure": bool(speaker), **{
                    k: v for k, v in numbers.items() if isinstance(v, (int, float, str)) and not isinstance(v, bool)}})
            kind = trouble_kind(question, reply, self.previous, now)
            did = "" if kind else repaired(question, calls or [])
            if did:
                kind = "repaired"       # it went right, but only because he guessed past a wrong word
            before, self.previous = self.previous, (now, question)
            if words:
                self._tried(question, kind, calls or [], before, now, spoken_at)
            else:
                self.tries = []
            if kind:
                self._add({"correction": "corrections", "repeat": "repeats"}.get(kind, kind), now)
                if words and self.keep_words and len(self.data["trouble"]) < MAX_TROUBLE \
                        and not memory.sensitive(question) and not memory.sensitive(reply):
                    self.data["trouble"].append({"at": time.strftime("%H:%M", time.localtime(now)), "why": kind,
                                                 "said": question[:MAX_CHARS], "reply": reply[:MAX_CHARS],
                                                 **({"did": did[:MAX_CHARS]} if did else {})})
            self._save()
            return kind


STUDY_PROMPT = """You are the nightly study session of Rocky, a desk robot at someone's home. Below are the counts of \
his day and the exchanges that went wrong. Work out what he should do differently. Reply with JSON only:
{{"score": "one plain sentence a person reads in the morning: how the day went, with the numbers that matter",
  "lessons": ["a short rule for Rocky, as an instruction to himself, at most 25 words"],
  "heard_as": [{{"heard": "words the speech recognizer wrote", "meant": "what the person really said"}}],
  "suggestions": ["a setting or habit a person might change, in plain words, with the reason"],
  "self": [{{"text": "one line Rocky would say about himself, in the first person, at most 25 words",
            "because": "what happened today that it comes from, at most 15 words",
            "revises": "the id of a line he already has that this replaces, or empty"}}],
  "first_try": [{{"said": "what was written down at a first try", "meant": "what they were really saying",
                 "why": "not_heard | written_wrong | not_for_him | too_slow | wrong_action | unclear"}}],
  "questions": [{{"ask": "one short question Rocky could ask the people at home, in plain words, at most 20 words",
                 "why": "what their answer would let him do better, at most 15 words"}}]}}
Rules:
- lessons: only what the exchanges below clearly show, at most 3. None if nothing is clear: []. Never repeat or \
contradict a lesson he already has; improve on it only if the day shows it was wrong.
- heard_as: only when a correction, a repeat or a "repaired" exchange shows the same words were misheard. "repaired" means he did the right thing although the recognizer wrote a word nobody said: what he did is given after "he did", and the wrong word is the one in what they said that sounds like it. Always keep a word of context on both sides ("lamp boil" = "lamp blue", never "boil" = "blue"), so the same word elsewhere stays as it is. At most 3.
- first_try: one entry for each chain under "Asked more than once before it worked", at most 5: why the first try \
failed. written_wrong = the recognizer wrote other words than they said (then it is a heard_as pair too, with a word \
of context); not_for_him = he heard it and let it pass; wrong_action = he did something else; too_slow = they asked \
again before he answered; not_heard = nothing like it was written down at all; unclear if the chain doesn't show it.
- What worked is for you to know what goes well: never a lesson to change it.
- suggestions: at most 2. He never changes anything himself; a person reads these.
- Nothing about health, money, passwords or codes, and no guesses about people's private lives.
- What he may have missed: many near misses of the speech detector, faint names or unknown faces at the hours \
people were talking to him point at hearing or seeing, not at his answers. Say so in the score with the number, and \
make it a suggestion for a person (a setting, where he stands, teaching him a face). It is never a lesson for him.
- A day with few requests proves little: say so in the score rather than drawing conclusions.
- questions: what a person would simply ask to get better at this, when the day leaves something open that only they \
can answer in a sentence: which of two things they meant, whether his answers are too long, what they want when they \
say a certain phrase. At most 2, none when nothing is open: []. Never one he already has, never about private matters.
- self: who Rocky is becoming by living here: a taste, an opinion, a running joke, a shared story, something he has \
learned about life in this home. Only from "What happened today" below, at most 2, and none on most days: []. An \
opinion is his own and may differ from theirs, kindly. Revise a line only when today shows he has changed his mind. \
Never about the people as a couple or as partners, never a side between them, never anything said in private.

Lessons he already has:
{lessons}

Who he is so far (id: line):
{self}

What happened today (summaries of his conversations):
{happened}

The day ({date}):
{counts}

Requests by hour of the day: {hours}

What he may have missed (nobody knows for sure; numbers only):
{missed}

His answers: {answers}

Asked more than once before it worked (tries, then what worked and what he did):
{retries}

What worked today, as it was said (times):
{worked}

Exchanges that went wrong ({n}):
{trouble}"""


def _day_lines(counts: dict) -> str:
    c = {k: int(counts.get(k, 0)) for k in COUNTS}
    asked = c["requests"]
    return "\n".join([
        f"- woke {c['wakes']} times; {c['empty_wakes']} of those nobody then said anything (likely woke by mistake)",
        f"- {asked} requests answered; {c['passed']} more let pass as not meant for him or senseless",
        f"- sure who was speaking for {c['sure_who']} of {asked}",
        f"- corrected {c['corrections']} times, asked the same again {c['repeats']} times, "
        f"said he did not understand {c['not_understood']} times, cut off mid-answer {c['cut_off']} times",
        f"- got it right past a word the recognizer wrote down wrong {c['repaired']} times"])


def missed_lines(missed) -> str:
    out = []
    for kind, what in MISSED.items():
        hours = (missed or {}).get(kind) or {}
        total = sum(int(v) for v in hours.values())
        if total:
            when = ", ".join(f"{h}h: {n}" for h, n in sorted(hours.items(), key=lambda x: int(x[0])))
            out.append(f"- {total} {what} ({when})")
    return "\n".join(out) or "- nothing noted"


def answers_line(turns: list) -> str:
    """The day's answers in numbers: how long, how quick, and what they met with."""
    turns = [t for t in turns if isinstance(t, dict)]
    if not turns:
        return "no numbers kept"
    def mean(key):
        values = [float(t[key]) for t in turns if isinstance(t.get(key), (int, float))]
        return sum(values) / len(values) if values else None
    met = {}
    for t in turns:
        if t.get("then"):
            met[t["then"]] = met.get(t["then"], 0) + 1
    words, seconds, first = mean("words"), mean("seconds"), mean("first_sound")
    slow = max((float(t["first_sound"]) for t in turns if isinstance(t.get("first_sound"), (int, float))), default=None)
    return (f"{len(turns)} answers"
            + (f", {words:.0f} words" if words is not None else "") + (f" and {seconds:.1f} s" if seconds is not None else "")
            + (" on average" if words is not None or seconds is not None else "")
            + (f"; first sound {first:.1f} s after their last word on average, {slow:.1f} s at worst" if first is not None else "")
            + ("; met with: " + ", ".join(f"{k} {v}" for k, v in sorted(met.items())) if met else "")
            + " (cut_off = talked over, quiet = told to be quiet or that it was too long, more = asked to go on)")


def self_notes() -> list[dict]:
    """The lines of his "who I am" page (memory notes of kind "self"); none while memory has no such page."""
    rocky, select = getattr(memory, "ROCKY", None), getattr(memory.store, "select", None)
    if not SELF or not rocky or select is None:
        return []
    try:
        return [n for n in select(about=rocky, kind="self") if isinstance(n, dict) and n.get("id") and n.get("text")]
    except Exception:
        return []


def happened(date: str) -> str:
    """That day's conversation summaries, as memory kept them. Never a private one."""
    if not SELF:
        return ""
    out = []
    for s in list(memory.store.summaries):
        try:
            on = datetime.datetime.fromtimestamp(float(s.get("at") or 0)).date().isoformat()
        except (TypeError, ValueError, OverflowError, OSError):
            continue
        if on == date and not s.get("private") and s.get("text"):
            out.append(f"- {s['text']}")
    return "\n".join(out[-12:])


def grow(proposals, date: str) -> list[dict]:
    """The night's lines about himself, into memory: a new one, or a changed one with the earlier wording kept there.
    At most SELF_A_NIGHT, each with where it came from. Returns what was kept, for the report."""
    rocky = getattr(memory, "ROCKY", None)
    if not SELF or not rocky or not isinstance(proposals, list):
        return []
    have = {n["id"]: n for n in self_notes()}
    clean = lambda v, n: " ".join(str(v or "").split())[:n].strip()
    kept = []
    for p in proposals:
        if len(kept) >= SELF_A_NIGHT:
            break
        if not isinstance(p, dict):
            continue
        text, why, old = clean(p.get("text"), SELF_CHARS), clean(p.get("because"), 120), clean(p.get("revises"), 20)
        if not text or not why or memory.sensitive(text + " " + why) or _BETWEEN_THEM.search(text + " " + why):
            continue
        reason = f"{date}: {why}"
        try:
            if old in have:
                revise = getattr(memory.store, "revise", None)
                note = revise(old, text, reason) if revise else None
                if note:
                    kept.append({"id": old, "text": text, "because": why, "was": have[old]["text"]})
            elif not old and not any(memory._norm(text) == memory._norm(n["text"]) for n in have.values()):
                result, note = memory.store.add(text, rocky, source="study", kind="self", reason=reason)
                if result == "kept" and note:
                    kept.append({"id": note.get("id"), "text": text, "because": why})
        except Exception as e:   # memory without the page yet, or a refusal: he stays as he was
            print(f"(study: a line about himself wasn't kept: {type(e).__name__})")
    return kept


def plain_score(counts: dict) -> str:
    """The score line when the model gave none (or couldn't be reached): from the counts alone."""
    c = {k: int(counts.get(k, 0)) for k in COUNTS}
    if not c["requests"] and not c["wakes"]:
        return "Nobody talked with me."
    wrong = c["corrections"] + c["repeats"] + c["not_understood"]
    return (f"{max(0, c['requests'] - wrong)} of {c['requests']} requests went right, "
            f"{c['empty_wakes']} wakes by mistake, sure who spoke {c['sure_who']} of {c['requests']} times.")


class Study:
    def __init__(self, folder: Path | None = None) -> None:
        self.folder = folder
        self.lock = threading.Lock()
        self.lessons: list[dict] = []
        self.heard_as: list[dict] = []
        self.pairs: dict[str, list] = {}    # "written|meant" from retries -> the days it turned up
        self.worked: dict[str, dict] = {}   # a way of asking that worked -> {"did", "n", "last"}
        self.questions: list[dict] = []     # what he wants to ask, to get better: {"id", "text", "why", "from", "days"}
        self.asked_today: list = ["", 0]    # (the day, answers that carried a question)
        self.reports: list[dict] = []
        self.loaded = False

    def _dir(self) -> Path:
        return (self.folder or memory.MEMORY_DIR) / FOLDER

    def load(self) -> None:
        try:
            data = json.loads((self._dir() / LESSONS).read_text())
        except (OSError, json.JSONDecodeError):
            data = {}
        ok = lambda items, key: [x for x in items or [] if isinstance(x, dict) and x.get(key)]
        with self.lock:
            self.lessons = ok(data.get("lessons"), "text")
            self.heard_as = ok(data.get("heard_as"), "heard")
            self.questions = ok(data.get("questions"), "text")
            self.worked = {str(k): v for k, v in (data.get("worked") or {}).items() if isinstance(v, dict) and v.get("did")}
            self.pairs = {str(k): list(v) for k, v in (data.get("pairs") or {}).items() if isinstance(v, list)}
            self.reports = ok(data.get("reports"), "date")
            self.loaded = True
        self._move_lessons()

    def _move_lessons(self) -> None:
        """Lessons live in one place, his long memory (notes of kind "lesson", with the dashboard's list and delete):
        any kept here from before move there once. With long memory off they stay here."""
        if not memory.ENABLED or not self.lessons:
            return
        with self.lock:
            moving, self.lessons = self.lessons, []
        for x in moving:
            memory.store.add(x["text"], memory.HOUSEHOLD, source="study", kind="lesson", now=x.get("created"))
        with self.lock:
            self._save()
        print(f"(study: {len(moving)} lessons moved into long memory)")

    def _save(self) -> None:
        self._dir().mkdir(parents=True, exist_ok=True)
        tmp = self._dir() / (LESSONS + ".part")
        tmp.write_text(json.dumps({"lessons": self.lessons, "heard_as": self.heard_as, "questions": self.questions,
                                   "worked": self.worked, "pairs": self.pairs, "reports": self.reports},
                                  indent=1, ensure_ascii=False))
        tmp.replace(self._dir() / LESSONS)

    # ── which days are waiting ─────────────────────────────────────────────
    def waiting(self, now: float | None = None) -> list[str]:
        """Days that are over (it's past STUDY_HOUR the morning after) and not studied yet, oldest first."""
        now = now or time.time()
        done = {r["date"] for r in self.reports}
        last_over = (datetime.datetime.fromtimestamp(now) - datetime.timedelta(hours=STUDY_HOUR)).date() \
            - datetime.timedelta(days=1)
        out = []
        try:
            files = sorted(self._dir().glob("day-*.json"))
        except OSError:
            return out
        for f in files:
            date = f.stem[4:]
            try:
                day = datetime.date.fromisoformat(date)
            except ValueError:
                continue
            if day <= last_over and date not in done:
                out.append(date)
        return out

    def tidy(self, now: float | None = None) -> None:
        """Old day records go, studied or not."""
        cutoff = (datetime.datetime.fromtimestamp(now or time.time()) - datetime.timedelta(days=KEEP_DAYS)).date()
        try:
            for f in self._dir().glob("day-*.json"):
                try:
                    if datetime.date.fromisoformat(f.stem[4:]) < cutoff:
                        f.unlink()
                except (ValueError, OSError):
                    continue
        except OSError:
            pass

    # ── the session ────────────────────────────────────────────────────────
    def run(self, ask, date: str, now: float | None = None) -> dict | None:
        """Study one day. ask(prompt) -> the model's text. Returns the report, or None if the day's record is gone.
        The day's trouble exchanges are deleted from the disk once read, whatever the model answers."""
        path = self._dir() / f"day-{date}.json"
        try:
            day = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            return None
        counts = day.get("counts") or {}
        trouble = [t for t in day.get("trouble") or [] if isinstance(t, dict)][:MAX_TROUBLE]
        retries = [r for r in day.get("retries") or [] if isinstance(r, dict) and r.get("worked")][:MAX_RETRIES]
        worked = {k: v for k, v in (day.get("worked") or {}).items() if isinstance(v, dict) and v.get("did")}
        if trouble or retries or worked:   # the words have been read: they go now, the counts stay until tidy()
            try:
                path.write_text(json.dumps(dict(day, trouble=[], retries=[], worked={}), indent=1))
            except OSError:
                pass
        report = {"date": date, "at": now or time.time(), "score": plain_score(counts), "counts": counts,
                  "missed": {k: sum(int(n) for n in (v or {}).values()) for k, v in (day.get("missed") or {}).items()
                             if k in MISSED},
                  "lessons": [], "heard_as": [], "suggestions": [], "self": []}
        data: dict = {}
        if int(counts.get("requests", 0)) or trouble or retries or report["missed"]:   # an empty day isn't worth a call
            with self.lock:
                texts = [x["text"] for x in self.lessons]
            # (and those in his long memory, where study's go too: memory.py. A private one stays out)
            texts += [n["text"] for n in list(memory.store.notes) if n.get("kind") == "lesson" and not n.get("private")]
            have = "\n".join(f"- {t}" for t in texts) or "- none yet"
            hours = ", ".join(f"{h}h: {n}" for h, n in sorted((day.get("by_hour") or {}).items(), key=lambda x: int(x[0])))
            talk = "\n".join(f"- {t.get('at', '')} ({t.get('why', '')}) they said: \"{t.get('said', '')}\" / "
                             f"Rocky said: \"{t.get('reply', '')}\""
                             + (f" / he did: {t['did']}" if t.get("did") else "") for t in trouble) or "- none"
            try:
                data = memory._first_json(ask(STUDY_PROMPT.format(
                    self="\n".join(f"- {n['id']}: {n['text']}" for n in self_notes()) or "- nothing yet",
                    happened=happened(date) or "- nothing kept", lessons=have, date=date, counts=_day_lines(counts), hours=hours or "none", n=len(trouble),
                    answers=answers_line(day.get("turns") or []), missed=missed_lines(day.get("missed")),
                    retries="\n".join(
                        "- " + "; then ".join(f"\"{t.get('said', '')}\" ({t.get('why', '')})" for t in r.get("tries") or [])
                        + f"; then \"{r['worked']}\" worked: he did {r.get('did', '')}" for r in retries) or "- none",
                    worked="\n".join(f"- \"{k}\" -> {v['did']} ({v.get('n', 1)})" for k, v in
                                     sorted(worked.items(), key=lambda x: -int(x[1].get("n", 1)))[:20]) or "- nothing kept",
                    trouble=talk)))
            except Exception as e:   # no internet, no key: the counts still make a report
                print(f"(study: the model couldn't be asked: {type(e).__name__})")   # never the words
        clean = lambda s, n: " ".join(str(s or "").split())[:n].strip()
        score = clean(data.get("score"), 300)
        if score and not memory.sensitive(score):
            report["score"] = score
        with self.lock:
            for text in (data.get("lessons") or [])[:3]:
                text = clean(text, 200)
                if not text or memory.sensitive(text) or any(memory._norm(text) == memory._norm(x["text"]) for x in self.lessons):
                    continue
                if memory.ENABLED:   # one place for lessons: his long memory
                    result, note = memory.store.add(text, memory.HOUSEHOLD, source="study", kind="lesson",
                                                    now=report["at"])
                    if result == "kept":
                        report["lessons"].append({"id": note["id"], "text": text, "from": date,
                                                  "created": report["at"]})
                    continue
                lesson = {"id": uuid.uuid4().hex[:8], "text": text, "from": date, "created": report["at"]}
                self.lessons.append(lesson)
                report["lessons"].append(lesson)
            del self.lessons[:max(0, len(self.lessons) - MAX_LESSONS)]
            for pair in (data.get("heard_as") or [])[:3]:
                if not isinstance(pair, dict):
                    continue
                heard, meant = clean(pair.get("heard"), 60), clean(pair.get("meant"), 60)
                if not heard or not meant or memory._norm(heard) == memory._norm(meant) \
                        or memory.sensitive(heard + " " + meant) \
                        or any(memory._norm(heard) == memory._norm(x["heard"]) for x in self.heard_as):
                    continue
                item = {"id": uuid.uuid4().hex[:8], "heard": heard, "meant": meant, "from": date}
                self.heard_as.append(item)
                report["heard_as"].append(item)
            del self.heard_as[:max(0, len(self.heard_as) - MAX_HEARD_AS)]
            report["suggestions"] = [s for s in (clean(x, 240) for x in (data.get("suggestions") or [])[:2])
                                     if s and not memory.sensitive(s)]
            report["first_try"] = []
            for f in (data.get("first_try") or [])[:5]:
                if not isinstance(f, dict):
                    continue
                said, meant, why = clean(f.get("said"), 80), clean(f.get("meant"), 80), clean(f.get("why"), 20)
                if meant and why in WHY_FIRST and not memory.sensitive(said + " " + meant):
                    report["first_try"].append({"said": said, "meant": meant, "why": why})
                    if said and why == "written_wrong":
                        self._seen_twice(said, meant, date)
            report["retried"] = len(retries)
            for key, v in worked.items():       # ways of asking that worked, kept for good (no model needed)
                old = self.worked.get(key) or {}
                self.worked[key] = {"did": str(v["did"])[:MAX_CHARS], "n": int(old.get("n", 0)) + int(v.get("n", 1)),
                                    "last": date}
            for key in sorted(self.worked, key=lambda k: (self.worked[k]["n"], self.worked[k]["last"]))[:max(0, len(self.worked) - WORKED_KEEP)]:
                del self.worked[key]
            report["questions"] = []
            for q in (data.get("questions") or [])[:2]:
                if not isinstance(q, dict):
                    continue
                ask_, why = clean(q.get("ask"), 160), clean(q.get("why"), 120)
                if not ask_ or not why or memory.sensitive(ask_ + " " + why) or _BETWEEN_THEM.search(ask_) \
                        or any(memory._norm(ask_) == memory._norm(x["text"]) for x in self.questions):
                    continue
                item = {"id": uuid.uuid4().hex[:8], "text": ask_, "why": why, "from": date, "days": []}
                self.questions.append(item)
                report["questions"].append(item)
            del self.questions[:max(0, len(self.questions) - MAX_QUESTIONS)]
            report["self"] = grow(data.get("self"), date)
            self.reports = [r for r in self.reports if r["date"] != date] + [report]
            self.reports.sort(key=lambda r: r["date"])
            del self.reports[:max(0, len(self.reports) - MAX_REPORTS)]
            self._save()
        return report

    def _seen_twice(self, said: str, meant: str, date: str) -> None:
        """Written as `said` when they meant `meant`: worked out from a retry, so weaker than "no, I said ...". Only
        when the same pair turns up on two separate days is it offered to the phrase lessons (phrases.py, which
        takes its own few phrases and refuses words too unlike them). Never for switching everything off."""
        key = f"{memory._norm(said)}|{memory._norm(meant)}"
        days = self.pairs.setdefault(key, [])
        if date not in days:
            days.append(date)
        for old in sorted(self.pairs, key=lambda k: self.pairs[k][-1])[:max(0, len(self.pairs) - 100)]:
            del self.pairs[old]
        if len(days) != 2 or "everything off" in memory._norm(meant):
            return
        try:
            from . import phrases
            if phrases.phrases.correct(said, meant, ""):
                print("(study: a way of saying one of his phrases, learned from two retries)")   # never the words
        except Exception as e:
            print(f"(study: the phrase lessons couldn't be told: {type(e).__name__})")

    def delete(self, item_id: str) -> bool:
        """The dashboard's delete button on a lesson or a heard-as pair."""
        with self.lock:
            before = len(self.lessons) + len(self.heard_as) + len(self.questions)
            self.lessons = [x for x in self.lessons if x.get("id") != item_id]
            self.heard_as = [x for x in self.heard_as if x.get("id") != item_id]
            self.questions = [x for x in self.questions if x.get("id") != item_id]
            changed = len(self.lessons) + len(self.heard_as) + len(self.questions) != before
            if changed:
                self._save()
        return changed

    # ── what he uses ───────────────────────────────────────────────────────
    def prompt(self) -> str:
        if not ENABLED:
            return ""
        with self.lock:
            lessons = self.lessons[-PROMPT_LESSONS:]
            heard = self.heard_as[-PROMPT_LESSONS:]
            last = self.reports[-1] if self.reports else None
            worked = sorted(((k, v) for k, v in self.worked.items()
                             if int(v.get("n", 0)) >= 2 and not _OFF.search(k + " " + str(v.get("did", "")))),
                            key=lambda x: -int(x[1]["n"]))[:PROMPT_WORKED]
        if not lessons and not heard and not last and not worked:
            return ""
        lines = ["", "", "What you learned from your own mistakes (you study your day each night; follow these):"]
        lines += [f"- {x['text']}" for x in lessons]
        if heard:
            lines.append("- Your ears often get these wrong. When you hear the first, they very likely said the second: "
                         + "; ".join(f"\"{x['heard']}\" = \"{x['meant']}\"" for x in heard) + ".")
        if worked:
            lines.append("- These went right before, said this way. When you hear one, or something that sounds like it, "
                         "do the same: " + "; ".join(f"\"{k}\" = {v['did']}" for k, v in worked) + ".")
        if last:
            lines.append(f"- Your last study note ({last['date']}): {last['score']} Say it only if someone asks how you "
                         "did or what you learned.")
        return "\n".join(lines)

    def ask(self, now: float | None = None) -> str:
        """A line for his prompt: one thing he'd like to ask, to get better. The oldest open question, on at most
        ASK_DAYS days and ASK_A_DAY answers a day; then it's dropped. The caller decides whether the moment is one
        (someone who lives here, a calm talk)."""
        if not ENABLED:
            return ""
        today = time.strftime("%Y-%m-%d", time.localtime(now or time.time()))
        with self.lock:
            open_ = [q for q in self.questions if today in q.get("days", []) or len(q.get("days", [])) < ASK_DAYS]
            if len(open_) != len(self.questions):
                self.questions = open_
                self._save()
            if self.asked_today[0] != today:
                self.asked_today = [today, 0]
            if not open_ or self.asked_today[1] >= ASK_A_DAY:
                return ""
            q = open_[0]
            self.asked_today[1] += 1
            if today not in q.setdefault("days", []):
                q["days"].append(today)
                self._save()
        return (f"\n- Something you'd like to know, to get better: \"{q['text']}\" (why: {q['why']}). If the talk is "
                "relaxed and it fits, ask it once, in your own words, after answering what they asked. Never in the "
                "middle of a task, and not if they seem busy. If they answer, keep what you learned with `memory` "
                "(kind lesson) and don't ask again.")

    def status(self) -> dict:
        with self.lock:
            return {"on": ENABLED, "lessons": list(self.lessons), "heard_as": list(self.heard_as),
                    "questions": list(self.questions), "worked": dict(self.worked),
                    "reports": self.reports[-7:]}


day = Day()
study = Study()
