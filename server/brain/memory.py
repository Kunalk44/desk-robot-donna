"""Long memory: what Rocky remembers from one day to the next.

What he keeps, in server/memory/memory.json on this computer (never committed, like the face photos):
- Notes: short facts, each about one person (as spelled in server/people/) or the household. "Remember that..." by
  voice saves one; after each conversation the model may pull a few more out of it.
- Summaries: two or three sentences per conversation. Never a transcript: the conversation's words live only in
  memory (RAM) until it's summarized, and are gone after that or when the brain stops.

Profiles: one per person he knows, by name: how they're connected to the household, when he met them, when he
last talked with them, and (from their notes) what they like and what to follow up on. You, the household and
FAMILY get one from the settings at start (`seed`); the family's stay empty until he meets them. Someone new gets one
only after telling him their name and clearly agreeing when he asks to remember them (`meet`): until then nothing
about them is kept. He never asks a child, or a voice from a TV. Face photos and voice numbers stay in server/people/;
a profile only points to them.

Who it's about: a note goes under a person only when he's sure who spoke (main.py sets `context.speaker` to a name
only then). Otherwise it's about the household, or not kept: a private note needs a sure speaker.

Private: a note or summary marked private (a surprise, something said in confidence) is only in his prompt while
its person is the one talking and nobody else known is in view. Everything else is shared with the household.

Never kept (`sensitive`): health, money, passwords and codes. Talk from a TV or video isn't kept either; the
summarizer is told to leave it out, and he only hears what's said to him anyway.

What goes to the AI service (the same one that answers him, LLM_BASE_URL), and when:
- With every question: the "Your long memory" block below, at most about 3,000 characters: the notes and the latest
  four summaries he may use right now (private ones only while their person is talking alone with him).
- When he uses the `memory` ability: its answer (what was kept or deleted, or the list for "what do you know about me").
- With MEMORY=full (the default), once per conversation, 3 minutes after it goes quiet: its words (who said what, as far as he's sure, and his
  replies), plus up to 40 notes already kept (none of anyone else's private ones), to write the summary and pick notes.
Nothing else leaves the computer: no audio, no pictures for memory, and the file itself is never uploaded.

Two levels (MEMORY in server/.env): "full", the default, also keeps the summaries and notes from each conversation;
"asked" keeps only what someone asks him to remember, with no summaries and nothing sent anywhere for them.

By voice: "remember that...", "forget that", "forget everything about me", "what do you know about me?" (the
`memory` ability). On the dashboard: the list, with a delete button on each. MEMORY=off in server/.env turns it all
off.
"""

from __future__ import annotations

import datetime
import json
import os
import re
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

from . import config, people   # (both import nothing of this)

SERVER = Path(__file__).resolve().parent.parent
MEMORY_DIR = SERVER / "memory"
FILE = "memory.json"

# MEMORY in server/.env: "full" (the default) = what someone asks him to remember, plus a summary and a few notes from
# each conversation (which sends its words to the AI service once); "asked" = only what someone asks him to remember,
# no summaries; "off".
def mode(value: str | None) -> str:
    value = (value or "").strip().lower()
    return "off" if value in ("off", "0", "false", "no") else "asked" if value == "asked" else "full"


MODE = mode(os.environ.get("MEMORY"))
ENABLED = MODE != "off"
SUMMARIES = MODE == "full"

HOUSEHOLD = "household"
ROCKY = "rocky"   # his own notes (kind "self"): opinions, tastes, running jokes, what he's learned about the home
SELF_MAX = 40             # his own notes kept
PROMPT_SELF = 8           # ... in his prompt, at most this many
PROMPT_SELF_CHARS = 600   # ... and this long
SNAPSHOT_DAYS = 14        # a copy of memory.json each day, in memory/snapshots/, this many kept
# His own notes are never about health, money, or the two people at home as a couple.
_PARTNERS = re.compile(r"\b(?:marriage|married|marital|romance|romantic|relationship|dating|couple|husband|wife|"
                       r"spouse|partner|divorce|argu(?:e|ed|ing|ment)s?|fight(?:s|ing)?|sex\w*|intimate)\b", re.I)
# A note is a plain fact, something they like, something to ask about later, a lesson from his own mistake (what to do
# differently), or a date that comes round every year (a birthday, an anniversary, a festival), kept with its month and
# day so he can see it coming.
KINDS = ("fact", "like", "follow_up", "lesson", "date", "self")
DATE_AHEAD_DAYS = 21                    # a date shows in his prompt as "coming up" from this many days before
FOLLOW_UP_DAYS = 14                     # a follow-up is dropped from his prompt after this long
MAX_NOTES = 500             # oldest go first past this
MAX_SUMMARIES = 60
PROMPT_NOTES = 40           # at most this many notes in his prompt
PROMPT_SUMMARIES = 4        # and this many of the latest summaries
PROMPT_CHARS = 3000         # and no more than this in all
QUIET_S = 180               # a conversation is over after this long without a word
LONGEST = 30                # or after this many exchanges: summarized in parts
MAX_NOTE_CHARS = 200

# Health, money, passwords and codes: never kept, from "remember that" or a summary.
_SENSITIVE = re.compile(
    r"\b(?:health|sick|ill(?:ness)?|disease|doctor|dentist|hospital|clinic|surgery|medic(?:ine|ation|al)|pills?|"
    r"prescription|diagnos\w*|symptoms?|therap(?:y|ist)|pregnan\w*|fertility|blood pressure|cancer|diabetes|"
    r"injur\w*|allerg\w*|mental health|depress\w*|anxiety|"
    r"money|salary|income|paycheck|bank|account numbers?|routing|credit card|debit card|card numbers?|debt|loans?|"
    r"mortgage|rent payment|tax(?:es)?|invest\w*|stocks?|crypto|bitcoin|net worth|savings|budget|"
    r"\d+\s?(?:dollars|bucks|rupees)|"
    r"passwords?|passcodes?|pin(?: code| number)?|login|log-in|security codes?|verification codes?|"
    r"social security|ssn|wifi key|alarm code|garage code|door code)\b|[$€£₹]\s?\d", re.IGNORECASE)


def sensitive(text: str) -> bool:
    return bool(_SENSITIVE.search(text or ""))


def _month_day(month, day) -> tuple[int, int] | None:
    """A real month and day (February 29 counts), or None."""
    try:
        datetime.date(2028, int(month), int(day))   # (a leap year)
        return int(month), int(day)
    except (TypeError, ValueError, OverflowError):
        return None


def days_until(month, day, today: datetime.date) -> int | None:
    """Days from today to the next time this month and day come round."""
    if _month_day(month, day) is None:
        return None
    for year in range(today.year, today.year + 9):
        try:
            date = datetime.date(year, int(month), int(day))
        except ValueError:
            continue
        if date >= today:
            return (date - today).days
    return None


def _norm(text: str) -> str:
    return " ".join(re.sub(r"[^\w\s]", " ", text.lower()).split())


def _words(text: str) -> set[str]:
    return {w for w in _norm(text).split() if len(w) > 2}


@dataclass
class Context:
    """Who he's talking with right now (main.py sets it before each reply)."""
    speaker: str | None = None          # a name only when he's sure who spoke
    in_view: list[str] = field(default_factory=list)


class Memory:
    def __init__(self, folder: Path | None = None) -> None:
        self.folder = folder
        self.lock = threading.Lock()
        self.notes: list[dict] = []
        self.summaries: list[dict] = []
        self.profiles: dict[str, dict] = {}   # lowercase name -> profile
        self.loaded = False

    # ── the file ───────────────────────────────────────────────────────────
    def _path(self) -> Path:
        return (self.folder or MEMORY_DIR) / FILE

    def load(self) -> None:
        path = self._path()
        try:
            text = path.read_text()
            data = json.loads(text)
            self._backup(path, text, data)
            self._snapshot(path, text)
        except FileNotFoundError:
            data = {}
        except (OSError, json.JSONDecodeError) as e:
            # a broken file is moved aside, not overwritten by the next save
            print(f"memory: could not read {path} ({e}); kept it as {FILE}.broken, starting empty")
            try:
                path.replace(path.with_name(FILE + ".broken"))
            except OSError:
                pass
            data = {}
        with self.lock:
            self.notes = [n for n in data.get("notes", []) if isinstance(n, dict) and n.get("text")]
            self.summaries = [s for s in data.get("summaries", []) if isinstance(s, dict) and s.get("text")]
            self.profiles = {k: p for k, p in (data.get("profiles") or {}).items() if isinstance(p, dict) and p.get("name")}
            self.loaded = True

    @staticmethod
    def _backup(path: Path, text: str, data: dict) -> None:
        """A copy of the file as it was at start (memory.json.bak), and once, before profiles were added to it, a
        copy that's never overwritten (memory.before-profiles.json): nothing he knew is lost to an update."""
        try:
            path.with_name(FILE + ".bak").write_text(text)
            first = path.with_name("memory.before-profiles.json")
            if isinstance(data, dict) and "profiles" not in data and not first.exists():
                first.write_text(text)
                print(f"memory: saved a copy of the old notes as {first.name}")
        except OSError as e:
            print(f"memory: couldn't make a backup ({e})")

    @staticmethod
    def _snapshot(path: Path, text: str, now: float | None = None) -> None:
        """Once a day, a copy of the file as it was (memory/snapshots/memory-YYYY-MM-DD.json); SNAPSHOT_DAYS kept. To
        go back: stop him, copy one over memory.json, start him."""
        folder = path.parent / "snapshots"
        try:
            folder.mkdir(parents=True, exist_ok=True)
            today = folder / f"memory-{time.strftime('%Y-%m-%d', time.localtime(now or time.time()))}.json"
            if not today.exists():
                today.write_text(text)
            for old in sorted(folder.glob("memory-*.json"))[:-SNAPSHOT_DAYS]:
                old.unlink()
        except OSError as e:
            print(f"memory: couldn't keep a daily copy ({type(e).__name__})")

    def snapshots(self) -> list[str]:
        folder = self._path().parent / "snapshots"
        return sorted(p.name for p in folder.glob("memory-*.json")) if folder.is_dir() else []

    def _save(self) -> None:
        path = self._path()
        if path.exists():   # the first save of a day keeps the day's starting copy (he may run for days)
            today = path.parent / "snapshots" / f"memory-{time.strftime('%Y-%m-%d')}.json"
            if not today.exists():
                try:
                    self._snapshot(path, path.read_text())
                except OSError:
                    pass
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".part")
        tmp.write_text(json.dumps({"profiles": self.profiles, "notes": self.notes, "summaries": self.summaries},
                                  indent=1, ensure_ascii=False))
        tmp.replace(path)

    # ── notes ──────────────────────────────────────────────────────────────
    def add(self, text: str, about: str | None, private: bool = False, source: str = "told",
            said_by: str | None = None, now: float | None = None, kind: str = "fact",
            month: int | None = None, day: int | None = None, reason: str = "") -> tuple[str, dict | None]:
        """Keep one note. Returns ("kept" | "already" | "sensitive" | "empty" | "needs_who", the note). A "date" note
        has a real month and day, or it's kept as a plain fact. His own (about ROCKY) is always kind "self", never
        private, never about the two of them as a couple; `reason` says why he came to it."""
        text = " ".join((text or "").split())[:MAX_NOTE_CHARS].strip()
        if not text:
            return "empty", None
        if sensitive(text):
            return "sensitive", None
        about = about or HOUSEHOLD
        if (about == ROCKY) != (kind == "self"):
            return "empty", None       # his own notes are kind self, and kind self is only his
        if about == ROCKY and (private or _PARTNERS.search(text)):
            return "sensitive", None
        if private and about == HOUSEHOLD:
            return "needs_who", None   # private to nobody in particular: not kept
        now = now or time.time()
        when = _month_day(month, day) if kind == "date" else None
        if kind == "date" and when is None:
            kind = "fact"
        with self.lock:
            key = _norm(text)
            for n in self.notes:
                if n["about"].lower() == about.lower() and (_norm(n["text"]) == key or key in _norm(n["text"])):
                    n["confirmed"] = now
                    if when:
                        n["kind"], n["month"], n["day"] = "date", when[0], when[1]
                    n["private"] = bool(n.get("private")) or private
                    self._save()
                    return "already", n
            note = {"id": uuid.uuid4().hex[:8], "text": text, "about": about, "private": bool(private),
                    "source": source, "said_by": said_by, "created": now, "confirmed": now,
                    "kind": kind if kind in KINDS else "fact"}
            if when:
                note["month"], note["day"] = when
            if about == ROCKY:
                note["reason"] = " ".join((reason or "").split())[:160]
                note["was"] = []
            self.notes.append(note)
            mine = [n for n in self.notes if n["about"] == ROCKY]
            if len(mine) > SELF_MAX:   # his oldest own notes go first, not other people's
                drop = {id(n) for n in sorted(mine, key=lambda n: n.get("confirmed", 0))[:len(mine) - SELF_MAX]}
                self.notes = [n for n in self.notes if id(n) not in drop]
            if len(self.notes) > MAX_NOTES:
                del self.notes[:len(self.notes) - MAX_NOTES]
            self._save()
        return "kept", note

    def select(self, about: str | None = None, kind: str | None = None) -> list[dict]:
        """Copies of the notes about someone (or ROCKY, or HOUSEHOLD) and/or of a kind."""
        with self.lock:
            return [json.loads(json.dumps(n)) for n in self.notes
                    if (about is None or n["about"].lower() == about.lower()) and (kind is None or n.get("kind") == kind)]

    def revise(self, note_id: str, new_text: str, reason: str = "", now: float | None = None) -> dict | None:
        """His opinion changed: new words for one of his own notes, the earlier ones kept in note["was"]. None if the
        note is gone or the new words aren't allowed."""
        text = " ".join((new_text or "").split())[:MAX_NOTE_CHARS].strip()
        if not text or sensitive(text) or _PARTNERS.search(text):
            return None
        now = now or time.time()
        with self.lock:
            n = next((x for x in self.notes if x.get("id") == note_id and x["about"] == ROCKY), None)
            if n is None:
                return None
            if _norm(n["text"]) != _norm(text):
                n.setdefault("was", []).append({"text": n["text"], "reason": n.get("reason", ""),
                                                "until": now})
                del n["was"][:-5]
                n["text"] = text
            n["reason"] = " ".join((reason or "").split())[:160] or n.get("reason", "")
            n["confirmed"] = now
            self._save()
            return dict(n)

    def mine(self, speaker: str | None, include_household: bool = True) -> list[dict]:
        """What this person may hear, or change, about themselves: their own notes and the household's."""
        with self.lock:
            return [n for n in self.notes
                    if (speaker and n["about"].lower() == speaker.lower())
                    or (include_household and n["about"] == HOUSEHOLD)]

    def forget(self, what: str, speaker: str | None, everything: bool = False,
               last: dict | None = None) -> list[dict]:
        """Delete notes: everything of theirs (a sure speaker), the one he just kept (`last`, "forget that"), or the
        ones that best match `what`. Only their own notes or the household's. Returns what was deleted."""
        if everything:   # before the lock: forget_person() takes it too
            return self.forget_person(speaker)[0] if speaker else []
        allowed = {id(n) for n in self.mine(speaker)}
        with self.lock:
            if not (what or "").strip() or _norm(what) in ("that", "it", "this", "what i said", "the last one"):
                gone = [n for n in self.notes if last is not None and n is last and id(n) in allowed]
            else:
                want = _words(what)
                scored = []
                for n in self.notes:
                    if id(n) not in allowed:
                        continue
                    have = _words(n["text"])
                    hit = len(want & have) / max(1, len(want))
                    if hit >= 0.5 or _norm(what) in _norm(n["text"]):
                        scored.append((hit, n))
                best = max((h for h, _ in scored), default=0)
                gone = [n for h, n in scored if h == best]
            if gone:
                ids = {id(n) for n in gone}
                self.notes = [n for n in self.notes if id(n) not in ids]
                self._save()
        if gone:
            self._scrub(ids={n["id"] for n in gone})
        return gone

    def forget_person(self, name: str) -> tuple[list[dict], list[dict]]:
        """"Forget everything about me": their notes, the household's notes that name them, and every summary of a
        conversation they were in or that names them, shared ones too (a summary can't be cut down without asking the
        model again, so it goes whole). Returns (notes, summaries) deleted."""
        with self.lock:
            notes, summaries = _theirs(name, self.notes, self.summaries)
            if notes or summaries:
                gone = {id(x) for x in notes + summaries}
                self.notes = [n for n in self.notes if id(n) not in gone]
                self.summaries = [s for s in self.summaries if id(s) not in gone]
                self._save()
        self._scrub(person=name)   # the daily copies and backups too, even what's only left in those
        return notes, summaries

    def delete(self, note_id: str) -> bool:
        """The dashboard's delete button: a note or a summary, by id."""
        with self.lock:
            before = len(self.notes) + len(self.summaries)
            self.notes = [n for n in self.notes if n.get("id") != note_id]
            self.summaries = [s for s in self.summaries if s.get("id") != note_id]
            changed = len(self.notes) + len(self.summaries) != before
            if changed:
                self._save()
        if changed:
            self._scrub(ids={note_id})
        return changed

    def clear(self) -> None:
        with self.lock:
            self.notes, self.summaries, self.profiles = [], [], {}
            self._save()
        for f in self._copies():   # everything means the copies too
            f.unlink(missing_ok=True)

    def _copies(self) -> list[Path]:
        """Every other copy of the file he keeps: the daily ones, the start-up backup, the one from before profiles,
        and a broken one set aside."""
        base = self._path().parent
        out = sorted((base / "snapshots").glob("memory-*.json")) if (base / "snapshots").is_dir() else []
        return out + [p for p in (base / (FILE + ".bak"), base / "memory.before-profiles.json",
                                  base / (FILE + ".broken")) if p.exists()]

    def _scrub(self, ids: set[str] | None = None, person: str | None = None, profile: bool = False) -> int:
        """What was just forgotten, out of every copy too (_copies), so a restore can't bring it back: notes and
        summaries by id, or everything of a person's (as forget_person decides), and with `profile` their profile.
        Returns how many copies changed."""
        changed = 0
        for f in self._copies():
            try:
                data = json.loads(f.read_text())
            except (OSError, json.JSONDecodeError):
                continue   # not readable: nothing anyone could restore from it either
            if not isinstance(data, dict):
                continue
            notes = [n for n in data.get("notes", []) if isinstance(n, dict)]
            summaries = [x for x in data.get("summaries", []) if isinstance(x, dict)]
            before = len(notes) + len(summaries) + len(data.get("profiles") or {})
            if ids:
                notes = [n for n in notes if n.get("id") not in ids]
                summaries = [x for x in summaries if x.get("id") not in ids]
            if person:
                gone_n, gone_s = _theirs(person, [n for n in notes if n.get("text") and n.get("about")],
                                         [x for x in summaries if x.get("text")])
                gone = {id(x) for x in gone_n + gone_s}
                notes = [n for n in notes if id(n) not in gone]
                summaries = [x for x in summaries if id(x) not in gone]
            profiles = dict(data.get("profiles") or {})
            if person and profile:
                profiles.pop(person.lower(), None)
            if len(notes) + len(summaries) + len(profiles) == before:
                continue
            data.update(notes=notes, summaries=summaries)
            if "profiles" in data:
                data["profiles"] = profiles
            try:
                tmp = f.with_name(f.name + ".part")
                tmp.write_text(json.dumps(data, indent=1, ensure_ascii=False))
                tmp.replace(f)
                changed += 1
            except OSError as e:
                print(f"memory: couldn't clean a copy ({type(e).__name__})")
        return changed

    # ── summaries ──────────────────────────────────────────────────────────
    def add_summary(self, text: str, people: list[str], about: str | None = None, private: bool = False,
                    now: float | None = None) -> dict | None:
        text = " ".join((text or "").split())[:600].strip()
        if not text or sensitive(text):
            return None
        if private and not about:
            return None
        s = {"id": uuid.uuid4().hex[:8], "text": text, "people": people, "about": about, "private": bool(private),
             "at": now or time.time()}
        with self.lock:
            self.summaries.append(s)
            if len(self.summaries) > MAX_SUMMARIES:
                del self.summaries[:len(self.summaries) - MAX_SUMMARIES]
            self._save()
        return s

    # ── profiles ───────────────────────────────────────────────────────────
    def seed(self, roster: dict[str, dict], met: dict[str, tuple[float, str]] | None = None,
             now: float | None = None) -> None:
        """At start: a profile for everyone in the settings (people.roster()), kept up to date with their relation.
        `met`: name -> (when, how) for people he has already met (the first hello)."""
        now = now or time.time()
        with self.lock:
            for key, r in roster.items():
                kind = "owner" if r.get("human") else "household" if r.get("home") else "family"
                p = self.profiles.setdefault(key, {"name": r["name"], "first_met": None, "met_how": "",
                                                   "first_talked": None, "last_talked": None, "created": now})
                p.update(name=r["name"], relation=r.get("relation") or "", kind=kind)
                if kind == "owner" and not p.get("met_how"):
                    p["met_how"] = "built you"
            for name, (when, how) in (met or {}).items():
                p = self.profiles.get(name.lower())
                if p is not None and when and not p.get("first_met"):
                    p["first_met"], p["met_how"] = when, how
            self._save()

    def profile(self, name: str | None) -> dict | None:
        return self.profiles.get((name or "").lower())

    def known(self, name: str | None) -> bool:
        """Has a profile: he may keep things about them, and learn their face and voice."""
        return bool(name) and (name or "").lower() in self.profiles

    def may_keep(self, name: str | None) -> bool:
        """May he learn this person's face or voice? Those in the settings, and guests who said he may remember them
        (`meet`). With long memory off there are no profiles, and nobody to ask: as it was before."""
        return bool(name) and (not ENABLED or self.known(name) or (name or "").lower() in people.roster())

    def talked(self, name: str, now: float | None = None) -> None:
        """He's sure `name` was talking to him just now."""
        now = now or time.time()
        with self.lock:
            p = self.profiles.get(name.lower())
            if p is None:
                return
            p["first_talked"] = p.get("first_talked") or now
            p["first_met"] = p.get("first_met") or now
            p["last_talked"] = now
            self._save()

    def meet(self, name: str, relation: str = "", agreed: bool = False, now: float | None = None) -> tuple[str, dict | None]:
        """Someone new told him their name and was asked whether he may remember them. Only a clear yes makes a
        profile. Returns ("met" | "known" | "declined" | "no_name", the profile)."""
        name = " ".join(re.sub(r"[^\w' -]", "", name or "").split()).strip().title()[:40]
        if not name:
            return "no_name", None
        if self.known(name):
            return "known", self.profile(name)
        if not agreed:
            return "declined", None
        now = now or time.time()
        p = {"name": name, "relation": " ".join((relation or "").split())[:60], "kind": "guest", "first_met": now,
             "met_how": "introduced themselves and said you may remember them", "agreed_at": now,
             "first_talked": now, "last_talked": now, "created": now}
        with self.lock:
            self.profiles[name.lower()] = p
            self._save()
        return "met", p

    def delete_person(self, name: str) -> tuple[dict | None, list[dict], list[dict]]:
        """The dashboard's delete on a person: their profile, notes, and the summaries they were in or named in.
        Someone in the settings gets a fresh empty profile at the next start."""
        notes, summaries = self.forget_person(name)
        with self.lock:
            p = self.profiles.pop(name.lower(), None)
            self._save()
        self._scrub(person=name, profile=True)
        return p, notes, summaries

    def _profile_line(self, p: dict, notes: list[dict], now: float) -> str:
        def day(t):
            return time.strftime("%a %b %d %Y", time.localtime(t))
        who = _label(p)
        bits = []
        if p.get("first_met"):
            bits.append(f"met you {day(p['first_met'])}" + (f" ({p['met_how']})" if p.get("met_how") else ""))
        elif p.get("met_how"):
            bits.append(p["met_how"])
        else:
            bits.append("you haven't met yet")
        if p.get("last_talked"):
            bits.append(f"last talked {day(p['last_talked'])}")
        likes = [n["text"] for n in notes if n.get("kind") == "like"]
        follow = [n["text"] for n in notes if n.get("kind") == "follow_up"
                  and now - n.get("created", now) <= FOLLOW_UP_DAYS * 86400]
        if likes:
            bits.append("likes: " + "; ".join(likes[-6:]))
        if follow:
            bits.append("to ask about some time: " + "; ".join(follow[-3:]))
        return f"- {who}: " + "; ".join(bits) + "."

    # ── what he may use right now ──────────────────────────────────────────
    def _visible(self, item: dict, ctx: Context) -> bool:
        """Private: only while its person is talking and nobody else he knows is in view."""
        if not item.get("private"):
            return True
        who = (item.get("about") or "").lower()
        return bool(ctx.speaker and ctx.speaker.lower() == who
                    and all(n.lower() == who for n in ctx.in_view))

    def prompt(self, ctx: Context, now: float | None = None) -> str:
        if not ENABLED:
            return ""
        now = now or time.time()
        with self.lock:
            notes = [n for n in self.notes if self._visible(n, ctx)]
            summaries = [s for s in self.summaries if self._visible(s, ctx)][-PROMPT_SUMMARIES:]
        here = {n.lower() for n in [*(ctx.in_view or []), *([ctx.speaker] if ctx.speaker else [])]}
        # the people in front of him and the household first, then the newest
        notes.sort(key=lambda n: (n["about"].lower() in here or n["about"] == HOUSEHOLD, n.get("confirmed", 0)),
                   reverse=True)
        with self.lock:
            profiles = list(self.profiles.values())
        lines = []
        own = sorted((n for n in notes if n["about"] == ROCKY), key=lambda n: n.get("confirmed", 0), reverse=True)
        notes = [n for n in notes if n["about"] != ROCKY]
        if own:
            lines.append("Who you've become by living here (your own views, grown from your days; hold them lightly, "
                         "and let them show now and then):")
            used = 0
            for n in own[:PROMPT_SELF]:
                if used + len(n["text"]) > PROMPT_SELF_CHARS:
                    break
                used += len(n["text"])
                lines.append(f"- {n['text']}")
        # the people he knows: everyone at home and anyone in front of him in full; family and guests by name
        if profiles:
            lines.append("People you know (you have a profile on each; never treat someone here as new):")
            for p in profiles:
                key = p["name"].lower()
                if p.get("kind") in ("owner", "household") or key in here:
                    lines.append(self._profile_line(p, [n for n in notes if n["about"].lower() == key], now))
            rest = [p for p in profiles if p.get("kind") not in ("owner", "household") and p["name"].lower() not in here]
            if rest:
                lines.append("- Also: " + ", ".join(
                    _label(p) + ("" if p.get("first_met") else ", not met yet") for p in rest) + ".")
        shown_in_profiles = {id(n) for n in notes if n.get("kind") in ("like", "follow_up")
                             and n["about"].lower() in {p["name"].lower() for p in profiles}}
        lessons = [n for n in notes if n.get("kind") == "lesson"][:12]
        notes = [n for n in notes if id(n) not in shown_in_profiles and n.get("kind") != "lesson"][:PROMPT_NOTES]
        if lessons:
            lines.append("Lessons from your own mistakes (do it this way from now on):")
            for n in lessons:
                whose = "" if n["about"] == HOUSEHOLD else f" (with {n['about']})"
                lines.append(f"- {n['text']}{whose}")
        groups: dict[str, list[str]] = {}
        for n in notes:
            label = "the household" if n["about"] == HOUSEHOLD else n["about"]
            if n.get("private"):
                label += " (private: only for them, never say it in front of anyone else)"
            groups.setdefault(label, []).append(n["text"])
        for label, texts in groups.items():
            lines.append(f"- About {label}: " + " ".join(t if t.endswith((".", "!", "?")) else t + "." for t in texts))
        soon = self.coming_up(ctx, now)
        if soon:
            lines.append("Dates coming up (mention one when it fits, to the person who would want a reminder; never "
                         "spoil a surprise in front of the person it is for): " + " ".join(soon))
        if summaries:
            lines.append("Your latest conversations:")
            for s in summaries:
                day = time.strftime("%a %b %d", time.localtime(s["at"]))
                who = ", ".join(s.get("people") or []) or "someone"
                lines.append(f"- {day} with {who}: {s['text']}")
        body = "\n".join(lines)
        if len(body) > PROMPT_CHARS:
            body = body[:PROMPT_CHARS].rsplit("\n", 1)[0]
        talking = (f"The one talking to you now is {ctx.speaker}." if ctx.speaker else
                   "You are not sure who is talking right now, so don't treat anyone's private things as theirs.")
        return f"""

Your long memory:
- {kept_line()} If asked whether you remember things, say so plainly. Anyone can say "forget that", \
"forget everything about me", or ask "what do you know about me?"; use your `memory` ability for those, and for \
"remember that...".
- Use what you remember naturally, when it fits; don't recite it. Never invent a memory you don't have here. \
{talking}
- Never repeat one person's private note to someone else, or in front of guests.
- Someone new: once they have told you their name, you may ask once, warmly, whether you can remember them. Only if \
they clearly say yes, use `memory` with action meet. Until then keep nothing about them. Never ask a child, and never \
a voice from a TV, film or video.
{body or "- Nothing saved yet."}"""

    def coming_up(self, ctx: Context, now: float | None = None) -> list[str]:
        """The yearly dates he may speak of right now that fall within DATE_AHEAD_DAYS, soonest first."""
        today = datetime.date.fromtimestamp(now or time.time())
        with self.lock:
            dated = [n for n in self.notes if n.get("kind") == "date" and self._visible(n, ctx)]
        found = []
        for n in dated:
            days = days_until(n.get("month"), n.get("day"), today)
            if days is not None and days <= DATE_AHEAD_DAYS:
                found.append((days, n["text"]))
        return [f"{text.rstrip('.')} ({'today' if d == 0 else 'tomorrow' if d == 1 else f'in {d} days'})."
                for d, text in sorted(found)]

    def status(self) -> dict:
        """For the dashboard. A private note's or summary's words aren't in it, only whose it is and when: they can
        still delete it there, and its person can ask him what he knows about them."""
        def shown(item: dict) -> dict:
            item = dict(item)
            if item.get("private"):
                item["text"] = "(private)"
            return item
        with self.lock:
            people = [dict(p, **_links(p["name"])) for p in self.profiles.values()]
            return {"on": ENABLED, "mode": MODE, "people": people, "notes": [shown(n) for n in self.notes][-200:],
                    "summaries": [shown(s) for s in self.summaries][-30:], "snapshots": self.snapshots()}


def kept_line() -> str:
    """What he keeps, in one sentence, for his prompt (and the first hello's)."""
    if SUMMARIES:
        return (f"You remember things from one day to the next: short notes and summaries of your talks, kept on "
                f"{_owner()}'s computer, never recordings.")
    return (f"You remember from one day to the next only what someone asks you to remember (\"remember that...\"), "
            f"kept as short notes on {_owner()}'s computer. You don't keep your conversations or summaries of them.")


def _theirs(name: str, notes: list[dict], summaries: list[dict]) -> tuple[list[dict], list[dict]]:
    """Everything of a person's, for "forget everything about me": their notes, the household's and his own that
    name them, and every summary they were in or that names them."""
    who = name.lower()
    named = re.compile(rf"\b{re.escape(who)}\b", re.IGNORECASE)
    return ([n for n in notes if n["about"].lower() == who
             or (n["about"] in (HOUSEHOLD, ROCKY) and named.search(n["text"]))],
            [s for s in summaries if who in {p.lower() for p in s.get("people") or []}
             or (s.get("about") or "").lower() == who or named.search(s["text"])])


def _label(p: dict) -> str:
    """'Alex (your human)', 'Sandra (Alex's wife)', 'Priya (a guest: Sandra's coworker)'."""
    if p.get("kind") == "owner":
        return f"{p['name']} (your human)"
    if p.get("kind") == "guest":
        return f"{p['name']} (a guest" + (f": {p['relation']})" if p.get("relation") else ")")
    return f"{p['name']} ({_owner()}'s {p['relation']})" if p.get("relation") else p["name"]


def _links(name: str) -> dict:
    """Where his face photos and voice numbers for them are, if any (server/people/<name>/)."""
    try:
        folder = people._folder(name)
        photos = sum(1 for f in folder.iterdir() if f.suffix.lower() in people.PHOTO_TYPES) if folder.is_dir() else 0
        return {"face_photos": photos, "face_learned": any((folder / f).exists() for f in (people.LEARNED, people.LEARNED_STRONG)),
                "voice": (folder / "voice.npz").exists(), "folder": str(folder)}
    except (OSError, ValueError):
        return {"face_photos": 0, "face_learned": False, "voice": False, "folder": ""}


def _owner() -> str:
    return config.HUMAN_NAME


TOOL = {
    "type": "function",
    "function": {
        "name": "memory",
        "description": (
            "Your long memory. remember: when someone asks you to remember something (\"remember that my mom's "
            "birthday is May 5\", \"remember I like my coffee black\"): the fact in a few plain words, written so it "
            f"makes sense later (\"{config.HUMAN_NAME}'s mom's birthday is May 5\"). private: true only if they say it's a "
            "secret or just for them. forget: \"forget that\" (what: \"that\": the last thing you kept), \"forget what "
            "I said about X\" (what: X), \"forget everything about me\" (everything: true). list: \"what do you know "
            "about me?\", \"what do you remember?\". meet: someone new told you their name and you asked whether you may "
            "remember them: name, how they know the household if they said (relation), and agreed: true only for a "
            "clear yes (false: nothing is kept). stop_offering: they say to stop offering or suggesting something you "
            "offered from a routine (what: which one, in their words). Use it straight away, then say what happened in one short line. "
            "A date that comes round every year (a birthday, an anniversary, a festival they keep): kind date, with "
            "its month and day, and whose it is in the fact (\"Sandra's birthday is March 3\"). "
            "Health, money and passwords are never kept."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["remember", "forget", "list", "meet", "stop_offering"]},
                "fact": {"type": "string", "description": "With remember: the thing to remember."},
                "kind": {"type": "string", "enum": list(KINDS),
                         "description": "With remember: like = something they like; follow_up = something to ask "
                                        "them about later (a trip, an exam); lesson = how to do something better after "
                                        "they corrected you (\"when I say cozy mode I mean the living room lights\", "
                                        "\"don't answer when the TV says Rocky\"), written as a rule for you; "
                                        "date = a yearly date (give month and day); fact = anything else."},
                "month": {"type": "integer", "description": "With kind date: 1 to 12."},
                "day": {"type": "integer", "description": "With kind date: 1 to 31."},
                "shared": {"type": "boolean", "description": "With remember: true when it is about the household or the "
                                                             "couple together (how they met, their anniversary, a "
                                                             "tradition), not about the one talking."},
                "name": {"type": "string", "description": "With meet: their name."},
                "relation": {"type": "string", "description": f"With meet: e.g. \"{config.HUMAN_NAME}'s coworker\"."},
                "agreed": {"type": "boolean", "description": "With meet: they clearly said yes."},
                "private": {"type": "boolean", "description": "With remember: only for the person telling you."},
                "what": {"type": "string", "description": "With forget: what to forget, or \"that\"."},
                "everything": {"type": "boolean", "description": "With forget: everything about the one talking."},
            },
            "required": ["action"],
        },
    },
}


class Abilities:
    """The `memory` ability, for whoever `context` says is talking."""

    def __init__(self, store: Memory, ctx: Context) -> None:
        self.store, self.ctx = store, ctx
        self.last: dict | None = None    # the last note kept, for "forget that"
        self.stop_offering = None        # habits.py's mute_like(what, who), plugged in by main.py
        self.forgot_person = None        # habits.py's forget_person(name), plugged in by main.py

    def __call__(self, args: dict) -> tuple[str, None]:
        if not ENABLED:
            return "Your long memory is switched off.", None
        action = args.get("action")
        who = self.ctx.speaker
        if action == "remember":
            fact = str(args.get("fact") or "")
            private = bool(args.get("private"))
            if private and not who:
                return ("Not kept: you aren't sure who is talking, and a private thing has to be kept for someone. "
                        "Say so, kindly; they can teach you their voice."), None
            shared = bool(args.get("shared")) and not private    # about the two of them: the household's
            result, note = self.store.add(fact, who if who and not shared else HOUSEHOLD, private, "told", who,
                                          kind=str(args.get("kind") or "fact"), month=args.get("month"),
                                          day=args.get("day"))
            if result == "sensitive":
                return "Not kept: you never keep health, money or passwords. Say so in one short line.", None
            if result == "empty":
                return "Nothing to keep: ask what to remember.", None
            self.last = note
            where = "for the household, as something about them together" if who and shared else \
                f"under {who}" + (" (private)" if note.get("private") else "") if who else \
                "for the whole household (you aren't sure who is talking)"
            return (f"Kept {where}: {note['text']}" if result == "kept" else f"You knew that already: {note['text']}"), None
        if action == "forget" and args.get("everything"):
            if not who:
                return ("Nothing forgotten: you aren't sure who is talking, so you can't tell whose things to forget. "
                        "They can say it again near you, or delete it on the dashboard."), None
            notes, summaries = self.store.forget_person(who)
            habits = self.forgot_person(who) if self.forgot_person else 0
            self.last = None
            if not notes and not summaries and not habits:
                return f"There was nothing kept about {who}. Say so.", None
            return (f"Deleted everything about {who}: {len(notes)} notes and {len(summaries)} summaries of "
                    "conversations they were in or that named them, shared ones too"
                    + (f", and {habits} entries of what they asked you to do and when" if habits else "")
                    + ". Tell them plainly, with the numbers."), None
        if action == "forget":
            gone = self.store.forget(str(args.get("what") or ""), who, False, self.last)
            if not gone:
                return ("Found nothing of theirs or the household's that matches. Only their own things can be "
                        "forgotten by voice; the dashboard can delete anything."), None
            if any(n is self.last for n in gone):
                self.last = None
            return "Forgotten: " + "; ".join(n["text"] for n in gone), None
        if action == "stop_offering":
            if self.stop_offering is None:
                return "You aren't offering anything from routines.", None
            gone = self.stop_offering(str(args.get("what") or ""), who)
            if not gone:
                return "No routine you'd offer right now matches that. Say you'll keep it in mind.", None
            return "You won't bring these up again: " + "; ".join(gone) + ". Say so in one short line.", None
        if action == "meet":
            result, p = self.store.meet(str(args.get("name") or ""), str(args.get("relation") or ""),
                                        bool(args.get("agreed")))
            if result == "no_name":
                return "Not kept: you need their name first.", None
            if result == "known":
                return f"You know {p['name']} already: you have a profile on them. Don't treat them as new.", None
            if result == "declined":
                return "Nothing kept about them, as they asked. Don't ask again.", None
            return (f"You'll remember {p['name']} now. If they want you to know their voice, they can say "
                    f"\"learn my voice, I'm {p['name']}\"."), None
        if action == "list":
            notes = [n for n in self.store.mine(who) if self.store._visible(n, self.ctx)]
            if not notes:
                return (("Nothing kept about them yet." if who else
                         "You aren't sure who is talking, and nothing is kept for the household yet.")), None
            mine = [n["text"] for n in notes if who and n["about"].lower() == who.lower()]
            shared = [n["text"] for n in notes if n["about"] == HOUSEHOLD]
            parts = []
            if mine:
                parts.append(f"About {who}: " + "; ".join(mine[-12:]))
            if shared:
                parts.append("About the household: " + "; ".join(shared[-8:]))
            if not who:
                parts.append("(You aren't sure who is talking, so only the household's.)")
            return " ".join(parts) + " Tell them the gist in a few short spoken lines, not a list.", None
        return "Unknown memory action.", None


# ── After a conversation: a summary and a few notes ───────────────────────────

SUMMARY_PROMPT = """You keep a desk robot's long memory. Below is one conversation between the robot (Rocky) and \
the people at home. Reply with JSON only, in this shape:
{{"summary": "2 or 3 plain sentences: what was talked about or done, worth remembering next time",
  "private": false,
  "notes": [{{"about": "<one of: {names}>", "text": "a lasting fact, in a few words, with names", "private": false,
              "kind": "fact, like (something they like), follow_up (something to ask them about later) or lesson"}}]}}
Rules:
- notes: only lasting things worth knowing on another day (likes, plans, routines, people, projects). At most 4. \
Most conversations have none: then []. Don't repeat what is already kept (listed below).
- about: a person's name only if that person said it about themselves; otherwise "household".
- lesson: if someone corrected Rocky (he misheard, did the wrong thing, answered something not meant for him, talked \
too much), a note of kind "lesson": a short rule for Rocky in the second person, e.g. "When they say cozy mode, they \
mean the living room lights". Only when the correction is clear; never blame, never about health or money.
- Nothing about visitors who aren't one of: {known}. Don't name them in the summary either.
- Lines of "Someone (not sure who)" may be a visitor's. Nothing personal from them, in the summary or the notes: only what \
was asked of Rocky or concerns the home.
- private: true only if it was said as a secret or "just between us"; "private" on the summary likewise.
- Never keep anything about health, money, passwords or codes, and nothing that sounds like it came from a TV, film \
or video playing in the room.
- If nothing is worth remembering, reply {{"summary": "", "private": false, "notes": []}}.

Already kept:
{kept}

The conversation ({when}):
{talk}"""


def _first_json(text: str) -> dict:
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        return {}
    try:
        data = json.loads(m.group(0))
    except json.JSONDecodeError:
        return {}
    return data if isinstance(data, dict) else {}


class Notebook:
    """This conversation's words, in RAM only, until it's summarized."""

    def __init__(self, store: Memory) -> None:
        self.store = store
        self.lock = threading.Lock()
        self.turns: list[tuple[str | None, str, str]] = []   # (sure speaker or None, what they said, his reply)
        self.last_at = 0.0

    def heard(self, speaker: str | None, question: str, reply: str, now: float | None = None) -> None:
        if not SUMMARIES or not question.strip() or question.lstrip().startswith("("):
            return   # (a note from the brain itself, such as "Alex just came into view": not a conversation)
        with self.lock:
            self.turns.append((speaker, question.strip(), reply.strip()))
            self.last_at = now or time.time()

    def forget_unsure(self) -> None:
        """There are visitors: what he isn't sure who said may be theirs."""
        with self.lock:
            self.turns = [t for t in self.turns if t[0]]

    def due(self, now: float | None = None) -> bool:
        now = now or time.time()
        with self.lock:
            return bool(self.turns) and (now - self.last_at >= QUIET_S or len(self.turns) >= LONGEST)

    def take(self) -> list[tuple[str | None, str, str]]:
        with self.lock:
            turns, self.turns = self.turns, []
        return turns

    def summarize(self, ask, turns: list[tuple[str | None, str, str]] | None = None,
                  now: float | None = None) -> dict:
        """ask(prompt) -> the model's text. Keeps what it says is worth keeping. Returns what was kept."""
        turns = self.take() if turns is None else turns
        kept = {"summary": None, "notes": []}
        if not turns:
            return kept
        sure = sorted({s for s, _, _ in turns if s})
        unsure = any(s is None for s, _, _ in turns)
        talk = "\n".join(f"{s or 'Someone (not sure who)'}: {q}\nRocky: {r}" for s, q, r in turns)
        mine = {x.lower() for x in sure}
        shown = [n for n in self.store.notes if not n.get("private") or n["about"].lower() in mine][-40:]
        existing = "\n".join(f"- {n['about']}: {n['text']}" for n in shown) or "- nothing yet"
        names = ", ".join([*sure, HOUSEHOLD])
        known = ", ".join(p["name"] for p in self.store.profiles.values()) or "the household"
        prompt = SUMMARY_PROMPT.format(names=names, kept=existing, known=known,
                                       when=time.strftime("%a %b %d, %I:%M %p", time.localtime(now or time.time())),
                                       talk=talk)
        try:
            data = _first_json(ask(prompt))
        except Exception as e:   # no internet, no key: this one is lost, nothing else breaks
            print(f"memory: could not summarize ({type(e).__name__})")   # never the words: they may be in the error
            return kept
        people = sure + (["someone"] if unsure else [])
        only = sure[0] if len(sure) == 1 and not unsure else None   # one sure person: a private summary is theirs
        summary = str(data.get("summary") or "")
        if summary:
            kept["summary"] = self.store.add_summary(summary, people, only, bool(data.get("private")) and bool(only),
                                                     now=now)
        allowed = {s.lower(): s for s in sure}
        for n in (data.get("notes") or [])[:4]:
            if not isinstance(n, dict):
                continue
            about = allowed.get(str(n.get("about") or "").strip().lower())
            private = bool(n.get("private"))
            if about is None and private:
                continue   # private, but not sure whose: not kept
            result, note = self.store.add(str(n.get("text") or ""), about or HOUSEHOLD, private, "summary",
                                          about, now=now, kind=str(n.get("kind") or "fact"))
            if result == "kept":
                kept["notes"].append(note)
        return kept


context = Context()
store = Memory()
notebook = Notebook(store)
ability = Abilities(store, context)
