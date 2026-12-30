"""Long memory: what Rocky remembers from one day to the next.

What he keeps, in server/memory/memory.json on this computer (never committed, like the face photos):
- Notes: short facts, each about one person (as spelled in server/people/) or the household. "Remember that..." by
  voice saves one; after each conversation the model may pull a few more out of it.
- Summaries: two or three sentences per conversation. Never a transcript: the conversation's words live only in
  memory (RAM) until it's summarized, and are gone after that or when the brain stops.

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

import json
import os
import re
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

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
        self.loaded = False

    # ── the file ───────────────────────────────────────────────────────────
    def _path(self) -> Path:
        return (self.folder or MEMORY_DIR) / FILE

    def load(self) -> None:
        path = self._path()
        try:
            data = json.loads(path.read_text())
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
            self.loaded = True

    def _save(self) -> None:
        path = self._path()
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".part")
        tmp.write_text(json.dumps({"notes": self.notes, "summaries": self.summaries}, indent=1, ensure_ascii=False))
        tmp.replace(path)

    # ── notes ──────────────────────────────────────────────────────────────
    def add(self, text: str, about: str | None, private: bool = False, source: str = "told",
            said_by: str | None = None, now: float | None = None) -> tuple[str, dict | None]:
        """Keep one note. Returns ("kept" | "already" | "sensitive" | "empty" | "needs_who", the note)."""
        text = " ".join((text or "").split())[:MAX_NOTE_CHARS].strip()
        if not text:
            return "empty", None
        if sensitive(text):
            return "sensitive", None
        about = about or HOUSEHOLD
        if private and about == HOUSEHOLD:
            return "needs_who", None   # private to nobody in particular: not kept
        now = now or time.time()
        with self.lock:
            key = _norm(text)
            for n in self.notes:
                if n["about"].lower() == about.lower() and (_norm(n["text"]) == key or key in _norm(n["text"])):
                    n["confirmed"] = now
                    n["private"] = bool(n.get("private")) or private
                    self._save()
                    return "already", n
            note = {"id": uuid.uuid4().hex[:8], "text": text, "about": about, "private": bool(private),
                    "source": source, "said_by": said_by, "created": now, "confirmed": now}
            self.notes.append(note)
            if len(self.notes) > MAX_NOTES:
                del self.notes[:len(self.notes) - MAX_NOTES]
            self._save()
        return "kept", note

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
        return gone

    def forget_person(self, name: str) -> tuple[list[dict], list[dict]]:
        """"Forget everything about me": their notes, the household's notes that name them, and every summary of a
        conversation they were in or that names them, shared ones too (a summary can't be cut down without asking the
        model again, so it goes whole). Returns (notes, summaries) deleted."""
        who = name.lower()
        named = re.compile(rf"\b{re.escape(who)}\b", re.IGNORECASE)
        with self.lock:
            notes = [n for n in self.notes if n["about"].lower() == who
                     or (n["about"] == HOUSEHOLD and named.search(n["text"]))]
            summaries = [s for s in self.summaries
                         if who in {p.lower() for p in s.get("people") or []}
                         or (s.get("about") or "").lower() == who or named.search(s["text"])]
            if notes or summaries:
                gone = {id(x) for x in notes + summaries}
                self.notes = [n for n in self.notes if id(n) not in gone]
                self.summaries = [s for s in self.summaries if id(s) not in gone]
                self._save()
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
        return changed

    def clear(self) -> None:
        with self.lock:
            self.notes, self.summaries = [], []
            self._save()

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
        notes = notes[:PROMPT_NOTES]
        lines = []
        groups: dict[str, list[str]] = {}
        for n in notes:
            label = "the household" if n["about"] == HOUSEHOLD else n["about"]
            if n.get("private"):
                label += " (private: only for them, never say it in front of anyone else)"
            groups.setdefault(label, []).append(n["text"])
        for label, texts in groups.items():
            lines.append(f"- About {label}: " + " ".join(t if t.endswith((".", "!", "?")) else t + "." for t in texts))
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
{body or "- Nothing saved yet."}"""

    def status(self) -> dict:
        """For the dashboard. A private note's or summary's words aren't in it, only whose it is and when: they can
        still delete it there, and its person can ask him what he knows about them."""
        def shown(item: dict) -> dict:
            item = dict(item)
            if item.get("private"):
                item["text"] = "(private)"
            return item
        with self.lock:
            return {"on": ENABLED, "mode": MODE, "notes": [shown(n) for n in self.notes][-200:],
                    "summaries": [shown(s) for s in self.summaries][-30:]}


def kept_line() -> str:
    """What he keeps, in one sentence, for his prompt (and the first hello's)."""
    if SUMMARIES:
        return (f"You remember things from one day to the next: short notes and summaries of your talks, kept on "
                f"{_owner()}'s computer, never recordings.")
    return (f"You remember from one day to the next only what someone asks you to remember (\"remember that...\"), "
            f"kept as short notes on {_owner()}'s computer. You don't keep your conversations or summaries of them.")


def _owner() -> str:
    from . import config
    return config.HUMAN_NAME


TOOL = {
    "type": "function",
    "function": {
        "name": "memory",
        "description": (
            "Your long memory. remember: when someone asks you to remember something (\"remember that my mom's "
            "birthday is May 5\", \"remember I like my coffee black\"): the fact in a few plain words, written so it "
            "makes sense later (\"Kunal's mom Anjana's birthday is May 5\"). private: true only if they say it's a "
            "secret or just for them. forget: \"forget that\" (what: \"that\": the last thing you kept), \"forget what "
            "I said about X\" (what: X), \"forget everything about me\" (everything: true). list: \"what do you know "
            "about me?\", \"what do you remember?\". Use it straight away, then say what happened in one short line. "
            "Health, money and passwords are never kept."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["remember", "forget", "list"]},
                "fact": {"type": "string", "description": "With remember: the thing to remember."},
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
            result, note = self.store.add(fact, who if who else HOUSEHOLD, private, "told", who)
            if result == "sensitive":
                return "Not kept: you never keep health, money or passwords. Say so in one short line.", None
            if result == "empty":
                return "Nothing to keep: ask what to remember.", None
            self.last = note
            where = f"under {who}" + (" (private)" if note.get("private") else "") if who else \
                "for the whole household (you aren't sure who is talking)"
            return (f"Kept {where}: {note['text']}" if result == "kept" else f"You knew that already: {note['text']}"), None
        if action == "forget" and args.get("everything"):
            if not who:
                return ("Nothing forgotten: you aren't sure who is talking, so you can't tell whose things to forget. "
                        "They can say it again near you, or delete it on the dashboard."), None
            notes, summaries = self.store.forget_person(who)
            self.last = None
            if not notes and not summaries:
                return f"There was nothing kept about {who}. Say so.", None
            return (f"Deleted everything about {who}: {len(notes)} notes and {len(summaries)} summaries of "
                    "conversations they were in or that named them, shared ones too. Tell them plainly, with the "
                    "numbers."), None
        if action == "forget":
            gone = self.store.forget(str(args.get("what") or ""), who, False, self.last)
            if not gone:
                return ("Found nothing of theirs or the household's that matches. Only their own things can be "
                        "forgotten by voice; the dashboard can delete anything."), None
            if any(n is self.last for n in gone):
                self.last = None
            return "Forgotten: " + "; ".join(n["text"] for n in gone), None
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
  "notes": [{{"about": "<one of: {names}>", "text": "a lasting fact, in a few words, with names", "private": false}}]}}
Rules:
- notes: only lasting things worth knowing on another day (likes, plans, routines, people, projects). At most 4. \
Most conversations have none: then []. Don't repeat what is already kept (listed below).
- about: a person's name only if that person said it about themselves; otherwise "household".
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
            return   # (a note from the brain itself, such as "Kunal just came into view": not a conversation)
        with self.lock:
            self.turns.append((speaker, question.strip(), reply.strip()))
            self.last_at = now or time.time()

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
        prompt = SUMMARY_PROMPT.format(names=names, kept=existing,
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
                                          about, now=now)
            if result == "kept":
                kept["notes"].append(note)
        return kept


context = Context()
store = Memory()
notebook = Notebook(store)
ability = Abilities(store, context)
