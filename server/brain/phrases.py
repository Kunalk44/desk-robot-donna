"""What his speech model writes down wrong, again and again. "Turn on cozy mode" came out as "closing mode", "Cosney mode" and
"turn on call"; once he took "closing mode" for closing up the house, and switched everything off (Jan 1 2027).

Put right before anyone reads it, and only when it's the whole request: "the store is closing" stays as it is.

He can be taught, too. "Rocky, learn how I say cozy mode": he asks for it again and again, and keeps what was written down
each time, until he understands it three times in a row. From then on those count as the phrase, whoever says them, but only
where a request would have it: alone, or after "turn on". (Corrections, "no, I said ...", are study.py's and clips.py's.)

Only those few written words are kept, in server/phrases.local.json on this computer (git ignores it), with the name of
whoever taught them. No sound is kept here.

    python -m brain.phrases                     what he has learned
    python -m brain.phrases forget "cozy mode"  forget it
"""

from __future__ import annotations

import difflib
import json
import os
import re
import sys
import time
from pathlib import Path

from . import config

_COZY = (r"(?:co[sz]e?y|cou?[sz]ie|cou?sy|cosn?ey|cozi|k[oi][sz]{1,2}[yi]|k[ou]ji|coji|kozimo|closing|closed?|clothing|closey|closer|causing|"
         r"cou?[sz]ing|cau?se he|close he|cruising|cruise|rosy|posi|posy|pose he|tozzy|koki)")
_MODE = r"(?:modes?|moods?|mod|molds?|moat|mow|more|load|note|moles?|mouth|mouse)"
_START = r"(\W*(?:(?:hey|hi|ok|okay|a)\W+)?(?:(?:rocky|rockie|ricky)\b)?[\s,.!?]*(?:(?:can|could|will|would) you |please |and |now )?)"
_ON = r"(?:turns?|turned|switch|put)(?: it)? (?:on|into|in)(?: (?:the|a|my|our|some))?|(?:start|activate|set|go(?: in)?to)(?: (?:the|a|my|our))?"
_TAIL = r"((?: (?:on|please|now|for me|for us|again|rocky|thanks|thank you))*)[\s.,!?]*"
# ("Turn on Alex." The model is told the household's names to expect, and takes "cozy" for one. Nobody can be turned on.)
_NAMES = "".join("|" + re.escape(n.lower()) for n in config._STT_NAMES)
_REQUEST = re.compile(rf"{_START}(?:(?:{_ON}) (?:{_COZY} {_MODE}|co[sz]e?y|cosn?ey)|{_COZY} (?:mode|mood)|"
                      rf"(?:turn|switch|put) on (?:a )?(?:call|closing|clothing|causing|kozimo{_NAMES})(?: him)?){_TAIL}", re.IGNORECASE)


def _cozy(text: str) -> str:
    """The sentence, with a misheard "turn on cozy mode" put right."""
    plain = re.sub(r"[‘’]", "'", re.sub(r"(?<=\w)[,;:-]+(?= )", "", text))
    m = _REQUEST.fullmatch(plain)
    if m is None or re.search(r"\bcozy mode\b", text, re.IGNORECASE):
        return text
    called = re.match(r"\W*(?:(?:hey|hi|ok|okay|a)\W+)?(?:rocky|rockie|ricky)\b[\s,.!?]*", text, re.IGNORECASE)
    return f"{called[0].rstrip() + ' ' if called else ''}{'t' if called else 'T'}urn on cozy mode{m[2]}."


FILE = Path(__file__).resolve().parent.parent / "phrases.local.json"

# What can be taught: what he does by itself when he hears it. The pattern is how the speech model already writes it wrong.
# What can be taught: what he does by himself when he hears it.
PHRASES = ("cozy mode", "good night", "movie mode", "turn everything off")
_VERB = (r"(?:(?:turn|switch|put|set|get|bring|start|activate|do|go(?: in)?to|make it|make)(?: (?:on|off|in|to|up|it|us|me))*"
         r"(?: (?:the|a|my|our|some))?)")
_NAME_LAST = re.compile(r"^\W*(?:\w+\W+)?(?:rocky|rockie|ricky)$", re.IGNORECASE)
_PLEASE = r"(?:(?:can|could|will|would) you |please |and |now )?"
_AFTER = r"(?: (?:on|off|please|now|for me|for us|again|rocky|thanks|thank you))*"
_BEGIN = r"^((?:\W*(?:hey|hi|ok|okay|a)?\W*(?:rocky|rockie|ricky)\b)?[\s,.!?]*)"


def _words(text: str) -> str:
    return " ".join(re.sub(r"[^\w' ]+", " ", text.lower()).split())


def _plain(text: str) -> str:
    """Without his name."""
    return re.sub(r"^(?:(?:hey|hi|ok|okay|a) )?(?:rocky|rockie|ricky)\b ?", "", _words(text))


def _core(text: str) -> str:
    """What's left of it without his name, "turn on", "please": the phrase as it was written down."""
    said = re.sub(rf"^{_PLEASE}", "", _plain(text))
    return re.sub(r"(?: (?:please|now|rocky|thanks))+$", "", re.sub(rf"^{_VERB} ", "", said)).strip()


class Phrases:
    def __init__(self, file: Path = FILE) -> None:
        self.file = file
        self.learned: dict[str, dict[str, list[str]]] = {}      # phrase -> who taught it ("" = not sure) -> as written down
        try:
            got = json.loads(file.read_text())
            self.learned = {p: {w: [str(v) for v in said] for w, said in by.items()}
                            for p, by in got.get("phrases", {}).items() if p in PHRASES}
        except FileNotFoundError:
            pass
        except (OSError, ValueError, AttributeError, TypeError) as e:
            print(f"(phrases: {file.name} can't be read: {e})")

    def fix(self, text: str) -> str:
        """The sentence with a misheard phrase put right: only when the rest of it is a request for it, or nothing."""
        text = _cozy(text)
        for phrase, by in self.learned.items():
            ways = sorted({re.escape(v) for said in by.values() for v in said}, key=len, reverse=True)
            if not ways or phrase in text.lower():
                continue
            m = re.match(rf"{_BEGIN}({_PLEASE}(?:{_VERB} )?)({'|'.join(ways)})({_AFTER})[\s.,!?]*$",
                         re.sub(r"[‘’]", "'", re.sub(r"[-,.!?]+(?=\s\S)", lambda p: p[0] if _NAME_LAST.search(text[:p.start()]) else "", text)), re.IGNORECASE)
            # (one learned word alone, "call", can be anything; after "turn on" it's the phrase)
            if m and (m[2] or " " in m[3]):
                return f"{m[1]}{m[2]}{phrase}{m[4]}"
        return text

    def correct(self, heard: str, meant: str, who: str = "") -> bool:
        """They said what he got wrong: `heard` is what he wrote down, `meant` what it was. True: a phrase, learned."""
        said = _core(heard)
        for phrase in PHRASES:
            if phrase in _words(meant) and not self.understood(heard, phrase) and teachable(said, phrase):
                self.add(phrase, who, said)
                return True
        return False

    def understood(self, text: str, phrase: str) -> bool:
        return phrase in _words(self.fix(text))

    def add(self, phrase: str, who: str, said: str) -> None:
        have = self.learned.setdefault(phrase, {}).setdefault(who, [])
        if said not in have:
            have.append(said)
            del have[:-20]
            self._save()

    def forget(self, phrase: str) -> bool:
        had = self.learned.pop(phrase, None) is not None
        if had:
            self._save()
        return had

    def _save(self) -> None:
        part = self.file.with_name(self.file.name + ".part")
        with os.fdopen(os.open(part, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w") as f:
            json.dump({"phrases": self.learned}, f, ensure_ascii=False, indent=1)
        os.replace(part, self.file)


_TEACH = re.compile(r"\b(?:learn|teach you|practi[cs]e|remember|train)\b(?: on)?(?: (?:how|the way) (?:i|we) (?:say|pronounce|call)| (?:the )?(?:phrase|words?))(?: (.*))?$")
_FORGET = re.compile(r"\bforget (?:how|the way) (?:i|we) (?:say|pronounce|call)(?: (.*))?$")


def asked(norm: str) -> tuple[str, str] | None:
    """"Learn how I say cozy mode" -> ("learn", "cozy mode"). The phrase itself may well be misheard here: then it's the one
    most like it, and he says which. None: that wasn't about a phrase."""
    for what, pattern in (("learn", _TEACH), ("forget", _FORGET)):
        if m := pattern.search(norm):
            said = re.sub(rf"^{_VERB} ", "", (m[1] or "").strip())
            best = max(PHRASES, key=lambda p: _like(said, p))
            if _like(said, best) < 0.6 and not re.search(r"\b(?:say|pronounce|call)\b", norm):
                return None     # ("remember the word apple")
            return what, best if _like(said, best) >= 0.6 else "cozy mode"
    return None


def _like(said: str, phrase: str) -> float:
    return difflib.SequenceMatcher(None, said, phrase).ratio()


def teachable(said: str, phrase: str, like: float = 0.35) -> bool:
    """Whether `said` may be learned as the phrase: short, a bit like it, and nothing that means something itself."""
    return 4 <= len(said) and len(said.split()) <= 5 and said not in COMMON and _like(said, phrase) >= like


# "No, I said X", "I said X, not Y", "you misheard me, I said X", "that's not what I said, I said X"
_NO = r"(?:(?:no|nope|nah|wait|hey|sorry|rocky|listen)[\s,.!]+)*"
_WRONG = (r"(?:(?:that'?s|that is|it'?s|this is) (?:not|wrong)(?: what (?:i|we) said)?|(?:i|we) (?:didn'?t|did not) say (?:that|it)|"
          r"you (?:misheard|heard|got|understood)(?: (?:me|that|it|this))?(?: wrong)?)")
_CORRECTS = re.compile(rf"^\W*{_NO}(?:{_WRONG}[\s,.!;:-]+(?:{_NO})?)?(?:(?:what )?(?:i|we) (?:actually )?(?:said|meant)(?: was| is)?|"
                       rf"it was|i'?m saying)[\s,:]+(?:to )?(.+)$", re.IGNORECASE)
_STARTS_NO = re.compile(rf"^\W*(?:no|nope|nah|{_WRONG})\b", re.IGNORECASE)
_NOT = re.compile(r"[\s,]+(?:and )?not\b.*$", re.IGNORECASE)


def correction(text: str, before: str) -> str | None:
    """What they meant, when `text` corrects `before`, the sentence he had just written down. "I said X" without a "no" in
    front counts only if X is rather like it: people also say "I said that to her"."""
    m = _CORRECTS.match(re.sub(r"[‘’]", "'", text))
    if m is None or not before:
        return None
    meant = _NOT.sub("", m[1]).strip(" \"'.,!?")
    if not meant or len(meant.split()) > 20 or _words(meant) in ("that", "it", "so", "no", "yes", "stop it", "nothing"):
        return None
    if _STARTS_NO.match(text) and re.search(r"\b(?:said|meant|saying)\b", text, re.IGNORECASE):
        return meant
    return meant if _like(_core(meant), _core(before)) >= 0.5 else None


class Lesson:
    """He asks for a phrase until he has understood it RIGHT times in a row, at least LEAST times in all."""
    LEAST, RIGHT, MOST = 5, 3, 15
    TIME = 25.0                 # s without a word, and he gives up

    def __init__(self) -> None:
        self.phrase: str | None = None
        self.who, self.odd, self.id, self.count, self.row, self.until = "", "", 0, 0, 0, 0.0
        self.told = -1              # the try after which he said that it was something else

    @property
    def left(self) -> float:
        return self.until - time.time()

    @property
    def active(self) -> bool:
        return self.phrase is not None

    def begin(self, phrase: str, who: str) -> None:
        self.phrase, self.who, self.count, self.row, self.odd, self.told = phrase, who, 0, 0, "", -1
        self.id += 1
        self.wait()

    def wait(self) -> None:
        self.until = time.time() + self.TIME

    def hear(self, text: str, known: Phrases) -> str:
        """One more try: "next" (again, please), "odd" (that was something else), "done", or "enough" (it doesn't settle)."""
        said = _core(text)
        if known.understood(text, self.phrase):
            self.row += 1
        elif not teachable(said, self.phrase) and (said in COMMON or len(said) < 4 or said != self.odd):
            self.odd = said         # (something else, a TV? The same again is how he hears it)
            return "odd"
        else:
            self.row = 0
            known.add(self.phrase, self.who, said)
        self.count += 1
        if self.count >= self.LEAST and self.row >= self.RIGHT:
            return "done"
        return "enough" if self.count >= self.MOST else "next"

    def end(self) -> None:
        self.phrase = None


# Never learned as another phrase: they mean something themselves, or the speech model makes them up from noise.
COMMON = {"yes", "yeah", "okay", "no", "what", "thank you", "thanks", "you", "hello", "music", "the music", "lights", "the lights", "the tv",
          "tv", "heat", "the heat", "everything", "focus mode", "night mode", "good morning", "good night", "stop", "pause", "play",
          "rocky is a robot", config.ROBOT_NAME.lower()} | set(PHRASES)

phrases = Phrases()
fix = phrases.fix


def _cli(argv: list[str]) -> None:
    if argv[:1] == ["forget"] and len(argv) == 2:
        print("forgotten (restart the brain if it's running)" if phrases.forget(argv[1]) else f"nothing learned for {argv[1]!r}")
    elif argv:
        print(__doc__)
    else:
        print("\n".join(f"  {p}: {', '.join(v)}" + (f" ({w})" if w else "") for p, by in phrases.learned.items()
                        for w, v in by.items()) or "  nothing learned yet")


if __name__ == "__main__":
    _cli(sys.argv[1:])
