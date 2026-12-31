"""Rocky's catchphrases, found in what he's about to say, so his head can move with them (body.py)."""

from __future__ import annotations

import re

# kind: (the word or words, how many in a row it takes). "Amaze amaze" is one phrase with a count of 2.
_WORDS: dict[str, tuple[str, int]] = {
    "amaze": (r"amaze", 1),
    "bump":  (r"fist my bump", 1),
    "yes":   (r"yes|हाँ|हां|ਹਾਂ", 1),
    "joy":   (r"happy|good", 2),                      # "happy happy happy", "good good"
    "bad":   (r"bad|no|problem", 2),                  # "bad bad bad", "problem, problem"
    "ask":   (r"question|सवाल|ਸਵਾਲ", 1),
}
_GAP = r"[\s,.!?;:…-]+"
_EDGE = r"(?<![\w'’])", r"(?![\w'’])"    # not inside a word ("amazed"); \w misses Hindi vowel signs, hence the next line
_SIGNS = r"(?![\u0900-\u0963\u0a00-\u0a75])"
_FIND = {kind: re.compile(rf"{_EDGE[0]}({w}){_EDGE[1]}{_SIGNS}(?:{_GAP}\1{_EDGE[1]}{_SIGNS}){{{n - 1},}}", re.IGNORECASE)
         for kind, (w, n) in _WORDS.items()}
MOST = 3        # repeats that get a move of their own


def alone(text: str) -> str | None:
    """Which catchphrase, if the line is nothing else ("Amaze!")."""
    return next((kind for kind, p in _FIND.items()
                 if re.fullmatch(rf"[\s,.!?;:…-]*{p.pattern}[\s,.!?;:…-]*", text, re.IGNORECASE)), None)


def find(text: str) -> list[tuple[float, str, int]]:
    """The catchphrases in a line: (how far into it, 0 to 1; which; how many times in a row), in order."""
    found = []
    for kind, pattern in _FIND.items():
        for m in pattern.finditer(text):
            if kind == "ask" and text[:m.start()].strip(" .,!"):
                continue                    # only the "Question:" he opens with, not every use of the word
            times = len(re.findall(re.escape(m.group(1)), m.group(0), re.IGNORECASE))
            found.append((m.start() / max(1, len(text)), kind, min(MOST, times)))
    return sorted(found)
