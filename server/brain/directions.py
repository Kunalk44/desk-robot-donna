"""Spoken directions: "turn left", "look a bit to your right", "turn all the way", "look behind you", "straight ahead".

parse() says what was asked, and only when it's the whole request: "what's on your left?" and "turn left at the light" are
not orders to his neck. Left is his own left, unless they say "my left". His microphone makes words dull, so what they're
often taken for counts too ("turned left", "look lift"), but only in such a sentence. main.py does the turning.
"""

from __future__ import annotations

import re
from typing import NamedTuple


class Direction(NamedTuple):
    way: str                     # "side", "tilt", "ahead", "behind", or "search": they say that they are on that side
    sign: int = 0                # side: 1 his right, -1 his left. tilt: 1 up, -1 down. 0: wherever he's turning already
    how: str | float = ""        # "all", "bit", "more", degrees further, or "" (just that way)
    bare: bool = False           # without a word for turning or looking ("to your left")


_PRE = (r"(?:(?:hey|hi|rocky|rockie|ricky|please|can you|could you|will you|would you|try to|now|then|just|okay|ok|and|but|so|no|"
        r"yes|yeah|i said|i want you to|you can|you should|you have to|you need to|need to) )*")
_END = r"(?: (?:rocky|rockie|ricky|please|now|right now|again|for me|then|okay|ok|buddy))*"
_VERB = r"(?:turn(?:ed|s|ing)?|torn|tern|term|look(?:ed|s|ing)?|luck|lock|face|go|move|rotate|swing|spin|point|swivel)"
_HEAD = r"(?: (?:your|the|a) (?:head|neck|face)| yourself| it)?"
_LEFT = r"(?:left|lef|leff|lift|laughed|loft|let)"
_RIGHT = r"(?:right|write|rite|wright|ride|bright)"
_ALL = (r"(?:all the way|all away|all of the way|the whole way|completely|fully|entirely|as far as (?:you can|it goes|possible|you can go|"
        r"your neck goes)|full)")
_MORE = r"(?:some more|even more|more|further|farther|keep going)"
_BIT = (r"(?:(?:just )?(?:a )?(?:little|tiny|wee|small|slight) bit|(?:just )?a (?:bit|little|touch|tad)|slightly|(?:a )?little)"
        r"(?: (?:more|further|farther))?")
_TENS = {"ten": 10, "twenty": 20, "thirty": 30, "forty": 40, "forty five": 45, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80,
         "ninety": 90}
_DEG = rf"(?:(?:\d{{1,3}}|{'|'.join(sorted(_TENS, key=len, reverse=True))}) degrees?)"
_HOW = rf"(?:(?:by )?(?:{_ALL}|{_BIT}|{_MORE}|{_DEG}))"
_SIDE = rf"(?:(?:over )?(?:to|on|towards?) )?(?:(?P<whose>the|your|my|our|a) )?(?:(?P<left>{_LEFT})|(?P<right>{_RIGHT}))(?: (?:hand )?side| direction)?"

_SIDEWAYS = re.compile(rf"{_PRE}(?P<verb>{_VERB}{_HEAD})?(?: ?(?P<how>{_HOW}))? ?{_SIDE}(?: (?P<how2>{_HOW}))?{_END}")
_ON = re.compile(rf"{_PRE}(?P<verb>{_VERB}{_HEAD} |keep )?(?P<how>{_ALL}|{_BIT}|{_MORE}|turning){_END}")
_UP_DOWN = re.compile(rf"{_PRE}(?:(?:look(?:ed|s|ing)?|luck|lock|tilt|nod|face|point){_HEAD}|(?:turn|move|lift|put|hold) (?:your|the) head|"
                      rf"(?:your )?head)(?: (?P<how>{_HOW}))? (?:(?P<up>up|upwards?|app|hup|op)|(?P<down>down|downwards?|town|dawn))"
                      rf"(?: (?P<how2>{_HOW}))?{_END}")
_AHEAD = re.compile(rf"{_PRE}(?:{_VERB}{_HEAD} )?(?:back )?(?:to )?(?:look )?(?:straight(?: (?:ahead|forward|on|a head))?|ahead|forwards?|(?:to |in )?the "
                    rf"(?:middle|center|centre|front)|center|centre){_END}")
_BEHIND = re.compile(rf"{_PRE}(?:{_VERB}{_HEAD}(?: {_ALL})? (?:behind(?: (?:you|yourself|your back))?|to the back)|"
                     rf"(?:turn(?:ed|s)?|torn|churn|spin|swing)(?: (?:your head|your neck|yourself|it))?(?: {_ALL})? (?:around|a ?round|round|ground|or round)|"
                     rf"look be ?hind (?:you|your)){_END}")
_IM_THERE = re.compile(rf"{_PRE}(?:i am|i.?m|im|we are|we.?re|(?:he|she)(?: is|.?s)) (?:right |over |sitting |standing |here )*(?:on|to|at) "
                       rf"(?P<whose>the|your|my|our) (?:far )?(?:(?P<left>{_LEFT})|(?P<right>{_RIGHT}))(?: (?:hand )?side)?{_END}")


def _amount(said: str | None) -> str | float:
    if not said:
        return ""
    said = re.sub(r"^by ", "", said)
    if m := re.fullmatch(r"(.+) degrees?", said):
        return float(_TENS.get(m[1]) or m[1])
    return "all" if re.fullmatch(_ALL, said) else "bit" if re.fullmatch(_BIT, said) else "more"


def _sign(m: re.Match) -> int:
    """"My left" is on his right: they face each other."""
    return (-1 if m["left"] else 1) * (-1 if m["whose"] in ("my", "our") else 1)


def parse(said: str) -> Direction | None:
    """What was asked of his neck, or None. His name may be in it."""
    said = " ".join(re.sub(r"[^a-z0-9' ]+", " ", said.lower()).split())
    if m := _IM_THERE.fullmatch(said):
        return Direction("search", _sign(m))
    if _BEHIND.fullmatch(said):
        return Direction("behind")
    if m := _SIDEWAYS.fullmatch(said):
        real = (m["left"] or m["right"]) in ("left", "right")
        if not m["verb"] and not (real and (m["whose"] or m["how"] or m["how2"] or re.search(r"\b(?:left|right)$", said))):
            return None              # (a misheard word alone says nothing)
        return Direction("side", _sign(m), _amount(m["how"] or m["how2"]), not m["verb"])
    if m := _UP_DOWN.fullmatch(said):
        return Direction("tilt", 1 if m["up"] else -1, _amount(m["how"] or m["how2"]))
    if _AHEAD.fullmatch(said) and not re.search(r"\b(?:go|move) (?:right )?ahead\b", said):       # ("go ahead")
        return Direction("ahead", bare=not re.search(rf"\b(?:{_VERB}|straight)\b", said))
    if m := _ON.fullmatch(said):
        return Direction("side", 0, _amount(m["how"]) if m["how"] != "turning" else "more", not m["verb"])
    return None
