"""What his speech model writes down wrong, again and again. "Turn on cozy mode" came out as "closing mode", "Cosney mode" and
"turn on call"; once he took "closing mode" for closing up the house, and switched everything off (Jan 1 2027).

Put right before anyone reads it, and only when it's the whole request: "the store is closing" stays as it is."""

from __future__ import annotations

import re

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


def fix(text: str) -> str:
    """The sentence, with a misheard "turn on cozy mode" put right."""
    plain = re.sub(r"[‘’]", "'", re.sub(r"(?<=\w)[,;:-]+(?= )", "", text))
    m = _REQUEST.fullmatch(plain)
    if m is None or re.search(r"\bcozy mode\b", text, re.IGNORECASE):
        return text
    called = re.match(r"\W*(?:(?:hey|hi|ok|okay|a)\W+)?(?:rocky|rockie|ricky)\b[\s,.!?]*", text, re.IGNORECASE)
    return f"{called[0].rstrip() + ' ' if called else ''}{'t' if called else 'T'}urn on cozy mode{m[2]}."
