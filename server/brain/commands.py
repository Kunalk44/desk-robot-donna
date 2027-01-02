"""The short requests he gets every day, recognized by comparing the sound with each of them.

His microphone makes voices dull, and the speech model then writes down something that sounds alike: "Rocky never" for
"lamp off". Telling it which words to expect doesn't work: it then writes them for noise too, and "lamp on" for "lamp off".
Here it's asked the other way round: how well would each of these sentences fit the sound? One is taken only when it fits
about as well as what was written, and clearly better than all the others, so "on" and "off" that can't be told apart are
left alone, as is a sentence most like one of NOT_THESE.

match() is the whole interface: a trained model can take its place, with the same answer.
"""

from __future__ import annotations

import re
from typing import Callable

ENABLED = True       # (tried on 19 real sentences from the sofa: 11 right instead of 7, with phrases.py, and none wrong)

# What he's taken to have heard -> how it may have been said.
COMMANDS: dict[str, tuple[str, ...]] = {
    "turn on cozy mode": ("turn on cozy mode", "cozy mode", "make it cozy"),
    "lamp on": ("lamp on", "turn on the lamp"),
    "lamp off": ("lamp off", "turn off the lamp"),
    "turn on the lights": ("turn on the lights", "lights on"),
    "turn off the lights": ("turn off the lights", "lights off"),
    "turn on the TV lights": ("turn on the TV lights",),
    "turn off the TV lights": ("turn off the TV lights",),
    "turn off the TV": ("turn off the TV",),
    "turn off the heat": ("turn off the heat",),
    "play some jazz": ("play some jazz",),
    "pause the music": ("pause the music",),
    "stop the music": ("stop the music",),
    "good night": ("good night",),
    "good morning": ("good morning",),
    "go to sleep": ("go to sleep",),
    "how's the weather outside": ("how's the weather outside", "how's the weather"),
    "what time is it": ("what time is it",),
}
HEAT = [f"set the heat to {n}" for n in range(64, 77)]      # compared only when one of them is among the best
NOT_THESE = ("don't turn off the lights", "don't turn on the lights", "did you go to sleep", "play some rock", "play some music",
             "play some blues", "turn on the oven", "turn on the fan", "make the lamp blue", "leave the lamp on", "how's it going", "what's your name",
             "tell me a joke", "stop talking")
NEAR = 8.0          # worse than what was written down by no more than this (log of how likely)
CLEAR = 3.0         # better than anything else by this much...
CLEAR_OFF = 4.0     # ... and for switching something off
MORE_WORDS = 2
_NOT = re.compile(r"\b(?:don't|dont|do not|not|never mind|did|didn't|should|if|when|after|before|at|in|until|tomorrow|later)\b")


def known(said: str) -> bool:
    """`said` (without his name) is one of them already."""
    said = re.sub(r"[^\w' ]+", "", said.lower()).strip()
    return any(said == w.lower() for ways in COMMANDS.values() for w in ways) or said in HEAT


def match(fits: Callable[[str], float], written: str) -> tuple[str, float] | None:
    """The command that was said, and by how much it beats the next, or None. fits: how well a sentence said to him fits
    the sound (log of how likely). written: what the speech model wrote, without his name."""
    if known(written) or _NOT.search(written.lower()):
        return None
    # (confused, the model says the same thing again and again: once is enough)
    parts = list(dict.fromkeys(re.split(r"(?<=[.?!])\s+", written.strip())))
    score = {c: max(map(fits, ways)) for c, ways in COMMANDS.items()}
    score[HEAT[6]] = fits(HEAT[6])
    if max(score.values()) < (least := fits(parts[0]) - NEAR) - 6:
        return None     # (nothing like any of them, as most sentences; the 6 is for another number of degrees)
    score |= {n: fits(n) for n in NOT_THESE}
    if score[HEAT[6]] > max(score.values()) - 6:
        score |= {h: fits(h) for h in HEAT}
    (best, top), (_, second) = sorted(score.items(), key=lambda s: -s[1])[:2]
    if best in NOT_THESE or top - second < (CLEAR_OFF if re.search(r"\boff\b", best) else CLEAR) or top < least:
        return None
    if len(" ".join(parts).split()) > len(best.split()) + MORE_WORDS:
        return None     # "good night was a fun movie"
    return best, top - second
