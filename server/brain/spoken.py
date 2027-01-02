"""How long a sentence takes to say, estimated from its text before there is any sound. Words alone mislead: "$189.99"
is one word on paper and eight out loud. Measured on his voice on 2027-01-01: 37 plain words in four sentences took 15.9 s."""

from __future__ import annotations

import re

WORD_S = 0.4            # one word
PAUSE_S = 0.35          # the end of a sentence
_NUMBER = re.compile(r"\d+(?:,\d{3})+|\d+")
_TAGS = re.compile(r"\[[^\]]*\]|<[^>]*>")       # an emotion or a direction for the voice: not said


def _number_words(n: int) -> int:
    """45 -> 2 ("forty five"), 300 -> 2, 1299 -> 5 or so. Close enough for years too ("twenty twenty seven")."""
    if n >= 1_000_000:
        return _number_words(n // 1_000_000) + 1 + (_number_words(n % 1_000_000) if n % 1_000_000 else 0)
    if n >= 1000:
        return _number_words(n // 1000) + 1 + (_number_words(n % 1000) if n % 1000 else 0)
    if n >= 100:
        return 2 + (_number_words(n % 100) if n % 100 else 0)
    return 1 if n <= 20 or n % 10 == 0 else 2


def words(text: str) -> int:
    """The words he says for it: numbers written out, and "$", "%", "°F" and the point in "1.5" said too."""
    text = _TAGS.sub(" ", text)
    numbers = [int(n.replace(",", "")[:12]) for n in _NUMBER.findall(text)]
    count = sum(_number_words(n) for n in numbers)
    count += len(re.findall(r"[$€£%°]|\d\.\d", text))
    return count + len(re.findall(r"[^\W\d_]+(?:['’][^\W\d_]+)*", text))


def seconds(sentence: str) -> float:
    n = words(sentence)
    return n * WORD_S + PAUSE_S if n else 0.0


def words_in(s: float) -> int:
    """About how many words two sentences of `s` seconds have: what the model is told, as it can't count seconds."""
    return max(5, round((s - 2 * PAUSE_S) / WORD_S))
