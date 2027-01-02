"""Shopping: a search that looks for the thing and for what it really costs ("find me a rain jacket under 100 dollars").

Before it, he may ask one short question, and only when the answer changes what he'd look for: a price limit, a day it's
needed by, a size, a color. The model decides and writes it (online.tools); this file holds the question and the wait:

  - They answer: the model starts the search itself, with what they said, and the waiting one is dropped.
  - Nobody does, for WAIT_S of quiet: it starts anyway with the model's guesses, and he says which they were.
  - "Never mind", or "Rocky, sleep": nothing starts.

What he can't do, and says so: try a discount code (that takes a cart) or collect cashback (that takes an account). He
finds them, and the people use them.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field

WAIT_S = 12.0           # quiet after his question before he goes ahead with his guesses
LONGEST_S = 30.0        # ... and with a TV or others talking all the time, this long after he asked
ASK_MAX = 120           # characters of the question

SEARCHES = 6            # web searches in one shopping search (an ordinary one: 4)
FETCHES = 3             # pages opened (2)
SEARCH_S = 75.0         # s it may take (40)

SYSTEM = """

This time they want to buy something. Find what fits what they asked for, then what it really costs today:
- Price: what the store asks now, with shipping when you can find it. Add the two up as the final price only if you have both.
- Sale: call it one only if a source shows what it usually sells for, or what other stores ask. A crossed-out list price \
alone proves nothing: if the "sale" is the usual price, say that.
- Codes: one search for a current discount code for the store you pick. You can't try a code, so it is always "code found, \
not tested", with its terms if given. Never make one up, and never take a code's saving off the price.
- Cashback: the store's rate now, on Rakuten or a page comparing cashback sites, if you find it. It comes back later and \
needs an account, so keep it apart from the price.
- When: if they need it by a certain time, compare delivery dates with pickup at stores in their town, and choose what \
surely gets there. You can't see a store's shelves unless its page says so: then say to check the stock first.
- In the last part, each page's line may have these parts too, each only if that page says so: price: | usual: (what it \
normally costs) | shipping: | final: (price and shipping) | deal: (real sale, usual price or not proven) | code: (the code, \
then "not tested") | cashback: (rate and where) | arrives: (date, or pickup and where).
- Spoken: your pick and its price, and only if it matters most, one saving or how to get it in time. All the rest goes under \
the line.
Searches are limited: the thing first, then price and sale, then code and cashback for your pick only."""


@dataclass
class Waiting:
    task: str
    guess: str                                     # what he assumed, in a few words, to tell them
    since: float
    off: threading.Event = field(default_factory=threading.Event)


class Question:
    """His one question before a search, and what happens if nobody answers it."""

    def __init__(self, start: Callable[[str, str], object], clock: Callable[[], float] = time.time) -> None:
        self.start = start                         # start(task, guess): the search itself
        self.busy: Callable[[], bool] = lambda: False    # main.py: is anybody talking, or he, or is he thinking?
        self.clock = clock
        self.lock = threading.Lock()
        self.waiting: Waiting | None = None

    def ask(self, question: str, task: str, guess: str) -> tuple:
        """What the ability gives back: his question is said as it is, and ends the reply."""
        question = " ".join(question.split())[:ASK_MAX]
        with self.lock:
            if self.waiting is not None:
                self.waiting.off.set()
            self.waiting = w = Waiting(task, " ".join(guess.split())[:120], self.clock())
        print(f"shopping: asks: {question} (else: {w.guess or 'as it is'})")
        threading.Thread(target=self._wait, args=(w,), daemon=True, name="shopping").start()
        return ("You asked them. When they answer, call go_online again with the whole task and what they said, and ask nothing "
                "more; if they don't care, use your guesses. If they call it off: how stop. If nobody answers, the search "
                "starts by itself with your guesses.", None, True, question)

    def drop(self) -> bool:
        """Answered, called off, or he was sent to sleep."""
        with self.lock:
            w, self.waiting = self.waiting, None
        if w is not None:
            w.off.set()
        return w is not None

    def _wait(self, w: Waiting) -> None:
        quiet = self.clock()
        while not w.off.wait(0.25):
            now = self.clock()
            if self.busy():
                quiet = now
            if now - quiet >= WAIT_S or now - w.since >= LONGEST_S:
                if self._take(w):
                    print("shopping: nobody answered: goes ahead with his guesses")
                    self.start(w.task, w.guess)
                return

    def _take(self, w: Waiting) -> bool:
        with self.lock:
            if self.waiting is not w:
                return False
            self.waiting = None
            return True
