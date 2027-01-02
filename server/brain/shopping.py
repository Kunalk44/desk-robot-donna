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

import re
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from urllib.parse import urlsplit

WAIT_S = 12.0           # quiet after his question before he goes ahead with his guesses
LONGEST_S = 30.0        # ... and with a TV or others talking all the time, this long after he asked
ASK_MAX = 120           # characters of the question

SEARCHES = 5            # web searches in one shopping search (an ordinary one: 4)
FETCHES = 2             # pages opened (as an ordinary one)
SEARCH_S = 75.0         # s it may take (40)

SYSTEM = """

This time they want to buy something. Your searches are few, so go in this order and stop when you have it:
1. What fits what they asked for: as many as they asked for, or your one pick.
2. What the very same model costs at other stores (the big ones, and the brand's own). This saves the most. Your price is \
the lowest you saw for it in stock, new, from a seller people know, and you name that store.
3. For your first pick only, one search for its usual price, and one for a discount code and cashback at that store.

- Price: what the store's page or the search result says. Never work one out yourself, except price plus shipping as the \
final price when you have both.
- Sale: real only if a page you name gives the usual price (a price history, or what other stores ask now). A crossed-out \
list price proves nothing. No such page: not proven. Say it only in the deal: \
part of the last part, never in the lines above it or out loud.
- Codes: only from the store itself or a well-known coupon site, never from anywhere else: those are often somebody's \
referral. Put one that may not work for this thing last. You can't try one, so it is always "not tested", and never taken off the price. Finding none is fine: say so.
- Cashback: the store's rate now, on Rakuten or a page comparing cashback sites. It comes back later and needs an \
account, so keep it apart from the price.
- When: if they need it by a certain time, compare delivery dates with pickup at stores in their town, and choose what \
surely gets there. You can't see a store's shelves unless its page says so: then say to check the stock first.
- In the last part, each page's line may have these parts too, each only if that page says so: price: | usual: (what it \
normally costs) | shipping: | final: (price and shipping) | deal: (real sale, usual price or not proven) | code: (the code, \
then "not tested") | cashback: (rate and where) | arrives: (date, or pickup and where).
- Spoken: each one they asked for with its lowest price, or your pick, its price and the store. If it's urgent, how to get \
it in time. Nothing like "confirm prices". Codes, cashback and the rest only under the line."""

# Where a code may come from, besides the store: on the first try one came from a film site, somebody's referral code.
COUPON_SITES = ("rakuten.com", "retailmenot.com", "couponfollow.com", "slickdeals.net", "joinhoney.com", "capitaloneshopping.com",
                "coupons.com", "groupon.com", "dealnews.com", "simplycodes.com", "couponcabin.com", "topcashback.com", "befrugal.com",
                "thekrazycouponlady.com", "bradsdeals.com", "offers.com", "savings.com", "wethrift.com")
_SALE = re.compile(r"\b(?:real|genuine|true|actual) (?:sale|discount|deal)\b", re.I)
_DOUBTFUL = re.compile(r"\b(?:may not|might not|won't|expired|exclud\w+|unverified)\b", re.I)
_CODE = re.compile(r"\b(?=[A-Z0-9]*[A-Z])[A-Z0-9]{4,}\b")


def honest(compare: dict | None, details: str) -> tuple[dict | None, str]:
    """What the model wrote, held to the rules above wherever they can be checked: (the pages side by side, the text)."""
    # Whether a sale is real is said in one place, where it's checked: not also in the text. And a doubtful code last.
    lines = [" ".join(c for c in re.split(r"(?<=[.;])\s+", l) if not _SALE.search(c)).rstrip("; ") for l in details.splitlines()]
    doubtful = [l for l in lines if "code" in l.lower() and _DOUBTFUL.search(l)]
    details = "\n".join([l for l in lines if l and l not in doubtful] + doubtful)
    if not compare:
        return compare, details
    rows = []
    for row in compare["rows"]:
        row = dict(row)
        site = re.sub(r"^www\.", "", (urlsplit(row["url"]).hostname or "").lower())
        sells = "price" in row and ("shipping" in row or "arrives" in row)
        if "code" in row and not (sells or any(site == c or site.endswith("." + c) for c in COUPON_SITES)):
            for code in _CODE.findall(row.pop("code")):
                print(f"shopping: dropped a code from {site}")
                details = "\n".join(l for l in details.splitlines() if code not in l)
        if row.get("deal", "").lower().startswith("real") and not re.search(r"\d", row.get("usual", "")):
            row["deal"] = "not proven"
        if "final" in row and not ("price" in row and "shipping" in row):
            del row["final"]
        rows.append(row)
    rows.sort(key=lambda r: bool(_DOUBTFUL.search(r.get("code", ""))))
    return {**compare, "rows": rows}, details


def one_question(text: str) -> str:
    """The model likes to ask for everything ("Price limit, and what size? Need it soon?"): two things at most."""
    text = re.sub(r",? question\s*\?", "?", " ".join(text.split()), flags=re.I)
    first, *more = re.findall(r"[^?]+\?", text) or [text]
    if more and not re.search(r",| and | or ", first):
        first += more[0]
    return first.strip()[:ASK_MAX]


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
        question = one_question(question)
        with self.lock:
            if self.waiting is not None:
                self.waiting.off.set()
            self.waiting = w = Waiting(task, " ".join(guess.split())[:120], self.clock())
        print(f"shopping: asks: {question} (else: {w.guess or 'as it is'})")
        threading.Thread(target=self._wait, args=(w,), daemon=True, name="shopping").start()
        return ("You asked them. When they answer, call go_online again with the whole task and what they said, and ask nothing "
                "more; if they don't care, use your guesses. If they call it off: how stop. If nobody answers, the search "
                "starts by itself with your guesses.", None, True, question, True)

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
