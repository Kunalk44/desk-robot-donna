"""Updating and restarting him by voice: understanding you, what he says, and asking the launcher.

  "Hey Rocky, check for updates"   he says what's new and asks; your yes installs it
  "Hey Rocky, restart"             he restarts

The work, and the rule for which versions he may install at all, are in server/updater.py. Here it's fixed phrases and
fixed lines on purpose: the language model can neither start an update nor choose one.
"""

from __future__ import annotations

import http.client
import json
import os
import re
import time

from . import computer

OFFER_S = 60.0      # s his "want it?" stays open

LINES = {
    "none": "No new updates. I am already best Rocky.",
    "offline": "I can not reach the internet place for updates. Try later.",
    "broken": "My update tool on computer is broken. Needs fixing there first.",
    "busy": "I already work on that! Patience.",
    "blocked": "There is update, but it needs help at computer first. Ask the other Claude.",
    "cant": "Problem. I can not do that from here. Look at dashboard.",
    "later": "Okay. We do it later.",
    "who": "I only do this for my crew. Let me see your face, then ask me again.",
    "installing": "Yes yes yes! I go get new brain. Back in one or two minutes.",
    "restarting": "Okay. I restart. Back soon!",
}
RESULTS = {
    "updated": "I am back! New brain works. Amaze!",
    "restarted": "I am back! All good.",
    "rolled_back": "I am back. New brain had problem, so I keep old brain. I am okay.",
    "not_installed": "New brain has problem, so I do not install it. I am okay, still old me.",
}

# The whole sentence must be the request: "how do I restart my router" is a question for him, not an order.
_POLITE = r"(?:(?:please|ok|okay|now|can you|could you|can u|will you|would you|go|just) )*"
_END = r"(?: (?:please|now|for me|for yourself|right now|again|thanks|thank you))*"
_SELF = r"(?: (?:yourself|your brain|your self))"
_CHECK = (r"(?:(?:check|look|see)(?: (?:for|if there's|if there is|if there are|if you have))?(?: (?:any|a|an|some|new|the|your|"
          r"software))* updates?(?: available)?"
          r"|(?:do you have|are there|is there|got)(?: (?:any|a|an|new|some))* updates?(?: available)?"
          r"|any(?: new)? updates?(?: for you)?|update" + _SELF + ")")
_RESTART = rf"(?:restart|reboot){_SELF}?"
_ASK_CHECK = re.compile(rf"{_POLITE}{_CHECK}{_END}")
_ASK_BOTH = re.compile(rf"{_POLITE}(?:{_RESTART} and (?:then )?{_CHECK}|{_CHECK} and (?:then )?{_RESTART}){_END}")
_ASK_RESTART = re.compile(rf"{_POLITE}{_RESTART}{_END}")
_NAMED = re.compile(r"(?:(?:hey|hi|ok|okay) )?rocky ")
_NO = re.compile(r"\b(?:no|nope|nah|not|don't|dont|never|later|wait|stop|cancel|tomorrow)\b")
_INSTALL = re.compile(r"(?:install|update|get|take|want|do) (?:it|that|now|yourself)\b|i want it\b")


def asked(norm: str, called: bool, playing: bool = False) -> set[str]:
    """{"check"}, {"restart"}, both, or nothing, from what you said (ears.normalize'd, without the "hey Rocky").
    `called`: it came with "hey Rocky" (his name alone in front counts too). Without it, only a request that names him ("restart yourself") or updates
    counts, and mid-game "restart" means the game."""
    if m := _NAMED.match(norm):     # "Rocky, restart", without the "hey"
        norm, called = norm[m.end():], True
    if _ASK_BOTH.fullmatch(norm):
        return {"check", "restart"}
    if _ASK_CHECK.fullmatch(norm):
        return {"check"}
    if _ASK_RESTART.fullmatch(norm) and (re.search(_SELF, norm) or (called and not playing)):
        return {"restart"}
    return set()


def offer_line(says: list[str]) -> str:
    news = " ".join(str(s).strip() for s in says if str(s).strip())
    return f"New update for me! {news or 'Small fixes.'} I install it now, question?"


class Offer:
    """The update he just asked you about. Only the next thing you say can take it."""

    def __init__(self) -> None:
        self.commit: str | None = None
        self.at = 0.0
        self._taken: str | None = None

    def make(self, commit: str) -> None:
        self.commit, self.at = commit, time.time()

    def take(self) -> str | None:
        commit, self._taken = self._taken, None
        return commit

    def answer(self, norm: str, started_at: float) -> str | None:
        """"yes", "no", or None (no offer open, or you said something else, which closes it too)."""
        if self.commit is None or not norm:     # (just "hey Rocky": still waiting)
            return None
        commit, self.commit = self.commit, None
        if not self.at <= started_at <= self.at + OFFER_S or len(norm.split()) > 8:
            return None
        if _NO.search(norm):
            return "no"
        if computer.YES.match(norm) or _INSTALL.match(norm):
            self._taken = commit
            return "yes"
        return None


def allowed(rule: str, here: list[str], roster: dict[str, dict]) -> bool:
    if rule == "anyone":
        return True
    known = [roster.get(name.lower()) for name in here]
    return any(p is not None and (p["human"] if rule == "owner" else p["home"]) for p in known)


def launcher(what: str, body: dict | None = None) -> dict:
    """One request to the launcher that started this brain. {} if there is none (he was started by hand)."""
    port = os.environ.get("ROCKY_LAUNCHER_PORT", "")
    if not port.isdigit():
        return {}
    c = http.client.HTTPConnection("127.0.0.1", int(port), timeout=60)
    try:
        c.request("POST", f"/launcher/update/{what}", json.dumps(body or {}),
                  {"Host": f"localhost:{port}", "X-Rocky-Console": "1", "Content-Type": "application/json"})
        out = json.loads(c.getresponse().read())
        return out if isinstance(out, dict) else {}
    except (OSError, ValueError, http.client.HTTPException) as e:
        print(f"(updates: the launcher didn't answer: {e})")
        return {}
    finally:
        c.close()
