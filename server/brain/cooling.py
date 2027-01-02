"""He cools himself down.

The chip in his closed head warms by 3 to 6 C a minute while he talks, and from about 70 C his head feels hot to the
touch. Asleep (camera off, motors without a signal, the radio resting) it loses most of that in a few minutes. So:

  warm     he saves quietly: fewer pictures, no small head moves, no looking all round. Nobody is told.
  due      hot: at the next pause he says so, once, and goes to sleep. Until then he finishes what he's doing.
  cooling  asleep. His name still gets an answer, a short one, with the camera off and his head still; then he rests on.

It ends when he's cool enough, without a word. What he does about each is in main.py (cool_loop); this only decides.
"""

from __future__ import annotations

from . import config


def fahrenheit(c: float) -> int:
    return round(c * 9 / 5 + 32)


class Cooling:
    def __init__(self) -> None:
        self.warm = False
        self.due_since = 0.0       # hot since then, and not resting yet (0: no)
        self.since = 0.0           # resting since then (0: he isn't)
        self.last: float | None = None
        self._read_at = 0.0
        self._hot_readings = 0
        self._told_at = float("-inf")

    @property
    def active(self) -> bool:
        return self.since > 0

    @property
    def due(self) -> bool:
        return self.due_since > 0

    @property
    def urgent(self) -> bool:
        return self.last is not None and self.last >= config.COOL_URGENT_C

    def reading(self, c: float, now: float) -> str:
        """A new chip temperature (the robot sends one every 10 s). "due": time for a rest. "done": he's cool again."""
        self.last, self._read_at = c, now
        if c >= config.COOL_WARM_C:
            self.warm = True
        elif c <= config.COOL_WARM_C - 3:
            self.warm = False
        if self.active:
            rested = now - self.since
            # (a hot day: he may never get all the way down, and mustn't rest for ever)
            if rested >= config.COOL_MIN_S and (c <= config.COOL_DONE_C or (
                    rested >= config.COOL_MAX_S and c <= config.COOL_HOT_C - 3)):
                self.since = 0.0
                self._hot_readings = 0
                return "done"
            return ""
        # Two in a row: one reading can be off.
        self._hot_readings = self._hot_readings + 1 if c >= config.COOL_HOT_C else 0
        if not config.COOL_DOWN or (self.due and c < config.COOL_HOT_C - 2):
            self.due_since = 0.0             # he cooled by himself meanwhile: nothing to announce
        elif self._hot_readings >= 2 and not self.due:
            self.due_since = now
            return "due"
        return ""

    def may_start(self, now: float, talking: bool, sound: bool, busy: bool) -> bool:
        """Is this the moment? talking: he's being talked to, or answers. sound: the microphone hears speech, perhaps
        only the TV's, so that holds him up for COOL_WAIT_S at most. busy: something he was asked to keep doing (watch,
        focus, a game): only when it's urgent."""
        if not self.due or talking:
            return False
        if self.urgent:
            return True
        return not busy and (not sound or now - self.due_since >= config.COOL_WAIT_S)

    def stale(self, now: float) -> bool:
        """Resting for its full time, and his temperature no longer comes: nothing would ever end it."""
        return self.active and now - max(self.since, self._read_at) >= config.COOL_MAX_S

    def start(self, now: float) -> None:
        self.since, self.due_since = now, 0.0

    def announce(self, now: float) -> str:
        """Which line: "full" the first time, "again" if he said it not long ago."""
        again = now - self._told_at < config.COOL_TELL_AGAIN_S
        self._told_at = now
        return "again" if again else "full"

    def prompt(self) -> str:
        """For the model, while he rests and someone calls him anyway."""
        if not self.active or self.last is None:
            return ""
        return (f"\n\nRight now you are cooling down: your chip is at {fahrenheit(self.last)} degrees Fahrenheit, which is "
                "too warm, so your camera and your neck are resting for a few minutes. Still do what they ask, but answer "
                "in one short sentence, and ask nothing back. Mention the heat only if they ask about it, or want you to "
                "look, turn or dance.")
