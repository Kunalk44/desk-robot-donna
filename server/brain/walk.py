"""Walk: where someone who's walking about is, and where they're heading.

The tracker (tracker.py) normally turns once, stops, waits for a picture that shows it, and looks again. Someone walking
past his desk is out of the picture by then. So once he sees that a person is really walking, he follows without
stopping: pictures taken while the head turns count too, each with the direction the head had when it was taken, and he
aims where the person should be by now instead of where they were in the last picture, 0.4 s ago.
"""

from __future__ import annotations

from collections import deque

START_SPEED = 9.0     # deg/s: slower than this, single turns keep up with them
START_DEG = 5.0       # they've moved at least this far
STOP_SPEED = 6.0      # deg/s: they've stopped
GONE_S = 1.0          # not seen for this long: lost
AHEAD_S = 0.5         # never guess further ahead than this: more than a sidestep, and he'd turn far past them
SLOWING = 0.7         # their last step was slower than this share of their speed: they're stopping
WINDOW_S = 0.75       # their speed is taken over about this long
FASTEST = 90.0        # deg/s
STEP_S = 0.1          # how often he corrects his aim while following


class Walk:
    """Directions (deg) in which someone was seen, and when. Their speed is worked out from their steps from picture to
    picture, which can come from the room behind them: that holds even when it isn't sure where the head was."""

    def __init__(self) -> None:
        self.seen: deque[tuple[float, float, float]] = deque(maxlen=12)     # when, direction, sum of the steps

    def add(self, when: float, pan: float, step: float | None = None) -> None:
        """step: how far they've moved since the last time, if that's known better than from the two directions."""
        if step is None:
            step = pan - self.seen[-1][1] if self.seen else 0.0
        self.seen.append((when, pan, self.seen[-1][2] + step if self.seen else 0.0))
        while when - self.seen[0][0] > WINDOW_S and len(self.seen) > 2:
            self.seen.popleft()

    @property
    def last(self) -> tuple[float, float] | None:
        return self.seen[-1][:2] if self.seen else None

    def speed(self) -> float:
        """deg/s, + = to his right."""
        n = len(self.seen)
        if n < 2:
            return 0.0
        t0, p0 = sum(s[0] for s in self.seen) / n, sum(s[2] for s in self.seen) / n
        over = sum((s[0] - t0) ** 2 for s in self.seen)
        v = sum((s[0] - t0) * (s[2] - p0) for s in self.seen) / over if over > 1e-6 else 0.0
        return max(-FASTEST, min(FASTEST, v))

    def _steps(self) -> list[float]:
        seen = list(self.seen)
        return [b[2] - a[2] for a, b in zip(seen, seen[1:])]

    def moved(self) -> float:
        return self.seen[-1][2] - self.seen[0][2] if self.seen else 0.0

    def trim(self) -> None:
        """Forget the pictures from before they set off (or turned round)."""
        steps = self._steps()
        i = len(steps)
        while i > 0 and steps[i - 1] * steps[-1] > 0 and abs(steps[i - 1]) > 0.4 * abs(steps[-1]):
            i -= 1
        for _ in range(i):
            self.seen.popleft()

    def steady(self) -> bool:
        """Every picture showed them further the same way."""
        steps = self._steps()
        return bool(steps) and (all(s > 0.5 for s in steps) or all(s < -0.5 for s in steps))

    def even(self) -> bool:
        """Three pictures or more, and about as fast in each: not one jump from one person to another."""
        seen = list(self.seen)
        rates = [abs(b[2] - a[2]) / max(0.05, b[0] - a[0]) for a, b in zip(seen, seen[1:])]
        return len(rates) >= 2 and min(rates) > 0.35 * max(rates)

    def at(self, when: float) -> float:
        """Where they should be at that time."""
        if not self.seen:
            return 0.0
        t, pan, _ = self.seen[-1]
        sure = 0.35 + t - self.seen[0][0]        # the longer he has watched them walk, the further he trusts it
        speed = self.speed()
        if len(self.seen) > 2:                   # slowing down shows in the last step first
            a, b = self.seen[-2], self.seen[-1]
            last = (b[2] - a[2]) / max(0.05, b[0] - a[0])
            if last * speed <= 0:
                speed = 0.0
            elif abs(last) < SLOWING * abs(speed):
                speed = last
        return pan + speed * max(0.0, min(AHEAD_S, sure, when - t))
