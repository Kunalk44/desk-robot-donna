"""How loud is nearby, and how loud is the next room? Measures it at the robot's own mic, for config.NEARBY_LEVEL.

    python -m brain.nearby [seconds]        (from the server folder, with the brain running; default 90)

Talk normally where you usually sit for about 15 s, be quiet for at least 8 s while you walk, then talk normally in
the next room for about 15 s. Do it while he's asleep (the clock is up), so nothing you say goes anywhere. It only
reads loudness and "is this speech" from the brain's status page: no words, no sound, and nothing is changed or saved.
"""

from __future__ import annotations

import json
import sys
import time
import urllib.request

from . import config

GAP_S = 8.0          # this long without speech: the next speech is from the next place
MIN_LOOKS = 15       # speech seen in fewer looks than this is a cough or a word, not a place
CLEAR = 1.5          # nearby must be at least this many times as loud to tell the two apart


def places(looks: list[tuple[float, float]]) -> list[list[float]]:
    """The levels heard at each place, from (time, level) of the looks that had speech."""
    out: list[list[float]] = []
    last = None
    for at, level in looks:
        if last is None or at - last >= GAP_S:
            out.append([])
        out[-1].append(level)
        last = at
    return [p for p in out if len(p) >= MIN_LOOKS]


def share(levels: list[float], q: float) -> float:
    s = sorted(levels)
    return s[min(len(s) - 1, int(q * len(s)))]


def suggest(near: list[float], far: list[float]) -> tuple[float, float, float | None]:
    """(nearby, faraway, where to put NEARBY_LEVEL or None if they're too alike), measured like ears.loudness():
    a short question nearby counts by its loudest quarter, a long chat far away by its loudest moments."""
    n, f = share(near, 0.75), share(far, 0.95)
    return n, f, round((n * f) ** 0.5, 4) if n >= CLEAR * f else None


def main() -> None:
    seconds = float(sys.argv[1]) if len(sys.argv) > 1 else 90.0
    url = f"http://127.0.0.1:{config.LIVE_VIEW_PORT}/status"
    looks: list[tuple[float, float]] = []
    end = time.time() + seconds
    print(f"listening for {seconds:.0f} s: talk where you sit, {GAP_S:.0f} s of quiet, then talk in the next room")
    while time.time() < end:
        try:
            with urllib.request.urlopen(url, timeout=2) as r:
                s = json.load(r)
        except OSError as e:
            sys.exit(f"the brain doesn't answer ({e}): start it first")
        if s.get("mic") != "robot":
            sys.exit("he isn't listening through the robot's mic")
        if s["speech_prob"] > config.VAD_THRESHOLD and not s["speaking"]:
            looks.append((time.time(), s["level"]))
        time.sleep(0.1)
    found = places(looks)
    for i, p in enumerate(found, 1):
        print(f"place {i}: {len(p)} looks with speech, level {share(p, 0.75):.4f}, loudest {share(p, 0.95):.4f}")
    if len(found) < 2:
        sys.exit("heard speech from fewer than two places: talk longer, with a longer quiet gap between them")
    near, far, level = suggest(found[0], found[-1])
    print(f"nearby {near:.4f}, faraway {far:.4f} ({near / far:.1f} times as loud)")
    print(f"suggested NEARBY_LEVEL: {level:.4f}" if level else "too alike to tell apart by loudness: leave it off")


if __name__ == "__main__":
    main()
