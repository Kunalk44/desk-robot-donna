"""Does his motor hide a voice? The same sentence at the same loudness, with his head still and with it turning.

    python -m brain.motor_test [rounds]          (from the server folder, with the brain running; a Mac says the sentence)
    python -m brain.motor_test [rounds] --me     you say it, each time the screen here tells you to

Put the Mac where you usually sit, with nothing else playing, and leave Rocky asleep (the clock is up): then nothing he hears
is answered. He turns SWING degrees to each side, never to the ends. Each round has, in a random order: the sentence with
his head still, the sentence while it turns, and turning without the sentence; about 15 s in all. First the Mac finds the
volume that reaches his microphone as loud as you do (LOUD).

It only reads loudness and speech scores from the brain's status page, about 20 times a second: no sound, no words, and
nothing is kept. "Heard" means that his speech detector would have begun to listen.
"""

from __future__ import annotations

import json
import random
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

from . import config

SENTENCE = "How's the weather outside?"
LOUD = 0.016         # a call from the sofa, at his microphone (--level sets another)
SWING = 40.0         # he turns from here on one side to here on the other, there and back while the sentence lasts
TURN_S = 0.9         # what one such turn takes, about
SPEAK_S = 1.8        # from the start of the sentence to its end
REST_S = 2.5         # after a turn: the robot lets go of its motor 1.5 s after it arrives
KINDS = ("still", "turning", "turning, no voice")


class Brain:
    """The running brain, over its page."""

    def __init__(self, url: str = f"http://127.0.0.1:{config.LIVE_VIEW_PORT}") -> None:
        self.url = url

    def status(self) -> dict:
        with urllib.request.urlopen(self.url + "/status", timeout=2) as r:
            return json.load(r)

    def head(self, pan: float) -> None:
        self._post("head", {"pan": pan, "tilt": 0})

    def center(self) -> None:
        self._post("center", {})

    def _post(self, action: str, payload: dict) -> None:
        req = urllib.request.Request(f"{self.url}/api/{action}", json.dumps(payload).encode(),
                                     {"Content-Type": "application/json", "X-Rocky-Console": "1"})
        try:
            urllib.request.urlopen(req, timeout=10).close()
        except urllib.error.HTTPError as e:
            raise RuntimeError(e.read().decode(errors="replace")) from e


class MacVoice:
    """The Mac says it, the same every time."""

    def __init__(self) -> None:
        self.file = Path(tempfile.mkdtemp()) / "sentence.aiff"
        subprocess.run(["say", "-o", str(self.file), SENTENCE], check=True)
        self.volume = 0.3

    def __call__(self) -> None:
        subprocess.Popen(["afplay", "-v", f"{self.volume:.3f}", str(self.file)])


class You:
    def __call__(self) -> None:
        print(f"    >>> NOW: \"{SENTENCE}\"", flush=True)


class Test:
    def __init__(self, brain, voice, clock=time.time, sleep=time.sleep, seed: int | None = None) -> None:
        self.brain, self.voice, self.clock, self.sleep = brain, voice, clock, sleep
        self.random = random.Random(seed)
        self.side = 1
        self.wait_for_you = 1.5 if isinstance(voice, You) else 0.0      # (to read the line, and begin)

    def watch(self, seconds: float, turns: bool) -> list[tuple[float, float]]:
        """(level, speech score) of each look."""
        looks, began, turned = [], self.clock(), -1e9
        while self.clock() - began < seconds:
            if turns and self.clock() - turned >= TURN_S:
                self.side, turned = -self.side, self.clock()
                self.brain.head(self.side * SWING)
            s = self.brain.status()
            if s["speaking"]:
                raise RuntimeError("he is talking: run this while he's asleep")
            looks.append((s["level_recent"], s["speech_recent"]))
            self.sleep(0.05)
        return looks

    def one(self, kind: str) -> dict:
        self.sleep(REST_S)
        self.watch(0.3, False)           # (what is in the last quarter second belongs to the one before)
        if kind != "turning, no voice":
            self.voice()
        looks = self.watch(SPEAK_S + self.wait_for_you, kind != "still")
        levels = sorted(level for level, _ in looks)
        score = max(score for _, score in looks)
        return {"kind": kind, "score": score, "heard": score > config.VAD_THRESHOLD,
                "level": levels[int(0.75 * len(levels))], "peak": levels[-1]}

    def find_volume(self, level: float) -> float:
        """Sets the Mac's volume so that the sentence arrives this loud. How loud it is then."""
        got = 0.0
        for _ in range(4):
            got = self.one("still")["level"]
            if 0.8 * level <= got <= 1.25 * level:
                break
            self.voice.volume = max(0.01, min(4.0, self.voice.volume * level / max(got, 1e-4)))
        return got

    def run(self, rounds: int) -> list[dict]:
        out = []
        for n in range(rounds):
            for kind in self.random.sample(KINDS, len(KINDS)):
                out.append(self.one(kind))
                r = out[-1]
                print(f"  round {n + 1}, {kind}: score {r['score']:.2f}, level {r['level']:.4f}, at most {r['peak']:.4f}",
                      flush=True)
        return out


def report(results: list[dict]) -> str:
    mid = lambda v: sorted(v)[len(v) // 2]
    lines, heard = [], {}
    for kind in KINDS:
        got = [r for r in results if r["kind"] == kind]
        heard[kind] = sum(r["heard"] for r in got)
        lines.append(f"{kind}: heard {heard[kind]} of {len(got)}, score usually {mid([r['score'] for r in got]):.2f}, "
                     f"level usually {mid([r['level'] for r in got]):.4f}, loudest {max(r['peak'] for r in got):.4f}")
    n = len(results) // len(KINDS)
    still, turning, alone = (heard[k] for k in KINDS)
    if n < 6:
        end = "Too few rounds to say anything."
    elif still < 0.7 * n:
        end = "He misses it with his head still too: that comes first, this test can't tell about the motor."
    elif alone > 0.3 * n:
        end = "The motor alone counts as speech: \"heard\" says nothing here, look at the scores."
    elif still - turning >= 0.4 * n:
        end = "He hears it clearly less often while his head turns."
    elif still - turning <= 0.15 * n:
        end = "He hears it about as well while his head turns: the motor isn't the problem at this loudness."
    else:
        end = "A small difference: more rounds are needed to be sure."
    return "\n".join(lines + [end])


def main() -> None:
    args = sys.argv[1:]
    me, level = "--me" in args, LOUD
    if "--level" in args:
        level = float(args.pop(args.index("--level") + 1))
    numbers = [a for a in args if a.isdigit()]
    rounds = int(numbers[0]) if numbers else 10
    brain = Brain()
    try:
        s = brain.status()
    except OSError as e:
        sys.exit(f"the brain doesn't answer ({e}): start it first")
    if s["mic"] != "robot" or not s["robot"]:
        sys.exit("he isn't listening through the robot's mic")
    if s["awake"]:
        sys.exit("he's awake: let him fall asleep first, so that he doesn't answer")
    test = Test(brain, You() if me else MacVoice())
    try:
        if not me:
            got = test.find_volume(level)
            print(f"the Mac's voice reaches him at {got:.4f} (wanted: {level:.4f})")
            if not 0.6 * level <= got <= 1.6 * level:
                sys.exit("that's too far off: move the Mac, or turn its volume up or down")
        print(report(test.run(rounds)))
    except RuntimeError as e:
        sys.exit(f"stopped: {e}")
    finally:
        try:
            brain.center()
        except (RuntimeError, OSError):
            print("(couldn't send his head back to the middle)")


if __name__ == "__main__":
    main()
