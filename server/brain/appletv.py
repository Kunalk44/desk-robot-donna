"""Your Apple TV, when you ask him: "turn on the TV", "open YouTube on the TV", "pause the TV", "TV a bit louder".

He uses what the remote on an iPhone uses, over your home WiFi (the pyatv library, the one Home Assistant uses too).
Nothing goes to a cloud. He can open an app, but not find a film or a song in it.

Most of it goes one way: the Apple TV takes a button press, and nobody says what came of it. Whether the TV set itself
goes on and off with it, and gets louder, is up to the set (on the Apple TV: Settings > Remotes and Devices).

Off until it's paired, once, while you can see the TV:

    python -m brain.appletv setup        finds the Apple TV, it shows a code, you type it; saved in server/.env
    python -m brain.appletv              is it there, and which apps has it; changes nothing
    python -m brain.appletv pause        do it now (any of ACTIONS; "open YouTube", "louder 3", "volume 20")

It saves APPLE_TV_ID (which one) and APPLE_TV_KEY (lets this computer use it: keep it private).
"""

from __future__ import annotations

import asyncio
import difflib
import os
import re
import sys
import threading
import time
import warnings
from pathlib import Path

from . import music

SCAN_S = 3             # how long to listen for it
SETUP_SCAN_S = 6
ENOUGH_S = 15.0        # a request that takes longer has failed
WAKE_S = 2.0           # from asleep to ready to open an app
PRESS_S = 0.15         # between two presses of a volume button
STEPS = 6              # presses for "louder" and "quieter"; on most TVs one press is one number
MAX_STEPS = {"louder": 15, "quieter": 30}     # the most in one request: he doesn't know how loud it is already
ECHO_S = 1.5           # after setting a volume, how long it may take to tell the new one (it often never does)
SETTLE_S = 0.5         # from a new volume to asking what it is
AWAKE_S, AWAKE_WAIT_S = 10.0, 2.0     # awake(): an answer is good this long, and is waited for this long
FLAGS_S = 0.6          # after connecting, how long it may take to say what it can do right now
MAX_NAMES = 60
LOOK_S = 10.0          # waiting for it to wake: a new connection this often, as an open one may not hear of it
RETRY_S = (3.0,) * 20 + (30.0,)     # ... or this long after it couldn't be reached: soon at first, as it refuses now
                       # and then (going to sleep, maybe) and could wake up unseen; the last one from then on
SAID = {"on": "The Apple TV was told to wake up.", "off": "The Apple TV was told to go to sleep.",
        "play": "Play was sent to the TV.", "pause": "Pause was sent to the TV.",
        "next": "Next was sent to the TV.", "previous": "Previous was sent to the TV.",
        "home": "The TV was sent to its home screen.", "back": "Back was sent to the TV."}
ACTIONS = ("on", "off", "open", "play", "pause", "louder", "quieter", "volume", "next", "previous", "home", "back")
QUICK = {"apple_tv"}   # done once it succeeds and he has said his line


class NotDone(Exception):
    """It didn't work; the message goes back to the model. Never with the key in it."""


def _env(name: str) -> str:
    return os.environ.get(name, "").strip()


def wanted() -> bool:
    return bool(_env("APPLE_TV_ID") and _env("APPLE_TV_KEY"))


def _number(given: object) -> int | None:
    try:
        return max(0, min(100, round(float(given))))
    except (TypeError, ValueError, OverflowError):
        return None


def usual_volume() -> int | None:
    """The number the TV shows when it's comfortable to listen to."""
    return _number(_env("APPLE_TV_VOLUME"))


def pick(asked: str, names: list[str]) -> str | None:
    """The app they mean: the same name, else the shortest one with all their words, else the nearest spelling."""
    by = {music._words(n): n for n in reversed(names)}
    want = music._words(asked)
    tries = [want, re.sub(r"^(?:the|my) | (?:app|application|channel)$", "", want)]
    tries += [t.removeprefix("apple ") for t in tries]       # (Apple's own are just "Music", "TV")
    for t in tries:
        if t and t in by:
            return by[t]
    said = set(tries[1].split())
    if not said:
        return None
    holding = [k for k in by if said <= set(k.split())]
    if holding:
        return by[min(holding, key=len)]
    squeezed = {k.replace(" ", ""): n for k, n in by.items()}     # "you tube"
    near = difflib.get_close_matches(tries[1].replace(" ", ""), list(squeezed), n=1, cutoff=0.75)
    return squeezed[near[0]] if near else None


# "Pause the TV" as the speech recognizer writes it down: "paws for TV", "posta TV".
_TV = r"(?:the |a |for |at |to |my |our |this )*(?:apple )?(?:tv|t v|tele|television)"
# Any one word that sounds like it will do ("Paul the TV", "Boswell TV"): p or b, a dark vowel, then an s or "ul".
_NOT_PAUSE = ("basketball|baseball|basement|basic|basically|busy|bus|business|boost|bose|buys|past|password|possible|possibly|"
              "public|pull|bull|full|because")
_PAUSE = re.compile(rf"(?:please |can you |could you )*(?:pause it|pause|(?!(?:{_NOT_PAUSE})\b)[pb][aou]\w{{0,3}}(?:s|z|ce|ul)\w{{0,5}})(?: s)? ?{_TV}(?: please| now)*")
# "Hey Rocky" written down as "here are Rocky's": what comes after it, if that is plainly for the TV.
_HEY = r"(?:(?:hey|he|her|hi|here|hear|are|a|ok|okay|eh|hay|the) ){0,3}rocky ?s? "     # (not "did Rocky ...")
_AFTER_NAME = re.compile(rf"{_HEY}((?:please )?(?:(?:turn|switch) (?:on|off) {_TV}|(?:turn|switch) {_TV} (?:on|off))"
                         r"(?: please| now)*)")


def heard(question: str) -> str:
    """What they said, with a misheard short request for the TV put right. Anything else stays as it is."""
    if not wanted() or len(question) > 60:
        return question
    norm = re.sub(r"[^\w\s]", " ", question.casefold().replace("'", " ").replace("\u2019", " "))
    norm = re.sub(r"\s+", " ", norm).strip()
    after = re.fullmatch(_HEY + "(.+)", norm)
    if _PAUSE.fullmatch(norm) or (after and _PAUSE.fullmatch(after[1])):
        return "Pause the TV."
    if m := _AFTER_NAME.fullmatch(norm):
        return m[1].replace(" t v", " tv").capitalize() + "."
    return question


def _clean(name: object) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[\x00-\x1f\x7f]", " ", str(name))).strip()[:40]


def _library():
    try:
        import pyatv
        return pyatv
    except ImportError:
        raise NotDone("the Apple TV software (pyatv) isn't installed on the computer") from None


async def _scan(seconds: int) -> list:
    return await _library().scan(asyncio.get_running_loop(), timeout=seconds)


def _remote(device):
    """The part of a found device that the iPhone's remote talks to, or None."""
    from pyatv.const import Protocol
    return device.get_service(Protocol.Companion)


class _Ears:
    """What an open connection tells by itself: a new power state, or None when it's gone."""

    def __init__(self) -> None:
        self.heard: asyncio.Queue = asyncio.Queue()

    def powerstate_update(self, old_state, new_state) -> None:
        self.heard.put_nowait(new_state)

    def connection_lost(self, exception) -> None:
        self.heard.put_nowait(None)

    def connection_closed(self) -> None:
        self.heard.put_nowait(None)


class AppleTV:
    def __init__(self, scan=None, count_file: Path | None = None) -> None:
        self.count, self.count_file = None, count_file
        self._awake: tuple | None = None     # (when, awake or not) it was last asked
        self.scan = scan or _scan        # Tests swap it.
        self.lock = threading.Lock()     # one request at a time
        self._asks, self._woke = 0, False          # how many requests so far; whether the last one woke it up
        self.after: threading.Thread | None = None      # sets the usual volume then
        self.apps: dict[str, str] = {}   # name -> bundle id
        self._at: tuple | None = None    # (address, port) where it was last: the port changes when it restarts

    def start(self) -> None:
        """Find it and read its apps in the background, so he knows them and the first request is quick."""
        if wanted():
            threading.Thread(target=self._warm_up, daemon=True, name="appletv").start()

    def _warm_up(self) -> None:
        try:
            print(f"Apple TV: found, {len(self.read_apps())} app(s)")
        except Exception as e:      # whatever it is, he works without the TV and looks again when asked
            print(f"(Apple TV: {e})")

    # ── what the model calls (on a worker thread) ──

    def ability(self, args: dict) -> tuple[str, str]:
        """What happened, for the model, and what he says about it word for word ("": his own words)."""
        action = str(args.get("action") or "")
        if action not in ACTIONS:
            raise NotDone(f"action must be one of {', '.join(ACTIONS)}")
        app = _clean(args.get("app") or "")
        if action == "open" and not app:
            raise NotDone("say which app to open")
        level, now = _number(args.get("level")), _number(args.get("now"))
        if action == "volume" and level is None and now is None:
            raise NotDone("give a level from 0 to 100")
        try:
            steps = max(1, min(MAX_STEPS.get(action, 1), round(float(args.get("steps") or STEPS))))
        except (TypeError, ValueError, OverflowError):
            steps = STEPS
        self._asks += 1
        self._woke = False
        done = self._ask(lambda tv: self._do(tv, action, app, steps, level, now))
        self._awake = None               # (it may just have woken up, or gone to sleep)
        if self._woke and usual_volume() is not None:
            # In the background: he'd fall silent in the middle of his line, waiting for it.
            self.after = threading.Thread(target=self._usual, args=(self._asks,), daemon=True, name="appletv-usual")
            self.after.start()
            done += " You don't know how loud it is now, so name no volume."
        return done if isinstance(done, tuple) else (done, "")

    def read_apps(self) -> list[str]:
        self._ask(self._read_apps)
        return list(self.apps)

    def on_next_wake(self, act, going=lambda: True) -> None:
        """Run `act` once, in the background, the next time it wakes up (its remote, an app on a phone, or Rocky), as
        long as `going()`. Awake already: it has to sleep first. A restart of the brain forgets it."""
        if wanted():
            threading.Thread(target=self._wait_for_wake, args=(act, going), daemon=True, name="appletv-wake").start()

    def _wait_for_wake(self, act, going) -> None:
        try:
            if asyncio.run(AppleTV(self.scan)._next_wake(going)) and going():
                print("Apple TV: it woke up")
                act()
        except Exception as e:
            print(f"(Apple TV: waiting for it to wake: {type(e).__name__}: {e})")

    async def _next_wake(self, going) -> bool:
        from pyatv.const import PowerState
        slept, failed = False, 0
        while going():
            try:
                tv = await asyncio.wait_for(self._connect(), ENOUGH_S)
            except (NotDone, TimeoutError) as e:
                if failed == 2:          # (once or twice is nothing)
                    print(f"(Apple TV: can't see if it wakes, still trying: {e or 'no answer'})")
                self._at = None
                await asyncio.sleep(RETRY_S[min(failed, len(RETRY_S) - 1)])
                failed += 1
                continue
            if failed > 2:
                print("(Apple TV: it answers again)")
            failed = 0
            ears = _Ears()
            try:
                tv.listener = tv.power.listener = ears      # (kept only weakly there)
                state, until = tv.power.power_state, time.monotonic() + LOOK_S
                while state is not None:                    # (None: the connection is gone)
                    if state == PowerState.Off:
                        slept = True
                    elif state == PowerState.On and slept:
                        return True
                    try:
                        state = await asyncio.wait_for(ears.heard.get(), max(0, until - time.monotonic()))
                    except TimeoutError:
                        break
            finally:
                await self._hang_up(tv)
            if state is None:
                await asyncio.sleep(1)
        return False

    def state(self) -> str:
        """on, asleep, or that it can't be told; for the log."""
        async def go(tv) -> str:
            return {"On": "on", "Off": "asleep"}.get(tv.power.power_state.name, "not saying if it's on")
        try:
            return self._ask(go)
        except Exception as e:
            return f"not answering ({e})"

    def awake(self) -> bool | None:
        """Whether it's on: a show may be playing (it doesn't say whether one is). None: can't be told. Quick, or it
        gives up; not on the event loop."""
        if not wanted():
            return None
        if self._awake is None or time.monotonic() - self._awake[0] > AWAKE_S:
            other = AppleTV(self.scan)              # (so it doesn't wait for a request that's going on)
            other._at = self._at

            async def ask() -> bool | None:
                tv = await other._connect()
                try:
                    return {"On": True, "Off": False}.get(tv.power.power_state.name)
                finally:
                    await self._hang_up(tv)
            try:
                got = asyncio.run(asyncio.wait_for(ask(), AWAKE_WAIT_S))
            except Exception:
                got = None
            self._awake = time.monotonic(), got
        return self._awake[1]

    @staticmethod
    def wanted() -> bool:
        return wanted()

    # ── helpers ──

    @staticmethod
    async def _hang_up(tv) -> None:
        if left := tv.close():
            await asyncio.wait(left, timeout=2)

    async def _do(self, tv, action: str, app: str, steps: int, level: int | None, now: int | None) -> str | tuple[str, str]:
        from pyatv.const import PowerState
        asleep = tv.power.power_state == PowerState.Off       # (some versions don't say: then it's Unknown)
        if action == "on":
            await tv.power.turn_on()
            if tv.power.power_state == PowerState.On and not asleep:
                raise NotDone("the Apple TV says it was on already (it was told to wake up anyway). If they didn't clearly "
                              "say to turn it on, they may have said pause: tell them to say \"Rocky, pause TV\" (with the "
                              "TV on, you only hear answers with your name in them)")
            self._woke = True
        elif action == "off":
            await tv.power.turn_off()
        elif action == "open":
            return await self._open(tv, app, asleep)
        elif asleep:
            raise NotDone("the Apple TV is asleep, so there was nothing to do that to. Say that, and offer to wake it")
        elif action == "volume":
            return await self._volume(tv, level, now)
        elif action in ("louder", "quieter"):
            await self._press(tv, steps if action == "louder" else -steps)
            await asyncio.sleep(SETTLE_S)
            print(f"  (Apple TV: after {steps} {action}, it says {round(tv.audio.volume) or 'nothing'})")
            return f"The TV was told to go {steps} step{'s' * (steps > 1)} {action}."
        elif action in ("play", "pause"):
            # The remote's one play/pause button, as apps like YouTube ignore the separate "pause". Which of the two it
            # does is up to what's on, and whoever asks can see that.
            await self._can(tv)
            await tv.remote_control.play_pause()
        else:
            await getattr(tv.remote_control, "menu" if action == "back" else action)()
        return SAID[action]

    @staticmethod
    async def _can(tv) -> set[str]:
        """What it says it can do right now, of play, pause and volume (for the log too: apps differ in it)."""
        from pyatv.const import FeatureName, FeatureState
        names = {"play": FeatureName.Play, "pause": FeatureName.Pause, "volume": FeatureName.SetVolume}
        end = time.monotonic() + FLAGS_S
        while True:
            can = {n for n, f in names.items() if tv.features.in_state(FeatureState.Available, f)}
            if can or time.monotonic() > end:
                print(f"  (Apple TV: right now it offers: {', '.join(sorted(can)) or 'none of play, pause, volume'})")
                return can
            await asyncio.sleep(0.05)

    async def _press(self, tv, steps: int) -> None:
        """Louder (or quieter, below 0) that many times, and count along."""
        press = tv.remote_control.volume_up if steps > 0 else tv.remote_control.volume_down
        for i in range(abs(steps)):
            if i:
                await asyncio.sleep(PRESS_S)
            # (the newer volume calls wait for the new level, which a TV set never tells)
            with warnings.catch_warnings(record=True):      # (which it complains about, in the log, each time)
                await press()
            if (at := self._count()) is not None:
                self._keep(max(0, min(100, at + (1 if steps > 0 else -1))))

    def _count(self) -> int | None:
        """The number the TV shows, as far as he knows: the last one someone told him (or its usual one), and his own
        steps since. Someone who used the remote makes it wrong."""
        if self.count is None and self.count_file is not None:
            try:
                self.count = _number(self.count_file.read_text())
            except (OSError, ValueError):
                pass
        return usual_volume() if self.count is None else self.count

    def _keep(self, count: int) -> None:
        self.count = count
        if self.count_file is not None:
            try:
                self.count_file.parent.mkdir(parents=True, exist_ok=True)
                self.count_file.write_text(str(count))
            except OSError as e:
                print(f"(Apple TV: {e})")

    async def _volume(self, tv, level: int | None, now: int | None) -> tuple[str, str]:
        """To a number. The Apple TV only does that for speakers it controls itself; a TV set takes just louder and
        quieter, so there he counts."""
        if now is not None:
            self._keep(now)
        if level is None:
            return f"You know now that the TV shows {now}.", f"TV at {now}. I remember."
        if "volume" in await self._can(tv):
            return await self._exactly(tv, level)
        at = self._count()
        if at is None:
            raise NotDone("this TV only takes louder and quieter, not a number, and you can't see its number. Say that, "
                          "and that they can say \"Rocky, the TV is at\" and the number it shows now")
        steps = max(-MAX_STEPS["quieter"], min(MAX_STEPS["louder"], level - at))
        await self._press(tv, steps)
        return (f"The TV was told to go from {at} to {at + steps}, by your own count.",
                f"I count TV at {at + steps}." + (" That is as far as I go in one step." if at + steps != level else "")
                + " Other number on screen, say: Rocky, TV is at, and number.")

    async def _exactly(self, tv, level: int, most: int = MAX_STEPS["louder"]) -> tuple[str, str]:
        """Set it, and tell only what it says afterwards."""
        now = await self._level(tv)
        to = min(level, (now or 0) + most)
        if to != now:
            try:
                await asyncio.wait_for(tv.audio.set_volume(to), ECHO_S)
                await asyncio.sleep(SETTLE_S)       # (it may get there in steps)
                now = round(tv.audio.volume)
            except TimeoutError:                    # sent, but it didn't say the new level: a new connection asks for it
                now = await self._look_again()
        print(f"  (Apple TV: volume {to} was asked for; it says {'nothing' if now is None else now})")
        if now is None:
            return f"The TV was told to go to {to}, but it doesn't say where it is.", f"I tell TV {to}. TV not answer. Look at number."
        if now != to:
            return f"The TV was told to go to {to}, but it says {now}.", f"I ask for {to}. TV says {now}."
        return f"The TV says it's at {now}.", f"TV says {now} now." + (
            " That is as far up as I go in one step." if to < level else "")

    async def _look_again(self) -> int | None:
        try:
            tv = await self._connect()
        except NotDone:
            return None
        try:
            return await self._level(tv)
        finally:
            await self._hang_up(tv)

    @staticmethod
    async def _level(tv) -> int | None:
        """What it says its volume is; None (or 0: that's also what it says when it doesn't know) when it doesn't."""
        end = time.monotonic() + FLAGS_S
        while not tv.audio.volume and time.monotonic() < end:       # (it's asked as soon as it offers volume)
            await asyncio.sleep(0.05)
        return round(tv.audio.volume) or None

    def _usual(self, ask: int) -> None:
        """In the background, unless they ask for something else meanwhile."""
        async def go() -> None:
            await asyncio.sleep(WAKE_S)
            if self._asks != ask:
                return
            other = AppleTV(self.scan)          # (so the next request doesn't wait for this)
            other._at = self._at
            tv = await other._connect()
            try:
                await other._woken(tv, lambda: self._asks == ask)
            finally:
                await self._hang_up(tv)
        try:
            asyncio.run(asyncio.wait_for(go(), ENOUGH_S))
        except Exception as e:
            print(f"(Apple TV: its usual volume: {type(e).__name__}: {e})")

    async def _woken(self, tv, newest) -> None:
        """He just woke it: to its usual volume, if it takes a number. If not, it's left as it is: a TV set comes on as
        loud as it went off, and steps by count could make it loud all of a sudden."""
        if (usual := usual_volume()) is None:
            return
        if "volume" in await self._can(tv) and await self._level(tv) is not None and newest():
            await self._exactly(tv, usual, 100)

    async def _open(self, tv, app: str, asleep: bool) -> str:
        name = pick(app, list(self.apps))
        if name is None:         # not read yet, or they just installed it
            await self._read_apps(tv)
            name = pick(app, list(self.apps))
        if name is None:
            have = ", ".join(list(self.apps)[:12])
            raise NotDone(f"there is no app like \"{app}\" on the Apple TV. " + (f"It has: {have}. " if have else "")
                          + "Say that, short")
        await tv.power.turn_on()      # (harmless when it's awake)
        if asleep:
            await asyncio.sleep(WAKE_S)
            self._woke = True
        await tv.apps.launch_app(self.apps[name])
        return f"The TV was told to open {name}. What plays in it, they pick themselves."

    async def _read_apps(self, tv) -> None:
        found = {}
        for a in await tv.apps.app_list():
            if (name := _clean(a.name)) and len(found) < MAX_NAMES:
                found.setdefault(name, a.identifier)
        self.apps = found

    def _ask(self, do):
        """Connect, do it, hang up. A connection kept open goes dead unnoticed while the Apple TV sleeps."""
        if not wanted():
            raise NotDone("no Apple TV is set up")
        _library()
        with self.lock:
            try:
                return asyncio.run(asyncio.wait_for(self._once(do), ENOUGH_S))
            except TimeoutError:
                self._at = None
                raise NotDone("the Apple TV didn't answer in time, so you don't know if it worked. Say that") from None

    async def _once(self, do):
        tv = await self._connect()
        try:
            return await do(tv)
        except NotDone:
            raise
        except Exception as e:       # (its own errors name the problem, not the key)
            print(f"(Apple TV: {type(e).__name__}: {e})")
            self._at = None
            raise NotDone("the Apple TV wouldn't do that right now. Say that, short") from e
        finally:
            await self._hang_up(tv)

    async def _connect(self):
        """Where it was last, else look for it. Only connecting is tried twice, so nothing is ever pressed twice."""
        from pyatv import conf, connect, exceptions
        from pyatv.const import Protocol
        for known in ((True, False) if self._at else (False,)):
            if not known:
                self._at = await self._find()
            address, port = self._at
            config = conf.AppleTV(address, "Apple TV")
            config.add_service(conf.ManualService(_env("APPLE_TV_ID"), Protocol.Companion, port, {},
                                                  credentials=_env("APPLE_TV_KEY")))
            try:
                return await connect(config, asyncio.get_running_loop())
            except exceptions.AuthenticationError:
                raise NotDone("the Apple TV doesn't accept this computer any more. Say it has to be paired again: "
                              "python -m brain.appletv setup") from None
            except Exception as e:      # (pyatv has no error of its own that covers the others)
                why = f": {e}" if isinstance(e, exceptions.ProtocolError) else ""     # (names the step, never the key)
                print(f"(Apple TV: connecting: {type(e).__name__}{why})")
        self._at = None
        raise NotDone("the Apple TV didn't let you connect. Say that, short")

    async def _find(self) -> tuple:
        for device in await self.scan(SCAN_S):
            if _env("APPLE_TV_ID") in device.all_identifiers and (service := _remote(device)) is not None:
                return device.address, service.port
        raise NotDone("the Apple TV isn't on the home WiFi right now, or this computer isn't. Say that")


controller = AppleTV(count_file=Path(os.environ.get("DESK_ROBOT_CACHE", Path.home() / ".cache" / "desk-robot"))
                     / "tv-volume")


def tools(c: AppleTV | None = None) -> list[dict]:
    """What the model sees; nothing until it's paired."""
    if not wanted():
        return []
    names = list((c or controller).apps)
    have = ("It has these apps: " + "; ".join(names) + ". They may have added one since: asked for another, try it "
            "anyway. ") if names else ""
    return [{"type": "function", "function": {
        "name": "apple_tv",
        "description": "Your remote for their Apple TV: wake it or put it to sleep, open an app (Netflix, YouTube, "
                       "Spotify...), play, pause, louder, quieter, a volume number. Use it when someone asks you, right now, to do "
                       "something with the TV or what is on it. You can do this yourself: it needs no computer and no "
                       "switch. " + have + "You can open an app, but not pick a film, a video or a song in it: say so "
                       "if they ask for one, and offer to open the app. Music with no word about the TV is for the "
                       "speaker, not for this, and so is \"louder\" or \"pause\" when it's the music they mean; but when they say TV, it's always this. Your "
                       "own voice is not this either. A command is sent, never sure to have worked, so don't say it "
                       "did. Say one short line as you call it, but nothing before volume: "
                       "your line for that comes by itself. Never say something is done, set or noted for the TV, "
                       "a volume number too, without calling this in the same answer. Nothing here can do harm, so when "
                       "it's likely what they want (also when it sounds misheard), do it and don't ask first; if you did "
                       "ask and they say yes, call it then. A volume with no word on what it's for, when you were just "
                       "talking about the TV, is the TV's.",
        "parameters": {"type": "object", "properties": {
            "action": {"type": "string", "enum": list(ACTIONS)},
            "app": {"type": "string", "description": "with open: the app's name"},
            "steps": {"type": "number", "description": "with louder or quieter: how many numbers on the TV. \"A bit\": 3, "
                      f"plain: leave out ({STEPS}), \"a lot\": 12, \"10 louder\": 10. At most {MAX_STEPS['louder']} up and "
                      f"{MAX_STEPS['quieter']} down at once"},
            "level": {"type": "number", "description": "with volume, when they name the number it should be at: 0-100. "
                      "If only the number it shows now, leave this out"},
            "now": {"type": "number", "description": "with volume, only when they tell you the number the TV shows right "
                    "now (\"the TV is at 12\")"}},
            "required": ["action"]}}}]


# ── Setting it up (python -m brain.appletv) ──────────────────────────────────

async def _pair(device, ask) -> str:
    """The key for this computer. The Apple TV shows a code; `ask` gets it from whoever sees the screen."""
    from pyatv import pair
    from pyatv.const import Protocol
    pairing = await pair(device, Protocol.Companion, asyncio.get_running_loop(), name="Desk robot")
    try:
        await pairing.begin()
        code = (await asyncio.to_thread(ask, "The code on the TV: ")).strip()
        if not re.fullmatch(r"\d{4}", code):
            raise NotDone("That isn't a code of four digits. Nothing saved; start again.")
        pairing.pin(int(code))
        await pairing.finish()
        if not pairing.has_paired or not pairing.service.credentials:
            raise NotDone("The Apple TV didn't accept that. Nothing saved; start again.")
        return pairing.service.credentials
    except NotDone:
        raise
    except Exception as e:
        raise NotDone(f"Pairing didn't work ({type(e).__name__}). Nothing saved. Is the code right, and does the "
                      "Apple TV allow it (Settings > AirPlay and HomeKit > Allow Access)?") from None
    finally:
        await pairing.close()


async def _setup(scan, ask) -> dict[str, str]:
    from pyatv.const import DeviceModel, PairingRequirement
    print("Looking for the Apple TV. It has to be awake, on the same WiFi.")
    other = (DeviceModel.HomePod, DeviceModel.HomePodMini, DeviceModel.HomePodGen2)
    found = [d for d in await scan(SETUP_SCAN_S) if (s := _remote(d)) is not None and d.device_info.model not in other
             and s.pairing != PairingRequirement.Unsupported]
    if not found:
        raise NotDone("No Apple TV found. Is it awake and on the same WiFi, and may Terminal use the local network "
                      "(System Settings > Privacy & Security > Local Network)?")
    device = found[0]
    if len(found) > 1:
        for i, d in enumerate(found, 1):
            print(f"  {i}. {_clean(d.name)}")
        answer = (await asyncio.to_thread(ask, "Which one? Its number: ")).strip()
        if not answer.isdecimal() or not 1 <= int(answer) <= len(found):
            raise NotDone("That isn't one of them. Nothing saved; start again.")
        device = found[int(answer) - 1]
    if _remote(device).pairing == PairingRequirement.Disabled:
        raise NotDone("The Apple TV doesn't allow it yet. On the TV: Settings > AirPlay and HomeKit > Allow Access > "
                      "Anyone on the Same Network. Then start again.")
    if not device.identifier:
        raise NotDone("The Apple TV didn't say which one it is. Try again in a minute.")
    print(f"Found {_clean(device.name)}. Look at the TV: it shows a code.")
    return {"APPLE_TV_ID": device.identifier, "APPLE_TV_KEY": await _pair(device, ask)}


def setup(scan=_scan, ask=input, file=None) -> bool:
    from . import home      # (which uses this file)
    _library()
    given = asyncio.run(_setup(scan, ask))
    home.save_env(given, file or home.ENV_FILE)
    os.environ.update(given)
    print("Paired, and saved in server/.env. Rocky uses it after a restart.")
    return check()


def check() -> bool:
    """Print what he can see. Changes nothing on the TV."""
    if not wanted():
        print("No Apple TV is paired yet: python -m brain.appletv setup")
        return False
    names = controller.read_apps()
    print(f"The Apple TV answers. Apps: {', '.join(names) or 'none listed'}")
    return bool(names)


def _main(args: list[str]) -> bool:
    from . import config  # noqa: F401  (reads server/.env)
    try:
        if not args:
            return check()
        if args[0] == "setup":
            return setup()
        if args[0] not in ACTIONS:
            print(__doc__)
            return False
        print(controller.ability({"action": args[0], "app": " ".join(args[1:]), "steps": (args[1:] or [None])[0],
                                  "level": (args[1:] or [None])[0]})[0])
        if controller.after is not None:
            controller.after.join(ENOUGH_S)
        return True
    except NotDone as e:
        print(e)
        return False


if __name__ == "__main__":
    sys.exit(0 if _main(sys.argv[1:]) else 1)
