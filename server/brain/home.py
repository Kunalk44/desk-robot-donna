"""Making the place cozy when you ask: "Rocky, I'm home, can we make it nice and cozy?" (any wording), and "good
night, Rocky", which turns it all off.

Cozy: the lights go to their cozy look, the heating or cooling goes on if it's cold or hot outside, and a jazz
favorite starts on the Sonos (music.py). Each part runs by itself: one that fails doesn't stop the others, and he says
which one it was.

- Heating and cooling: SwitchBot's cloud API runs the scenes made in the SwitchBot app, by name (SCENES). They go out
  over infrared, one way: SwitchBot says it sent them, nobody can say the unit heard. So each is sent twice.
- Lights: Govee's cloud API can't run the app's Tap-to-Run ones. It can put a light on one of its saved DIY effects,
  so each light gets the one named GOVEE_COZY..., or plain orange if it has none, at BRIGHTNESS %. Without a Govee key,
  lan_lights.py does it with a shortcut or over the home WiFi instead.

Off until its keys are in server/.env. `python -m brain.home setup` asks for them (nothing shows as you paste), tries
them, and saves them:
    SWITCHBOT_TOKEN, SWITCHBOT_SECRET    GOVEE_API_KEY
Optional there: COZY_MUSIC (a Sonos favorite's name; default "jazz"), COZY_VOLUME (default 30), GOVEE_COZY.

    python -m brain.home          what he can see and would use; changes nothing
    python -m brain.home cozy     do it now (also: lights, climate, music, off)

Who may: turning things on (cozy, a light, normal heat) anyone who says his name; turning things off takes someone who lives here:
by voice, by their face in view or seen just before, or saying who they are in a voice like theirs (main.py decides).
"""

from __future__ import annotations

import base64
import concurrent.futures
import getpass
import hashlib
import hmac
import http.client
import json
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import NamedTuple

from . import appletv, lan_lights, music, weather

ENV_FILE = Path(__file__).resolve().parent.parent / ".env"
SWITCHBOT = "https://api.switch-bot.com/v1.1"
GOVEE = "https://openapi.api.govee.com/router/api/v1"
TIMEOUT_S = 6.0
ENOUGH_S = 12.0          # he waits this long for all of it, then says what's still going
NO_ANSWER = (OSError, ValueError, http.client.HTTPException)     # (the last: an answer cut off or garbled)
AGAIN_S = 4.0            # the second infrared command comes this long after the first
TV_SHORTCUT_S = 25.0     # the shortcut for when the TV goes on may switch the lights off, wait, and switch them on
TV_WAIT_S = 72 * 3600.0  # how long he waits for the TV to go on
KEEP_S = 60 * 60.0       # the lists of scenes and lights are read again after this long
SCENES = {"boost": "Rocky Heat Boost", "heat": "Rocky Heat", "cool": "Rocky Cool", "off": "Rocky All Off"}
# What those scenes set (degrees C and mode), so "a bit warmer" knows where it starts. Change both together.
SCENE_SETS = {"boost": (23, "heat"), "heat": (22, "heat"), "cool": (24, "cool")}
FREEZING_F, COLD_F, HOT_F = 32, 60, 78     # outside: below = boost, up to = heat, above = cool, between = leave it
BRIGHTNESS = 40
ORANGE = 0xFF7F00
PARTS = ("lights", "climate", "music")
KEYS = ("SWITCHBOT_TOKEN", "SWITCHBOT_SECRET", "GOVEE_API_KEY")


class NotDone(Exception):
    """It didn't work; the message is for him to tell, never with a key in it."""


def _env(name: str, default: str = "") -> str:
    return os.environ.get(name, "").strip() or default


def _request(url: str, headers: dict, body: dict | None = None, post: bool = False) -> dict:
    """One JSON request. Tests swap it."""
    import ssl
    try:
        import certifi     # Python.org builds on macOS have no system roots
        ctx = ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        ctx = None
    data = json.dumps(body or {}).encode() if post else None
    req = urllib.request.Request(url, data, {"Content-Type": "application/json", "User-Agent": "desk-robot", **headers})
    with urllib.request.urlopen(req, timeout=TIMEOUT_S, context=ctx) as r:
        out = json.loads(r.read())
    if not isinstance(out, dict):
        raise ValueError("not an object")
    return out


class SwitchBot:
    def __init__(self, fetch=None) -> None:
        self.fetch = fetch or (lambda *a, **k: _request(*a, **k))
        self._scenes: dict[str, str] = {}
        self._at = 0.0

    @staticmethod
    def ready() -> bool:
        return bool(_env("SWITCHBOT_TOKEN") and _env("SWITCHBOT_SECRET"))

    def _call(self, path: str, post: bool = False, body: dict | None = None) -> object:
        token, t, nonce = _env("SWITCHBOT_TOKEN"), str(int(time.time() * 1000)), str(uuid.uuid4())
        sign = hmac.new(_env("SWITCHBOT_SECRET").encode(), f"{token}{t}{nonce}".encode(), hashlib.sha256).digest()
        headers = {"Authorization": token, "sign": base64.b64encode(sign).decode(), "t": t, "nonce": nonce}
        try:
            out = self.fetch(SWITCHBOT + path, headers, body, post=post)
        except urllib.error.HTTPError as e:
            raise NotDone("SwitchBot doesn't accept the key" if e.code in (401, 403) else
                          f"SwitchBot had a problem ({e.code})") from None
        except NO_ANSWER:
            raise NotDone("SwitchBot didn't answer") from None
        code = out.get("statusCode")
        if code != 100:
            raise NotDone({161: "the SwitchBot device is offline", 171: "the SwitchBot hub is offline",
                           401: "SwitchBot doesn't accept the key"}.get(code, f"SwitchBot refused ({code})"))
        return out.get("body")

    def scenes(self, fresh: bool = False) -> dict[str, str]:
        """{name in lower case: id} of the app's manual scenes."""
        if fresh or not self._scenes or time.monotonic() - self._at > KEEP_S:
            body = self._call("/scenes")
            self._scenes = {str(s["sceneName"]).strip().casefold(): str(s["sceneId"]) for s in body or []
                            if isinstance(s, dict) and s.get("sceneName") and s.get("sceneId")}
            self._at = time.monotonic()
        return self._scenes

    def run(self, name: str) -> None:
        key = name.casefold()
        scene = self.scenes().get(key) or self.scenes(fresh=True).get(key)
        if not scene:
            raise NotDone(f"there is no SwitchBot scene called {name}")
        try:
            self._call(f"/scenes/{scene}/execute", post=True)
        except NotDone:
            self._scenes = {}        # made again in the app, it has another id: look next time
            raise


class Govee:
    def __init__(self, fetch=None, key: str = "GOVEE_API_KEY") -> None:
        self.key = key          # the setting its key is in
        self.fetch = fetch or (lambda *a, **k: _request(*a, **k))
        self._lights: list[dict] = []
        self._at = 0.0
        self.settle = 1.0       # s before asking a light how it is

    def ready(self) -> bool:
        return bool(_env(self.key))

    def _call(self, path: str, payload: dict | None = None) -> dict:
        body = None if payload is None else {"requestId": str(uuid.uuid4()), "payload": payload}
        try:
            out = self.fetch(GOVEE + path, {"Govee-API-Key": _env(self.key)}, body, post=body is not None)
        except urllib.error.HTTPError as e:
            raise NotDone("Govee doesn't accept the key" if e.code in (401, 403) else
                          "Govee says too many requests, try in a minute" if e.code == 429 else
                          f"Govee had a problem ({e.code})") from None
        except NO_ANSWER:
            raise NotDone("Govee didn't answer") from None
        if out.get("code", 200) != 200:
            raise NotDone(f"Govee refused ({out.get('code')})")
        return out

    def lights(self, fresh: bool = False) -> list[dict]:
        """Each light: name, sku, device, look (the capability for its cozy effect, or None) and effect (its name)."""
        if not fresh and self._lights and time.monotonic() - self._at < KEEP_S:
            return self._lights
        found = []
        for d in self._call("/user/devices").get("data") or []:
            can = {c.get("instance") for c in d.get("capabilities") or []}
            # (its groups are listed as devices too, with a word for a model: their lights are here already)
            if not re.match(r"H\w*\d", str(d.get("sku"))) or not {"powerSwitch", "colorRgb"} <= can:
                continue
            light = {"name": str(d.get("deviceName") or "a light")[:40], "sku": d["sku"], "device": d["device"]}
            light["look"], light["effect"] = self._cozy(light)
            found.append(light)
        self._lights, self._at = found, time.monotonic()
        return found

    def _cozy(self, light: dict) -> tuple[dict | None, str]:
        want = _env("GOVEE_COZY", "cozy embers").casefold()
        try:
            got = self._call("/device/diy-scenes", {"sku": light["sku"], "device": light["device"]})
        except NotDone as e:
            if "key" in str(e) or "answer" in str(e) or "many" in str(e):
                raise                # not about this light: don't settle for orange
            return None, ""
        for c in (got.get("payload") or {}).get("capabilities") or []:
            for o in (c.get("parameters") or {}).get("options") or []:
                if str(o.get("name")).strip().casefold().startswith(want):
                    return {"type": c["type"], "instance": c["instance"], "value": o["value"]}, str(o["name"])
        return None, ""

    def _set(self, light: dict, kind: str, instance: str, value) -> None:
        self._call("/device/control", {"sku": light["sku"], "device": light["device"], "capability": {
            "type": kind if kind.startswith("devices.") else f"devices.capabilities.{kind}",
            "instance": instance, "value": value}})

    def _online(self, light: dict) -> bool:
        """Govee takes commands for a light that isn't there without a word. Only a clear "offline" counts."""
        try:
            got = self._call("/device/state", {"sku": light["sku"], "device": light["device"]})
        except NotDone:
            return True
        return not any(c.get("instance") == "online" and (c.get("state") or {}).get("value") is False
                       for c in (got.get("payload") or {}).get("capabilities") or [])

    def state(self, light: dict) -> dict:
        """{instance: value}: powerSwitch, brightness, colorRgb, online..."""
        got = self._call("/device/state", {"sku": light["sku"], "device": light["device"]})
        return {c.get("instance"): (c.get("state") or {}).get("value")
                for c in (got.get("payload") or {}).get("capabilities") or []}

    def switch(self, light: dict, on: bool, newest=lambda: True) -> None:
        steps = [("on_off", "powerSwitch", int(on))]
        if on:
            look = light["look"]
            steps += [(look["type"], look["instance"], look["value"]) if look else ("color_setting", "colorRgb", ORANGE),
                      ("range", "brightness", BRIGHTNESS)]
        for step in steps:
            if not newest():
                raise NotDone("they asked for something else meanwhile")
            self._set(light, *step)
        time.sleep(self.settle)
        if not self._online(light):
            raise NotDone(f"{light['name']} is offline")

    def all(self, on: bool, newest=lambda: True) -> str:
        lights = self.lights()
        if not lights:
            raise NotDone("Govee lists no lights")
        bad = []
        with concurrent.futures.ThreadPoolExecutor(len(lights)) as pool:
            for light, job in [(l, pool.submit(self.switch, l, on, newest)) for l in lights]:
                try:
                    job.result()
                except NotDone as e:
                    bad.append(str(e) if light["name"] in str(e) else f"{light['name']}: {e}")
        if bad:
            self._lights = []
            rest = len(lights) - len(bad)
            raise NotDone("; ".join(bad) + (f" (the other {'light' if rest == 1 else 'lights'} worked)" if rest else ""))
        return "the lights are cozy" if on else "the lights are off"


class Result(NamedTuple):
    good: dict[str, str]     # what worked: {part: what happened}
    bad: list[str]           # "part: why not"
    going: list[str]         # parts not finished when he stopped waiting


class Home:
    def __init__(self, switchbot: SwitchBot | None = None, govee: Govee | None = None, sonos=None,
                 nearby: lan_lights.Lights | None = None, tv=None, tv_file: Path | None = None) -> None:
        self.tv, self.tv_file, self.tv_check = tv or appletv.controller, tv_file, 20.0
        self._lights_busy = threading.Lock()
        self.nearby = nearby or lan_lights.Lights()      # the lights without a key
        self.switchbot, self.govee = switchbot or SwitchBot(), govee or Govee()
        self.sonos = sonos or music.controller
        self.lock = threading.Lock()
        self.turn = 0            # counts the questions
        self.on_scene = lambda which: None       # told which scene went out (devices.py)
        self.may = False         # whether whoever is asking now may (main.py, with each question)
        self.everyday = False    # or may at least have what's harmless: cozy, lights on, normal heat, for anyone who calls him
        self.guest = False       # he knows who it is, and they don't live here
        self.only_on = False     # they asked to turn something on, now or just before: nothing goes off (new_turn)
        self._on_until = 0.0
        self._used = True        # once per question: a model that repeats itself doesn't
        self._asks = dict.fromkeys(PARTS, 0)     # which request is the newest for each part: an older one that is
                                                 # still going (or its second infrared command) stops there

    def wanted(self) -> bool:
        return self.switchbot.ready() or self.govee.ready()

    def has_lights(self) -> bool:
        return self.govee.ready() or lan_lights.enabled()

    def new_turn(self, may: bool, guest: bool = False, said: str = "", everyday: bool = False) -> None:
        with self.lock:
            self.everyday = everyday
            now, said = time.monotonic(), said.lower()
            on, off = _TURN_ON.search(said) is not None, _TURN_OFF.search(said) is not None
            if on and not off:
                self._on_until = now + ON_S
            elif _DONE.search(said):
                self._on_until = 0.0
            self.only_on = now < self._on_until
            self.may, self.guest, self._used = may, guest, False
            self.turn += 1

    def _ticket(self, part: str):
        """Take over that part: returns whether this is still the newest request for it."""
        with self.lock:
            self._asks[part] += 1
            mine = self._asks[part]
        return lambda: self._asks[part] == mine

    # ── the parts ──
    def _outside(self) -> float:
        """Degrees F outside, at the town set for his clock."""
        place = weather._home_place()
        if place is None:
            raise NotDone("no town is set for the weather, so you don't know if it's cold")
        try:
            t = float(weather._forecast(place[1], place[2])["current"]["temperature_2m"])
        except (*NO_ANSWER, KeyError, TypeError):
            raise NotDone("the weather service didn't answer, so you don't know if it's cold outside; they can ask "
                          "for heat or cooling by name") from None
        return t * 9 / 5 + 32 if weather._home.get("units") == "c" else t

    def climate(self, mode: str = "", newest=None) -> str:
        newest = newest or self._ticket("climate")
        if not self.switchbot.ready():
            raise NotDone("SwitchBot isn't set up")
        if mode == "off":
            scene, said, why = "off", "off command sent to the heating and cooling", "asked"
        elif mode == "cool":
            scene, said, why = "cool", "cooling command sent", "asked for cooling"
        else:
            try:
                f = self._outside()
            except NotDone:
                if mode != "heat":
                    raise
                f = None
            why = "no weather, asked for heat" if f is None else f"{round(f)} F outside"
            if f is None:
                f = COLD_F
            if mode != "heat" and COLD_F < f <= HOT_F:
                return f"it's a mild {round(f)} F outside, so the heating and cooling were left as they are"
            scene = "boost" if f < FREEZING_F else "heat" if mode == "heat" or f <= COLD_F else "cool"
            said = "cooling command sent" if scene == "cool" else "heat command sent"
        if not newest():
            raise NotDone("they asked for something else meanwhile")
        print(f"home: heating: scene {SCENES[scene]} ({why})")
        self.switchbot.run(SCENES[scene])
        self.on_scene(scene)
        threading.Thread(target=self._again, args=(SCENES[scene], newest), daemon=True, name="home-again").start()
        return said

    def _again(self, scene: str, newest) -> None:
        """Infrared sometimes doesn't reach a unit the first time."""
        time.sleep(AGAIN_S)
        if not newest():
            return
        try:
            self.switchbot.run(scene)
        except NotDone as e:
            print(f"(home: the second {scene}: {e})")

    def lights(self, on: bool = True, newest=lambda: True) -> str:
        with self._lights_busy:
            return self._lights(on, newest)

    def _lights(self, on: bool, newest) -> str:
        if self.govee.ready():
            return self.govee.all(on, newest)
        if not lan_lights.enabled():
            raise NotDone("Govee isn't set up")
        try:
            return self.nearby.all(on, newest)
        except lan_lights.LanError as e:
            raise NotDone(str(e)) from None

    def music(self) -> str:
        try:
            level = int(_env("COZY_VOLUME", "30"))
        except ValueError:
            level = 30
        name = _env("COZY_MUSIC", "jazz")
        try:
            return self.sonos.play_if_quiet(name, volume=max(5, min(music.MAX_VOLUME, level)))
        except music.Busy:
            return "music was already playing, so it was left alone"
        except music.NoSuchFavorite:
            raise NotDone(f"no Sonos Favorite matches \"{name}\"") from None
        except music.NotDone:
            raise NotDone("the Sonos didn't play") from None

    def _pause(self) -> str:
        try:
            return "the music is paused" if self.sonos.pause_if_playing() else "no music was on"
        except music.NotDone:
            raise NotDone("the Sonos didn't answer, so you don't know if music is on") from None

    # ── all of it ──
    @staticmethod
    def _run(jobs: dict, bad: list[str]) -> Result:
        """Do them side by side, and wait ENOUGH_S at most: one that takes longer goes on by itself."""
        if not jobs:
            return Result({}, bad or ["all of it: that isn't set up"], [])
        good, bad, going = {}, list(bad), []
        pool = concurrent.futures.ThreadPoolExecutor(len(jobs))
        futures = {n: pool.submit(fn) for n, fn in jobs.items()}
        pool.shutdown(wait=False)
        concurrent.futures.wait(futures.values(), timeout=ENOUGH_S)
        for name, job in futures.items():
            if not job.done():
                going.append(name)
                job.add_done_callback(lambda j, n=name: print(f"home: {n}, late: {j.exception() or j.result()}"))
                continue
            try:
                good[name] = job.result()
            except NotDone as e:
                bad.append(f"{name}: {e}")
            except Exception as e:      # a surprise in one part: the others still count
                print(f"(home: {name}: {type(e).__name__}: {e})")
                bad.append(f"{name}: something broke")
        print(f"home: {'; '.join(good.values()) or 'nothing done'}" + (f" | NOT done: {'; '.join(bad)}" if bad else "")
              + (f" | still going: {', '.join(going)}" if going else ""))
        return Result(good, bad, going)

    def cozy(self, parts=PARTS, mode: str = "") -> Result:
        jobs, newest = {}, {p: self._ticket(p) for p in parts}
        self._then_tv(newest.get("lights"))
        if "lights" in parts:
            jobs["lights"] = lambda: self.lights(True, newest["lights"])
        if "climate" in parts:
            jobs["heating"] = lambda: self.climate(mode, newest["climate"])
        if "music" in parts and self.sonos.wanted():
            jobs["music"] = self.music
        return self._run(jobs, self._missing(parts, jobs))

    def off(self, parts=PARTS) -> Result:
        jobs, newest = {}, {p: self._ticket(p) for p in parts}
        self._then_tv(newest.get("lights"))
        if "lights" in parts and self.has_lights():
            jobs["lights"] = lambda: self.lights(False, newest["lights"])
        if "climate" in parts and self.switchbot.ready():
            jobs["heating"] = lambda: self.climate("off", newest["climate"])
        if "music" in parts and self.sonos.wanted():
            jobs["music"] = self._pause
        return self._run(jobs, self._missing(parts, jobs))

    def _then_tv(self, newest, since: float | None = None) -> None:
        """Lights behind the TV that follow its picture don't any more once they were cozy or off. If there's a shortcut
        that brings that back (TV_WAKE_SHORTCUT), it runs when the Apple TV next wakes up, once, unless something else is
        asked of the lights by then. On already: not before it has slept. Called before the lights are done, so a TV that
        goes on meanwhile counts too."""
        name = _env("TV_WAKE_SHORTCUT")
        if newest is None or not name or not lan_lights.enabled() or not self.tv.wanted():
            return
        since = since or time.time()
        self._remember(since)
        self.tv.on_next_wake(lambda: self._tv_woke(name, newest),
                             lambda: newest() and time.time() - since < TV_WAIT_S)

    def _tv_woke(self, name: str, newest) -> None:
        # One at a time with lights(): asked for cozy while this runs, cozy comes after it and stays.
        with self._lights_busy:
            if not newest():
                return
            self.nearby.lan.stop_glow()       # (the lamp may follow the picture too)
            code, _, err = self.nearby.run(["shortcuts", "run", name], TV_SHORTCUT_S)
            if newest():
                self._remember(None)
        print(f"home: the TV is on: ran the shortcut {name}" if code == 0 else
              f"(home: the TV is on, but the shortcut {name} "
              + ("isn't done; macOS may be asking about it on the Mac's screen)" if code is None else
                 f"failed: {err.strip()[:120]})"))
        time.sleep(self.tv_check)
        print(f"home: {round(self.tv_check)} s after that, the Apple TV is {self.tv.state()}")

    def _remember(self, since: float | None) -> None:
        """That he's waiting for the TV, for after a restart."""
        if self.tv_file is None:
            return
        try:
            if since is None:
                self.tv_file.unlink(missing_ok=True)
            else:
                self.tv_file.parent.mkdir(parents=True, exist_ok=True)
                self.tv_file.write_text(str(since))
        except OSError as e:
            print(f"(home: {e})")

    def resume(self) -> None:
        """At the start: still waiting for the TV, from before?"""
        try:
            since = float(self.tv_file.read_text())
        except (OSError, ValueError, AttributeError):
            return
        if 0 <= time.time() - since < TV_WAIT_S:
            self._then_tv(self._ticket("lights"), since)

    @staticmethod
    def _missing(parts, jobs: dict) -> list[str]:
        """Parts they asked for by name that aren't set up. ("Everything" is everything there is.)"""
        if set(parts) == set(PARTS):
            return []
        return [f"{n}: that isn't set up" for p, n in zip(PARTS, ("lights", "heating", "music"))
                if p in parts and n not in jobs]

    def ability(self, args: dict) -> tuple[str, str]:
        """What the model calls (on a worker thread). Returns what happened, for the model, and what he says about it,
        word for word ("": the model finds the words)."""
        with self.lock:
            if self.only_on and args.get("action") == "off":
                return NOT_OFF, LINES["on"]
            if not self.may and not (self.everyday and args.get("action") == "cozy"):
                return ("Nothing done: you only do this for the crew who live here, and you can't tell that this is one "
                        "of them."), LINES["guest" if self.guest else "who"]
            if self._used:
                return "You did that already for this question. Just say your line.", ""
            self._used = True
        action, only = str(args.get("action") or ""), args.get("only")
        if action not in ("cozy", "off"):
            return "Nothing done: action must be cozy or off.", ""
        if isinstance(only, str):
            only = [only]
        only = [str(o) for o in only or []]
        mode = next((o for o in only if o in ("heat", "cool")), "")
        parts = {"climate" if o in ("heat", "cool") else o for o in only} & set(PARTS) or set(PARTS)
        result = self.off(parts) if action == "off" else self.cozy(parts, mode)
        good, bad, going = result
        out = f"Done: {'; '.join(good.values())}. " if good else "" if going else "Nothing worked. "
        if bad:
            out += f"NOT done, and you must say so: {'; '.join(bad)}. "
        if going:
            out += f"STILL GOING, so you don't know yet, and you must say so: {', '.join(going)}. "
        line = short_line(result, action == "off")
        return out + (f"Tell them just this: \"{line}\" Heating commands go one way: sent, never sure to be running."), line


# "Turn on ..." never ends in something going off, however the rest of it was written down ("turn on closing mode" once
# switched the whole house off), and neither does a "yes" soon after it: only words for off do.
ON_S = 120.0
_TURN_ON = re.compile(r"\b(?:turn|turns|turned|switch|put|start|activate)\b(?: \w+){0,4}? on\b|\b(?:start|activate)\b")
_TURN_OFF = re.compile(r"\b(?:off|shut|stop|kill)\b")
_DONE = re.compile(r"\b(?:off|out|shut|stop|kill|leaving|leave|bed|sleep|night|bye|goodbye|undo|cancel)\b|[\u0900-\u097f\u0a00-\u0a7f]")
NOT_OFF = ("Nothing done, and nothing may go off: they asked to turn something ON, and you likely misheard what. Don't offer to "
           "turn anything off. If they say it was cozy mode, call home with action cozy.")


# ── What you say, without the model ─────────────────────────────────────────

_CALL = r"(?:(?:hey|hi|ok|okay|alright|hello|and|well|so) )*"
_HOME = re.compile(r"\b(?:i ?'?m|i am|we ?'?re|we are) (?:back |finally |now )?home\b|\b(?:got|came|back) home\b|"
                   r"\bco[zs]e?y\b")
_NIGHT = re.compile(rf"{_CALL}(?:rocky )?{_CALL}(?:good ?night)(?: (?:rocky|buddy|my friend|everyone|sleep well|"
                    r"see you tomorrow|time for bed|(?:i ?'?m|we ?'?re) going to (?:bed|sleep)|"
                    r"(?:please )?(?:turn|switch|shut) (?:it|everything|all|the lights?)(?: all)? off|"
                    r"(?:please )?(?:turn|switch|shut) off (?:everything|it all|the lights?)))*(?: please)?")


def calls_him(norm: str) -> bool:
    """"Rocky, I'm home" and "good night, Rocky" count as calling him, without the "hey": only those, and only with
    his name first or last. `norm`: ears.normalize'd."""
    words = norm.split()
    named = bool(re.match(rf"{_CALL}rocky\b", norm)) or words[-1:] == ["rocky"]
    return named and len(words) <= 25 and bool(_HOME.search(norm) or _NIGHT.fullmatch(norm))


_PART = r"(?:lights?|lamps?|heat|heating|heater|ac|air conditioning|everything|it all)"
_ASKS = re.compile(rf"\b(?:turn|switch|shut|put|start)\b(?: \w+){{0,3}} {_PART}\b|"
                   rf"\b{_PART} (?:on|off)\b|\bmake (?:it|this|us|the|my|our)\b(?: \w+){{0,3}} (?:warm|warmer|cool|cooler|comfortable|nice)\b|"
                   r"\b(?:cold|freezing|chilly|hot) in here\b|\bgood ?night$|\b(?:going|off) to (?:bed|sleep)\b")
_NOT_ASKING = re.compile(r"\b(?:stor(?:y|ies)|joke|poem|song|movie|tell me|explain|why|how|who|what|whats)\b")


def about_home(norm: str) -> bool:
    """A request for the home ability, by the sound of it: then words before it are held back, so his one line is all
    he says. When in doubt no: holding back makes any other answer start later."""
    return bool(_HOME.search(norm) or _ASKS.search(norm)) and not _NOT_ASKING.search(norm)


def good_night(norm: str) -> bool:
    """The whole sentence is a good night: to somebody else by name, or about one, doesn't count."""
    return bool(_NIGHT.fullmatch(norm))


LINES = {
    "none": "Problem. Nothing turn off. Do it by hand, then sleep.",
    "who": "Question: who is asking? Tell me your name.",        # (main.who_answered: then he does it)
    "who no": "I still not sure it is you. Look at me, say my name, ask again.",
    "look first": "One moment. I look who it is.",
    "on": "I not hear that good. You want cozy mode, question?",
    "guest": "Sorry. House I change only for my crew.",
    "who night": "I sleep. House stays on, I not sure it is you. Look at me, say it again.",
    "guest night": "I sleep. House I turn off only for my crew.",
}


def _done(part: str, what: str, off: bool) -> str:
    """One part that worked, in a few words, and never more than is known: a command sent is only "sent"."""
    if part == "heating":
        return ("Heat off, sent." if "off command" in what else "Cool air, sent." if "cooling command" in what else
                "Heat, sent." if "heat command" in what else "Mild outside, heat I leave.")
    if part == "music":
        return ("Your music stays." if "left alone" in what else "Music off." if "paused" in what else
                "" if "no music" in what else "Music plays.")
    if "shortcut" in what:      # (it passes the request on: not every light can be asked whether it worked)
        return "Lights off, sent." if off else "Lights, sent."
    return "Lights off." if off else "Lights cozy."


def short_line(result: Result, off: bool = False) -> str:
    """What he says: each part that was really done, then what wasn't. Parts not set up aren't in it at all."""
    good, bad, going = result
    says = [_done(part, what, off) for part, what in good.items()]
    if bad:
        says.append(f"Problem: {' and '.join(b.split(':')[0] for b in bad)} not {'turn off' if off else 'work'}.")
    if going:
        says.append(f"Still wait for {' and '.join(going)}.")
    return " ".join(s for s in says if s) or "No music on."


def night_line(result: Result) -> str:
    good, bad, going = result
    if bad and not good and not going:
        return LINES["none"]
    return f"{short_line(result, off=True)} Good night, crew."


controller = Home(tv_file=Path(os.environ.get("DESK_ROBOT_CACHE", Path.home() / ".cache" / "desk-robot"))
                  / "waiting-for-tv")

TOOL = {"type": "function", "function": {
    "name": "home",
    "description": "Your power over their home: the lights, the heating and cooling, and jazz on the Sonos. Call it with "
                   "action cozy when someone tells you they just came home and wants it nice, or asks in any words to "
                   "make the place cozy, warm or comfortable, or to put the cozy lights or the heat on. It picks heat or "
                   "cooling by the weather itself. Call it with off when they ask to turn things off, are leaving, or go "
                   "to bed; never for a \"turn on\": \"closing mode\" is cozy mode, misheard. Only for a request "
                   "they are making right now, to you: not for talk about homes, stories, a "
                   "TV, or a question, and not for one light, a color, a brightness or a number of degrees: that's home_device. \"I'm home\" alone: greet them and ask if they want it cozy. You can do this "
                   "yourself: it needs no computer and no switch. It takes a few seconds, so say nothing before you "
                   "call it.",
    "parameters": {"type": "object", "properties": {
        "action": {"type": "string", "enum": ["cozy", "off"]},
        "only": {"type": "array", "items": {"type": "string", "enum": ["lights", "heat", "cool", "climate", "music"]},
                 "description": "leave it out for everything; else just the parts they named"}},
        "required": ["action"]}}}


def tools(h: Home | None = None) -> list[dict]:
    """What the model sees; nothing until a key is set."""
    return [TOOL] if (h or controller).wanted() else []


# ── Setting it up (python -m brain.home) ─────────────────────────────────────

def save_env(values: dict[str, str], file: Path = ENV_FILE) -> None:
    """Put these lines in server/.env, the rest untouched. Readable by this user only."""
    file = file.resolve()
    text = file.read_text() if file.is_file() else ""
    for key, value in values.items():
        line = re.compile(rf"^[ \t]*{key}[ \t]*=.*$", re.MULTILINE)
        if line.search(text):
            text = line.sub(lambda m: f"{key}={value}", text, count=1)
        else:
            text += ("" if not text or text.endswith("\n") else "\n") + f"{key}={value}\n"
    # Beside it, then swapped in: a crash halfway can't cost the other keys.
    part = file.with_name(".env.home")     # (git ignores .env.*)
    part.unlink(missing_ok=True)
    with os.fdopen(os.open(part, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as f:
        f.write(text)
    os.replace(part, file)


def check_nearby(h: Home) -> bool:
    """The lights without a Govee key."""
    print("Govee: no key, so the lights go by shortcut, or else over the home WiFi (LAN Control)")
    names = {on: h.nearby.shortcut(on) for on in (True, False)}
    for on, name in names.items():
        print(f"Shortcut {lan_lights.SHORTCUTS[on]}: {'found' if name else 'not there (optional)'}")
    try:
        found = h.nearby.lan.scan()
    except lan_lights.LanError as e:
        print(f"LAN Control: {e}")
        return False
    for light in found.values():
        print(f"LAN Control: {h.nearby.lan.name(light)} ({light['sku']}) answers")
    if not found and not all(names.values()):
        print("LAN Control: no light answers. In the Govee app, open the light, tap the gear, switch LAN Control on.")
    return bool(found) or all(names.values())


def check() -> bool:
    """Print what he can see. Changes nothing at home."""
    h = controller
    ok = True
    try:
        if not h.switchbot.ready():
            raise NotDone("no key yet")
        have = h.switchbot.scenes(fresh=True)
        for name in SCENES.values():
            found = name.casefold() in have
            ok &= found
            print(f"SwitchBot scene {name}: {'found' if found else 'MISSING'}")
    except NotDone as e:
        ok = False
        print(f"SwitchBot: {e}")
    if not h.govee.ready() and lan_lights.enabled():
        return check_nearby(h) and ok
    try:
        if not h.govee.ready():
            raise NotDone("no key yet")
        lights = h.govee.lights(fresh=True)
        ok &= bool(lights)
        for light in lights:
            print(f"Govee light {light['name']} ({light['sku']}): "
                  + (f"effect {light['effect']}" if light["look"] else "no cozy effect found, would be plain orange")
                  + ("" if h.govee._online(light) else ", OFFLINE now"))
        if not lights:
            print("Govee: no lights listed")
    except NotDone as e:
        ok = False
        print(f"Govee: {e}")
    return ok


def setup(ask=getpass.getpass, file: Path = ENV_FILE) -> bool:
    print("Paste each key and press Enter. Nothing shows while you paste; that's on purpose.\n"
          "Just press Enter to keep one you gave before.")
    given = {}
    for key, label in zip(KEYS, ("SwitchBot token", "SwitchBot secret key", "Govee API key (none? press Enter)")):
        value = ask(f"{label}: ").strip()
        if value and not re.fullmatch(r"[\x21-\x7e]{8,300}", value):
            print("That doesn't look like a key (it has a space in it, or it's too short). Nothing saved; start again.")
            return False
        if value:
            given[key] = value
    os.environ.update(given)
    ok = check()
    if given:
        save_env(given, file)
        print("Saved in server/.env.")
    print("All good. Rocky uses it after a restart." if ok else "Something is missing, see above.")
    return ok


def _main(args: list[str]) -> None:
    from . import config, settings  # noqa: F401  (config reads server/.env)
    weather.configure(settings.load()["weather"])
    what = (args or ["check"])[0]
    if what == "setup":
        setup()
    elif what == "check":
        check()
    elif what in ("cozy", "off", *PARTS):
        parts = (what,) if what in PARTS else PARTS
        controller.off() if what == "off" else controller.cozy(parts)
        time.sleep(AGAIN_S + 2 * TIMEOUT_S if controller.switchbot.ready() and what not in ("lights", "music") else 0)
        if "lights" in parts and what != "off" and not controller.govee.ready():
            print("The slow fade runs for a minute here (Rocky himself keeps it going). Ctrl+C stops it.")
            time.sleep(60)
    else:
        print(__doc__)


if __name__ == "__main__":
    _main(sys.argv[1:])
