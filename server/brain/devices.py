"""One thing at home by itself: "make the lamp blue", "TV lights to 20 percent", "heat to 70", "a bit warmer".

home.py does whole moods (cozy, good night, everything off); this changes single lights and air conditioners, by name,
with the same keys, and only for the same people. Every device is one entry with a name and what it can do, whatever
service is behind it, so a central one (Home Assistant) can take their place without changing what he understands.

- Lights with LAN Control on (lan_lights.py): over the home WiFi, and the light itself says whether it worked.
- Other Govee lights, like a sync box: Govee's cloud. GOVEE_LIGHT_KEY in server/.env is a Govee key used only here, so
  the cozy shortcuts stay as they are; without it GOVEE_API_KEY counts, if set.
- Air conditioners: the remotes in the SwitchBot app. Infrared goes one way and always carries everything (degrees, mode,
  fan), so he keeps what he last sent in climate.local.json, and can't know about a change made on the wall remote.
  AC_ROOMS says which rooms each remote reaches: "Air Conditioner: living room, kitchen; Bedroom AC: bedroom".

    python -m brain.devices       what he can control, one by one; changes nothing
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
from pathlib import Path

from . import home, lan_lights
from .home import NotDone

AC_FILE = Path(__file__).resolve().parent.parent / "climate.local.json"      # (git ignores it)
KEEP_S = 3600.0
RECENT_S = 24 * 3600.0       # a command older than this says little about how an air conditioner is set now
BOX_AGAIN_S = 6.0            # a sync box that goes on may start following the picture by itself a moment later
LOW_C, HIGH_C = 16, 30
USUAL = {"heat": 22, "cool": 24, "dry": 24, "fan": 24, "auto": 23}
MODES = {"auto": 1, "cool": 2, "dry": 3, "fan": 4, "heat": 5}                # SwitchBot's numbers
FANS = {"auto": 1, "low": 2, "medium": 3, "high": 4}
STEP = 20                    # percent, for "brighter" and "dimmer"
COLORS = {"red": 0xFF0000, "orange": 0xFF6400, "amber": 0xFF8C00, "gold": 0xFFA000, "yellow": 0xFFD200,
          "lime": 0x96FF00, "green": 0x00FF00, "teal": 0x00FF96, "turquoise": 0x00FFC8, "cyan": 0x00FFFF,
          "light blue": 0x3CAAFF, "blue": 0x0000FF, "indigo": 0x4600FF, "purple": 0x8C00FF, "violet": 0xA000FF,
          "magenta": 0xFF00FF, "pink": 0xFF3C96, "rose": 0xFF1E5A, "crimson": 0xDC0028, "coral": 0xFF5032}
WHITES = {"candle": 2000, "warm white": 2700, "soft white": 3000, "white": 4000, "neutral white": 4000,
          "daylight": 5500, "cool white": 6500, "cold white": 6500}
_AC_WORDS = re.compile(r"\b(?:the|my|our|in|ac|a c|aircon|air|conditioner|conditioning|heat|heating|heater|cooling|"
                       r"thermostat|temperature|unit|daikin|climate)\b")


class Ask(Exception):
    """Can't be done as asked. str(): why, for the model. line: what he says."""

    def __init__(self, why: str, line: str) -> None:
        super().__init__(why)
        self.line = line


def _plain(text: object) -> str:
    return " ".join(re.sub(r"[^\w#]+", " ", str(text or "").casefold()).split())


def _number(value: object, what: str) -> float | None:
    if value is None or value == "":
        return None
    try:
        n = float(value)
        if abs(n) < 1000:
            return n
    except (TypeError, ValueError):
        pass
    raise Ask(f"{what} must be a number", "Number I not understand. Say again.")


def color(said: object) -> tuple[str, int | None, int | None]:
    """(what to call it, rgb or None, kelvin or None)."""
    name = _plain(said)
    name = name.replace("grey", "gray")
    if name in WHITES:
        return name, None, WHITES[name]
    if name in COLORS:
        return name, COLORS[name], None
    m = re.fullmatch(r"#?([0-9a-f]{6})", name)
    if m and int(m[1], 16):
        return "new color", int(m[1], 16), None
    raise Ask(f"no color called {name!r}: call again with its hex code, like #ff8800", "That color I not know.")


def fahrenheit(unit: object = "") -> bool:
    """Whether degrees are Fahrenheit: what they said, else the units set for the weather."""
    return _plain(unit).startswith("f") if _plain(unit) else home.weather._home.get("units") != "c"


def shown(c: int) -> str:
    """Degrees C as they say them at home."""
    return f"{round(c * 9 / 5 + 32) if fahrenheit() else c} degrees"


def celsius(n: float, unit: object = "") -> tuple[int, str]:
    """The degrees to send, and how to say them. Nobody heats a room to 45 C, so a big number is always Fahrenheit."""
    f = fahrenheit(unit) or (not _plain(unit) and n >= 45)
    c = round((n - 32) * 5 / 9) if f else round(n)
    if not LOW_C <= c <= HIGH_C:
        low, high = (61, 86) if f else (LOW_C, HIGH_C)
        raise Ask(f"{n:g} is out of range ({low} to {high})", f"No no. I can do {low} to {high} degrees.")
    return c, f"{n:g} degrees"


NORMAL_C = (17, 25)      # heat or cooling anyone may ask for


def _each(changes) -> list:
    return [changes] if isinstance(changes, dict) else list(changes or [])


def off(c) -> bool:
    return isinstance(c, dict) and (_plain(c.get("power")) == "off" or c.get("brightness") in (0, "0"))


def serious(c) -> bool:
    """A change that takes someone who lives here: something off, or an unusual temperature."""
    if not isinstance(c, dict) or off(c):
        return True
    if c.get("temperature") in (None, ""):
        return False
    try:
        return not NORMAL_C[0] <= celsius(_number(c["temperature"], "temperature"), c.get("unit"))[0] <= NORMAL_C[1]
    except Ask:
        return True


class Devices:
    def __init__(self, h: home.Home | None = None, file: Path | None = None) -> None:
        self.home, self.file = h or home.controller, file
        self.cloud = home.Govee(key="GOVEE_LIGHT_KEY")
        self.lock = threading.Lock()
        self._acs: list[dict] = []
        self._acs_at = -KEEP_S
        self.sent: dict[str, dict] = self._load()    # what each air conditioner was last sent; "*": all of them
        self._turn = None                            # the question he has done something for already

    # ── what there is ──
    def govee(self) -> home.Govee | None:
        return self.cloud if self.cloud.ready() else self.home.govee if self.home.govee.ready() else None

    def wanted(self) -> bool:
        return self.home.wanted() or self.cloud.ready()

    @staticmethod
    def _behind_tv(name: str, sku: str) -> bool:
        return sku.startswith("H66") or bool(re.search(r"\bsync box\b|\btv\b", name.casefold()))

    def lights(self) -> list[dict]:
        """{name, lan: its id there or None, cloud: Govee's entry or None, tv: whether it's behind the TV}."""
        found = []
        if lan_lights.enabled():
            found = [{"name": "", "sku": l["sku"], "lan": k, "cloud": None, "tv": self._behind_tv("", l["sku"])}
                     for k, l in self.home.nearby.lan.known.items()]
        if govee := self.govee():
            try:
                listed = govee.lights()
            except NotDone as e:
                print(f"(home: the list of lights: {e})")
                listed = []
            for c in listed:
                same = next((l for l in found if l["lan"] == c["device"]), None) or next(
                    (l for l in found if l["sku"] == c["sku"] and not l["cloud"]
                     and sum(x["sku"] == c["sku"] for x in listed) == 1), None)
                if same is None:
                    found.append(same := {"lan": None, "sku": c["sku"]})
                same.update(cloud=c, name=c["name"], tv=self._behind_tv(c["name"], c["sku"]))
        if not any(l["tv"] for l in found) and home._env("TV_WAKE_SHORTCUT") and lan_lights.enabled():
            found.append({"name": "", "sku": "", "lan": None, "cloud": None, "tv": True})
        # The everyday name when it's the only one of its kind, else the one from the Govee app.
        for kind, usual in ((True, "TV lights"), (False, "lamp")):
            those = [l for l in found if l["tv"] is kind]
            for i, l in enumerate(those):
                l["app"] = l["name"]
                l["name"] = usual if len(those) == 1 else l["name"] or f"{usual} {i + 1}"
        return found

    def acs(self) -> list[dict]:
        """{name, app: its name in the SwitchBot app, ids: of its remotes, id: the first one, rooms}."""
        if not self.home.switchbot.ready():
            return []
        if time.monotonic() - self._acs_at > KEEP_S:
            body = self.home.switchbot._call("/devices")
            named: dict[str, dict] = {}
            for d in (body or {}).get("infraredRemoteList") or []:
                if isinstance(d, dict) and d.get("deviceId") and "air conditioner" in str(d.get("remoteType")).casefold():
                    app = str(d.get("deviceName") or "air conditioner")
                    # Two remotes with the same name can't be told apart: one device, until one is renamed in the app.
                    named.setdefault(_plain(app), {"app": app, "ids": []})["ids"].append(str(d["deviceId"]))
            self._acs = [{"id": ac["ids"][0], **ac} for ac in named.values()]
            self._acs_at = time.monotonic()
        rooms = {}
        for part in home._env("AC_ROOMS").split(";"):
            name, _, which = part.partition(":")
            rooms[_plain(name)] = [_plain(r) for r in which.split(",") if _plain(r)]
        for ac in self._acs:
            ac["rooms"] = rooms.get(_plain(ac["app"]), [])
            ac["name"] = f"{' and '.join(ac['rooms'])} AC" if ac["rooms"] else ac["app"]
        return self._acs

    def names(self) -> tuple[list[str], list[str]]:
        """What's known without asking anyone: (lights, air conditioners)."""
        return [l["name"] for l in self._seen_lights], [a["name"] for a in self._acs if "name" in a]

    _seen_lights: list[dict] = []

    def warm(self) -> None:
        """Read the lists in the background, so the model knows the names from the first question on."""
        def look() -> None:
            for what in (self._look_lights, self.acs):
                try:
                    what()
                except (NotDone, lan_lights.LanError) as e:
                    print(f"(home: {e})")
            lights, acs = self.names()
            print(f"home, one by one: {', '.join(lights + acs) or 'nothing found'}")
        if self.wanted():
            threading.Thread(target=look, daemon=True, name="home-devices").start()

    def _look_lights(self) -> list[dict]:
        self._seen_lights = self.lights()
        return self._seen_lights

    def find(self, said: object) -> list[tuple[str, dict]]:
        """("light" or "ac", device) for a name. One room of a shared remote is that remote: his line names all of it."""
        name = re.sub(r"^(?:the|my|our) ", "", _plain(said))
        lights = self._look_lights()
        for l in lights:
            if name in (_plain(l["name"]), _plain(l["app"])):
                return [("light", l)]
        if name in ("lights", "light", "all lights", "all the lights", "both lights"):
            if lights:
                return [("light", l) for l in lights]
        if name in ("lamp", "floor lamp", "lamp light"):
            if those := [l for l in lights if not l["tv"]]:
                return [("light", l) for l in those]
        if re.search(r"\b(?:tv|sync box|backlight)\b", name) and (those := [l for l in lights if l["tv"]]):
            return [("light", l) for l in those]
        have = [l["name"] for l in lights]
        if not re.search(r"\b(?:lamps?|lights?)\b", name):
            try:
                acs = self.acs()
            except NotDone as e:
                raise Ask(str(e), "SwitchBot not answer. Try again soon.") from None
            for ac in acs:
                if name in (_plain(ac["name"]), _plain(ac["app"])):
                    return [("ac", ac)]
            room = " ".join(_AC_WORDS.sub(" ", name).split())
            if not room and name and acs:
                if len(acs) == 1:
                    return [("ac", acs[0])]
                raise Ask(f"which one: {', '.join(a['name'] for a in acs)}?", "Which room?")
            if those := [a for a in acs if room and room in a["rooms"]]:
                return [("ac", a) for a in those]
            have += [a["name"] for a in acs]
        raise Ask(f"there's no {name or 'such device'} you can reach. You have: {', '.join(have) or 'nothing'}",
                  f"{(name or 'that').capitalize()}, I not reach. I have {', '.join(have) or 'nothing yet'}.")

    # ── one light ──
    def _plan_light(self, l: dict, c: dict):
        """Check what's asked; returns what does it."""
        power = _plain(c.get("power"))
        if power not in ("", "on", "off"):
            raise Ask("power must be on or off", "On or off? Say again.")
        if c.get("follow_tv") is True:
            if not l["tv"] or not home._env("TV_WAKE_SHORTCUT"):
                raise Ask("only the lights behind the TV can follow it, with TV_WAKE_SHORTCUT set",
                          f"{l['name'].capitalize()} not follow the TV.")
            return lambda: self._follow(l)
        tint = color(c["color"]) if c.get("color") else None
        level, by = _number(c.get("brightness"), "brightness"), _number(c.get("brighter"), "brighter")
        if level == 0:
            power, level = "off", None
        if level is not None and not 1 <= level <= 100:
            raise Ask("brightness is 1 to 100", "Brightness is one to one hundred.")
        if power == "off":
            tint = level = by = None
        elif not power and tint is None and level is None and by is None:
            raise Ask("say what to change about it", f"What should {l['name']} do?")
        if l["lan"] is None and l["cloud"] is None:
            raise Ask("their color and switch need a Govee key (GOVEE_LIGHT_KEY), which isn't set up; you can only make "
                      "them follow the TV", "TV lights alone, I not control yet. Need the Govee key.")
        return lambda: self._light(l, power != "off", tint, level, by)

    def _light(self, l: dict, on: bool, tint, level, by) -> str:
        with self.home._lights_busy:         # one at a time with cozy, off, and the TV's shortcut
            why = ""
            if l["lan"] is not None:
                try:
                    level = self._over_wifi(l, on, tint, level, by)
                    return self._said(l, on, tint, level, sure=True)
                except lan_lights.LanError as e:
                    why = str(e)
                    if l["cloud"] is None:
                        raise NotDone(why) from None
                    print(f"(home: {why}; trying Govee's cloud)")
            level = self._over_cloud(l, on, tint, level, by)
        return self._said(l, on, tint, level, sure=False)

    @staticmethod
    def _said(l: dict, on: bool, tint, level, sure: bool) -> str:
        name = l["name"][0].upper() + l["name"][1:]
        what = ([tint[0]] if tint else []) + [f"{level} percent"] * (level is not None) or ["on" if on else "off"]
        return f"{name} {', '.join(what)}{'' if sure else ', sent'}."

    @staticmethod
    def _level(now: object, level, by) -> int | None:
        if level is not None:
            return round(level)
        if by is None:
            return None
        try:
            return max(1, min(100, round(float(now) + by)))
        except (TypeError, ValueError):
            raise NotDone("it doesn't say how bright it is now; they can give a number") from None

    def _over_wifi(self, l: dict, on: bool, tint, level, by) -> int | None:
        lan = self.home.nearby.lan
        lan.stop_glow()                      # the cozy fade would paint over it
        now = lan.state(lan.known[l["lan"]]["ip"], tries=1)
        if now is None:                      # it may have a new address
            if l["lan"] not in lan.scan() or (now := lan.state(lan.known[l["lan"]]["ip"])) is None:
                raise lan_lights.LanError(f"the {l['name']} didn't answer")
        ip, level = lan.known[l["lan"]]["ip"], self._level(now.get("brightness"), level, by)
        steps = [] if on and now.get("onOff") else [("turn", {"value": int(on)})]
        want = None
        if tint:
            rgb = tint[1]
            want = None if rgb is None else (rgb >> 16, rgb >> 8 & 255, rgb & 255)
            steps.append(("colorwc", {"color": dict(zip("rgb", want or (0, 0, 0))), "colorTemInKelvin": tint[2] or 0}))
        if level is not None:
            steps.append(("brightness", {"value": level}))

        def wrong(now: dict) -> str:
            if bool(now.get("onOff")) != on:
                return f"didn't turn {'on' if on else 'off'}"
            if level is not None and abs(int(now.get("brightness") or 0) - level) > lan_lights.SAME_BRIGHTNESS:
                return "didn't take the brightness"
            seen = now.get("color") or {}
            if want and (now.get("colorTemInKelvin") or any(
                    abs(int(seen.get(k) or 0) - v) > lan_lights.SAME_COLOR for k, v in zip("rgb", want))):
                return "didn't take the color"
            if tint and tint[2] and abs(int(now.get("colorTemInKelvin") or 0) - tint[2]) > 200:
                return "didn't take the color"
            return ""

        why = ""
        for _ in range(2):                   # (a lost message is just gone)
            if steps:
                lan.tell(ip, *steps)
                time.sleep(0.4)
                now = lan.state(ip)
            why = "didn't answer" if now is None else wrong(now)
            if not why:
                return level
        raise lan_lights.LanError(f"the {l['name']} {why}")

    def _over_cloud(self, l: dict, on: bool, tint, level, by) -> int | None:
        govee, light = self.govee(), l["cloud"]
        now = govee.state(light)
        if now.get("online") is False:
            raise NotDone(f"the {l['name']}: offline")
        level = self._level(now.get("brightness"), level, by)
        was_on = now.get("powerSwitch") == 1
        paint = []
        if tint:
            paint.append(("color_setting", "colorRgb", tint[1]) if tint[2] is None
                         else ("color_setting", "colorTemperatureK", tint[2]))
        if level is not None:
            paint.append(("range", "brightness", level))
        if l["tv"]:
            self._painted = None             # (the second time of an older color doesn't go out any more)
        for step in ([] if on and was_on else [("on_off", "powerSwitch", int(on))]) + paint:
            govee._set(light, *step)
        if l["tv"] and (tint or not on):
            # From here on they don't follow the picture: that comes back when the TV next goes on.
            asks = self.home._asks
            mine = asks["lights"]
            newest = lambda: asks["lights"] == mine
            self.home._then_tv(newest)
            if tint and not was_on:
                self._painted = job = object()
                threading.Thread(target=self._paint_again, args=(govee, light, paint, job, newest), daemon=True).start()
        return level

    _painted: object = None      # the newest color for the lights behind the TV: an older second one doesn't go out

    def _paint_again(self, govee: home.Govee, light: dict, paint: list, job: object, newest) -> None:
        time.sleep(BOX_AGAIN_S)
        try:
            with self.home._lights_busy:
                if newest() and self._painted is job:
                    for step in paint:
                        govee._set(light, *step)
        except NotDone as e:
            print(f"(home: the color again: {e})")

    def _follow(self, l: dict) -> str:
        name = home._env("TV_WAKE_SHORTCUT")
        newest = self.home._ticket("lights")         # nothing waits for the TV any more, and no fade goes on
        with self.home._lights_busy:
            if not newest():
                raise NotDone("they asked for something else meanwhile")
            self._painted = None
            self.home.nearby.lan.stop_glow()
            code, _, err = self.home.nearby.run(["shortcuts", "run", name], home.TV_SHORTCUT_S)
            self.home._remember(None)
        if code != 0:
            print(f"(home: the shortcut {name}: {'not done' if code is None else err.strip()[:120]})")
            raise NotDone(f"the shortcut {name} didn't finish")
        return f"{l['name'][0].upper() + l['name'][1:]} follow the TV, sent."

    # ── one air conditioner ──
    _newest = staticmethod(lambda: True)         # whether the newest request for the heating is still that

    def _load(self) -> dict[str, dict]:
        try:
            return {str(k): {"c": int(v["c"]), "mode": str(v["mode"]), "fan": str(v["fan"]), "on": bool(v["on"]),
                             "at": float(v["at"])}
                    for k, v in json.loads(self.file.read_text()).items() if v["mode"] in MODES and v["fan"] in FANS}
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            return {}

    def note(self, which: str, c: int, mode: str, fan: str, on: bool) -> None:
        """What was sent. A scene (which "*") goes to all of them."""
        with self.lock:
            if which == "*":
                self.sent.clear()
            self.sent[which] = {"c": c, "mode": mode, "fan": fan, "on": on, "at": time.time()}
            if self.file is None:
                return
            try:
                part = self.file.with_name(self.file.name + ".part")
                part.write_text(json.dumps(self.sent))
                os.replace(part, self.file)
            except OSError as e:
                print(f"(home: couldn't keep what the heating was sent: {e})")

    def scene(self, which: str) -> None:
        """home.py ran one of its scenes."""
        if which == "off":
            for key in list(self.sent) or ["*"]:
                last = self.sent.get(key) or {"c": USUAL["heat"], "mode": "heat", "fan": "auto"}
                self.note(key, last["c"], last["mode"], last["fan"], False)
        else:
            self.note("*", *home.SCENE_SETS[which], "auto", True)

    def last(self, ac: dict) -> dict | None:
        return self.sent.get(ac["id"]) or self.sent.get("*")

    def _mode_now(self, last: dict | None) -> str:
        """Heat or cooling, when they didn't say."""
        if last and last["on"] and time.time() - last["at"] < RECENT_S:
            return last["mode"]
        try:
            f = self.home._outside()
        except NotDone:
            f = (home.COLD_F + home.HOT_F) / 2
        if f <= home.COLD_F:
            return "heat"
        if f > home.HOT_F:
            return "cool"
        raise Ask("you don't know whether they want heat or cooling: ask, then call again with mode", "Heat or cool air?")

    def _plan_ac(self, ac: dict, c: dict):
        last, label = self.last(ac), ac["name"][0].upper() + ac["name"][1:]
        if _plain(c.get("power")) == "off":
            return lambda: self._send_ac(ac, None, label)
        mode, fan = _plain(c.get("mode")), _plain(c.get("fan"))
        degrees, by = _number(c.get("temperature"), "temperature"), _number(c.get("warmer"), "warmer")
        if mode and mode not in MODES or fan and fan not in FANS:
            raise Ask(f"mode is one of {', '.join(MODES)}; fan is one of {', '.join(FANS)}", "That, AC can not do.")
        if not (mode or fan or _plain(c.get("power")) == "on") and degrees is None and by is None:
            raise Ask("say what to change about it: a light's color or brightness doesn't fit an air conditioner",
                      "What should AC do?")
        mode = mode or self._mode_now(last)
        known = last if last and last["mode"] == mode else None
        if degrees is not None:
            to, said = celsius(degrees, c.get("unit"))
        else:
            to = known["c"] if known else USUAL[mode]
            if by:
                step = by * 5 / 9 if fahrenheit(c.get("unit")) else by
                step = round(step) or (1 if by > 0 else -1)
                if not known or not known["on"]:
                    raise Ask("you don't know what it's set to now: ask for a number, then call again with temperature",
                              "How many degrees now, I not know. Tell me number.")
                to = max(LOW_C, min(HIGH_C, to + step))
            said = shown(to)
        fan = fan or (last["fan"] if last else "auto")
        what = {"heat": f"heat {said}", "cool": f"cool air {said}", "auto": f"auto {said}", "dry": "dry mode",
                "fan": "only fan"}[mode] + (f", fan {fan}" if c.get("fan") else "")
        return lambda: self._send_ac(ac, (to, mode, fan), f"{label}: {what}")

    def _send_ac(self, ac: dict, to: tuple[int, str, str] | None, label: str) -> str:
        newest = self._newest
        command = ("turnOff", "default") if to is None else ("setAll", f"{to[0]},{MODES[to[1]]},{FANS[to[2]]},on")

        def send() -> None:
            for remote in ac["ids"]:
                self.home.switchbot._call(f"/devices/{remote}/commands", post=True, body={
                    "command": command[0], "parameter": command[1], "commandType": "command"})
        try:
            send()
        except NotDone:
            self._acs_at = -KEEP_S                   # removed or made again in the app: look next time
            raise
        last = self.last(ac) or {"c": USUAL["heat"], "mode": "heat", "fan": "auto"}
        self.note(ac["id"], *(to or (last["c"], last["mode"], last["fan"])), to is not None)

        def again() -> None:                         # infrared sometimes doesn't reach a unit the first time
            time.sleep(home.AGAIN_S)
            try:
                if newest():
                    send()
            except NotDone as e:
                print(f"(home: the second signal: {e})")
        threading.Thread(target=again, daemon=True, name="home-again").start()
        return f"{label}{' off' if to is None else ''}, sent."

    # ── what the model calls ──
    def status(self) -> str:
        """How things are, as far as he can know."""
        says = []
        for l in self._look_lights():
            now = None
            try:
                if l["lan"] is not None:
                    got = self.home.nearby.lan.state(self.home.nearby.lan.known[l["lan"]]["ip"])
                    now = got and {"on": got.get("onOff"), "level": got.get("brightness"), "k": got.get("colorTemInKelvin"),
                                   "rgb": "#%02x%02x%02x" % tuple(int((got.get("color") or {}).get(k) or 0) for k in "rgb")}
                if now is None and l["cloud"]:
                    got = self.govee().state(l["cloud"])
                    if got.get("online") is not False and "powerSwitch" in got:
                        now = {"on": got["powerSwitch"], "level": got.get("brightness"), "k": got.get("colorTemperatureK"),
                               "rgb": "#%06x" % int(got.get("colorRgb") or 0)}
            except (NotDone, lan_lights.LanError, TypeError, ValueError) as e:
                print(f"(home: {l['name']}: {e})")
            says.append(f"{l['name']}: " + ("you can't tell" if now is None else "off" if not now["on"] else
                        f"on, {now['level']}%, " + (f"white {now['k']} K" if now["k"] else f"color {now['rgb']}")))
        try:
            acs = self.acs()
        except NotDone as e:
            acs = []
            says.append(f"heating: {e}")
        for ac in acs:
            last = self.last(ac)
            says.append(f"{ac['name']}: " + ("you never sent it anything" if not last else
                        f"last sent {'off' if not last['on'] else last['mode'] + ' ' + shown(last['c'])} "
                        f"{round((time.time() - last['at']) / 3600, 1)} hours ago (a wall remote may have changed it since)"))
        return "; ".join(says) or "nothing is set up"

    def ability(self, args: dict) -> tuple[str, str]:
        """Like home.Home.ability: what happened, and his line word for word ("": the model finds the words)."""
        h = self.home
        with h.lock:
            changes = args.get("changes")
            if h.only_on and any(off(c) for c in _each(changes)):
                return home.NOT_OFF, home.LINES["on"]
            if not h.may and not (h.everyday and not any(serious(c) for c in _each(changes))):
                return ("Nothing done: you only do this for the crew who live here, and you can't tell that this is one "
                        "of them."), home.LINES["guest" if h.guest else "who"]
            turn = h.turn
        changes = _each(changes)
        if not changes:
            return f"How it is now: {self.status()}. Nothing was changed.", ""
        with h.lock:
            if self._turn == turn:
                return "You did that already for this question. Just say your line.", ""
            self._turn = turn
        jobs, notes, lines, any_ac = {}, [], [], False
        for c in changes[:8]:
            try:
                if not isinstance(c, dict):
                    raise Ask("each change is an object with device", "Say again, please.")
                for kind, d in self.find(c.get("device")):
                    if d["name"] in jobs:
                        raise Ask(f"{d['name']} is in there twice: put it all in one change", "")
                    any_ac = any_ac or kind == "ac"
                    jobs[d["name"]] = (self._plan_light if kind == "light" else self._plan_ac)(d, c)
            except Ask as e:
                notes.append(str(e))
                lines.append(e.line)
        if jobs:
            if any_ac:       # one for all of them (an older request's second signal doesn't go out any more)
                self._newest = h._ticket("climate")
            good, bad, going = h._run(jobs, [])
        else:
            good, bad, going = {}, [], []
            with h.lock:
                self._turn = None            # nothing was sent: a better call may follow
        says = [*good.values()]
        if bad:
            says.append(f"Problem: {' and '.join(b.split(':')[0] for b in bad)} not listen.")
        if going:
            says.append(f"Still wait for {' and '.join(going)}.")
        says += [x for x in dict.fromkeys(lines) if x]
        line = " ".join(says)
        if not jobs and any("call again with its hex" in n for n in notes):
            line = ""                        # the model can fix that by itself
        out = (f"Done: {' '.join(good.values())} " if good else "") + (
            f"NOT done: {'; '.join(bad + notes)}. " if bad or notes else "") + (
            f"STILL GOING, so you don't know yet: {', '.join(going)}. " if going else "")
        return out + (f"Tell them just this: \"{line}\"" if line else ""), line

    def tool(self) -> dict:
        lights, acs = self.names()
        have = ("Lights: " + (", ".join(lights) or "none found yet") + ". Air conditioners, which also heat: "
                + (", ".join(acs) or "none found yet") + ". ")
        return {"type": "function", "function": {
            "name": "home_device",
            "description": "Change one thing at home by itself: one light on or off, its color or brightness; the heating "
                           "or cooling to a number of degrees, a bit warmer or cooler, its fan; one unit off. Call it "
                           "when someone asks you that right now. " + have + "Several things in one sentence: one call "
                           "with a change for each. For the whole mood (cozy, good night, everything off, heat with no "
                           "number) use home, not this. Asked how a light or the heat is set: call it with no changes, "
                           "then answer. Never say one of these is changed without calling it in the same answer. You "
                           "do it yourself: it needs no computer. Words may be misheard (\"make the lamb blue\"): take the "
                           "likely meaning. Say nothing before you call it.",
            "parameters": {"type": "object", "properties": {"changes": {"type": "array", "items": {
                "type": "object", "properties": {
                    "device": {"type": "string", "description": "its name from the list; \"lights\" for all lights; a room "
                               "they name goes here as they said it, also when it's not on the list"},
                    "power": {"type": "string", "enum": ["on", "off"]},
                    "color": {"type": "string", "description": "lights: " + ", ".join([*COLORS, *WHITES])
                              + "; any other color as a hex code like #ff8800"},
                    "brightness": {"type": "number", "description": "lights: percent, 1 to 100"},
                    "brighter": {"type": "number", "description": f"lights: percent more, or less with a minus. Brighter "
                                 f"or dimmer with no number: {STEP} or -{STEP}"},
                    "follow_tv": {"type": "boolean", "description": "the TV lights: match the picture on the TV again"},
                    "temperature": {"type": "number", "description": "air conditioners: the degrees, as they said it"},
                    "unit": {"type": "string", "enum": ["C", "F"], "description": "leave it out unless they "
                             "said Celsius or Fahrenheit; they use " + ("Fahrenheit" if fahrenheit() else "Celsius")},
                    "warmer": {"type": "number", "description": "air conditioners: degrees more, or less with a minus. "
                               "Warmer or cooler with no number: " + ("2 or -2" if fahrenheit() else "1 or -1")},
                    "mode": {"type": "string", "enum": list(MODES), "description": "only if they said it"},
                    "fan": {"type": "string", "enum": list(FANS)}},
                "required": ["device"]}}}}}}


_LIGHT = r"(?:lights?|lamps?|sync box)"
_TINT = "|".join(sorted({w for c in (*COLORS, *WHITES) for w in c.split()} - {"light", "candle"}))
_HEAT = r"(?:thermostat|temperature|temp|heat|heating|heater|ac|air conditioner|air conditioning|aircon)"
_ONE = re.compile(
    rf"\b{_LIGHT}\b.*\b(?:{_TINT}|percent|brighter|dimmer|darker|brightness|follow)\b|"
    rf"\b(?:{_TINT})\b (?:\w+ )?{_LIGHT}\b|\b(?:dim|brighten)\b.*\b{_LIGHT}\b|"
    rf"\b(?:set|turn|put|make|change|raise|lower|bring)\b.*\b{_HEAT}\b.*\b(?:\d+|degrees?|up|down|to|higher|lower)\b|"
    rf"\b(?:set|turn|put|make|raise|lower|change)\b.*\b(?:\d+|\w+) degrees\b|\b(?:bit|little) (?:warmer|cooler|colder|hotter)\b")


def about_one(norm: str) -> bool:
    """A request for this, by the sound of it (see home.about_home)."""
    return bool(_ONE.search(norm)) and not home._NOT_ASKING.search(norm)


# "Lamp on" is two short words, and the speech recognizer makes other ones of them ("live on", on 2027-01-01).
_LAMP = r"(?:lamps?|lambs?|lamb ?s|lam|lamp ?s)"
_LIKE_LAMP = r"(?:live|lab|lap|lan|land|lump|limp|clamp|lent|glam|lame|ramp|damp|lamp and)"     # only for "on": that harms nothing
_SWITCH = re.compile(rf"(?:please )?(?:(?:the|a|my) )?(?:(?P<sure>{_LAMP})|(?P<like>{_LIKE_LAMP})) (?P<way>on|off)(?: please| now)*")
_LAMB = re.compile(rf"\b(?:lambs?|lam)\b(?! (?:chops?|curry|stew|shank|kebabs?|biryani|sauce))", re.IGNORECASE)
# A color, last in a request about a light: "can you make the lamp boil?" (2027-01-01).
_TINTED = re.compile(r"(\b(?:lamps?|lights?)\b(?: to| go| in)? )(?:(?P<blue>boil|boils|boiled|blew|bloo)|(?P<red>read))"
                     r"(?=(?:\W+(?:please|now|rocky))*\W*$)", re.IGNORECASE)
_TELLS = re.compile(r"(?:please |can you |could you )*(?:turn|switch|set|put|make|dim|brighten|change)\b")
_SHORT = re.compile(r"(?:please )?(?:the |a |my )?(?P<what>\w+(?: \w+)?) (?P<way>on|off)(?: please| now)*")
# Said for something else, or clear enough for the model.
_NOT_SHORT = re.compile(
    r"\b(?:come|hold|go|goes|going|went|move|moving|carry|keep|hang|so|right|later|early|bring|is|was|are|were|be|been|not|"
    r"what|whats|who|why|how|i|im|you|we|they|he|she|it|its|that|thats|this|and|drop|take|took|show|back|day|days|"
    r"work|based|depends|focus|tv|t|television|music|sonos|song|heat|heating|heater|ac|air|fan|lights?|everything|all|"
    r"thermostat|cozy|watch|put|piss|fuck|see|call|called|catch|log|sign|logged|signed)\b")


_SAID_TINT = re.compile(rf"\b(?:lamp|lights)\b ({'|'.join(sorted([*COLORS, *WHITES], key=len, reverse=True))})\b")


def _bare(text: str) -> str:
    return " ".join(re.sub(r"[^\w\s]", " ", text.casefold().replace("'", "").replace("\u2019", "")).split())


def heard(question: str, d: Devices | None = None) -> str:
    """What they said, with a misheard "lamp" in a short request put right. Anything else stays as it is."""
    d = d or controller
    if len(question) > 80 or "lamp" not in d.names()[0]:
        return question
    norm = _bare(question)
    m = _SWITCH.fullmatch(norm)
    if m and (m["sure"] or m["way"] == "on"):
        return f"Lamp {m['way']}."
    if not _TELLS.match(norm):
        return question
    return _TINTED.sub(lambda m: m[1] + ("blue" if m["blue"] else "red"), _LAMB.sub("lamp", question))


def guessed(question: str, reply: str) -> bool:
    """He gave a light a color whose name isn't in what was written down: maybe a word he mishears (study.py)."""
    asked = set(_bare(question).split())
    return any(not asked & set(name.split()) for name in _SAID_TINT.findall(reply.casefold()))


def unclear(question: str, d: Devices | None = None) -> str:
    """For the model, with "<something> on" or "off" that names nothing at home: ask which, never guess."""
    lights = (d or controller).names()[0]
    m = _SHORT.fullmatch(_bare(question))
    if not m or not lights or re.search(rf"\b{_LAMP}\b", m["what"]) or _NOT_SHORT.search(m["what"]):
        return ""
    ask = ", or ".join(f"the {n}" for n in lights)
    return (f"(This may be a misheard short command to switch something {m['way']}. Unless it clearly fits your talk so "
            f"far, change nothing and ask just this: \"{ask[0].upper() + ask[1:]}?\" When they answer, do it.)")


controller = Devices(file=AC_FILE)
home.controller.on_scene = controller.scene


def tools(d: Devices | None = None) -> list[dict]:
    d = d or controller
    return [d.tool()] if d.wanted() else []


def check(d: Devices | None = None) -> None:
    """Print what he can control, one by one. Changes nothing at home."""
    d = d or controller
    if lan_lights.enabled():
        try:
            d.home.nearby.lan.scan()
        except lan_lights.LanError as e:
            print(f"Lights over WiFi: {e}")
    if d.govee() is None:
        print("Govee: no key for single lights (GOVEE_LIGHT_KEY), so only those with LAN Control")
    print("How it is now: " + d.status().replace("; ", "\n  ").join(("\n  ", "")))


if __name__ == "__main__":
    from . import config, settings  # noqa: F401  (config reads server/.env)
    home.weather.configure(settings.load()["weather"])
    check()
