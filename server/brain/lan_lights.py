"""The cozy lights without a Govee key (home.py uses this when GOVEE_API_KEY is empty).

Two ways:

- Govee's LAN Control: small UDP messages on the home WiFi, no key, no account. Each light needs its "LAN Control"
  switch on in the Govee app (the light > the gear). It knows on/off, brightness and one color for the whole light, not
  the app's effects, so he draws a slow fade himself, a small step every GLOW_STEP seconds (server/.env; default 2).
  Right before each step he asks the light how it is, and leaves it alone for good if it's off, or its color or brightness
  isn't what he last gave it: someone changed it. No answer: he sends nothing. The fade also ends after GLOW_HOURS, or
  when he restarts (the light then stays on the color it had).
- Two Apple Shortcuts on this Mac, if they exist: "Rocky Lights Cozy" and "Rocky Lights Off". What they do is up to
  you: send the message that makes your iPhone run the Govee app's own scene (its Shortcuts automation), or set lights in
  Apple Home. If there is one, it does the lights alone, and LAN Control is only used to look whether they're on.

GOVEE_LAN in server/.env: empty = as above; "on" = the shortcut and his own fade both (the shortcut is for other
lights); "off" = none of this.

The protocol: a light listens for "scan" on 239.255.255.250:4001 and for commands on its own port 4003, and answers to
our port 4002.
"""

from __future__ import annotations

import contextlib
import errno
import ipaddress
import json
import os
import socket
import sys
import threading
import time
from pathlib import Path

BRIGHTNESS = 40
SCAN_TO, REPLY_PORT, COMMAND_PORT = ("239.255.255.250", 4001), 4002, 4003
SCAN_S = 0.75            # for answers to one look; two looks, and
LOOKS = 4                # up to this many while a light he knows (or any light at all) is missing
KNOWN_FILE = Path(__file__).resolve().parent.parent / "lights.local.json"    # where each light last was (git ignores it)
FORGET_S = 30 * 86400    # a light not seen for this long is gone
ANSWER_S = 1.0           # to be asked how it is
STEP_S = 2.0             # between two steps of the fade, unless GLOW_STEP says otherwise
SAME_COLOR = 12          # of 255, and
SAME_BRIGHTNESS = 2      # of 100: closer than this to what he sent is what he sent
GLOW_HOURS = 8
SHORTCUT_S = 8.0         # a shortcut not done by then may be waiting for an answer on the Mac's screen
WATCH_S = 6.0            # for the lights to follow the shortcut
SHORTCUTS = {True: "Rocky Lights Cozy", False: "Rocky Lights Off"}

RED, ORANGE, EMBER, AMBER = (255, 20, 0), (255, 90, 0), (255, 50, 0), (255, 125, 0)
GOLD, CRIMSON, ROSE = (255, 160, 10), (200, 0, 20), (215, 0, 55)
LAMP = ((RED, ORANGE, EMBER, AMBER, ORANGE, EMBER, GOLD, AMBER), 20.0)       # the colors, and seconds for each
TV = ((RED, ORANGE, AMBER, GOLD, ORANGE, EMBER, CRIMSON, ROSE), 14.0)       # neighbors stay close: no jumps


class LanError(Exception):
    """For home.py to tell."""


def enabled() -> bool:
    return os.environ.get("GOVEE_LAN", "").strip().lower() not in ("off", "0", "false", "no")


def step_seconds() -> float:
    try:
        return min(30.0, max(0.5, float(os.environ.get("GLOW_STEP", ""))))
    except ValueError:
        return STEP_S


def color_at(palette: tuple, seconds: float) -> tuple[int, int, int]:
    """The fade's color that long after its start: eased, so it lingers on each color a little."""
    colors, each = palette
    i, part = divmod(seconds / each, 1)
    a, b = colors[int(i) % len(colors)], colors[(int(i) + 1) % len(colors)]
    part = part * part * (3 - 2 * part)
    return tuple(round(x + (y - x) * part) for x, y in zip(a, b))


class Lan:
    def __init__(self, scan_to=SCAN_TO, reply_port: int = REPLY_PORT, command_port: int = COMMAND_PORT,
                 file: Path | None = None) -> None:
        self.scan_to, self.reply_port, self.command_port = scan_to, reply_port, command_port
        self.lock = threading.Lock()                # one at a time has the reply port
        self.file = file
        self.known: dict[str, dict] = self._load()  # device id -> {ip, sku, seen}: every light that ever answered
        self._glow = 0                              # which glow is the newest: older ones stop

    def _load(self) -> dict[str, dict]:
        """The lights from before a restart."""
        try:
            return {str(k): {"ip": str(ipaddress.ip_address(l["ip"])), "sku": str(l["sku"]), "seen": float(l["seen"])}
                    for k, l in json.loads(self.file.read_text()).items() if time.time() - float(l["seen"]) < FORGET_S}
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            return {}

    def _save(self) -> None:
        if self.file is None:
            return
        try:
            part = self.file.with_name(self.file.name + ".part")
            part.write_text(json.dumps(self.known))
            os.replace(part, self.file)
        except OSError as e:
            print(f"(home: couldn't keep where the lights are: {e})")

    # ── the wire ──
    def _open(self) -> socket.socket:
        for left in (3, 2, 1, 0):
            s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            try:
                s.setsockopt(socket.IPPROTO_IP, socket.IP_MULTICAST_TTL, 2)
                s.bind(("", self.reply_port))
                return s
            except OSError as e:
                s.close()
                if not left:
                    raise LanError("another program is using Govee's port on this computer") from e
                time.sleep(0.3)

    @staticmethod
    def _send(s: socket.socket, to: tuple, cmd: str, data: dict) -> None:
        try:
            s.sendto(json.dumps({"msg": {"cmd": cmd, "data": data}}).encode(), to)
        except OSError as e:
            if e.errno in (errno.EHOSTUNREACH, errno.EPERM, errno.EACCES):
                raise LanError("this computer doesn't let you onto the home network (macOS: Privacy & Security, "
                               "Local Network), or the light left the WiFi") from e
            raise LanError("the home network didn't take the message") from e

    @staticmethod
    def _answers(s: socket.socket, cmds: tuple[str, ...], seconds: float):
        """(sender's address, data) of each answer to one of `cmds` until time is up. Anything else on that port is skipped."""
        end = time.monotonic() + seconds
        while (left := end - time.monotonic()) > 0:
            s.settimeout(left)
            try:
                raw, (ip, _) = s.recvfrom(4096)
                msg = json.loads(raw)["msg"]
                if msg["cmd"] in cmds and isinstance(msg["data"], dict) and ipaddress.ip_address(ip).is_private:
                    yield ip, msg["data"]
            except TimeoutError:
                return
            except (OSError, ValueError, KeyError, TypeError):
                continue

    def scan(self) -> dict[str, dict]:
        """The lights that answer now: {id: {ip, sku, seen}}. A lost message is just gone, and the call to every light at
        once (multicast) is the kind WiFi loses most: so he looks again while one is missing, and also asks each light he
        knows at its last address."""
        found, there = {}, set()        # (there: addresses where something answered like a light)
        missing = lambda: {k: l for k, l in self.known.items() if k not in found and l["ip"] not in there}
        with self.lock, self._open() as s:
            for look in range(LOOKS):
                if look >= 2 and (found or there) and not missing():
                    break
                self._send(s, self.scan_to, "scan", {"account_topic": "reserve"})
                for light in missing().values():
                    with contextlib.suppress(LanError):     # (nobody there: it may have a new address)
                        self._send(s, (light["ip"], self.command_port), "devStatus", {})
                for ip, d in self._answers(s, ("scan", "devStatus"), SCAN_S):
                    if d.get("device"):
                        found[str(d["device"])] = {"ip": ip, "sku": str(d.get("sku") or "?")[:12], "seen": time.time()}
                    else:
                        there.add(ip)
        taken = {l["ip"] for l in found.values()}
        for device, light in self.known.items():
            if device not in found and light["ip"] in there - taken:
                print(f"home: {self.name(light)} only answered at its last address")
                found[device] = {**light, "seen": time.time()}
        if found:
            self.known.update(found)
            self._save()
        return found

    def state(self, ip: str, tries: int = 2) -> dict | None:
        """onOff, brightness, color... or None: no answer."""
        with self.lock, self._open() as s:
            for _ in range(tries):
                self._send(s, (ip, self.command_port), "devStatus", {})
                for sender, d in self._answers(s, ("devStatus",), ANSWER_S):
                    if sender == ip:
                        return d
        return None

    def tell(self, ip: str, *commands: tuple[str, dict]) -> None:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            for cmd, data in commands:
                self._send(s, (ip, self.command_port), cmd, data)
                time.sleep(0.05)

    def stop_glow(self) -> None:
        self._glow += 1

    # ── the lights ──
    @staticmethod
    def name(light: dict) -> str:
        return "the TV lights" if light["sku"].startswith("H66") else "the lamp"

    def _switch(self, light: dict, on: bool) -> None:
        """Turn it on or off, and make sure it did."""
        r, g, b = color_at(self._palette(light), 0)
        turn = ("turn", {"value": int(on)})
        commands = [turn, ("colorwc", {"color": {"r": r, "g": g, "b": b}, "colorTemInKelvin": 0}),
                    ("brightness", {"value": BRIGHTNESS})] if on else [turn]
        for _ in range(2):
            self.tell(light["ip"], *commands)
            time.sleep(0.2)
            now = self.state(light["ip"], tries=1)
            if now is not None and bool(now.get("onOff")) == on:
                return
        raise LanError(f"{self.name(light)} didn't answer" if now is None else
                       f"{self.name(light)} didn't turn {'on' if on else 'off'}")

    @staticmethod
    def _palette(light: dict) -> tuple:
        return TV if light["sku"].startswith("H66") else LAMP

    def switch_all(self, on: bool, newest=lambda: True) -> tuple[list[str], list[str]]:
        """Every light he knows of. (what worked, what didn't)"""
        self._glow += 1
        glow = self._glow
        here = self.scan()
        good, bad, lit = [], [], []
        for device, light in self.known.items():
            if not newest():
                raise LanError("they asked for something else meanwhile")
            if device not in here and any(light["ip"] == l["ip"] for l in here.values()):
                bad.append(f"{self.name(light)} didn't answer")
                continue            # (another light has its address now; without an answer he still sends it there)
            try:
                self._switch(light, on)
                good.append(self.name(light))
                lit.append(light)
            except LanError as e:
                bad.append(str(e))
        if on and lit and newest() and self._glow == glow:
            threading.Thread(target=self._glowing, args=(lit, glow, newest), daemon=True, name="glow").start()
        return good, bad

    def _glowing(self, lights: list[dict], mine: int, newest) -> None:
        start, step = time.monotonic(), step_seconds()
        # What each light may show: the last colors he sent (the newest can get lost on the way).
        sent = {l["ip"]: [color_at(self._palette(l), 0)] for l in lights}
        lights = list(lights)
        going = lambda: self._glow == mine and newest() and time.monotonic() - start < GLOW_HOURS * 3600
        while lights and going():
            time.sleep(step)
            for light in list(lights):
                ip = light["ip"]
                if not going():
                    return
                try:
                    now = self.state(ip, tries=1)
                    if now is None:
                        continue         # he can't know what it shows, so he doesn't touch it
                    if why := self._changed(now, sent[ip]):
                        print(f"home: someone changed {self.name(light)} ({why}), so its fade stops")
                        lights.remove(light)
                        continue
                    if not going():      # (asking can take a second)
                        return
                    c = color_at(self._palette(light), time.monotonic() - start)
                    sent[ip] = [*sent[ip][-2:], c]
                    self.tell(ip, ("colorwc", {"color": dict(zip("rgb", c)), "colorTemInKelvin": 0}))
                except LanError as e:
                    print(f"(home: fade: {e})")

    @staticmethod
    def _changed(now: dict, sent: list) -> str:
        """What about the light isn't his doing ("" = nothing)."""
        try:
            if int(now.get("onOff") or 0) != 1:
                return "it's off"
            if int(now.get("colorTemInKelvin") or 0):
                return "it's on white"
            level = int(now.get("brightness", BRIGHTNESS))
            if abs(level - BRIGHTNESS) > SAME_BRIGHTNESS:
                return f"brightness {level}"
            seen = tuple(int(now["color"][k]) for k in "rgb")
        except (KeyError, TypeError, ValueError):
            return "it doesn't say its color"
        if any(max(abs(x - y) for x, y in zip(seen, was)) <= SAME_COLOR for was in sent):
            return ""
        return f"color {seen}, not {sent[-1]}"


def _run(argv: list[str], timeout: float) -> tuple[int | None, str, str]:
    from . import computer
    return computer._run(argv, timeout)


class Lights:
    """Both ways together."""

    def __init__(self, lan: Lan | None = None, run=None, mac: bool = sys.platform == "darwin") -> None:
        self.lan, self.run, self.mac = lan or Lan(file=KNOWN_FILE), run or _run, mac

    def shortcut(self, on: bool) -> str | None:
        """That shortcut's name, if this Mac has it."""
        if not self.mac:
            return None
        code, out, _ = self.run(["shortcuts", "list"], 5)
        want = SHORTCUTS[on]
        return next((n for n in (out or "").splitlines() if n.strip().casefold() == want.casefold()), None) \
            if code == 0 else None

    def all(self, on: bool, newest=lambda: True) -> str:
        shortcut = self.shortcut(on)
        ran = stuck = ""
        if shortcut:
            if not newest():
                raise LanError("they asked for something else meanwhile")
            self.lan.stop_glow()         # it would paint over the scene
            code, _, err = self.run(["shortcuts", "run", shortcut], SHORTCUT_S)
            if code is None:
                stuck = f"the shortcut {shortcut} isn't done; macOS may be asking about it on the Mac's screen"
                print(f"(home: {stuck})")
                if os.environ.get("GOVEE_LAN", "").strip().lower() != "on":
                    raise LanError(stuck)
            elif code == 0:
                if os.environ.get("GOVEE_LAN", "").strip().lower() != "on":
                    return self._watch(on)
                ran = "the shortcut's lights"
            else:       # (the WiFi may reach only some of its lights: the rest isn't done)
                stuck = f"the shortcut {shortcut} failed"
                print(f"(home: {stuck}: {err.strip()[:120]})")
        good, bad = self.lan.switch_all(on, newest)
        if not good and not bad:
            bad.append("no light answered on the WiFi; each needs LAN Control switched on in the Govee app")
        if ran and all(b.startswith("no light answered") or b.endswith("didn't answer") for b in bad) and bad:
            # Nothing says it failed, and nothing says it worked: "sent" is what he knows.
            return f"the shortcut to turn the lights {'on' if on else 'off'} ran, but this can't be checked: {'; '.join(bad)}"
        good = [ran] * bool(ran) + good
        bad = [stuck] * bool(stuck) + bad
        if bad:
            raise LanError("; ".join(bad) + (f" ({', '.join(good)} worked)" if good else ""))
        return f"cozy and on: {', '.join(good)}" if on else f"off: {', '.join(good)}"

    def _watch(self, on: bool) -> str:
        """The shortcut only passes the request on. Whether it worked shows on the lights that can be asked."""
        word = "on" if on else "off"
        try:
            waiting = list(self.lan.scan().values())
            seen = [self.lan.name(l) for l in waiting]
            end = time.monotonic() + WATCH_S
            while waiting:
                waiting = [l for l in waiting if bool((self.lan.state(l["ip"], 1) or {"onOff": not on}).get("onOff")) != on]
                if waiting and time.monotonic() > end:
                    raise LanError(f"the request went out, but {self.lan.name(waiting[0])} isn't {word} yet")
                if waiting:
                    time.sleep(0.3)
        except LanError as e:
            if "request went out" in str(e):
                raise
            seen = []
        return f"the shortcut to turn the lights {word} ran" + (
            f"; {' and '.join(seen)} is {word}, the other lights can't be checked" if seen else "")
