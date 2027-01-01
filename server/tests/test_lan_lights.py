"""The lights without a Govee key (brain/lan_lights.py): real UDP on this computer, to a made-up lamp."""
import contextlib
import io
import json
import socket
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from brain import home, lan_lights
from brain.lan_lights import Lan, LanError, Lights


def udp():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.bind(("127.0.0.1", 0))
    return s


class Lamp:
    def __init__(self, sku="H6076"):
        self.sku, self.got, self.on, self.color, self.deaf, self.stuck = sku, [], False, {"r": 1, "g": 1, "b": 1}, False, False
        self.miss, self.scanned = 0, 0             # miss: this many calls to all lights get lost
        self.brightness, self.kelvin, self.wakes, self.asked = 100, 0, False, 0      # wakes: a color turns it on
        self.scans, self.commands, free = udp(), udp(), udp()
        self.reply = free.getsockname()[1]
        free.close()
        for s, fn in ((self.scans, "_scan"), (self.commands, "_command")):
            threading.Thread(target=self._serve, args=(s, fn), daemon=True).start()

    def _serve(self, s, fn):
        while True:
            try:
                raw = s.recv(4096)
            except OSError:
                return
            if not raw:
                return                                  # (closed)
            if not self.deaf and raw != b"noise":       # (meant for a closed port that this one got)
                out = getattr(self, fn)(json.loads(raw)["msg"])
                if out:
                    with contextlib.suppress(OSError):       # (closed meanwhile)
                        s.sendto(b"noise", ("127.0.0.1", self.reply))
                        s.sendto(json.dumps({"msg": out}).encode(), ("127.0.0.1", self.reply))

    def _scan(self, m):
        self.scanned += 1
        if self.scanned <= self.miss:
            return None
        return {"cmd": "scan", "data": {"device": "AA:BB", "sku": self.sku, "ip": "8.8.8.8"}}

    def _command(self, m):
        if m["cmd"] == "devStatus":
            self.asked += 1
            return {"cmd": "devStatus", "data": {"onOff": int(self.on), "brightness": self.brightness,
                                                 "color": self.color, "colorTemInKelvin": self.kelvin}}
        self.got.append((m["cmd"], m["data"]))
        if m["cmd"] == "turn" and not self.stuck:
            self.on = bool(m["data"]["value"])
        if m["cmd"] == "brightness":
            self.brightness = m["data"]["value"]
        if m["cmd"] == "colorwc":
            self.color, self.on = m["data"]["color"], self.on or self.wakes
            self.kelvin = m["data"].get("colorTemInKelvin", 0)

    def lan(self, file=None):
        return Lan(self.scans.getsockname(), self.reply, self.commands.getsockname()[1], file)

    def close(self):
        for s in (self.scans, self.commands):
            with contextlib.suppress(OSError):
                s.shutdown(socket.SHUT_RDWR)
            s.close()


class LanTests(unittest.TestCase):
    def setUp(self):
        self.lamp = Lamp()
        self.lan = self.lamp.lan()
        self.addCleanup(self.lamp.close)
        self.addCleanup(lambda: self.lan.stop_glow())
        for p in (mock.patch.object(lan_lights, "SCAN_S", 0.1), mock.patch.object(lan_lights, "ANSWER_S", 0.2),
                  mock.patch.object(lan_lights, "STEP_S", 0.02), contextlib.redirect_stdout(io.StringIO())):
            p.__enter__()
            self.addCleanup(p.__exit__, None, None, None)

    def colors(self):
        return [d["color"] for c, d in self.lamp.got if c == "colorwc"]

    def test_on_glows_and_off_ends_it(self):
        self.assertEqual(self.lan.switch_all(True), (["the lamp"], []))
        self.assertTrue(self.lamp.on)
        self.assertIn(("brightness", {"value": 40}), self.lamp.got)
        time.sleep(0.4)
        self.assertGreater(len(self.colors()), 3)
        self.assertEqual(self.lan.switch_all(False), (["the lamp"], []))
        time.sleep(0.1)
        n = len(self.lamp.got)
        time.sleep(0.3)
        self.assertEqual(len(self.lamp.got), n)
        self.assertFalse(self.lamp.on)

    CHANGES = {"blue": {"color": {"r": 0, "g": 0, "b": 255}}, "another orange": {"color": {"r": 255, "g": 80, "b": 40}},
               "off": {"on": False}, "dimmer": {"brightness": 20}, "a bit brighter": {"brightness": 45},
               "white": {"kelvin": 4000}}

    def test_he_never_paints_over_someones_change(self):
        for wakes in (False, True):
            for what, change in self.CHANGES.items():
                with self.subTest(what, wakes=wakes):
                    self.lamp.wakes, self.lamp.kelvin = wakes, 0
                    self.lan.switch_all(True)
                    time.sleep(0.15)
                    self.assertGreater(len(self.colors()), 2)
                    self.change_between_steps(change)
                    n = len(self.lamp.got)
                    time.sleep(0.25)
                    self.assertEqual(self.lamp.got[n:], [])
                    for k, v in change.items():
                        self.assertEqual(getattr(self.lamp, k), v)

    def change_between_steps(self, change):
        """Right after a step, as someone with the app would."""
        n = len(self.lamp.got)
        while len(self.lamp.got) == n:
            time.sleep(0.001)
        for k, v in change.items():
            setattr(self.lamp, k, v)

    def test_with_the_normal_timing(self):
        """The real 2 s step, both kinds of lamp at once."""
        lamps = [Lamp(), Lamp()]
        lans = [l.lan() for l in lamps]
        with mock.patch.object(lan_lights, "STEP_S", 2.0):
            for lamp, lan, wakes in zip(lamps, lans, (False, True)):
                self.addCleanup(lamp.close)
                self.addCleanup(lan.stop_glow)
                lamp.wakes = wakes
                lan.switch_all(True)
        time.sleep(3)
        counts = [len(l.got) for l in lamps]
        self.assertEqual(counts, [4, 4])              # on, color, brightness, and one step since
        lamps[0].on = False
        lamps[1].on = False
        time.sleep(4.5)
        self.assertEqual([len(l.got) for l in lamps], counts)
        self.assertEqual([l.on for l in lamps], [False, False])

    def test_no_answer_nothing_sent_and_on_it_goes_after(self):
        self.lan.switch_all(True)
        real, self.lan.state = self.lan.state, lambda ip, tries=1: None
        time.sleep(0.1)
        n = len(self.lamp.got)
        time.sleep(0.2)
        self.assertEqual(len(self.lamp.got), n)
        self.lan.state = real
        time.sleep(0.2)
        self.assertGreater(len(self.lamp.got), n)

    def test_a_lost_color_is_no_change(self):
        sent = [(255, 50, 0), (255, 60, 0), (255, 70, 0)]
        state = lambda g: {"onOff": 1, "brightness": 40, "color": {"r": 255, "g": g, "b": 0}, "colorTemInKelvin": 0}
        self.assertEqual([Lan._changed(state(g), sent) for g in (70, 60, 50)], ["", "", ""])
        self.assertTrue(Lan._changed(state(120), sent))
        self.assertTrue(Lan._changed({}, sent))

    def test_the_step_setting(self):
        for given, want in (("", lan_lights.STEP_S), ("3", 3.0), ("0", 0.5), ("x", lan_lights.STEP_S)):
            with mock.patch.dict("os.environ", {"GLOW_STEP": given}):
                self.assertEqual(lan_lights.step_seconds(), want)

    def test_an_untouched_light_keeps_glowing(self):
        self.lan.switch_all(True)
        time.sleep(0.6)
        n = len(self.colors())
        time.sleep(0.3)
        self.assertGreater(len(self.colors()), n)

    def test_a_light_that_is_gone_or_wont_is_said(self):
        self.assertEqual(self.lan.switch_all(False)[1], [])
        self.lamp.stuck = True
        self.assertEqual(self.lan.switch_all(True), ([], ["the lamp didn't turn on"]))
        self.lamp.deaf = True
        self.assertEqual(self.lan.switch_all(True), ([], ["the lamp didn't answer"]))

    def test_the_first_calls_get_lost(self):
        self.lamp.miss = 3
        self.assertEqual(self.lan.switch_all(True), (["the lamp"], []))

    def test_a_known_lamp_is_found_at_its_last_address_also_after_a_restart(self):
        with tempfile.TemporaryDirectory() as d:
            file = Path(d) / "lights.json"
            self.lamp.lan(file).scan()
            self.lamp.miss = 10 ** 6                    # calls to all lights never arrive
            again = self.lamp.lan(file)
            self.assertEqual(again.switch_all(False), (["the lamp"], []))
            self.lamp.deaf = True
            self.assertEqual(again.switch_all(False), ([], ["the lamp didn't answer"]))
            with mock.patch.object(lan_lights, "FORGET_S", 0):
                self.assertEqual(self.lamp.lan(file).known, {})
            file.write_text('{"AA": 3}')                # broken: as if there were none
            self.assertEqual(self.lamp.lan(file).known, {})

    def test_another_light_at_its_old_address_is_not_it(self):
        self.lan.known = {"OLD": {"ip": "127.0.0.1", "sku": "H6076", "seen": time.time()}}
        self.assertEqual(set(self.lan.scan()), {"AA:BB"})

    def test_nothing_answers(self):
        self.lamp.deaf = True
        with self.assertRaisesRegex(LanError, "LAN Control"):
            Lights(self.lan, mac=False).all(True)

    def test_the_port_is_taken(self):
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.bind(("", self.lamp.reply))
            with self.assertRaisesRegex(LanError, "another program"):
                self.lan.scan()

    def shortcuts(self, *have, code=0, then=lambda: None):
        self.ran = []

        def run(argv, timeout):
            if argv[1] == "list":
                return 0, "\n".join(have), ""
            self.ran.append(argv[2])
            then()
            return code, "", "no"
        return Lights(self.lan, run, mac=True)

    def test_the_shortcut_does_it_and_the_lamp_is_only_asked(self):
        lights = self.shortcuts("Movie", "Rocky Lights Cozy", then=lambda: setattr(self.lamp, "on", True))
        self.assertIn("the lamp is on", lights.all(True))
        self.assertEqual(self.ran, ["Rocky Lights Cozy"])
        self.assertEqual(self.lamp.got, [])               # its real effect isn't painted over

    def test_the_shortcut_ran_and_nothing_happened(self):
        with mock.patch.object(lan_lights, "WATCH_S", 0.3), self.assertRaisesRegex(LanError, "the lamp isn't on yet"):
            self.shortcuts("Rocky Lights Cozy").all(True)

    def test_a_shortcut_that_waits_for_an_answer_did_not_work(self):
        self.lamp.on = True             # (as it was before: no proof)
        with self.assertRaisesRegex(LanError, "may be asking"):
            self.shortcuts("Rocky Lights Cozy", code=None).all(True)
        self.assertEqual(self.lamp.got, [])
        with mock.patch.dict("os.environ", {"GOVEE_LAN": "on"}), self.assertRaisesRegex(LanError, "may be asking.*the lamp"):
            self.shortcuts("Rocky Lights Cozy", code=None).all(True)
        self.assertTrue(self.lamp.got)

    def test_the_shortcut_ends_his_own_fade(self):
        self.lan.switch_all(True)
        self.shortcuts("Rocky Lights Cozy").all(True)
        time.sleep(0.1)
        n = len(self.lamp.got)
        time.sleep(0.2)
        self.assertEqual(len(self.lamp.got), n)

    def test_a_failed_shortcut_is_said_and_the_wifi_does_what_it_can(self):
        for lan in ("", "on"):
            self.lamp.on = False
            with mock.patch.dict("os.environ", {"GOVEE_LAN": lan}), \
                    self.assertRaisesRegex(LanError, r"Cozy failed \(.*the lamp.* worked\)"):
                self.shortcuts("Rocky Lights Cozy", code=1).all(True)
            self.assertTrue(self.lamp.on)

    def test_a_missing_shortcut_falls_back_to_the_wifi(self):
        self.assertEqual(self.shortcuts("Rocky Lights Cozy").all(False), "off: the lamp")
        self.assertEqual(self.ran, [])

    def test_the_shortcut_ran_and_no_light_answers_is_no_failure(self):
        self.lamp.deaf = True
        with mock.patch.dict("os.environ", {"GOVEE_LAN": "on"}):
            out = self.shortcuts("Rocky Lights Off").all(False)
            self.assertIn("ran, but this can't be checked: no light answered", out)
            self.assertEqual(home._done("lights", out, True), "Lights off, sent.")
            self.lan.known = {"AA:BB": {"ip": "127.0.0.1", "sku": "H6076", "seen": time.time()}}
            self.assertIn("the lamp didn't answer", self.shortcuts("Rocky Lights Off").all(False))
            self.lamp.deaf, self.lamp.stuck, self.lamp.on = False, True, True       # it says it's still on: a failure
            with self.assertRaisesRegex(LanError, "the lamp didn't turn off"):
                self.shortcuts("Rocky Lights Off").all(False)

    def test_both_when_asked_for(self):
        with mock.patch.dict("os.environ", {"GOVEE_LAN": "on"}):
            self.assertIn("the lamp", self.shortcuts("Rocky Lights Cozy").all(True))
        self.assertTrue(self.ran and self.lamp.got)


class FadeTests(unittest.TestCase):
    def test_the_colors_stay_warm_and_move_slowly(self):
        for palette in (lan_lights.LAMP, lan_lights.TV):
            before = lan_lights.color_at(palette, 0)
            for i in range(1, 400):
                r, g, b = now = lan_lights.color_at(palette, i * lan_lights.STEP_S)
                self.assertTrue(r >= 200 and g <= 165 and b <= 60, now)          # never white, pink or blue
                self.assertLess(max(abs(x - y) for x, y in zip(now, before)), 25)
                before = now


if __name__ == "__main__":
    unittest.main()
