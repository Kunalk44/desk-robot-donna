"""One light or air conditioner by itself (brain/devices.py): made-up clouds, and a made-up lamp on real UDP."""
import os
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from brain import devices, home, lan_lights
from brain.ears import normalize
from tests.test_home import Base, Cloud
from tests.test_lan_lights import Lamp


class Clouds(Cloud):
    def __init__(self):
        super().__init__()
        self.remotes = [{"deviceId": "ac1", "deviceName": "Air Conditioner", "remoteType": "Air Conditioner"},
                        {"deviceId": "tv1", "deviceName": "TV", "remoteType": "TV"}]
        self.sent, self.state = [], {"powerSwitch": 1, "brightness": 50}

    def __call__(self, url, headers, body=None, post=False):
        if url.endswith("/devices") and "switch-bot" in url:
            return {"statusCode": 100, "body": {"deviceList": [], "infraredRemoteList": self.remotes}}
        if url.endswith("/commands"):
            for part, error in self.fail.items():
                if part in url:
                    raise error
            self.sent.append((url.split("/")[-2], body["command"], body["parameter"]))
            return {"statusCode": 100, "body": {}}
        if url.endswith("/state"):
            online = body["payload"]["device"] not in self.offline
            return {"code": 200, "payload": {"capabilities": [
                {"instance": k, "state": {"value": v}} for k, v in {**self.state, "online": online}.items()]}}
        return super().__call__(url, headers, body, post)


class DeviceBase(Base):
    def setUp(self):
        super().setUp()
        self.cloud = self.home.switchbot.fetch = Clouds()
        self.lamp = Lamp("H6076")
        self.addCleanup(self.lamp.close)
        lan = lan_lights.Lan(("127.0.0.1", self.lamp.scans.getsockname()[1]), self.lamp.reply,
                             self.lamp.commands.getsockname()[1])
        lan.known = {"lamp": {"ip": "127.0.0.1", "sku": "H6076", "seen": time.time()}}
        self.ran = []
        self.home.nearby = SimpleNamespace(lan=lan, run=lambda argv, t: self.ran.append(argv[-1]) or (0, "", ""))
        self.home.tv = SimpleNamespace(wanted=lambda: True, on_next_wake=mock.Mock(), state=lambda: "on")
        for p in (mock.patch.dict(os.environ, {"GOVEE_API_KEY": "", "GOVEE_LIGHT_KEY": "gov-light-4", "GOVEE_LAN": "on",
                                               "TV_WAKE_SHORTCUT": "Movie",
                                               "AC_ROOMS": "Air Conditioner: living room, kitchen"}),
                  mock.patch.object(devices, "BOX_AGAIN_S", 0.05)):
            p.start()
            self.addCleanup(p.stop)
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.file = Path(d.name) / "climate.local.json"
        self.make()

    def make(self):
        self.d = devices.Devices(self.home, self.file)
        self.d.cloud.fetch = self.cloud
        self.home.on_scene = self.d.scene

    def ask(self, *changes, may=True):
        self.home.new_turn(may)
        self.out, line = self.d.ability({"changes": list(changes)})
        time.sleep(0.12)         # the second signal
        return line


class LightTests(DeviceBase):
    def test_only_the_lamp(self):
        self.assertEqual(self.ask({"device": "lamp", "color": "blue", "brightness": 30}), "Lamp blue, 30 percent.")
        self.assertEqual((self.lamp.on, self.lamp.color, self.lamp.brightness), (True, {"r": 0, "g": 0, "b": 255}, 30))
        self.assertEqual(self.cloud.set, [])
        self.assertEqual(self.ask({"device": "the lamp", "brighter": 20}), "Lamp 50 percent.")
        self.assertEqual(self.ask({"device": "floor lamp", "brighter": -80}), "Lamp 1 percent.")
        self.assertEqual(self.ask({"device": "Lamp", "power": "off"}), "Lamp off.")
        self.assertFalse(self.lamp.on)
        self.assertEqual(self.ask({"device": "lamp", "color": "#123456"}), "Lamp new color.")
        self.assertEqual(self.lamp.color, {"r": 0x12, "g": 0x34, "b": 0x56})
        self.home.tv.on_next_wake.assert_not_called()

    def test_white(self):
        self.assertEqual(self.ask({"device": "lamp", "color": "warm white"}), "Lamp warm white.")
        self.assertEqual(self.lamp.kelvin, 2700)

    def test_a_silent_lamp_goes_by_cloud_or_is_a_problem(self):
        self.lamp.deaf = True
        with mock.patch.object(lan_lights, "ANSWER_S", 0.03), mock.patch.object(lan_lights, "SCAN_S", 0.03):
            self.assertEqual(self.ask({"device": "lamp", "color": "red"}), "Lamp red, sent.")
            self.assertIn(("lamp", "color_setting", "colorRgb", 0xFF0000), self.cloud.set)
            with mock.patch.dict(os.environ, {"GOVEE_LIGHT_KEY": ""}):
                self.assertEqual(self.ask({"device": "lamp", "color": "red"}), "Problem: lamp not listen.")

    def test_tv_lights_by_cloud_then_back_to_the_picture(self):
        self.assertEqual(self.ask({"device": "TV lights", "color": "purple"}), "TV lights purple, sent.")
        self.assertEqual(self.cloud.set, [("box", "color_setting", "colorRgb", 0x8C00FF)])
        self.assertEqual(self.lamp.got, [])
        self.home.tv.on_next_wake.assert_called_once()
        self.assertTrue(self.home.tv.on_next_wake.call_args[0][1]())     # (still waiting)
        self.assertEqual(self.ask({"device": "tv lights", "follow_tv": True}), "TV lights follow the TV, sent.")
        self.assertEqual(self.ran, ["Movie"])
        self.assertFalse(self.home.tv.on_next_wake.call_args[0][1]())    # no more

    def test_a_box_that_was_off_gets_the_color_twice(self):
        self.cloud.state["powerSwitch"] = 0
        self.ask({"device": "TV lights", "color": "red"})
        self.assertEqual([c[2] for c in self.cloud.set], ["powerSwitch", "colorRgb", "colorRgb"])
        self.cloud.set.clear()
        with mock.patch.object(devices, "BOX_AGAIN_S", 0.3):
            self.ask({"device": "TV lights", "color": "red"})
            self.ask({"device": "TV lights", "power": "off"})
            time.sleep(0.3)
        self.assertEqual(self.cloud.set[-1][1:], ("on_off", "powerSwitch", 0))

    def test_tv_lights_without_a_key(self):
        with mock.patch.dict(os.environ, {"GOVEE_LIGHT_KEY": ""}):
            self.assertIn("Need the Govee key", self.ask({"device": "TV lights", "color": "red"}))
            self.assertEqual(self.ask({"device": "TV lights", "follow_tv": True}), "TV lights follow the TV, sent.")

    def test_offline(self):
        self.cloud.offline = {"box"}
        self.assertEqual(self.ask({"device": "TV lights", "brightness": 10}), "Problem: TV lights not listen.")
        self.assertEqual(self.cloud.set, [])

    def test_all_lights_and_a_mix(self):
        self.assertEqual(self.ask({"device": "lights", "color": "red"}, {"device": "heat", "temperature": 70}),
                         "Lamp red. TV lights red, sent. Living room and kitchen AC: heat 70 degrees, sent.")

    def test_what_makes_no_sense_changes_nothing(self):
        for change in ({"device": "lamp"}, {"device": "lamp", "brightness": 300}, {"device": "lamp", "brightness": "a lot"},
                       {"device": "bedroom lamp", "color": "red"}, {"device": "lamp", "follow_tv": True}, "lamp", {}):
            self.assertTrue(self.ask(change), change)
            self.assertIn("NOT done", self.out)
        self.assertEqual(self.ask({"device": "lamp", "color": "salmon"}), "")      # the model gives its hex next
        self.assertIn("lamp", self.d.ability({"changes": [{"device": "lamp", "color": "#fa8072"}]})[1].lower())
        self.assertEqual(self.cloud.set, [])

    def test_who_and_once(self):
        self.assertEqual(self.ask({"device": "lamp", "color": "red"}, may=False), home.LINES["who"])
        self.assertEqual((self.lamp.got, self.cloud.set), ([], []))
        self.ask({"device": "lamp", "color": "red"})
        self.assertIn("already", self.d.ability({"changes": [{"device": "lamp", "color": "blue"}]})[0])

    def test_cozy_stays_as_it_was(self):
        """The key for single lights is not a key for cozy: that keeps its shortcuts."""
        self.home.nearby.all = mock.Mock(return_value="the shortcut ran")
        self.home.new_turn(True)
        self.home.ability({"action": "cozy", "only": ["lights"]})
        self.home.nearby.all.assert_called_once()
        self.assertEqual(self.cloud.set, [])


class ClimateTests(DeviceBase):
    def heat(self, **change):
        self.cloud.sent.clear()
        line = self.ask({"device": "living room AC", **change})
        return line, self.cloud.sent[:1]

    def test_degrees(self):
        line, sent = self.heat(temperature=70)
        self.assertEqual(line, "Living room and kitchen AC: heat 70 degrees, sent.")
        self.assertEqual(self.cloud.sent, [("ac1", "setAll", "21,5,1,on")] * 2)
        self.assertEqual(self.heat(temperature=72)[1], [("ac1", "setAll", "22,5,1,on")])
        self.assertIn("72 degrees", self.heat(temperature=72)[0])
        self.assertEqual(self.heat(temperature=68, mode="cool", fan="low")[1], [("ac1", "setAll", "20,2,2,on")])
        for n in (21, 5, 100, 59):
            line, sent = self.heat(temperature=n)
            self.assertEqual(sent, [], n)
            self.assertIn("I can do", line)

    def test_always_fahrenheit_unless_said_or_set(self):
        self.assertIn("61 to 86", self.heat(temperature=21)[0])
        self.assertEqual(self.heat(temperature=21, unit="C")[1], [("ac1", "setAll", "21,5,1,on")])
        self.assertEqual(self.heat(warmer=2)[0], "Living room and kitchen AC: heat 72 degrees, sent.")
        self.assertEqual(self.heat(warmer=1)[0], "Living room and kitchen AC: heat 73 degrees, sent.")
        self.assertIn("they use Fahrenheit", str(self.d.tool()))
        home.weather._home["units"] = "c"
        self.assertEqual(self.heat(temperature=21)[0], "Living room and kitchen AC: heat 21 degrees, sent.")
        self.assertEqual(self.heat(warmer=1)[0], "Living room and kitchen AC: heat 22 degrees, sent.")
        self.assertEqual(self.heat(temperature=70)[1], [("ac1", "setAll", "21,5,1,on")])

    def test_warmer_starts_from_the_last_thing_sent(self):
        self.assertIn("Tell me number", self.heat(warmer=2)[0])
        self.home.new_turn(True)
        self.home.ability({"action": "cozy", "only": ["heat"]})          # the scene: 22
        self.assertEqual(self.heat(warmer=2)[1], [("ac1", "setAll", "23,5,1,on")])
        self.make()                                                     # a restart
        self.assertEqual(self.heat(warmer=-4)[1], [("ac1", "setAll", "21,5,1,on")])
        self.home.new_turn(True)
        self.home.ability({"action": "off", "only": ["heat"]})
        self.assertFalse(self.d.last({"id": "ac1"})["on"])
        self.assertIn("Tell me number", self.heat(warmer=2)[0])

    def test_heat_or_cool(self):
        self.outside = 90
        self.assertEqual(self.heat(temperature=72)[1], [("ac1", "setAll", "22,2,1,on")])
        self.outside = 40                                               # (it's on cooling: that stays)
        self.assertEqual(self.heat(temperature=73)[1], [("ac1", "setAll", "23,2,1,on")])
        self.ask({"device": "AC", "power": "off"})
        self.assertEqual(self.cloud.sent[-1], ("ac1", "turnOff", "default"))
        self.assertEqual(self.heat(temperature=73)[1], [("ac1", "setAll", "23,5,1,on")])
        self.ask({"device": "AC", "power": "off"})
        self.outside = 70
        self.assertEqual(self.heat(temperature=73), ("Heat or cool air?", []))

    def test_rooms(self):
        self.assertIn("Bedroom ac, I not reach", self.ask({"device": "bedroom AC", "temperature": 70}))
        self.assertEqual(self.cloud.sent, [])
        self.assertIn("Living room and kitchen", self.ask({"device": "kitchen", "temperature": 70}))
        self.cloud.remotes.append({"deviceId": "ac2", "deviceName": "Bedroom AC", "remoteType": "DIY Air Conditioner"})
        with mock.patch.dict(os.environ, {"AC_ROOMS": "Air Conditioner: living room, kitchen; Bedroom AC: bedroom"}):
            self.make()
            self.cloud.sent.clear()
            self.assertEqual(self.ask({"device": "heat", "temperature": 70}), "Which room?")
            self.assertEqual(self.ask({"device": "bedroom", "temperature": 66}), "Bedroom AC: heat 66 degrees, sent.")
        self.assertEqual({s[0] for s in self.cloud.sent}, {"ac2"})

    def test_two_remotes_with_one_name_are_one_until_renamed(self):
        self.cloud.remotes.append({"deviceId": "ac2", "deviceName": "Air Conditioner", "remoteType": "Air Conditioner"})
        self.assertEqual(self.ask({"device": "AC", "temperature": 70}), "Living room and kitchen AC: heat 70 degrees, sent.")
        self.assertEqual([s[0] for s in self.cloud.sent], ["ac1", "ac2"] * 2)
        self.cloud.remotes[-1]["deviceName"] = "Kitchen AC"
        self.cloud.sent.clear()
        with mock.patch.dict(os.environ, {"AC_ROOMS": "Air Conditioner: living room; Kitchen AC: kitchen"}):
            self.make()
            self.assertEqual(self.ask({"device": "kitchen", "temperature": 68}), "Kitchen AC: heat 68 degrees, sent.")
            self.assertEqual({s[0] for s in self.cloud.sent}, {"ac2"})
            self.cloud.sent.clear()
            self.ask({"device": "kitchen", "temperature": 68}, {"device": "living room", "temperature": 72})
        self.assertEqual(sorted(s[0] for s in self.cloud.sent), ["ac1", "ac1", "ac2", "ac2"])

    def test_good_night_stops_a_second_signal(self):
        with mock.patch.object(home, "AGAIN_S", 0.3):
            self.home.new_turn(True)
            self.d.ability({"changes": [{"device": "AC", "temperature": 70}]})
            self.home.climate("off")
            time.sleep(0.4)
        self.assertEqual(len(self.cloud.sent), 1)

    def test_a_refusal(self):
        self.ask()
        self.cloud.fail["commands"] = OSError("no net")
        self.assertEqual(self.ask({"device": "AC", "temperature": 70}), "Problem: living room and kitchen AC not listen.")
        self.assertIsNone(self.d.last({"id": "ac1"}))


class TalkTests(DeviceBase):
    def test_how_it_is_now(self):
        self.ask({"device": "AC", "temperature": 70}, {"device": "lamp", "color": "red"})
        self.assertEqual(self.ask(), "")
        for part in ("lamp: on, 100%, color #ff0000", "TV lights: on, 50%", "last sent heat 70 degrees"):
            self.assertIn(part, self.out)

    def test_the_model_knows_the_names(self):
        self.ask()
        text = self.d.tool()["function"]["description"]
        self.assertIn("Lights: lamp, TV lights", text)
        self.assertIn("living room and kitchen AC", text)

    def test_by_the_sound_of_it(self):
        for text in ("make the lamp blue", "turn the lamp to 20 percent", "set the thermostat to 70", "TV lights purple please",
                     "turn the heat up", "make it a bit warmer", "dim the lights", "set it to 21 degrees",
                     "lower the temperature to 68"):
            self.assertTrue(devices.about_one(normalize(text)), text)
        for text in ("what's the temperature outside", "why is the sky blue", "tell me a story about a red lamp",
                     "turn it up", "I like blue", "play Purple Rain", "turn the TV up"):
            self.assertFalse(devices.about_one(normalize(text)), text)

    def test_lamp_on_written_down_as_something_else(self):
        self.ask()
        right = lambda t: devices.heard(t, self.d)
        for text in ("Live on.", "Lamb on", "the lamp on!", "Land on, please.", "Lam on"):
            self.assertEqual(right(text), "Lamp on.", text)
        self.assertEqual(right("Lamb off."), "Lamp off.")
        self.assertEqual(right("Turn the lamb blue"), "Turn the lamp blue")
        for text in ("Live off.", "Come on", "We live on the third floor", "I like lamb", "TV on.", "make lamb curry",
                     "Is the show live on Netflix?"):
            self.assertEqual(right(text), text)
        self.assertEqual(devices.heard("Live on.", devices.Devices(self.home)), "Live on.")     # (no lamp known)

    def test_an_unclear_switch_is_asked_about(self):
        self.ask()
        for text in ("Live off.", "Glove on", "the wamp on", "turn on"):
            note = devices.unclear(text, self.d)
            self.assertIn('"The lamp, or the TV lights?"', note, text)
        for text in ("Lamp on.", "Come on!", "Hold on", "TV off", "Lights off", "turn it on", "and so on", "Go on please",
                     "I have the day off", "music on", "Alex is working on", "what are you working on"):
            self.assertEqual(devices.unclear(text, self.d), "", text)

    def test_on_then_off(self):
        """Lights asked to go on don't go off by a misunderstanding, and do as soon as someone says off."""
        def say(text, **change):
            text = devices.heard(text, self.d)
            self.home.new_turn(True, said=text)
            return self.d.ability({"changes": [{"device": "lamp", **change}]})[1]
        self.ask()
        self.assertEqual(say("Turn on the lamb", power="on"), "Lamp on.")
        for change in ({"power": "off"}, {"brightness": 0}):
            self.assertEqual(say("yes", **change), home.LINES["on"])
        self.assertTrue(self.lamp.on)
        say("Live off.", power="on")         # unclear: he asks which
        self.assertEqual(say("the lamp", power="off"), "Lamp off.")
        say("Live on.", power="on")
        self.assertEqual(say("Lamb off", power="off"), "Lamp off.")

    def test_a_lamp_that_boils_is_blue(self):
        self.ask()
        right = lambda t: devices.heard(t, self.d)
        self.assertEqual(right("can you make the lamp boil?"), "can you make the lamp blue?")
        self.assertEqual(right("Turn the TV lights to read, please."), "Turn the TV lights to red, please.")
        for text in ("I said can you make the lamp blue, not boil?", "make the water boil", "can you turn the light on so I can read",
                     "Does the lamp boil?", "put the lamp on, the eggs boil"):
            self.assertEqual(right(text), text)

    def test_a_color_nobody_wrote_down(self):
        """What the nightly study may learn from."""
        self.assertTrue(devices.guessed("make the lamp grain", "Lamp green."))
        for question, reply in (("make the lamp green", "Lamp green."), ("lamp warm please", "Lamp warm white."),
                                ("make the lamp glow", "Lamp not boil."), ("TV lights blue", "TV lights blue, sent.")):
            self.assertFalse(devices.guessed(question, reply), question)


if __name__ == "__main__":
    unittest.main()
