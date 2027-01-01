"""Making it cozy and "good night" (brain/home.py): made-up SwitchBot, Govee and Sonos. Nothing real is called."""
import asyncio
import base64
import contextlib
import hashlib
import hmac
import http.client
import io
import os
import tempfile
import time
import unittest
import urllib.error
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from brain import devices, home, main, music, people, voices, weather, who
from brain.ears import normalize

KEYS = {"SWITCHBOT_TOKEN": "tok-secret-1", "SWITCHBOT_SECRET": "sec-secret-2", "GOVEE_API_KEY": "gov-secret-3",
        "SONOS_SPEAKER": "auto", "COZY_MUSIC": "", "COZY_VOLUME": "", "GOVEE_COZY": ""}


class Cloud:
    """Both services."""

    def __init__(self):
        self.ran, self.set, self.headers = [], [], []
        self.scenes = {"1": "Rocky Heat", "2": "Rocky Heat Boost", "3": "Rocky Cool", "4": "Rocky All Off"}
        self.effects = {"lamp": {"Cozy sunset": 5, "Cozy embers lamp": 7}, "box": {"Cozy embers TV": 9}}
        self.offline, self.fail = set(), {}

    def __call__(self, url, headers, body=None, post=False):
        self.headers.append(headers)
        for part, error in self.fail.items():
            if part in url:
                raise error
        if url.endswith("/scenes"):
            return {"statusCode": 100, "body": [{"sceneId": k, "sceneName": v} for k, v in self.scenes.items()]}
        if url.endswith("/execute"):
            assert post
            self.ran.append(self.scenes[url.split("/")[-2]])
            return {"statusCode": 100, "body": {}}
        if url.endswith("/user/devices"):
            can = [{"instance": "powerSwitch"}, {"instance": "colorRgb"}]
            return {"code": 200, "data": [
                {"sku": "H6076", "device": "lamp", "deviceName": "Lamp", "capabilities": can},
                {"sku": "H6604", "device": "box", "deviceName": "TV box", "capabilities": can},
                {"sku": "SameModeGroup", "device": "9", "deviceName": "Group", "capabilities": can},
                {"sku": "H5080", "device": "plug", "deviceName": "Plug", "capabilities": can[:1]}]}
        p = body["payload"]
        if url.endswith("/diy-scenes"):
            options = [{"name": n, "value": v} for n, v in self.effects.get(p["device"], {}).items()]
            return {"code": 200, "payload": {"capabilities": [
                {"type": "devices.capabilities.diy_color_setting", "instance": "diyScene",
                 "parameters": {"options": options}}]}}
        if url.endswith("/state"):
            return {"code": 200, "payload": {"capabilities": [
                {"instance": "online", "state": {"value": p["device"] not in self.offline}}]}}
        c = p["capability"]
        self.set.append((p["device"], c["type"].split(".")[-1], c["instance"], c["value"]))
        return {"code": 200}


class Sonos:
    def __init__(self):
        self.played, self.error, self.on, self.paused = [], None, False, 0

    def wanted(self):
        return "auto"

    def play_if_quiet(self, name, volume=None):
        if self.error:
            raise self.error
        self.played.append((name, volume))
        return f"Playing {name} on the Sonos."

    def pause_if_playing(self):
        if self.error:
            raise self.error
        self.paused += self.on
        return self.on


class Base(unittest.TestCase):
    def setUp(self):
        self.cloud, self.sonos, self.outside = Cloud(), Sonos(), 40.0
        nearby = SimpleNamespace(all=mock.Mock(return_value="the lamp"), shortcut=lambda on: None)
        self.home = home.Home(home.SwitchBot(self.cloud), home.Govee(self.cloud), self.sonos, nearby)
        self.home.govee.settle = 0
        self.log = io.StringIO()
        for p in (mock.patch.dict(os.environ, KEYS), mock.patch.object(home, "AGAIN_S", 0.05),
                  mock.patch.object(home, "controller", self.home), contextlib.redirect_stdout(self.log),
                  mock.patch.object(weather, "_home", {"lat": 1.0, "lon": 2.0, "units": "f"}),
                  mock.patch.object(weather, "_forecast", lambda *a: {"current": {"temperature_2m": self.outside}})):
            p.__enter__()
            self.addCleanup(p.__exit__, None, None, None)


class HomeTests(Base):
    def ask(self, may=True, **args):
        self.home.new_turn(may)
        out, self.line = self.home.ability({"action": "cozy", **args})
        time.sleep(0.12)      # the second infrared command
        return out

    def test_all_of_it(self):
        out = self.ask()
        self.assertEqual(self.cloud.ran, ["Rocky Heat", "Rocky Heat"])
        self.assertEqual(self.sonos.played, [("jazz", 30)])
        for device, effect in (("lamp", 7), ("box", 9)):
            self.assertEqual([c[1:] for c in self.cloud.set if c[0] == device], [
                ("on_off", "powerSwitch", 1), ("diy_color_setting", "diyScene", effect), ("range", "brightness", 40)])
        self.assertEqual({c[0] for c in self.cloud.set}, {"lamp", "box"})
        self.assertNotIn("NOT done", out)

    def test_heat_or_cool_by_the_weather(self):
        for f, want in ((10, ["Rocky Heat Boost"] * 2), (31.9, ["Rocky Heat Boost"] * 2), (60, ["Rocky Heat"] * 2),
                        (70, []), (85, ["Rocky Cool"] * 2)):
            self.outside, self.cloud.ran = f, []
            self.ask(only=["climate"])
            self.assertEqual(self.cloud.ran, want, f)
        self.outside, self.cloud.ran = 70, []
        self.ask(only=["heat"])         # asked for by name
        self.assertEqual(self.cloud.ran, ["Rocky Heat"] * 2)
        self.cloud.ran = []
        weather._home["units"], self.outside = "c", 5
        self.ask(only=["climate"])
        self.assertEqual(self.cloud.ran, ["Rocky Heat"] * 2)

    def test_no_weather(self):
        with mock.patch.object(weather, "_forecast", side_effect=OSError):
            self.assertIn("heating: the weather service didn't answer", self.ask())
            self.assertEqual(self.cloud.ran, [])
            self.assertEqual(len(self.sonos.played), 1)
            self.ask(only=["heat"])
        self.assertEqual(self.cloud.ran, ["Rocky Heat"] * 2)

    def test_only_a_part(self):
        self.ask(only=["lights"])
        self.assertEqual((self.cloud.ran, self.sonos.played), ([], []))
        self.assertTrue(self.cloud.set)

    def test_one_part_fails_and_the_others_happen(self):
        cases = (("switch-bot", OSError("no net"), "heating: SwitchBot didn't answer"),
                 ("govee", urllib.error.HTTPError("u", 401, "no", {}, None), "lights: Govee doesn't accept the key"))
        for part, error, said in cases:
            self.setUp()
            self.cloud.fail[part] = error
            out = self.ask()
            self.assertIn(said, out)
            self.assertIn("Done: ", out)
            self.assertEqual(len(self.sonos.played), 1)
            self.assertEqual(bool(self.cloud.ran), part == "govee")
            self.assertEqual(bool(self.cloud.set), part != "govee")
        self.setUp()
        self.sonos.error = music.NoSuchFavorite("x")
        self.assertIn("music: no Sonos Favorite matches", self.ask())
        self.assertTrue(self.cloud.ran and self.cloud.set)

    def test_a_missing_scene_or_an_offline_lamp_is_said(self):
        self.cloud.scenes = {"1": "Movie"}
        self.cloud.offline = {"lamp"}
        out = self.ask()
        self.assertIn("no SwitchBot scene called Rocky Heat", out)
        self.assertIn("Lamp is offline (the other light worked)", out)

    def test_a_light_without_the_effect_turns_orange(self):
        self.cloud.effects = {}
        self.ask(only=["lights"])
        self.assertIn(("box", "color_setting", "colorRgb", home.ORANGE), self.cloud.set)

    def test_music_already_on_is_no_failure(self):
        self.sonos.error = music.Busy("x")
        out = self.ask()
        self.assertIn("left alone", out)
        self.assertNotIn("NOT done", out)

    def test_volume_setting(self):
        for given, want in (("45", 45), ("100", music.MAX_VOLUME), ("loud", 30)):
            with mock.patch.dict(os.environ, {"COZY_VOLUME": given, "COZY_MUSIC": "dinner jazz"}):
                self.ask(only=["music"])
            self.assertEqual(self.sonos.played[-1], ("dinner jazz", want))

    def test_he_says_only_what_was_done_and_short(self):
        self.ask()
        self.assertEqual(self.line, "Lights cozy. Heat, sent. Music plays.")
        self.assertIn("scene Rocky Heat (40 F outside)", self.log.getvalue())
        self.outside = 70
        self.ask(only=["climate"])
        self.assertEqual(self.line, "Mild outside, heat I leave.")
        self.sonos.on = True
        no_lights = {"GOVEE_API_KEY": "", "GOVEE_LAN": "off"}
        with mock.patch.dict(os.environ, no_lights):
            self.ask()
            self.assertIn("Problem: lights not work.", self.line)
            self.ask(action="off")
            self.assertEqual(self.line, "Heat off, sent. Music off.")
            self.ask(action="off", only=["lights", "heat"])
            self.assertEqual(self.line, "Heat off, sent. Problem: lights not turn off.")
            self.ask(action="off", only=["lights"])
            self.assertEqual(self.line, "Problem: lights not turn off.")

    def test_not_for_a_stranger_and_once_a_question(self):
        self.assertIn("Nothing done", self.ask(may=False))
        self.assertEqual((self.cloud.ran, self.cloud.set, self.sonos.played), ([], [], []))
        self.ask()
        self.assertIn("already", self.home.ability({"action": "off"})[0])

    def test_off(self):
        self.sonos.on = True
        self.assertNotIn("NOT done", self.ask(action="off"))
        self.assertEqual(self.cloud.ran, ["Rocky All Off"] * 2)
        self.assertEqual({c for c in self.cloud.set}, {(d, "on_off", "powerSwitch", 0) for d in ("lamp", "box")})
        self.assertEqual(self.sonos.paused, 1)

    def test_heat_then_off_sends_no_late_heat(self):
        with mock.patch.object(home, "AGAIN_S", 0.1):
            self.home.climate("heat")
            self.home.climate("off")
            time.sleep(0.3)
        self.assertEqual(self.cloud.ran, ["Rocky Heat", "Rocky All Off", "Rocky All Off"])

    def test_the_signature_and_no_key_in_what_he_says_or_logs(self):
        out = self.ask()
        h = next(h for h in self.cloud.headers if "sign" in h)
        want = hmac.new(b"sec-secret-2", f"tok-secret-1{h['t']}{h['nonce']}".encode(), hashlib.sha256).digest()
        self.assertEqual(base64.b64decode(h["sign"]), want)
        self.cloud.fail["http"] = urllib.error.HTTPError("https://x", 500, "tok-secret-1", {}, None)
        self.assertNotIn("secret", out + self.ask() + self.log.getvalue())

    def test_an_answer_cut_off_is_no_answer(self):
        for error in (http.client.IncompleteRead(b"x"), http.client.BadStatusLine("x")):
            self.cloud.fail = {"switch-bot": error, "govee": error}
            out = self.ask()
            self.assertIn("SwitchBot didn't answer", out)
            self.assertIn("Govee didn't answer", out)
            with tempfile.TemporaryDirectory() as d:        # and setup still saves the keys
                file = Path(d) / ".env"
                self.assertFalse(home.setup(lambda q: "some-key-1234", file))
                self.assertIn("GOVEE_API_KEY=some-key-1234", file.read_text())

    def test_he_stops_waiting_and_says_whats_pending(self):
        real = self.home.switchbot.run
        self.home.switchbot.run = lambda scene: (time.sleep(0.3), real(scene))
        with mock.patch.object(home, "ENOUGH_S", 0.1):
            t = time.monotonic()
            self.home.new_turn(True)
            out, line = self.home.ability({"action": "cozy"})
            self.assertIn("Still wait for heating.", line)
            self.assertLess(time.monotonic() - t, 0.25)
        self.assertIn("STILL GOING, so you don't know yet, and you must say so: heating", out)
        self.assertIn("the lights are cozy", out)
        self.home.off()                                      # asked before the heat's second command
        time.sleep(0.9)
        self.assertEqual(self.cloud.ran[-1], "Rocky All Off")
        self.assertIn("heating, late: heat command sent", self.log.getvalue())

    def test_off_overtakes_a_cozy_still_going(self):
        slow = lambda *a: (time.sleep(0.2), {"current": {"temperature_2m": 40}})[1]
        with mock.patch.object(weather, "_forecast", slow), mock.patch.object(home, "ENOUGH_S", 0.05):
            self.home.cozy(["climate"])
            self.home.off(["climate"])
            time.sleep(0.4)
        self.assertEqual(self.cloud.ran, ["Rocky All Off"] * 2)

    def test_off_when_the_sonos_cant_be_found(self):
        self.home.sonos = music.Sonos(discover=lambda: [])
        result = self.home.off()
        self.assertIn("music: the Sonos didn't answer", result.bad[0])
        self.assertIn("music not turn off", home.night_line(result))

    def test_off_finds_a_sonos_not_used_yet(self):
        paused = []
        den = SimpleNamespace(player_name="Den", group=None, pause=lambda: paused.append(1),
                              get_current_transport_info=lambda: {"current_transport_state": "PLAYING"})
        self.home.sonos = music.Sonos(discover=lambda: [den])
        self.assertIn("the music is paused", self.home.off(["music"]).good.values())
        self.assertEqual(paused, [1])

    def test_without_a_govee_key_the_lights_go_over_the_wifi(self):
        with mock.patch.dict(os.environ, {"GOVEE_API_KEY": ""}):
            self.assertIn("the lamp", self.ask())
            self.assertEqual(self.home.nearby.all.call_args[0][0], True)
            self.assertEqual(self.cloud.set, [])
            self.home.nearby.all.side_effect = home.lan_lights.LanError("no light answered")
            self.assertIn("lights: no light answered", self.ask())
            with mock.patch.dict(os.environ, {"GOVEE_LAN": "off"}):
                self.assertIn("Govee isn't set up", self.ask())
        self.ask()
        self.assertTrue(self.cloud.set)

    def test_no_keys_no_ability(self):
        with mock.patch.dict(os.environ, {k: "" for k in home.KEYS}):
            self.assertEqual(home.tools(self.home), [])
        self.assertEqual(len(home.tools(self.home)), 1)

    def test_setup(self):
        with tempfile.TemporaryDirectory() as d:
            file = Path(d) / ".env"
            file.write_text("LLM_API_KEY=keep\nGOVEE_API_KEY=\n#end")
            answers = iter(["token-aaaa", "secret-bbbb", "govee-\\1-cccc"])
            self.assertTrue(home.setup(lambda q: next(answers), file))
            self.assertEqual(file.read_text(), "LLM_API_KEY=keep\nGOVEE_API_KEY=govee-\\1-cccc\n#end\n"
                                               "SWITCHBOT_TOKEN=token-aaaa\nSWITCHBOT_SECRET=secret-bbbb\n")
            self.assertEqual(file.stat().st_mode & 0o777, 0o600)
            self.assertEqual(os.listdir(d), [".env"])
        self.assertNotIn("aaaa", self.log.getvalue())
        self.assertEqual((self.cloud.ran, self.cloud.set), ([], []))      # it only looked


class PhraseTests(unittest.TestCase):
    def test_calling_him_without_the_hey(self):
        for text in ("Rocky, I'm home, can we make it nice and cozy?", "Rocky, we're home!", "I'm home, Rocky.",
                     "Rocky, can you make it cozy in here", "Okay Rocky, I just got home", "Good night, Rocky.",
                     "Rocky, goodnight"):
            self.assertTrue(home.calls_him(normalize(text)), text)
        for text in ("I'm home!", "Rocky is a great movie", "Good night, Sandra", "I watched Rocky, then I'm home alone",
                     "We made it cozy", "Rocky, what's nine times nine?"):
            self.assertFalse(home.calls_him(normalize(text)), text)

    def test_words_held_back_only_for_a_home_request(self):
        for text in ("Rocky, I'm home, make it nice and cozy", "turn off the lights", "Turn the heat on please", "Lights off",
                     "make this place warmer", "it's cold in here", "I'm going to bed", "switch everything off"):
            self.assertTrue(home.about_home(normalize(text)), text)
        for text in ("Tell me a long story about a cold night", "tell me a story about a cozy house", "What's a light year?",
                     "I'm off tomorrow", "is it cold outside", "what do you think of home cooking", "That's cool",
                     "How do heat pumps work?", "Take off your hat"):
            self.assertFalse(home.about_home(normalize(text)), text)

    def test_good_night(self):
        for text in ("Good night", "Goodnight, Rocky!", "Okay, good night Rocky, turn everything off please"):
            self.assertTrue(home.good_night(normalize(text)), text)
        for text in ("Good night, Sandra", "It was a good night", "Say good night to Alex", "Go to sleep"):
            self.assertFalse(home.good_night(normalize(text)), text)

    def test_the_line(self):
        off = {"heating": "off command sent to the heating and cooling", "music": "the music is paused"}
        self.assertEqual(home.night_line(home.Result(off, [], [])), "Heat off, sent. Music off. Good night, crew.")
        self.assertIn("lights not turn off", home.night_line(home.Result(off, ["lights: no answer"], [])))
        self.assertEqual(home.night_line(home.Result({}, ["lights: x"], [])), home.LINES["none"])
        line = home.night_line(home.Result({"lights": "the lights are off"}, ["music: y"], ["heating"]))
        self.assertEqual(line, "Lights off. Problem: music not turn off. Still wait for heating. Good night, crew.")
        asked = home.Result({"lights": "the shortcut to turn the lights off ran; the lamp is off, the other lights can't be checked"}, [], [])
        self.assertIn("Lights off, sent.", home.night_line(asked))


class WhoTests(Base):
    """Who may, and what "good night, Rocky" does, through his real listening code."""

    def setUp(self):
        super().setUp()
        self.view, self.speaker, self.said = [], None, []
        self.model = mock.AsyncMock(return_value=True)

        async def nothing(*a, **k):
            return None

        async def say(line):
            self.said.append(line)
        roster = {"alex": {"name": "Alex", "home": True, "human": True},
                  "walter": {"name": "Walter", "home": False, "human": False}}
        for target, name, value in (
                (people, "roster", lambda: roster), (people.recognizer, "during", lambda a, b: (self.view, False)),
                (people.recognizer, "ready", True), (who, "asker", SimpleNamespace(
                    current=lambda: self.speaker, hear=lambda turn, norm, at: self.is_(self.sounds, at=at))),
                (main, "_call_until", 0.0), (main, "_home_ok_at", -1e9), (main, "awake_until", 0.0),
                (main, "_called_at", 0.0), (main, "say", say), (main, "converse", self.model),
                (main, "send_to_robot", nothing), (main, "wake_up", nothing), (main, "fall_asleep", nothing),
                (main, "voice_turn", nothing), (main, "tracker", None),
                (main, "game", main.pictionary.Game()), (main, "focus", main.focus_mode.Focus()),
                (main, "watcher", main.watch_mode.Watcher()), (main, "first_hello", main.FirstHello(""))):
            p = mock.patch.object(target, name, value)
            p.start()
            self.addCleanup(p.stop)
        self.sounds = None

    def is_(self, name, how="voice", at=100.0):
        self.speaker = who.Speaker(name, 0.9 if name else 0.0, None, how if name else "a voice he can't place", at, at)

    def may(self, at=100.0, text="make it cozy"):
        return main.home_allowed(at, text)

    def test_by_voice(self):
        for name, how, want in (("Alex", "voice", True), ("Walter", "voice", False), ("Alex", "said so", False),
                                (None, "", False)):
            self.is_(name, how)
            self.assertEqual(self.may(), want, (name, how))

    def waits(self, asked, answer, before, after=voices.NO_GUESS, wait=5.0):
        """He didn't know who asked; then they say it. What he does then."""
        async def turn(at):
            return None if after is voices.NO_GUESS else SimpleNamespace(guess=after)
        now = time.time()
        for name, value in (("_who_waits", None), ("_who_said", None), ("_call_until", 0.0), ("voice_turn", turn),
                            ("awake_until", now + 60), ("_meant", lambda *a: "")):
            p = mock.patch.object(main, name, value)
            p.start()
            self.addCleanup(p.stop)
        self.model.reset_mock()
        self.said.clear()
        self.speaker = who.Speaker(None, 0.0, None, "a voice he can't place", now, now + 1, before)
        main.home_waits(asked, False, now)
        asyncio.run(main._handle_heard((answer, now + wait, now + wait + 0.5, now + wait + 1, 0.02)))
        return [c.args[0] for c in self.model.await_args_list]

    def test_who_is_asking_and_then_it_is_done(self):
        """2027-01-01: "who's asking?", and the answer did nothing, again and again."""
        alex = voices.Guess("Alex", 0.45, False)
        for answer in ("Alex.", "It's Alex.", "I'm Alex", "It's me, Alex"):
            self.assertEqual(self.waits("Turn off the lights.", answer, alex), ["Turn off the lights."], answer)
        now = main._who_said[2]
        self.is_(None, at=now)
        self.assertTrue(self.may(at=now))                                   # that turn
        later = lambda score, name="Alex": who.Speaker(None, 0.0, None, "a voice he can't place", now + 60, now + 61,
                                                       voices.Guess(name, score, False))
        for s, want in ((later(0.42), True), (later(0.1), False), (later(0.42, "Walter"), False)):
            self.speaker = s
            self.assertEqual(self.may(at=now + 60), want)                   # the next ones: he doesn't ask again
        self.speaker = later(0.42)._replace(started_at=now + 700)
        self.assertFalse(self.may(at=now + 700))

    def test_he_looks_before_he_says_no(self):
        """2027-01-01: asked from asleep he said no, and recognized them two seconds later."""
        async def turn(at):
            return None
        for found in (True, False):
            at, finder = time.time(), SimpleNamespace(active=True)
            self.sounds, self.said[:], self.view[:] = None, [], []
            with mock.patch.multiple(main, finder=finder, _call_until=at + 12, _who_said=None, voice_turn=turn), \
                    mock.patch.object(home.controller, "wanted", lambda: True):
                async def go():
                    look = asyncio.ensure_future(main.home_look_first("Turn off the lights.", at))
                    await asyncio.sleep(0.15)
                    self.assertFalse(look.done())
                    self.assertFalse(self.may(at=at))
                    if found:
                        self.view.append("Alex")
                    finder.active = False
                    await look
                asyncio.run(go())
                self.assertEqual(self.said, [home.LINES["look first"]])
                self.assertEqual(self.may(at=at), found)
        with mock.patch.multiple(main, finder=SimpleNamespace(active=True), voice_turn=turn), mock.patch.object(home.controller, "wanted", lambda: True):
            self.said.clear()
            asyncio.run(main.home_look_first("What time is it?", at))      # not about the house: no waiting
            self.sounds = "Alex"
            asyncio.run(main.home_look_first("Turn off the lights.", at))    # he knows the voice
            self.assertEqual(self.said, [])

    def test_everyday_things_need_no_name(self):
        """He asks who it is only for what matters: turning things off."""
        now = time.time()
        self.speaker = who.Speaker(None, 0.0, None, "a voice he can't place", now, now + 1, voices.Guess("Alex", 0.12, False))
        for until, show, score, want in ((now + 12, False, 0.12, True), (now - 1, False, 0.12, False), (now + 12, True, 0.12, False),
                                         (now + 12, True, 0.42, True)):
            self.speaker = self.speaker._replace(guess=voices.Guess("Alex", score, False))
            with mock.patch.multiple(main, _call_until=until, _over_show=show):
                self.assertEqual(main.home_everyday(now), want, (until - now, show, score))
        with mock.patch.multiple(main, _call_until=now + 12, _who_waits=None):
            main.home_waits("Turn on cozy mode.", False, now)
            self.assertIsNone(main._who_waits)
            main.home_waits("Turn off the lights.", False, now)
            self.assertIsNotNone(main._who_waits)
        h = home.Home(mock.Mock(), mock.Mock(), sonos=mock.Mock(), nearby=mock.Mock(), tv=mock.Mock())
        h.cozy = h.off = mock.Mock(return_value=home.Result({"lights": "the lights are cozy"}, [], []))
        h.new_turn(False, said="make it cozy", everyday=True)
        self.assertEqual(h.ability({"action": "off"})[1], home.LINES["who"])
        h.cozy.assert_not_called()
        self.assertNotIn(h.ability({"action": "cozy"})[1], home.LINES.values())
        h.cozy.assert_called_once()

    def test_what_takes_someone_who_lives_here(self):
        for change, want in (({"device": "lamp", "power": "on"}, False), ({"device": "lamp", "color": "red"}, False),
                             ({"device": "lamp", "power": "off"}, True), ({"device": "lamp", "brightness": 0}, True),
                             ({"device": "ac", "temperature": 21, "unit": "C"}, False), ({"device": "ac", "temperature": 30, "unit": "C"}, True),
                             ({"device": "ac", "temperature": 70, "unit": "F"}, False), ("lamp", True)):
            self.assertEqual(devices.serious(change), want, change)

    def test_his_face_will_do_too(self):
        with mock.patch.object(people.recognizer, "lately", lambda crew, a, b: ("Alex", b, "")):
            self.assertEqual(self.waits("Turn off the lights.", "Alex.", voices.Guess("Alex", 0.1, False)), ["Turn off the lights."])

    def test_saying_a_name_is_not_enough(self):
        for before, after in ((voices.Guess("Alex", 0.12, False), voices.NO_GUESS), (voices.Guess("Walter", 0.4, False), voices.NO_GUESS),
                              (voices.NO_GUESS, voices.NO_GUESS), (voices.Guess("Alex", 0.45, False), voices.Guess("Walter", 0.7, True))):
            self.assertEqual(self.waits("Turn off the lights.", "Alex.", before, after), [])
            self.assertEqual(self.said, [home.LINES["who no"]])
        self.assertEqual(self.waits("Turn off the lights.", "Walter.", voices.Guess("Walter", 0.5, False)), [])   # a guest
        alex = voices.Guess("Alex", 0.45, False)
        self.assertEqual(self.waits("Turn off the lights.", "Alex.", alex, wait=main.WHO_S + 1), [])              # too late
        self.assertEqual(self.waits("What time is it?", "Alex.", alex), [])                                     # nothing for the house
        self.assertEqual(self.waits("Turn off the lights.", "Alex is in the kitchen.", alex), [])

    def test_an_unplaced_voice_needs_his_name_and_a_face(self):
        self.is_(None)
        self.view = ["Alex"]
        self.assertFalse(self.may())                       # the TV, with Alex on the sofa
        main._call_until = 105.0
        self.assertTrue(self.may())
        self.view = ["Walter"]
        self.assertFalse(self.may())

    def looks(self, *seen, now=120.0):
        """What the camera saw: (when, name or how alike an unknown face is to Alex, faces in all)."""
        def look(at, who_, total=1):
            f = (who_, 0.6, 0.1, 60, None) if isinstance(who_, str) else (None, 0.1, -1.0, 60, who_)
            return people.Look(at, [] if who_ is None else [f], total)
        for target, name, value in ((people.recognizer, "looks", [look(*s) for s in seen]),
                                    (people.recognizer, "gallery", SimpleNamespace(like=lambda n, f, *k: f)),
                                    (time, "time", lambda: now)):
            p = mock.patch.object(target, name, value)
            p.start()
            self.addCleanup(p.stop)

    def unsure(self, guess, how="a voice he can't place", name=None):
        self.speaker = who.Speaker(name, 0.0, None, how, 100.0, 102.0, guess)

    def test_a_face_seen_just_before_counts_with_his_name(self):
        """As it was on the sofa: found by face, then a voice too unlike to be sure, twice."""
        main._call_until = 130.0
        self.looks((97.0, "Alex"), (99.0, None, 0))
        for score in (0.37, 0.27):
            self.unsure(voices.Guess("Alex", score, False))
            self.assertTrue(self.may(text="turn everything off"), score)
        self.unsure(voices.NO_GUESS)                               # too short to tell, or no voices learned
        self.assertTrue(self.may())
        main._call_until = 0.0                                     # without his name
        self.assertFalse(self.may(text="turn everything off"))

    def test_when_a_face_seen_just_before_does_not_count(self):
        main._call_until = 130.0
        near = voices.Guess("Alex", 0.37, False)
        for why, seen, want in (
                ("too long ago", [(69.0, "Alex")], False), ("nobody", [(99.0, None, 0)], False),
                ("a guest since", [(90.0, "Alex"), (95.0, "Walter")], False),
                ("a stranger since", [(90.0, "Alex"), (95.0, 0.1), (95.5, 0.1), (96.0, 0.1)], False),
                ("one bad look since", [(90.0, "Alex"), (95.0, 0.1), (95.5, None, 0)], True),
                ("someone next to them", [(95.0, "Alex", 2)], False),
                ("turned away since", [(90.0, "Alex"), (95.0, 0.35)], True),
                ("a guest before", [(80.0, "Walter"), (95.0, "Alex")], True)):
            self.looks(*seen)
            self.unsure(near)
            self.assertEqual(self.may(), want, why)
        self.looks((97.0, "Alex"))
        for why, guess, how, name in (("like a guest", voices.Guess("Walter", 0.3, False), "a voice he can't place", None),
                                      ("like nobody", voices.Guess("Alex", 0.1, False), "a voice he can't place", None),
                                      ("says Walter", near, "said so", "Walter"),
                                      ("says not Alex", voices.NO_GUESS, "said not Alex", None)):
            self.unsure(guess, how, name)
            self.assertFalse(self.may(), why)
        self.looks()
        self.unsure(near, "said so", "Alex")                       # a name said is no proof
        self.assertFalse(self.may(text="this is Alex, turn everything off"))

    def test_what_he_says_when_not(self):
        for guest in (False, True):
            self.home.new_turn(False, guest)
            self.assertEqual(self.home.ability({"action": "off"})[1], home.LINES["guest" if guest else "who"])
        self.is_("Walter")
        self.assertTrue(main.home_guest(100.0))
        self.is_(None)
        self.assertFalse(main.home_guest(100.0))
        self.assertEqual(self.cloud.ran, [])

    def test_his_name_alone_is_not_enough_before_he_can_tell_people_apart(self):
        self.is_(None)
        main._call_until = 105.0
        with mock.patch.object(people.recognizer, "ready", False), \
                mock.patch.object(voices.recognizer.voices, "prints", {}):
            self.assertFalse(self.may())

    def test_a_short_yes_right_after(self):
        yes = lambda: setattr(self, "speaker", who.Speaker(None, 0.45, "Alex", "just spoke", 110.0, 110.0))
        yes()
        self.assertFalse(self.may(110.0, "yes please"))
        self.is_("Alex")
        self.assertTrue(self.may())
        yes()
        self.assertTrue(self.may(110.0, "yes please"))
        self.assertFalse(self.may(110.0, "make it as warm as you can in here"))

    def test_typed_yes_his_own_notes_no(self):
        self.assertTrue(self.may(None))
        self.assertFalse(self.may(None, "(Nobody said anything. Start a talk.)"))

    def hear(self, text):
        now = time.time()
        asyncio.run(main._handle_heard((text, now, now, now, 1.0)))
        time.sleep(0.12)

    def test_he_wakes_for_im_home(self):
        self.hear("Rocky, I'm home, can we make it nice and cozy?")
        self.model.assert_called_once()

    def test_without_keys_he_only_answers(self):
        with mock.patch.dict(os.environ, {k: "" for k in home.KEYS}):
            self.hear("Rocky, I'm home!")
        self.model.assert_called_once()
        self.assertEqual(self.cloud.ran, [])

    def test_good_night(self):
        self.sounds = "Alex"
        self.hear("Good night, Rocky.")
        self.assertEqual(self.said, ["Lights off. Heat off, sent. Good night, crew."])
        self.assertEqual(self.cloud.ran, ["Rocky All Off"] * 2)
        self.model.assert_not_called()

    def test_a_pause_after_his_name(self):
        self.sounds = "Alex"
        self.hear("Hey Rocky.")
        self.hear("Good night.")
        self.assertEqual(self.cloud.ran, ["Rocky All Off"] * 2)
        self.model.assert_not_called()
        self.hear("Hey Rocky.")
        self.hear("I'm home, can we make it nice and cozy?")
        self.model.assert_called_once()
        self.assertTrue(self.model.call_args.kwargs["keep_up"])     # (as said to him by name)

    def test_a_pause_after_his_name_from_a_stranger(self):
        self.sounds = "Walter"
        self.hear("Hey Rocky.")
        self.hear("Good night.")
        self.assertEqual((self.said, self.cloud.ran), ([home.LINES["guest night"]], []))

    def test_good_night_long_after_his_name_only_sleeps(self):
        self.sounds = "Alex"
        self.hear("Hey Rocky.")
        main._called_at -= 60
        with mock.patch.object(main, "_meant", lambda *a: "a reply"):
            self.hear("Good night.")
        self.assertEqual((self.said, self.cloud.ran), ([main.personality.LINES["sleep"]], []))

    def test_good_night_from_the_tv(self):
        self.hear("Good night, Rocky.")
        self.assertEqual(self.said, [home.LINES["who night"]])
        self.assertEqual(self.cloud.ran, [])

    def test_plain_sleep_leaves_the_house_alone(self):
        self.sounds = "Alex"
        self.hear("Hey Rocky, go to sleep.")
        self.assertEqual(self.said, [main.personality.LINES["sleep"]])
        self.assertEqual(self.cloud.ran, [])


if __name__ == "__main__":
    unittest.main()
