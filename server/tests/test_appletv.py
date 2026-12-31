"""The Apple TV remote (brain/appletv.py), against a stand-in on this computer that speaks the Apple TV's own protocol:
real pairing, real encryption, real messages. No real Apple TV is looked for or touched."""
import asyncio
import contextlib
import importlib.util
import io
import os
import tempfile
import threading
import time
import unittest
from ipaddress import IPv4Address
from pathlib import Path
from unittest import mock

from brain import appletv, home, main

APPS = {"com.netflix.Netflix": "Netflix", "com.google.ios.youtube": "YouTube", "com.google.ios.youtubekids": "YouTube Kids",
        "com.spotify.client": "Spotify", "com.apple.TVMusic": "Music", "com.apple.TVWatchList": "TV",
        "com.disney.disneyplus": "Disney+", "com.amazon.aiv.AIVApp": "Prime Video"}
BUTTONS = {5: "menu", 7: "home", 8: "volume up", 9: "volume down", 12: "sleep", 13: "wake", 14: "play/pause"}
ID = "stand-in"


class PickTests(unittest.TestCase):
    def test_names_as_people_say_them(self):
        names = list(APPS.values())
        for said, app in {"netflix": "Netflix", "YouTube": "YouTube", "you tube": "YouTube", "youtube kids": "YouTube Kids",
                          "the Spotify app": "Spotify", "Disney Plus": "Disney+", "prime": "Prime Video",
                          "Apple Music": "Music", "Apple TV": "TV", "Netflicks": "Netflix", "Hulu": None, "": None,
                          "the": None}.items():
            self.assertEqual(appletv.pick(said, names), app, said)


class HeardTests(unittest.TestCase):
    def test_misheard_requests(self):
        with mock.patch.dict(os.environ, {"APPLE_TV_ID": "x", "APPLE_TV_KEY": "y"}):
            for said in ("posta TV", "Paws for TV.", "Pause the T.V.", "pose the TV please", "Paul the TV", "Paul's the TV", "Boswell TV", "Pause it TV", "Paused the TV", "Balls TV", "Pores the TV", "Here are Rocky's paws the TV"):
                self.assertEqual(appletv.heard(said), "Pause the TV.", said)
            self.assertEqual(appletv.heard("Here are Rocky's turn on the TV."), "Turn on the tv.")
            self.assertEqual(appletv.heard("He Rocky switch the TV off"), "Switch the tv off.")
            for said in ("Don't pause the TV", "Why did you pause the TV?", "What is a paws?", "Post a letter",
                         "Did Rocky turn on the TV", "Alex asked Rocky to turn on the TV", "Turn on the TV",
                         "Is there a post about TV?", "I paused the TV", "Play the TV", "Prime TV", "Bye TV", "Buy a TV", "Big TV", "Better TV", "Basketball TV", "Basement TV", "Pay TV", "Party TV", "Pull the TV", "Put the TV on", "Open Pluto TV", "Pluto TV", "What about TV", ""):
                self.assertEqual(appletv.heard(said), said)
        self.assertEqual(appletv.heard("posta TV"), "posta TV")       # no Apple TV here


@unittest.skipUnless(importlib.util.find_spec("pyatv"), "pyatv isn't installed")
class StandInTests(unittest.TestCase):
    wait_after = True

    def setUp(self):
        self.tv = StandIn()
        self.addCleanup(self.tv.stop)
        self.scans = 0
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.env = Path(self.dir.name) / ".env"
        self.env.write_text("OTHER=kept\n")
        for p in (mock.patch.dict(os.environ, {"APPLE_TV_ID": "", "APPLE_TV_KEY": "", "APPLE_TV_VOLUME": ""}),
                  mock.patch.object(appletv, "PRESS_S", 0), mock.patch.object(appletv, "FLAGS_S", 0.3), mock.patch.object(appletv, "SETTLE_S", 0.05), mock.patch.object(appletv, "WAKE_S", 0)):
            p.start()
            self.addCleanup(p.stop)
        self.remote = appletv.AppleTV(self.scan, Path(self.dir.name) / "count")
        p = mock.patch.object(appletv, "controller", self.remote)
        p.start()
        self.addCleanup(p.stop)

    async def scan(self, seconds):
        from pyatv import conf
        from pyatv.const import PairingRequirement, Protocol
        self.scans += 1
        if self.tv.gone:
            return []
        device = conf.AppleTV(IPv4Address("127.0.0.1"), "Living Room")
        device.add_service(conf.ManualService(ID, Protocol.Companion, self.tv.port, {},
                                              pairing_requirement=PairingRequirement.Mandatory))
        return [device]

    def pair(self, code="1111"):
        self.out = io.StringIO()
        with contextlib.redirect_stdout(self.out):
            return appletv.setup(self.scan, lambda _: code, self.env)

    def do(self, action, **args):
        with contextlib.redirect_stdout(io.StringIO()):
            self.remote.after = None
            told, self.line = self.remote.ability({"action": action, **args})
            if self.remote.after and self.wait_after:
                self.remote.after.join(10)
            return told

    def paired(self):
        self.assertTrue(self.pair())
        self.tv.got.clear()

    def test_pairing_saves_the_key_and_never_shows_it(self):
        self.assertTrue(self.pair())
        saved = self.env.read_text()
        self.assertIn("OTHER=kept", saved)
        key = os.environ["APPLE_TV_KEY"]
        self.assertIn(f"APPLE_TV_KEY={key}", saved)
        self.assertNotIn(key, self.out.getvalue())
        self.assertIn("YouTube", self.out.getvalue())
        self.assertEqual(self.tv.got, [])          # looking changes nothing

    def test_a_wrong_code_saves_nothing(self):
        for code in ("2222", "12", "hello"):
            with self.assertRaises(appletv.NotDone):
                self.pair(code)
        self.assertEqual(self.env.read_text(), "OTHER=kept\n")
        self.assertFalse(appletv.wanted())

    def test_buttons(self):
        self.paired()
        self.tv.state = None
        for action, sent in {"on": ["wake"], "off": ["sleep"], "play": ["play/pause"], "pause": ["play/pause"], "next": ["next"],
                             "previous": ["previous"], "home": ["home"], "back": ["menu"],
                             "louder": ["volume up"] * 6, "quieter": ["volume down"] * 6}.items():
            self.tv.got.clear()
            self.do(action)
            self.assertEqual(self.tv.got, sent, action)

    def test_louder_is_limited(self):
        self.paired()
        self.assertIn("15 steps", self.do("louder", steps=99))
        self.assertEqual(self.tv.got, ["volume up"] * 15)
        self.tv.got.clear()
        self.do("quieter", steps=99)
        self.assertEqual(self.tv.got, ["volume down"] * 30)

    def test_a_number_on_a_tv_that_takes_none(self):
        self.paired()
        with self.assertRaisesRegex(appletv.NotDone, "the number it shows now"):
            self.do("volume", level=20)
        self.assertEqual(self.tv.got, [])

    def test_counting_from_a_number_they_told_him(self):
        self.paired()
        self.assertIn("from 12 to 20", self.do("volume", level=20, now=12))
        self.assertEqual(self.tv.got, ["volume up"] * 8)
        self.do("quieter", steps=3)
        self.remote = appletv.AppleTV(self.scan, self.remote.count_file)      # a restart
        self.tv.got.clear()
        self.assertIn("from 17 to 10", self.do("volume", level=10))
        self.assertEqual(self.tv.got, ["volume down"] * 7)
        self.assertIn("from 10 to 25", self.do("volume", level=90))   # never far up at once
        self.assertIn("as far as I go", self.line)
        self.assertIn("I count TV at 25", self.line)
        self.tv.got.clear()
        self.assertIn("shows 40", self.do("volume", now=40))
        self.assertEqual(self.tv.got, [])

    def test_the_usual_volume(self):
        self.paired()
        with mock.patch.dict(os.environ, {"APPLE_TV_VOLUME": "35"}):
            self.assertIn("from 35 to 30", self.do("volume", level=30))
            self.tv.got.clear()
            self.tv.state = 1
            self.do("on")                                  # takes no number: no blind steps
            self.assertEqual(self.tv.got, ["wake"])
            self.tv.got.clear()
            self.tv.volume = 0.6
            self.do("on")
            self.assertEqual(self.tv.got, ["wake", "volume to 35"])
            self.tv.got.clear()
            self.tv.state, self.tv.volume = 3, 0.2
            with self.assertRaisesRegex(appletv.NotDone, "on already.*pause"):
                self.do("on")                              # on already: they may have set it so
            self.assertEqual(self.tv.got, ["wake"])

    def test_the_usual_volume_doesnt_hold_him_up(self):
        self.paired()
        self.wait_after, self.tv.state, self.tv.volume = False, 1, 0.6
        with mock.patch.dict(os.environ, {"APPLE_TV_VOLUME": "35"}), mock.patch.object(appletv, "WAKE_S", 1.0):
            began = time.monotonic()
            told = self.do("on")
            self.assertLess(time.monotonic() - began, 0.9)
            self.assertIn("name no volume", told)
            self.tv.state = 3
            self.do("volume", level=20)                    # asked meanwhile: that's what stays
            waking = [t for t in threading.enumerate() if t.name == "appletv-usual"]
            for t in waking:
                t.join(10)
        self.assertEqual(self.tv.got, ["wake", "volume to 20"])

    def test_a_volume_it_never_confirms_is_asked_for_again(self):
        self.paired()
        self.tv.volume, self.tv.mute_echo = 0.3, True
        with mock.patch.object(appletv, "ECHO_S", 0.3):
            self.do("volume", level=20)
            self.assertEqual(self.line, "TV says 20 now.")
            self.tv.stuck = True
            self.do("volume", level=10)
            self.assertEqual(self.line, "I ask for 10. TV says 20.")

    def test_whether_its_awake(self):
        self.assertIsNone(self.remote.awake())
        self.paired()
        self.assertTrue(self.remote.awake())
        self.tv.state = 1
        self.assertTrue(self.remote.awake())               # asked a moment ago
        self.do("off")
        self.assertFalse(self.remote.awake())
        self.remote._awake = None
        self.tv.silent = True
        with mock.patch.object(appletv, "AWAKE_WAIT_S", 0.3):
            self.assertIsNone(self.remote.awake())
        self.assertEqual(self.tv.got, ["sleep"])

    def test_a_number_where_it_can(self):
        self.paired()
        self.tv.volume = 0.10
        self.assertIn("at 20.", self.do("volume", level=20))
        self.assertEqual(self.line, "TV says 20 now.")
        self.assertEqual(self.tv.got, ["volume to 20"])
        self.assertIn("at 35", self.do("volume", level=90))
        self.assertIn("as far up as I go", self.line)
        self.assertEqual(self.tv.got[1:], ["volume to 35"])
        self.do("volume", level=0)
        self.assertEqual((self.tv.got[2:], self.line), (["volume to 0"], "TV says 0 now."))
        self.tv.volume, self.tv.stuck = 0.3, True
        self.do("volume", level=20)
        self.assertEqual(self.line, "I ask for 20. TV says 30.")      # only what it says itself
        for level in (None, "loud"):
            with self.assertRaises(appletv.NotDone):
                self.do("volume", level=level)

    def test_opening_an_app_wakes_it_first(self):
        self.paired()
        self.tv.state = 1
        self.assertIn("YouTube", self.do("open", app="youtube"))
        self.assertEqual(self.tv.got, ["wake", "open com.google.ios.youtube"])

    def test_an_app_it_doesnt_have(self):
        self.paired()
        with self.assertRaisesRegex(appletv.NotDone, "no app like \"Hulu\".*Netflix"):
            self.do("open", app="Hulu")
        self.assertEqual(self.tv.got, [])

    def test_an_app_installed_since(self):
        self.paired()
        self.tv.apps = {**APPS, "com.hulu.plus": "Hulu"}
        self.do("open", app="Hulu")
        self.assertEqual(self.tv.got[-1], "open com.hulu.plus")

    def test_asleep_there_is_nothing_to_pause(self):
        self.paired()
        self.tv.state = 1
        for action in ("pause", "play", "louder"):
            with self.assertRaisesRegex(appletv.NotDone, "asleep"):
                self.do(action)
        self.assertEqual(self.tv.got, [])

    def test_a_version_that_doesnt_say_if_its_asleep(self):
        self.paired()
        self.tv.state = None
        self.do("pause")
        self.assertEqual(self.tv.got, ["play/pause"])

    def test_found_again_after_it_restarted_on_another_port(self):
        self.paired()
        self.do("pause")
        scans = self.scans
        self.do("pause")
        self.assertEqual(self.scans, scans)        # known: no search
        self.tv.stop()
        self.tv = StandIn()
        self.do("pause")
        self.assertEqual((self.scans, self.tv.got), (scans + 1, ["play/pause"]))

    def test_gone_from_the_wifi(self):
        self.paired()
        self.tv.stop()
        self.tv.gone = True
        with self.assertRaisesRegex(appletv.NotDone, "isn't on the home WiFi"):
            self.do("pause")

    def test_no_answer_in_time(self):
        self.paired()
        self.tv.silent = True
        with mock.patch.object(appletv, "ENOUGH_S", 1.0), self.assertRaisesRegex(appletv.NotDone, "in time"):
            self.do("pause")

    def test_what_the_model_sees(self):
        self.assertEqual(appletv.tools(), [])
        with self.assertRaisesRegex(appletv.NotDone, "set up"):
            self.do("pause")
        self.paired()
        tool = appletv.tools()[0]["function"]
        self.assertIn("Netflix", tool["description"])
        self.assertNotIn(os.environ["APPLE_TV_KEY"], str(tool))
        self.assertIn(tool["name"], main.ABILITIES)

    def test_bad_requests(self):
        self.paired()
        for args in ({"action": "explode"}, {"action": "open"}, {}):
            with self.assertRaises(appletv.NotDone):
                self.remote.ability(args)
        self.do("louder", steps="lots")
        self.assertEqual(self.tv.got, ["volume up"] * appletv.STEPS)

    # ── waiting for it to wake ──

    def wait(self, going=lambda: True):
        woke = threading.Event()
        with mock.patch("builtins.print"):
            self.remote.on_next_wake(woke.set, going)
        self.addCleanup(self.finish)
        return woke

    def finish(self):
        self.tv.stop()
        self.tv.gone = True

    def until(self, what):
        end = time.monotonic() + 5
        while not what() and time.monotonic() < end:
            time.sleep(0.01)
        self.assertTrue(what())

    def test_it_waits_for_the_next_time_it_wakes(self):
        self.paired()
        links = self.tv.listening
        woke = self.wait()                     # it's awake already: that doesn't count
        self.until(lambda: self.tv.listening > links)
        self.assertFalse(woke.wait(0.2))
        self.tv.push(1)
        self.assertFalse(woke.wait(0.2))
        self.tv.push(3)
        self.assertTrue(woke.wait(3))
        self.assertEqual(self.tv.got, [])      # only listened

    def test_it_finds_out_when_the_signal_never_came(self):
        self.paired()
        self.tv.state = 1
        with mock.patch.object(appletv, "LOOK_S", 0.1):
            links = self.tv.listening
            woke = self.wait()
            self.until(lambda: self.tv.listening > links)
            self.tv.state = 3
            self.assertTrue(woke.wait(3))

    def test_the_connection_breaks_while_it_sleeps(self):
        self.paired()
        self.tv.state = 1
        links = self.tv.listening
        woke = self.wait()
        self.until(lambda: self.tv.listening > links)
        self.tv.cut(3)
        self.assertTrue(woke.wait(4))

    def test_refused_while_it_falls_asleep(self):
        self.paired()
        with mock.patch.object(appletv, "RETRY_S", (0.05,)), mock.patch.object(appletv, "LOOK_S", 0.05):
            woke = self.wait()
            self.until(lambda: self.tv.listening)
            self.tv.refuse, self.tv.state = True, 1
            self.assertFalse(woke.wait(0.5))
            links = self.tv.listening
            self.tv.refuse = False
            self.until(lambda: self.tv.listening > links)
            self.tv.state = 3
            self.assertTrue(woke.wait(4))

    def test_nothing_happens_once_something_else_was_asked(self):
        self.paired()
        self.tv.state = 1
        going = [True]
        links = self.tv.listening
        woke = self.wait(lambda: going[0])
        self.until(lambda: self.tv.listening > links)
        going[0] = False
        self.tv.push(3)
        self.assertFalse(woke.wait(0.5))


class LightsTests(unittest.TestCase):
    """The shortcut home.py runs on that wake."""

    def setUp(self):
        self.waits, self.did = [], []
        self.running, self.finish = threading.Event(), threading.Event()
        self.finish.set()
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.file = Path(self.dir.name) / "waiting"
        self.home = self.make()
        self.set({"TV_WAKE_SHORTCUT": "TV back", "GOVEE_LAN": "", "GOVEE_API_KEY": "", "SWITCHBOT_TOKEN": ""})
        p = mock.patch("builtins.print")
        self.print = p.start()
        self.addCleanup(p.stop)

    def make(self):
        def run(argv, timeout):
            self.running.set()
            self.finish.wait(5)
            self.did.append(argv[-1])
            return 0, "", ""

        def lights(on, newest):
            if not newest():
                raise home.lan_lights.LanError("they asked for something else meanwhile")
            self.did.append("cozy" if on else "off")
            return "cozy and on: the lamp"
        tv, nearby, sonos = mock.Mock(), mock.Mock(), mock.Mock()
        tv.on_next_wake = lambda act, going: self.waits.append((act, going))
        tv.wanted.return_value, tv.state.return_value = True, "on"
        nearby.all, nearby.run = lights, run
        sonos.wanted.return_value = ""
        h = home.Home(sonos=sonos, nearby=nearby, tv=tv, tv_file=self.file)
        h.tv_check = 0
        return h

    def set(self, env):
        p = mock.patch.dict(os.environ, env)
        p.start()
        self.addCleanup(p.stop)

    def test_after_cozy_and_after_off_only_the_newest_counts(self):
        for ask in (self.home.cozy, self.home.off):
            ask(("lights",))
        self.assertEqual([going() for _, going in self.waits], [False, True])
        for act, _ in self.waits:
            act()
        self.assertEqual(self.did, ["cozy", "off", "TV back"])
        self.assertIn("the Apple TV is on", self.print.call_args[0][0])

    def test_cozy_asked_while_the_shortcut_runs_is_what_stays(self):
        self.home.off(("lights",))
        self.did.clear()
        self.finish.clear()
        movie = threading.Thread(target=self.waits[0][0])
        movie.start()
        self.assertTrue(self.running.wait(2))
        cozy = threading.Thread(target=self.home.cozy, args=(("lights",),))
        cozy.start()
        time.sleep(0.1)
        self.assertEqual(self.did, [])            # it waits its turn
        self.finish.set()
        movie.join(3)
        cozy.join(3)
        self.assertEqual(self.did, ["TV back", "cozy"])
        self.assertTrue(self.file.exists())       # and waits for the next time the TV goes on

    def test_after_a_restart_he_still_waits(self):
        self.home.off(("lights",))
        self.waits.clear()
        again = self.make()
        again.resume()
        self.assertTrue(self.waits[0][1]())
        self.waits[0][0]()
        self.assertFalse(self.file.exists())      # done
        self.waits.clear()
        self.make().resume()
        self.assertEqual(self.waits, [])

    def test_not_for_ever(self):
        self.home.off(("lights",))
        with mock.patch.object(home, "TV_WAIT_S", 0):
            self.assertFalse(self.waits[0][1]())
            self.make().resume()
        self.assertEqual(len(self.waits), 1)

    def test_off_by_default(self):
        for env in ({"TV_WAKE_SHORTCUT": ""}, {"TV_WAKE_SHORTCUT": "TV back", "GOVEE_LAN": "off"}):
            self.set(env)
            self.home.cozy(("lights",))
        self.set({"GOVEE_LAN": ""})
        self.home.cozy(("climate",))
        self.assertEqual(self.waits, [])


class StandIn:
    """An Apple TV on 127.0.0.1, in a thread of its own."""

    def __init__(self):
        self.got, self.state, self.apps, self.gone, self.silent = [], 3, APPS, False, False
        self.loop, up = asyncio.new_event_loop(), threading.Event()
        self.stuck = self.refuse = self.mute_echo = False
        self.links, self.talks, self.listening, self.volume = [], [], 0, None     # (volume: 0 to 1, or it has none)

        def run():
            asyncio.set_event_loop(self.loop)
            self.server = self.loop.run_until_complete(self.loop.create_server(self._link, "127.0.0.1", 0))
            self.port = self.server.sockets[0].getsockname()[1]
            up.set()
            self.loop.run_forever()
            self.server.close()
            self.loop.close()
        self.thread = threading.Thread(target=run, daemon=True)
        self.thread.start()
        up.wait(5)

    def push(self, state):
        """It wakes (3) or falls asleep (1), and tells whoever listens."""
        def go():
            from pyatv.protocols.companion.connection import FrameType
            self.state = state
            for link in self.talks:
                if link.box and not link.transport.is_closing():
                    link.send_to_client(FrameType.E_OPACK, {"_i": "TVSystemStatus", "_t": 1, "_x": 9, "_c": {"state": state}})
        self.loop.call_soon_threadsafe(go)

    def cut(self, state):
        """Every connection breaks, and it's in that state after."""
        def go():
            self.state = state
            for t in self.links:
                t.abort()
        self.loop.call_soon_threadsafe(go)

    def stop(self):
        if self.thread.is_alive():
            def end():
                for t in self.links:
                    t.abort()
                self.server.close()
                self.loop.call_later(0.02, self.loop.stop)
            self.loop.call_soon_threadsafe(end)
            self.thread.join(5)

    def _link(self):
        from pyatv.auth.server_auth import SERVER_IDENTIFIER
        from pyatv.protocols.companion.connection import FrameType
        from pyatv.protocols.companion.server_auth import CompanionServerAuth
        from pyatv.support import chacha20, opack
        tv = self
        media = {1: "play", 2: "pause", 3: "next", 4: "previous"}

        class Link(CompanionServerAuth, asyncio.Protocol):
            def __init__(self):
                super().__init__("Living Room", SERVER_IDENTIFIER)
                self.buffer, self.box = b"", None

            def connection_made(self, transport):
                if tv.refuse:
                    self.transport = transport
                    return transport.abort()
                self.transport = transport
                tv.links.append(transport)
                tv.talks.append(self)

            def enable_encryption(self, output_key, input_key):
                self.box = chacha20.Chacha20Cipher(output_key, input_key, nonce_length=12)

            def send_to_client(self, frame_type, data):
                raw = opack.pack(data)
                size = len(raw) + (16 if self.box else 0)
                head = bytes([frame_type.value]) + size.to_bytes(3, "big")
                self.transport.write(head + (self.box.encrypt(raw, aad=head) if self.box else raw))

            def data_received(self, data):
                self.buffer += data
                while len(self.buffer) >= 4 and len(self.buffer) >= (n := 4 + int.from_bytes(self.buffer[1:4], "big")):
                    head, raw, self.buffer = self.buffer[:4], self.buffer[4:n], self.buffer[n:]
                    if self.box:
                        raw = self.box.decrypt(raw, aad=head)
                    kind, message = FrameType(head[0]), opack.unpack(raw)[0]
                    if kind == FrameType.E_OPACK:
                        self.message(message)
                    else:
                        self.handle_auth_frame(kind, message)

            def offers(self):
                self.send_to_client(FrameType.E_OPACK, {"_i": "_iMC", "_t": 1, "_x": 8, "_c": {
                    "_mcF": 3 + (0x100 if tv.volume is not None else 0)}})

            def message(self, m):
                what, c = m["_i"], m.get("_c") or {}
                if what == "_interest" and "TVSystemStatus" in c.get("_regEvents", []):
                    tv.listening += 1
                if what == "_interest" and "_iMC" in c.get("_regEvents", []):
                    self.offers()
                if tv.silent or m["_t"] != 2:        # (2: a request)
                    return
                answer = {}
                if what == "_sessionStart":
                    answer = {"_sid": 7}
                elif what == "FetchAttentionState":
                    if tv.state is None:
                        return self.send_to_client(FrameType.E_OPACK, {"_t": 3, "_x": m["_x"], "_em": "No request handler"})
                    answer = {"state": tv.state}
                elif what == "FetchLaunchableApplicationsEvent":
                    answer = dict(tv.apps)
                elif what == "_launchApp":
                    tv.got.append(f"open {c['_bundleID']}")
                elif what == "_mcc" and c["_mcc"] == 5:
                    answer = {"_vol": tv.volume}
                elif what == "_mcc" and c["_mcc"] == 6:
                    tv.volume = tv.volume if tv.stuck else c["_vol"]
                    tv.got.append(f"volume to {round(c['_vol'] * 100)}")
                    if not tv.mute_echo:
                        self.offers()
                elif what == "_mcc":
                    tv.got.append(media[c["_mcc"]])
                elif what == "_hidC" and c["_hBtS"] == 2:       # (let go of the button)
                    tv.got.append(BUTTONS[c["_hidC"]])
                self.send_to_client(FrameType.E_OPACK, {"_t": 3, "_x": m["_x"], "_c": answer})
        return Link()


if __name__ == "__main__":
    unittest.main()
