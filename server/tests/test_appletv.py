"""The Apple TV remote (brain/appletv.py), against a stand-in on this computer that speaks the Apple TV's own protocol:
real pairing, real encryption, real messages. No real Apple TV is looked for or touched."""
import asyncio
import contextlib
import importlib.util
import io
import os
import tempfile
import threading
import unittest
from ipaddress import IPv4Address
from pathlib import Path
from unittest import mock

from brain import appletv, main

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


@unittest.skipUnless(importlib.util.find_spec("pyatv"), "pyatv isn't installed")
class StandInTests(unittest.TestCase):
    def setUp(self):
        self.tv = StandIn()
        self.addCleanup(self.tv.stop)
        self.scans = 0
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.env = Path(self.dir.name) / ".env"
        self.env.write_text("OTHER=kept\n")
        for p in (mock.patch.dict(os.environ, {"APPLE_TV_ID": "", "APPLE_TV_KEY": ""}),
                  mock.patch.object(appletv, "PRESS_S", 0), mock.patch.object(appletv, "WAKE_S", 0)):
            p.start()
            self.addCleanup(p.stop)
        self.remote = appletv.AppleTV(self.scan)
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
            return self.remote.ability({"action": action, **args})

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
        for action, sent in {"on": ["wake"], "off": ["sleep"], "play": ["play"], "pause": ["pause"], "next": ["next"],
                             "previous": ["previous"], "home": ["home"], "back": ["menu"],
                             "louder": ["volume up"] * 2, "quieter": ["volume down"] * 2}.items():
            self.tv.got.clear()
            self.do(action)
            self.assertEqual(self.tv.got, sent, action)

    def test_louder_is_limited(self):
        self.paired()
        self.assertIn("5 steps", self.do("louder", steps=99))
        self.assertEqual(self.tv.got, ["volume up"] * 5)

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
        self.assertEqual(self.tv.got, ["pause"])

    def test_found_again_after_it_restarted_on_another_port(self):
        self.paired()
        self.do("pause")
        scans = self.scans
        self.do("pause")
        self.assertEqual(self.scans, scans)        # known: no search
        self.tv.stop()
        self.tv = StandIn()
        self.do("pause")
        self.assertEqual((self.scans, self.tv.got), (scans + 1, ["pause"]))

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
        self.assertEqual(self.tv.got, ["volume up"] * 2)


class StandIn:
    """An Apple TV on 127.0.0.1, in a thread of its own."""

    def __init__(self):
        self.got, self.state, self.apps, self.gone, self.silent = [], 3, APPS, False, False
        self.loop, up = asyncio.new_event_loop(), threading.Event()
        self.links = []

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
                self.transport = transport
                tv.links.append(transport)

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

            def message(self, m):
                what, c = m["_i"], m.get("_c") or {}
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
                elif what == "_mcc":
                    tv.got.append(media[c["_mcc"]])
                elif what == "_hidC" and c["_hBtS"] == 2:       # (let go of the button)
                    tv.got.append(BUTTONS[c["_hidC"]])
                self.send_to_client(FrameType.E_OPACK, {"_t": 3, "_x": m["_x"], "_c": answer})
        return Link()


if __name__ == "__main__":
    unittest.main()
