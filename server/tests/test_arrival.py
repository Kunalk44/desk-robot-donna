"""Music when you come home (brain/arrival.py): over a real local connection, with a made-up speaker."""
import contextlib
import http.client
import io
import json
import os
import socket
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import requests

from brain import arrival, music

SECRET = "t" * 43


class Speaker:
    def __init__(self):
        self.player_name, self.volume, self.group, self.play_mode = "Den", 20, None, "NORMAL"
        self.state, self.done, self.fail = "STOPPED", [], None
        favorite = SimpleNamespace(title="Dinner Jazz", resources=[SimpleNamespace(uri="x-sonosapi-stream:s1")],
                                   resource_meta_data="<meta/>")
        self.music_library = SimpleNamespace(get_sonos_favorites=lambda complete_result: [favorite])
        self.music_source_from_uri = lambda uri: "RADIO"

    def get_current_transport_info(self):
        if self.fail:
            raise self.fail
        return {"current_transport_state": self.state}

    def play_uri(self, uri, meta, title):
        self.done.append((title, self.volume))


class ArrivalTests(unittest.TestCase):
    def setUp(self):
        p = patch.dict(os.environ, {"SONOS_SPEAKER": "auto", "ARRIVAL_TOKEN": SECRET})
        p.start()
        self.addCleanup(p.stop)
        self.log = io.StringIO()
        out = contextlib.redirect_stdout(self.log)
        out.__enter__()
        self.addCleanup(out.__exit__, None, None, None)
        self.speaker = Speaker()
        self.sonos = music.Sonos(discover=lambda: [self.speaker])
        self.srv = arrival.Server(("127.0.0.1", 0), SECRET, self.sonos.play_if_quiet)
        threading.Thread(target=self.srv.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()
        self.addCleanup(self.srv.server_close)
        self.addCleanup(self.srv.shutdown)

    def ask(self, body='{"name": "Dinner Jazz"}', auth=f"Bearer {SECRET}", path="/play", method="POST", **headers):
        c = http.client.HTTPConnection("127.0.0.1", self.srv.server_port, timeout=5)
        if auth is not None:
            headers["Authorization"] = auth
        c.request(method, path, body, headers)
        r = c.getresponse()
        text = r.read()
        c.close()
        return r.status, json.loads(text) if r.headers.get_content_type() == "application/json" else text

    def test_plays_the_favorite(self):
        self.assertEqual(self.ask(), (200, {"ok": True, "message": "Playing Dinner Jazz on the Sonos."}))
        self.assertEqual(self.speaker.done, [("Dinner Jazz", 20)])

    def test_the_token_comes_first(self):
        for auth in (None, "", SECRET, "Bearer ", "Bearer wrong", f"bearer {SECRET}", f"Bearer {SECRET}x", "Bearer \xe9"):
            for path in ("/play", "/status", "/"):
                self.assertEqual(self.ask(auth=auth, path=path)[0], 401, (auth, path))
        self.assertEqual(self.ask(Origin="http://evil.example")[0], 401)
        self.assertEqual(self.speaker.done, [])

    def test_nothing_else_is_there(self):
        for path in ("/", "/status", "/frame.jpg", "/play/", "/play?x=1", "/launcher/settings"):
            self.assertEqual(self.ask(path=path)[0], 404, path)
        for method in ("GET", "HEAD", "PUT", "DELETE", "OPTIONS"):
            self.assertEqual(self.ask(method=method)[0], 501, method)
        self.assertEqual(self.speaker.done, [])

    def test_odd_bodies(self):
        for body in ("", "x", "[]", "null", "{}", '{"name": ""}', '{"name": 5}', '{"name": ["Dinner Jazz"]}', "[" * 900,
                     json.dumps({"name": "x" * 2000}), b"\xff\xfe"):
            self.assertEqual(self.ask(body)[0], 400, body[:20])
        for size in ("-1", "1e3", "99999999"):
            self.assertEqual(self.ask(**{"Content-Length": size})[0], 400, size)
        # only a name counts: no other action gets through
        self.ask('{"name": "Dinner Jazz", "action": "volume", "level": 100}')
        self.assertEqual((self.speaker.volume, len(self.speaker.done)), (20, 1))

    def test_leaves_music_alone(self):
        for state in ("PLAYING", "TRANSITIONING", None):
            self.speaker.state = state
            code, answer = self.ask()
            self.assertEqual((code, answer["ok"]), (409, False))
        self.assertEqual(self.speaker.done, [])
        self.speaker.state = "PAUSED_PLAYBACK"
        self.assertEqual(self.ask()[0], 200)

    def test_never_starts_loud(self):
        self.speaker.volume = 95
        self.ask()
        self.assertEqual(self.speaker.done, [("Dinner Jazz", music.MAX_VOLUME)])

    def test_turns_every_grouped_speaker_down(self):
        other = SimpleNamespace(volume=80, is_visible=True)
        self.speaker.is_visible = True
        self.speaker.group = SimpleNamespace(coordinator=self.speaker, members=[self.speaker, other])
        self.ask()
        self.assertEqual((self.speaker.volume, other.volume), (20, music.MAX_VOLUME))

    def test_an_unknown_favorite_changes_nothing(self):
        self.speaker.volume = 95
        code, answer = self.ask('{"name": "Opera"}')
        self.assertEqual((code, answer["ok"], self.speaker.volume, self.speaker.done), (404, False, 95, []))

    def test_a_silent_speaker(self):
        self.speaker.fail = requests.ConnectionError("gone")
        self.assertEqual(self.ask()[0], 503)

    def test_a_phone_that_says_nothing_does_not_block_it(self):
        with patch.object(arrival.Handler, "timeout", 0.2), \
                socket.create_connection(("127.0.0.1", self.srv.server_port)):
            self.assertEqual(self.ask()[0], 200)

    def test_only_home_addresses(self):
        for a, home in (("192.168.1.20", True), ("10.0.0.4", True), ("172.20.1.1", True), ("127.0.0.1", True),
                        ("8.8.8.8", False), ("100.80.1.2", False), ("x", False)):
            self.assertEqual(arrival.at_home(a), home, a)
        with patch.object(arrival, "at_home", return_value=False):
            self.assertEqual(self.ask()[0], 403)
        self.assertEqual(self.speaker.done, [])

    def test_the_token_is_never_logged(self):
        self.ask()
        self.ask(auth="Bearer wrong-guess")
        self.ask("x")
        self.assertIn("refused", self.log.getvalue())
        self.assertNotIn(SECRET, self.log.getvalue())
        self.assertNotIn("wrong-guess", self.log.getvalue())

    def test_off_until_there_is_a_good_token_and_a_sonos(self):
        for env in ({"ARRIVAL_TOKEN": ""}, {"ARRIVAL_TOKEN": "short"}, {"SONOS_SPEAKER": ""}):
            with patch.dict(os.environ, env), patch.object(arrival, "Server") as made:
                self.assertIsNone(arrival.start(0))
                made.assert_not_called()
        self.assertNotIn("short\"", self.log.getvalue())
        srv = arrival.start(0)
        self.addCleanup(srv.server_close)
        self.addCleanup(srv.shutdown)
        again = arrival.start(srv.server_port)       # the port is taken: he carries on without
        self.assertIsNone(again)


class TokenTests(unittest.TestCase):
    def test_kept_with_the_other_keys(self):
        with tempfile.TemporaryDirectory() as d:
            env = Path(d) / ".env"
            env.write_text("LLM_API_KEY=abc\nARRIVAL_TOKEN=\nSONOS_SPEAKER=auto")
            secret, made = arrival.save_token(file=env)
            self.assertTrue(made)
            self.assertGreaterEqual(len(secret), arrival.TOKEN_MIN)
            self.assertEqual(env.read_text(), f"LLM_API_KEY=abc\nARRIVAL_TOKEN={secret}\nSONOS_SPEAKER=auto")
            self.assertEqual(env.stat().st_mode & 0o777, 0o600)
            self.assertEqual(arrival.save_token(file=env), (secret, False))
            other, made = arrival.save_token(new=True, file=env)
            self.assertTrue(made and other != secret)
            self.assertEqual([f.name for f in Path(d).iterdir()], [".env"])
            env.write_text("LLM_API_KEY=abc")
            secret, _ = arrival.save_token(file=env)
            self.assertEqual(env.read_text(), f"LLM_API_KEY=abc\nARRIVAL_TOKEN={secret}\n")

    def test_the_command_never_shows_it(self):
        with tempfile.TemporaryDirectory() as d, patch.object(arrival, "save_token", return_value=(SECRET, True)), \
                patch.object(arrival.subprocess, "run") as run, contextlib.redirect_stdout(io.StringIO()) as out:
            run.return_value.stdout = "den\n"
            arrival._main(["token"])
        self.assertNotIn(SECRET, out.getvalue())
        self.assertEqual(run.call_args_list[0].kwargs["input"], SECRET)


if __name__ == "__main__":
    unittest.main()
