"""Any song by name (brain/anysong.py): over real local connections, with a made-up Sonos and a made-up model."""
import contextlib
import io
import json
import os
import socket
import tempfile
import threading
import time
import unittest
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import requests

from brain import anysong, music
from brain.anysong import Failed, SignedOut

TOOLS = [{"name": "rooms_v3", "description": "Lists rooms", "inputSchema": {"type": "object", "properties": {}}},
         {"name": "start_it", "description": "Plays", "inputSchema": {"type": "object", "properties": {"q": {"type": "string"}}}}]


class FakeSonos(BaseHTTPRequestHandler):
    def do_POST(self):
        s, body = self.server, self.rfile.read(int(self.headers["Content-Length"]))
        if self.path == "/token":
            form = dict(urllib.parse.parse_qsl(body.decode()))
            s.forms.append(form)
            if s.refuse_refresh:
                return self.send(400, {"error": "invalid_grant"})
            s.good = f"access{len(s.forms)}"
            return self.send(200, {"access_token": s.good, "refresh_token": f"refresh{len(s.forms)}", "expires_in": 3600})
        m = json.loads(body)
        if self.headers.get("Authorization") != f"Bearer {s.good}":
            return self.send(401, {})
        s.got.append((m["method"], m.get("params"), self.headers.get("Mcp-Session-Id"), self.headers.get("MCP-Protocol-Version")))
        if s.status:
            return self.send(s.status, {})
        if "id" not in m:
            return self.send(202, None)
        if m["method"] == "initialize":
            result = {"protocolVersion": "2025-06-18", "capabilities": {}, "serverInfo": {}}
        elif m["method"] == "tools/list":
            more = not (m["params"] or {}).get("cursor")
            result = {"tools": TOOLS[:1], "nextCursor": "2"} if more else {"tools": TOOLS[1:]}
        else:
            result = s.answer(m["params"])
        self.send(200, {"jsonrpc": "2.0", "id": m["id"], "result": result}, stream=m["method"] == "tools/call")

    def send(self, code, obj, stream=False):
        data = b"" if obj is None else json.dumps(obj).encode()
        if stream:      # a notice first, then the answer
            data = b': hi\n\nevent: message\ndata: {"jsonrpc":"2.0","method":"notifications/progress"}\n\ndata: ' + data + b"\n\n"
        self.send_response(code)
        self.send_header("Content-Type", "text/event-stream" if stream else "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Mcp-Session-Id", "sess1")
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


class Model:
    """Says each of these in turn: a string, or (tool, arguments)."""
    def __init__(self, *turns):
        self.turns, self.asked = list(turns), []
        self.chat = SimpleNamespace(completions=self)

    def create(self, **kw):
        self.asked.append(json.loads(json.dumps(kw)))
        t = self.turns.pop(0) if len(self.turns) > 1 else self.turns[0]
        calls = None if isinstance(t, str) else [
            SimpleNamespace(id="c1", function=SimpleNamespace(name=t[0], arguments=t[1]))]
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(
            content=t if isinstance(t, str) else None, tool_calls=calls))])


class WithSonos(unittest.TestCase):
    def setUp(self):
        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), FakeSonos)
        self.srv.forms, self.srv.got, self.srv.good, self.srv.status, self.srv.refuse_refresh = [], [], "a", 0, False
        self.srv.answer = lambda p: {"content": [{"type": "text", "text": "ok"}]}
        threading.Thread(target=self.srv.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()
        self.addCleanup(self.srv.server_close)
        self.addCleanup(self.srv.shutdown)
        self.base = f"http://127.0.0.1:{self.srv.server_port}"
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        http = requests.Session()
        http.trust_env = False
        self.addCleanup(http.close)
        self.login = anysong.Login(Path(d.name) / ".env.sonos", http)
        self.keep("a")
        p = patch.object(anysong, "URL", self.base + "/mcp")
        p.start()
        self.addCleanup(p.stop)
        self.log = io.StringIO()
        out = contextlib.redirect_stdout(self.log)
        out.__enter__()
        self.addCleanup(out.__exit__, None, None, None)

    def keep(self, access, until=None):
        self.login.save({"client_id": "me", "token_endpoint": self.base + "/token", "access_token": access,
                         "refresh_token": "refresh0", "until": time.time() + 3600 if until is None else until})


class RequestTests(WithSonos):
    def test_finds_the_tools_each_time_and_plays(self):
        model = Model(("rooms_v3", "{}"), ("start_it", '{"q": "Song A"}'), "DONE: Song A by Band B")
        a = anysong.AnySong(self.login, model)
        self.assertEqual(a.play("Song A", "song", "Band B", "Den"), "Song A by Band B")
        self.assertEqual([g[0] for g in self.srv.got],
                         ["initialize", "notifications/initialized", "tools/list", "tools/list", "tools/call", "tools/call"])
        self.assertEqual(self.srv.got[-1][1], {"name": "start_it", "arguments": {"q": "Song A"}})
        self.assertEqual(self.srv.got[-1][2:], ("sess1", "2025-06-18"))
        self.assertEqual([t["function"]["name"] for t in model.asked[0]["tools"]], ["rooms_v3", "start_it"])
        self.assertIn('"service": "Spotify", "speaker": "Den"', model.asked[0]["messages"][1]["content"])
        self.assertEqual(model.asked[1]["messages"][-1], {"role": "tool", "tool_call_id": "c1", "content": "ok"})
        a._client = Model(("rooms_v3", "{}"), "DONE: x")
        a.play("Song B")
        self.assertEqual([g[0] for g in self.srv.got].count("tools/list"), 4)     # asked again, not remembered

    def test_only_tools_sonos_offers(self):
        model = Model(("delete_everything", "{}"), ("start_it", "nonsense"), ("start_it", "[]"), "DONE: Song A")
        with self.assertRaises(Failed):     # it says done, but nothing was done
            anysong.AnySong(self.login, model).play("Song A")
        self.assertNotIn("tools/call", [g[0] for g in self.srv.got])

    def test_a_failure_is_told(self):
        self.srv.answer = lambda p: {"content": [{"type": "text", "text": "no such track"}], "isError": True}
        model = Model(("start_it", '{"q": "x"}'), "FAILED: no such track")
        with self.assertRaisesRegex(Failed, "no such track"):
            anysong.AnySong(self.login, model).play("x")
        self.assertIn("That did not work", model.asked[1]["messages"][-1]["content"])

    def test_gives_up(self):
        with self.assertRaises(Failed):
            anysong.AnySong(self.login, Model(("rooms_v3", "{}"))).play("x")
        self.assertLessEqual([g[0] for g in self.srv.got].count("tools/call"), anysong.CALLS)
        with patch.object(anysong, "ENOUGH_S", -1), self.assertRaisesRegex(Failed, "too long"):
            anysong.AnySong(self.login, Model("DONE: x")).play("x")
        for status in (429, 500, 302):
            self.srv.status = status
            with self.assertRaises(Failed):
                anysong.AnySong(self.login, Model("DONE: x")).play("x")

    def test_renews_the_sign_in(self):
        self.keep("a", until=time.time() - 5)                 # run out
        self.assertEqual(self.login.token(), "access1")
        self.assertEqual((self.srv.forms[0]["refresh_token"], self.srv.forms[0]["resource"]), ("refresh0", anysong.URL))
        self.srv.good = "something else"                      # refused early
        anysong.Session(self.login)
        self.assertEqual(self.login.read()["refresh_token"], "refresh2")
        self.assertEqual(self.login.file.stat().st_mode & 0o777, 0o600)
        self.srv.refuse_refresh, self.srv.good = True, "gone"
        with self.assertRaises(SignedOut):
            anysong.Session(self.login)

    def test_nothing_secret_in_the_log(self):
        anysong.AnySong(self.login, Model(("rooms_v3", "{}"), "DONE: x")).play("x")
        self.keep("a", until=0)
        self.login.token()
        for secret in ("access1", "refresh0", "refresh1"):
            self.assertNotIn(secret, self.log.getvalue())

    def test_dropped_before_anything_is_asked_of_a_tool(self):
        with self.assertRaises(anysong.Dropped):
            anysong.AnySong(self.login, Model(("start_it", "{}"), "DONE: x")).play("x", stop=lambda: True)
        self.assertNotIn("tools/call", [g[0] for g in self.srv.got])

    def test_not_signed_in(self):
        self.login.file.unlink()
        a = anysong.AnySong(self.login, Model("DONE: x"))
        self.assertFalse(a.ready())
        with self.assertRaises(SignedOut):
            a.play("x")


class LoginTests(WithSonos):
    def test_the_whole_sign_in(self):
        meta = {"authorization_endpoint": "https://mcp.ws.sonos.com/authorize", "token_endpoint": "https://mcp.ws.sonos.com/token",
                "registration_endpoint": "https://mcp.ws.sonos.com/register"}
        answers = SimpleNamespace(
            get=lambda url, **kw: SimpleNamespace(json=lambda: meta, raise_for_status=lambda: None),
            post=lambda url, **kw: SimpleNamespace(status_code=201, json=lambda: {"client_id": "new"}))
        page, go = anysong.Login(self.login.file, answers).begin()
        q = dict(urllib.parse.parse_qsl(urllib.parse.urlsplit(page).query))
        self.assertEqual((q["client_id"], q["code_challenge_method"], q["state"]), ("new", "S256", go["state"]))
        self.assertNotIn(go["verifier"], page)
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]

        def browser():
            with requests.Session() as web:
                web.trust_env = False
                at = f"http://127.0.0.1:{port}"
                self.seen = [web.get(at + path).status_code for path in (
                    "/", "/callback?code=evil&state=wrong", "/callback?code=evil", f"/callback?code=good&state={go['state']}")]
        t = threading.Thread(target=browser)
        code = anysong.wait_for_browser(go["state"], port, 10, ready=t.start)
        t.join()
        self.assertEqual((code, self.seen), ("good", [404, 404, 404, 200]))
        self.login.finish({**go, "token_endpoint": self.base + "/token"}, code)
        self.assertEqual((self.srv.forms[0]["code"], self.srv.forms[0]["code_verifier"]), ("good", go["verifier"]))
        self.assertEqual(self.login.token(), "access1")

    def test_only_sonos_addresses(self):
        for bad in ("https://evil.example/token", "http://mcp.ws.sonos.com/token", "https://notsonos.com/token"):
            meta = {"authorization_endpoint": "https://mcp.ws.sonos.com/a", "token_endpoint": bad,
                    "registration_endpoint": "https://mcp.ws.sonos.com/r"}
            http = SimpleNamespace(get=lambda url, **kw: SimpleNamespace(json=lambda: meta, raise_for_status=lambda: None))
            with self.assertRaises(Failed):
                anysong.Login(self.login.file, http).begin()

    def test_no_and_nobody(self):
        with self.assertRaisesRegex(Failed, "five minutes"):
            anysong.wait_for_browser("s", 0, 0)


class Speaker:
    def __init__(self):
        self.player_name, self.group, self.volume, self.state = "Den", None, 90, "STOPPED"
        self.track = {"title": "", "artist": "", "uri": ""}
        self.played = []
        fav = SimpleNamespace(title="Dinner Jazz", resources=[SimpleNamespace(uri="x-sonosapi-stream:s1")],
                              resource_meta_data="<meta/>")
        self.music_library = SimpleNamespace(get_sonos_favorites=lambda complete_result: [fav])
        self.music_source_from_uri = lambda uri: "RADIO"
        self.play_uri = lambda uri, meta, title: self.played.append(title)

    def get_current_transport_info(self):
        return {"current_transport_state": self.state}

    def get_current_track_info(self):
        return self.track


class MusicTests(unittest.TestCase):
    """The music ability with it (music.py)."""
    def setUp(self):
        p = patch.dict(os.environ, {"SONOS_SPEAKER": "auto"})
        p.start()
        self.addCleanup(p.stop)
        self.speaker, self.asked, self.signed_in, self.error, self.starts = Speaker(), [], True, None, True

        def play(name, kind, artist, room, stop=None):
            self.asked.append((name, kind, artist, room, self.speaker.volume))
            if self.error:
                raise self.error
            if self.starts:
                self.speaker.state = "PLAYING"
                self.speaker.track = {"title": name, "artist": artist or "Band B", "uri": f"x:{name}"}
        self.c = music.Sonos(discover=lambda: [self.speaker],
                             any_song=SimpleNamespace(ready=lambda: self.signed_in, play=play))

    def play(self, **args):
        return self.c.music({"action": "play", **args})

    def test_a_song(self):
        self.assertEqual(self.play(name="Song A", kind="song", artist="Band B"), 'Playing "Song A" by Band B on the Sonos.')
        self.assertEqual(self.asked, [("Song A", "song", "Band B", "Den", music.MAX_VOLUME)])    # turned down first

    def test_favorites_stay_the_quick_way(self):
        self.assertEqual(self.play(name="some jazz", kind="favorite"), "Playing Dinner Jazz on the Sonos.")
        self.assertEqual(self.play(name="dinner jazz"), "Playing Dinner Jazz on the Sonos.")
        self.assertEqual(self.asked, [])
        self.play(name="Jazz", kind="genre")                 # not the favorite with that word in it
        self.play(name="Something Else", kind="favorite")    # no such favorite: all of the music
        self.assertEqual([a[0] for a in self.asked], ["Jazz", "Something Else"])

    def test_without_the_sign_in_nothing_changes(self):
        self.signed_in = False
        with self.assertRaisesRegex(music.NotDone, "isn't one of their Sonos Favorites"):
            self.play(name="Song A", kind="song")
        self.assertNotIn("kind", music.tools(self.c)[0]["function"]["parameters"]["properties"])
        self.assertIn("only play their saved favorites", music.tools(self.c)[0]["function"]["description"])

    def test_the_speaker_has_the_last_word(self):
        self.starts = False
        with patch.object(music, "START_S", 0):
            with self.assertRaisesRegex(music.NotDone, "no music came on"):
                self.play(name="Song A", kind="song")
            self.speaker.state = "PLAYING"
            self.assertIn("still shows the same song", self.play(name="Song A", kind="song"))

    def test_failures_are_said(self):
        for self.error, why in ((SignedOut("the sign-in has run out"), "only play their favorites"),
                                (Failed("not found"), "not found"), (RuntimeError("secret detail"), "went wrong")):
            with self.assertRaisesRegex(music.NotDone, why) as e, contextlib.redirect_stdout(io.StringIO()):
                self.play(name="Song A", kind="song")
            self.assertNotIn("secret detail", str(e.exception))

    def test_the_music_can_come_back_up_meanwhile(self):
        self.speaker.uid, self.speaker.volume, self.speaker.state = "u1", 40, "PLAYING"
        self.speaker.all_zones = [self.speaker]
        self.c._speaker = self.speaker
        self.assertTrue(self.c.hush())
        free = []
        real = self.c.any_song.play

        def play(*args, **kw):       # another thread gets at the speaker while this one waits for Sonos
            t = threading.Thread(target=lambda: free.append(self.c.unhush()))
            t.start()
            t.join(2)
            real(*args, **kw)
        self.c.any_song.play = play
        self.play(name="Song A", kind="song")
        self.assertEqual((free, self.speaker.volume), ([True], 40))

    def test_what_the_model_sees(self):
        f = music.tools(self.c)[0]["function"]
        self.assertIn("any song, artist, album or playlist", f["description"])
        self.assertIn("Anyone in the room may ask", f["description"])
        self.assertEqual(f["parameters"]["properties"]["kind"]["enum"], ["favorite", "mix", *anysong.KINDS])


if __name__ == "__main__":
    unittest.main()
