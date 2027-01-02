"""His own mix (brain/dj.py) and the music ability with it: a made-up speaker, a made-up Sonos and a made-up model."""
import contextlib
import io
import json
import os
import threading
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from brain import anysong, dj, music


class Model:
    """Picks A1, A2, ... then B1, B2, ...; `says` overrides what it writes."""
    def __init__(self):
        self.asked, self.says = [], None
        self.chat = SimpleNamespace(completions=self)

    def create(self, **kw):
        self.asked.append(json.loads(kw["messages"][1]["content"]))
        letter = "ABCDEFGH"[len(self.asked) - 1]
        text = self.says or "Here: " + json.dumps({"title": f"Mix {letter}", "songs": [
            {"name": f"{letter}{n}", "artist": "Band"} for n in range(1, 5)]})
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text))])


class Speaker:
    def __init__(self):
        self.player_name, self.volume, self.group, self.is_visible, self.uid = "Den", 20, None, True, "u1"
        self.state, self.done, self.all_zones = "STOPPED", [], [self]
        self.show("")

    def show(self, title, left=200, artist="Band"):
        self.track = {"title": title, "artist": artist if title else "", "uri": f"x:{title}", "duration": "0:10:00",
                      "position": f"0:{(600 - left) // 60:02}:{(600 - left) % 60:02}"}

    def get_current_transport_info(self):
        return {"current_transport_state": self.state}

    def get_current_track_info(self):
        return self.track

    def play(self):
        self.state = "PLAYING"

    def pause(self):
        self.state = "PAUSED_PLAYBACK"

    def next(self):
        self.done.append("next")


class MixTests(unittest.TestCase):
    def setUp(self):
        for p in (patch.dict(os.environ, {"SONOS_SPEAKER": "auto"}), patch.object(dj, "LOOK_S", 0.01),
                  patch.object(music, "START_S", 0.0), patch.object(dj, "SETTLE_S", 0.0)):
            p.start()
            self.addCleanup(p.stop)
        out = contextlib.redirect_stdout(io.StringIO())
        out.__enter__()
        self.addCleanup(out.__exit__, None, None, None)
        self.speaker, self.model, self.started, self.missing = Speaker(), Model(), [], set()
        self.signed_in = True

        def play(name, kind, artist, room, stop=None):
            if stop is not None and stop():
                raise anysong.Dropped("dropped")
            if name in self.missing:
                raise anysong.Failed("not found")
            self.started.append(name)
            self.speaker.state = "PLAYING"
            self.speaker.show(name)
        self.any = SimpleNamespace(ready=lambda: self.signed_in, play=play)
        self.c = music.Sonos(discover=lambda: [self.speaker], any_song=self.any, picker=dj.DJ(self.model))
        self.addCleanup(self.c.mix.end)

    def ask(self, action, **args):
        return self.c.music({"action": action, **args})

    def until(self, true, seconds=3.0):
        end = time.monotonic() + seconds
        while not true():
            self.assertLess(time.monotonic(), end, f"started: {self.started}")
            time.sleep(0.005)

    def song_ends(self):
        self.speaker.show(self.speaker.track["title"], left=1)

    def test_a_mood_song_after_song_without_end(self):
        said = self.ask("play", kind="mix", name="mellow rainy evening")
        self.assertEqual(said, 'Playing "A1" by Band on the Sonos. It\'s the start of your own mix: Mix A.')
        self.assertIn("After it: A2 by Band.", self.c.playing({}))
        for n in range(2, 7):
            self.song_ends()
            self.until(lambda n=n: len(self.started) >= n)
        self.assertEqual(self.started, ["A1", "A2", "A3", "A4", "B1", "B2"])
        self.assertEqual(self.model.asked[1]["wishes"], ["mellow rainy evening"])
        self.assertIn("A4 - Band", self.model.asked[1]["heard"])

    def test_nothing_is_started_before_the_song_is_nearly_over(self):
        self.ask("play", kind="mix", name="soul")
        time.sleep(0.15)
        self.assertEqual(self.started, ["A1"])

    def test_the_song_stopped_by_itself(self):
        self.ask("play", kind="mix", name="soul")
        with patch.object(dj.Program, "_lead", lambda s: 0.5):
            self.speaker.show("A1", left=3)
            time.sleep(0.1)
            self.speaker.state = "STOPPED"
            self.until(lambda: self.started == ["A1", "A2"])

    def test_changes_build_on_what_was_asked(self):
        self.ask("play", kind="mix", name="mellow soul")
        self.ask("next")
        self.assertEqual(self.ask("change", name="more upbeat")[:12], 'Playing "B1"')
        self.ask("change", name="no rap")
        last = self.model.asked[-1]
        self.assertEqual(last["wishes"], ["mellow soul", "more upbeat", "no rap"])
        self.assertEqual(last["skipped"], ["A1 by Band"])
        self.assertIn("B1", last["on_now"])
        self.assertEqual(self.started, ["A1", "A2", "B1", "C1"])

    def test_more_like_this_lets_the_song_finish(self):
        self.speaker.state = "PLAYING"
        self.speaker.show("Their Song")
        self.assertIn("This song plays on. After it comes: Mix A.", self.ask("change", name="more like this", keep=True))
        self.assertIn("Their Song", self.model.asked[0]["on_now"])
        time.sleep(0.1)
        self.assertEqual(self.started, [])
        self.song_ends()
        self.until(lambda: self.started == ["A1"])

    def test_play_next(self):
        self.ask("play", kind="mix", name="soul")
        self.ask("play_next", kind="song", name="X")
        self.ask("play_next", kind="song", name="Y")
        for want in (["X"], ["X", "Y"], ["X", "Y", "A2"]):
            self.song_ends()
            self.until(lambda want=want: self.started[1:] == want)

    def test_play_next_over_something_else_goes_on_like_it(self):
        self.speaker.state = "PLAYING"
        self.speaker.show("Their Song")
        self.ask("play_next", kind="song", name="X", artist="Y")
        for want in (["X"], ["X", "A1"]):
            self.song_ends()
            self.until(lambda want=want: self.started == want)
        self.assertIn("Their Song", self.model.asked[0]["wishes"][0])

    def test_play_next_over_a_station(self):
        self.speaker.state = "PLAYING"
        self.speaker.show("On Air")
        self.speaker.track["duration"] = "NOT_IMPLEMENTED"
        self.ask("play_next", kind="song", name="X")
        self.speaker.show("Next On Air")
        self.speaker.track["duration"] = ""
        self.until(lambda: self.started == ["X"])

    def test_an_album_next_plays_through(self):
        self.ask("play", kind="mix", name="soul")
        self.ask("play_next", kind="album", name="Album")
        self.song_ends()
        self.until(lambda: self.started == ["A1", "Album"] and not self.c.mix.on())

    def test_next_and_previous(self):
        self.ask("play", kind="mix", name="soul")
        with self.assertRaisesRegex(music.NotDone, "no song before"):
            self.ask("previous")
        self.ask("next")
        self.ask("previous")
        self.ask("next")
        self.assertEqual((self.started, self.speaker.done), (["A1", "A2", "A1", "A2"], []))

    def test_songs_sonos_does_not_have(self):
        self.missing = {"A1", "A2"}
        self.assertIn('"A3"', self.ask("play", kind="mix", name="soul"))
        self.missing = {"B1", "B2", "B3"}
        with self.assertRaisesRegex(music.NotDone, "not found"):
            self.ask("change", name="older")
        self.assertEqual(self.c.mix.title(), "Mix A")       # the old mix goes on
        self.song_ends()
        self.until(lambda: self.started == ["A3", "A4"])

    def test_someone_puts_on_something_else(self):
        self.ask("play", kind="mix", name="soul")
        self.speaker.show("From The App")
        self.until(lambda: not self.c.mix.on())
        self.assertEqual(self.started, ["A1"])
        self.ask("next")
        self.assertEqual(self.speaker.done, ["next"])

    def test_a_pause_holds_the_mix(self):
        self.ask("play", kind="mix", name="soul")
        self.speaker.show("A1", left=5)
        with patch.object(dj.Program, "_lead", lambda s: 0.5):
            time.sleep(0.05)
            self.ask("pause")
            time.sleep(0.1)
            self.assertEqual((self.started, self.speaker.state), (["A1"], "PAUSED_PLAYBACK"))
            self.ask("resume")
        self.song_ends()
        self.until(lambda: self.started == ["A1", "A2"])

    def slowly(self):
        """The next song hangs until `go`; (asked, go)."""
        busy, go, real = threading.Event(), threading.Event(), self.any.play

        def slow(name, kind, artist, room, stop=None):
            busy.set()
            go.wait(2)
            self.any.play = real
            real(name, kind, artist, room, stop)
        self.any.play = slow
        return busy, go

    def test_the_tv_at_the_end_of_a_song(self):
        for on_its_way, state in ((False, "PLAYING"), (True, "PLAYING"), (True, "STOPPED")):
            self.started.clear()
            self.ask("play", kind="mix", name="soul")
            first = list(self.started)
            busy, go = self.slowly() if on_its_way else (None, None)
            self.speaker.show(first[0], left=1 if on_its_way else 8)
            with patch.object(dj.Program, "_lead", lambda s: 2.0):
                self.assertTrue(busy.wait(2)) if on_its_way else time.sleep(0.05)
                self.speaker.track = {"uri": "x-sonos-htastream:u1:spdif", "title": "", "artist": ""}
                self.speaker.state = state
                if on_its_way:
                    go.set()
                self.until(lambda: not self.c.mix.on())
            time.sleep(0.05)
            self.assertEqual(self.started, first, on_its_way)

    def test_airplay_is_somebody_elses_too(self):
        vli = "x-sonos-vli:RINCON_1:2,"
        self.assertFalse(dj._follows((vli + "spotify:a", "A", "B"), (vli + "airplay:b", "", "")))
        self.assertTrue(dj._follows((vli + "spotify:a", "A", "B"), (vli + "spotify:b", "C", "D")))

    def test_pause_does_not_wait_for_the_next_song(self):
        self.ask("play", kind="mix", name="soul")
        busy, go = self.slowly()
        self.song_ends()
        self.assertTrue(busy.wait(2))
        start = time.monotonic()
        self.assertEqual(self.ask("pause"), "The music is paused.")
        self.assertLess(time.monotonic() - start, 0.5)
        go.set()
        time.sleep(0.1)
        self.assertEqual((self.started, self.speaker.state), (["A1"], "PAUSED_PLAYBACK"))
        self.ask("resume")
        self.until(lambda: self.started == ["A1", "A2"])

    def test_pause_when_the_next_song_comes_all_the_same(self):
        self.ask("play", kind="mix", name="soul")
        real = self.any.play

        def late(name, kind, artist, room, stop=None):
            self.any.play = real
            self.c.mix.hold(True)
            real(name, kind, artist, room)
        self.any.play = late
        self.song_ends()
        self.until(lambda: self.started == ["A1", "A2"] and self.speaker.state == "PAUSED_PLAYBACK")
        self.ask("resume")
        self.song_ends()
        self.until(lambda: self.started == ["A1", "A2", "A3"])

    def test_sonos_plays_another_song_than_the_one_asked_for(self):
        real = self.any.play

        def play(name, *args, **kw):
            real(name, *args, **kw)
            if name == "A1":
                self.speaker.show("Something Different Altogether", artist="Nobody Known")
        self.any.play = play
        self.assertIn('"A2"', self.ask("play", kind="mix", name="soul"))
        song = {"name": "Halo", "artist": "Singer"}
        for title, artist, near in (("Halo (Live)", "A Choir", True), ("Other", "Singer, Friend", True), ("", "", True),
                                    ("Winter Wind", "Quartet", False)):
            self.assertEqual(dj._near(song, ("u", title, artist)), near, title)

    def test_the_stronger_model_picks_and_the_everyday_one_steps_in(self):
        asked = []
        text = json.dumps({"title": "T", "songs": [{"name": "S", "artist": "B"}]})
        strong = SimpleNamespace(create=lambda **kw: asked.append(kw) or SimpleNamespace(
            content=[SimpleNamespace(type="thinking"), SimpleNamespace(type="text", text=text)]))
        client = SimpleNamespace(with_options=lambda **kw: SimpleNamespace(messages=strong))
        with patch.object(dj.online, "available", lambda: True), patch.object(dj.online, "client", lambda s: client), \
                patch.object(anysong.AnySong, "_model", staticmethod(lambda: self.model)):
            self.assertEqual(dj.DJ().choose(["soul"]).title, "T")
            self.assertNotIn("thinking", asked[0])
            strong.create = lambda **kw: 1 / 0
            self.assertEqual(dj.DJ().choose(["soul"]).title, "Mix A")

    def test_good_night_ends_it_even_while_a_song_is_being_started(self):
        self.ask("play", kind="mix", name="soul")
        busy, go, real = threading.Event(), threading.Event(), self.any.play

        def slow(*args, **kw):
            busy.set()
            go.wait(2)
            real(*args[:4], **{**kw, "stop": None})     # too late to drop: it starts anyway
        self.any.play = slow
        self.song_ends()
        self.assertTrue(busy.wait(2))
        threading.Timer(0.05, go.set).start()
        self.assertTrue(self.c.pause_if_playing())
        time.sleep(0.05)
        self.assertEqual((self.speaker.state, self.c.mix.on()), ("PAUSED_PLAYBACK", False))

    def test_a_song_by_name_ends_the_mix(self):
        self.ask("play", kind="mix", name="soul")
        self.ask("play", kind="song", name="X")
        self.assertFalse(self.c.mix.on())
        self.song_ends()
        time.sleep(0.05)
        self.assertEqual(self.started, ["A1", "X"])

    def test_it_ends_when_nobody_asks_any_more(self):
        with patch.object(dj, "ON_S", -1):
            self.ask("play", kind="mix", name="soul")
            for n in range(2, 5):
                self.song_ends()
                self.until(lambda n=n: len(self.started) >= n)
            self.song_ends()
            self.until(lambda: not self.c.mix.on())
        self.assertEqual(len(self.model.asked), 1)

    def test_the_volume_someone_sets_is_left_alone_between_songs(self):
        self.speaker.volume = 90
        self.ask("play", kind="mix", name="soul")
        self.assertEqual(self.speaker.volume, music.MAX_VOLUME)
        self.speaker.volume = 75
        self.song_ends()
        self.until(lambda: len(self.started) == 2)
        self.assertEqual(self.speaker.volume, 75)

    def test_no_idea_and_no_sign_in(self):
        for self.model.says in ("Hm.", "[]", '{"songs": [{"name": "X"}, 3]}', '{"songs": "X"}'):
            with self.assertRaisesRegex(music.NotDone, "couldn't think of songs"):
                self.ask("play", kind="mix", name="soul")
        for action in ("change", "play_next"):
            with self.assertRaisesRegex(music.NotDone, "no music is on|say in name"):
                self.ask(action, name="X" if action == "play_next" else "")
        self.signed_in = False
        with self.assertRaisesRegex(music.NotDone, "sign-in"):
            self.ask("change", name="older")
        acts = music.tools(self.c)[0]["function"]["parameters"]["properties"]["action"]["enum"]
        self.assertFalse({"change", "play_next"} & set(acts))


if __name__ == "__main__":
    unittest.main()
