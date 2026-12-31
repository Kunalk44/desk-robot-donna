"""Music on a Sonos (brain/music.py), with a made-up speaker."""
import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import requests
import soco
from soco.data_structures_entry import from_didl_string

from brain import computer, music
from brain.music import NotDone, Sonos

URI = "x-rincon-cpcontainer:1006206cspotify%3aplaylist%3aAAAAAAAAAAAAAAAAAAAAAA?sid=12&amp;flags=8300&amp;sn=1"
# A favorite the way a speaker sends it: the playlist itself is packed as text inside resMD.
FAVORITE = ('<DIDL-Lite xmlns:dc="http://purl.org/dc/elements/1.1/" xmlns:upnp="urn:schemas-upnp-org:metadata-1-0/upnp/" '
            'xmlns:r="urn:schemas-rinconnetworks-com:metadata-1-0/" xmlns="urn:schemas-upnp-org:metadata-1-0/DIDL-Lite/">'
            '<item id="FV:2/1" parentID="FV:2" restricted="false"><dc:title>Late Night Jazz</dc:title>'
            '<upnp:class>object.itemobject.item.sonos-favorite</upnp:class><r:ordinal>1</r:ordinal>'
            f'<res protocolInfo="x-rincon-cpcontainer:*:*:*">{URI}</res><r:type>instantPlay</r:type>'
            '<r:description>Spotify Playlist</r:description><r:resMD>&lt;DIDL-Lite xmlns:dc="http://purl.org/dc/elements/1.1/" '
            'xmlns:upnp="urn:schemas-upnp-org:metadata-1-0/upnp/" xmlns:r="urn:schemas-rinconnetworks-com:metadata-1-0/" '
            'xmlns="urn:schemas-upnp-org:metadata-1-0/DIDL-Lite/"&gt;&lt;item id="1006206cspotify%3aplaylist%3aA" parentID="0" '
            'restricted="true"&gt;&lt;dc:title&gt;Late Night Jazz&lt;/dc:title&gt;&lt;upnp:class&gt;'
            'object.container.playlistContainer&lt;/upnp:class&gt;&lt;desc id="cdudn" '
            'nameSpace="urn:schemas-rinconnetworks-com:metadata-1-0/"&gt;SA_RINCON3079_X_#Svc3079-0-Token&lt;/desc&gt;'
            '&lt;/item&gt;&lt;/DIDL-Lite&gt;</r:resMD></item></DIDL-Lite>')


def station(name):
    return SimpleNamespace(title=name, resources=[SimpleNamespace(uri="x-sonosapi-stream:s1?sid=254")],
                           resource_meta_data="<meta/>")


class Speaker:
    def __init__(self, name="Den", favorites=()):
        self.player_name, self.volume, self.group, self.play_mode = name, 20, None, "NORMAL"
        self.done, self.saved, self.fail = [], list(favorites), None
        self.track = {"title": "So What", "artist": "Miles Davis"}
        self.music_library = SimpleNamespace(get_sonos_favorites=lambda complete_result: self.saved)
        self.music_source_from_uri = soco.SoCo.music_source_from_uri

    def __getattr__(self, name):     # play, pause, next, clear_queue, ...: written down
        if name.startswith("_"):
            raise AttributeError(name)

        def call(*args, **kw):
            if self.fail:
                raise self.fail
            self.done.append((name, *args, *kw.values()))
        return call

    def get_current_transport_info(self):
        return {"current_transport_state": "PLAYING"}

    def get_current_track_info(self):
        return self.track


class MusicTests(unittest.TestCase):
    def setUp(self):
        p = patch.dict(os.environ, {"SONOS_SPEAKER": "auto"})
        p.start()
        self.addCleanup(p.stop)
        self.speaker = Speaker(favorites=[from_didl_string(FAVORITE)[0], station("Morning Radio")])
        self.found = [self.speaker]
        self.searches = 0
        self.c = Sonos(discover=self.discover)

    def discover(self):
        self.searches += 1
        return self.found

    def test_plays_a_spotify_playlist_shuffled(self):
        self.assertEqual(self.c.music({"action": "play", "name": "some jazz"}), "Playing Late Night Jazz on the Sonos.")
        self.assertEqual([d[0] for d in self.speaker.done], ["clear_queue", "add_to_queue", "play_from_queue", "play"])
        item = self.speaker.done[1][1]
        self.assertIn("spotify%3aplaylist", item.resources[0].uri)       # the playlist, not the favorite around it
        self.assertEqual(item.item_class, "object.container.playlistContainer")
        self.assertEqual(self.speaker.play_mode, "SHUFFLE")

    def test_plays_a_station(self):
        self.c.music({"action": "play", "name": "morning radio"})
        self.assertEqual([d[0] for d in self.speaker.done], ["play_uri"])

    def test_only_favorites_and_finds_one_saved_since(self):
        with self.assertRaisesRegex(NotDone, "Late Night Jazz, Morning Radio"):
            self.c.music({"action": "play", "name": "Mr. Blue Sky"})
        self.assertEqual(self.speaker.done, [])
        self.speaker.saved.append(station("Mr Blue Sky"))
        self.c.music({"action": "play", "name": "Mr. Blue Sky"})
        self.assertEqual(self.speaker.done[0][0], "play_uri")

    def test_controls_and_the_loudness_limit(self):
        for action in ("pause", "next", "previous"):
            self.c.music({"action": action})
        self.c.music({"action": "play"})
        self.assertEqual([d[0] for d in self.speaker.done], ["pause", "next", "previous", "play"])
        self.c.music({"action": "louder"})
        self.assertEqual(self.speaker.volume, 26)
        self.c.music({"action": "volume", "level": 100})
        self.assertEqual(self.speaker.volume, music.MAX_VOLUME)
        with self.assertRaisesRegex(NotDone, "as loud as you go"):
            self.c.music({"action": "louder"})
        for args in ({"action": "volume"}, {"action": "volume", "level": float("nan")}, {"action": "explode"}):
            with self.assertRaises(NotDone):
                self.c.music(args)

    def test_a_group_takes_the_commands_at_its_first_speaker(self):
        first = Speaker("Kitchen")
        first.group = self.speaker.group = SimpleNamespace(coordinator=first, volume=30)
        self.c.music({"action": "pause"})
        self.c.music({"action": "quieter"})
        self.assertEqual(([d[0] for d in first.done], self.speaker.done, first.group.volume), (["pause"], [], 24))

    def test_what_is_playing(self):
        self.assertEqual(self.c.playing({}), 'Playing: "So What" by Miles Davis.')
        self.speaker.track = {"title": "", "artist": ""}
        self.assertEqual(self.c.playing({}), "Nothing is playing on the Sonos.")

    def test_which_speaker(self):
        self.found = [Speaker("Office"), self.speaker]
        with patch.dict(os.environ, {"SONOS_SPEAKER": "office"}):
            self.c.music({"action": "pause"})
        self.assertEqual(self.found[0].done, [("pause",)])
        with patch.dict(os.environ, {"SONOS_SPEAKER": "Attic"}), self.assertRaisesRegex(NotDone, "isn't on the WiFi"):
            Sonos(discover=self.discover).music({"action": "pause"})
        self.found = []
        with self.assertRaisesRegex(NotDone, "no Sonos speaker found"):
            Sonos(discover=self.discover).music({"action": "pause"})

    def test_looks_again_when_the_speaker_moved_address(self):
        self.c.music({"action": "pause"})
        self.speaker.fail = requests.ConnectionError("gone")
        self.found = [Speaker()]
        self.c.music({"action": "next"})
        self.assertEqual((self.found[0].done, self.searches), ([("next",)], 2))
        self.found[0].fail = requests.ConnectTimeout("gone")
        with self.assertRaisesRegex(NotDone, "did not answer"):
            self.c.music({"action": "next"})

    def test_a_refusal_is_said_plainly(self):
        self.speaker.fail = soco.exceptions.SoCoUPnPException("no", "701", "")
        with self.assertRaisesRegex(NotDone, "would not do that"):
            self.c.music({"action": "next"})

    def test_pick(self):
        names = ["Jazz Vibes", "Jazz Vibes in Rome", "Dinner"]
        for asked, want in (("jazz vibes", "Jazz Vibes"), ("jazz vibes in rome", "Jazz Vibes in Rome"), ("some jazz", "Jazz Vibes"),
                            ("the diner playlist", "Dinner"), ("diner", "Dinner"), ("some music", None), ("", None)):
            self.assertEqual(music.pick(asked, names), want, asked)

    def test_a_playlist_named_after_the_two_of_them(self):
        names = ["Jazz Vibes", "Ana + Ben", "Ben's Gym"]
        for asked in ("Ana + Ben", "ana and ben", "Ana plus Ben", "ben and ana", "Ben & Ana", "the Ana and Ben playlist",
                      "Anna and Ben", "Ben and Anna", "our playlist", "our music", "our blend"):
            self.assertEqual(music.pick(asked, names, ["ana", "ben"]), "Ana + Ben", asked)
        self.assertEqual(music.pick("our jazz playlist", names, ["ana", "ben"]), "Jazz Vibes")
        self.assertIsNone(music.pick("our playlist", ["Jazz Vibes", "Ben's Gym"], ["ana", "ben"]))
        self.assertIsNone(music.pick("our playlist", names, ["ana"]))
        with patch.multiple("brain.config", HUMAN_NAME="Ben", HOUSEHOLD=["Ana Maria"]):
            self.speaker.saved = [station("Ana + Ben")]
            self.assertIn("Ana + Ben", self.c.music({"action": "play", "name": "our playlist"}))

    def test_tools_and_the_computer_ones_beside_them(self):
        self.c._read_favorites(self.speaker)
        tool = music.tools(self.c)[0]["function"]
        self.assertIn("Late Night Jazz; Morning Radio", tool["description"])
        off, on = computer.Computer(), computer.Computer()
        on.enabled = True
        with patch.object(computer, "MAC", True):
            names = {t["function"]["name"] for t in music.beside(computer.tools(on), self.c)}
            self.assertFalse(names & music.INSTEAD_OF)
            self.assertIn("open_app", names)
            self.assertIn("Not for music", music.beside(computer.tools(off), self.c)[0]["function"]["description"])
            for value in ("", "off"):
                with patch.dict(os.environ, {"SONOS_SPEAKER": value}):
                    self.assertEqual(music.tools(self.c), [])
                    self.assertEqual(music.beside(computer.tools(on), self.c), computer.tools(on))


if __name__ == "__main__":
    unittest.main()
