"""Music on your Sonos, when you ask him: "play some jazz", "pause", "a bit quieter", "what's playing?"

He plays your Sonos Favorites by name: whatever you saved in the Sonos app, like a Spotify playlist. He talks to the
speaker straight over your WiFi (the SoCo library) and the speaker fetches the music with the account it's already
signed in to, so there is no key here and nothing to log in to.

Any other song, artist, album or playlist goes through anysong.py, once someone has signed in to Sonos there. For a
mood, a style or several artists at once he makes his own mix (dj.py), which "more upbeat" or "play this next" change. A
Spotify developer key isn't a way to do it: Spotify's developer policy (III.3) doesn't allow those for voice control or
assistants.

Off until SONOS_SPEAKER is set in server/.env: "auto" (the first speaker found) or a room's name from the Sonos app.
Try it: python -m brain.music               (the speakers and favorites he can see; plays nothing)
        python -m brain.music play jazz
"""

from __future__ import annotations

import difflib
import json
import os
import re
import threading
import time
from pathlib import Path

from . import anysong, dj

TIMEOUT_S = 4.0
FIND_S = 3.0           # how long to listen for speakers
KEEP_S = 10 * 60.0     # favorites are read again after this long
MAX_NAMES = 60
START_S = 5.0          # how long a song from anysong.py may take to be heard
STEP = 6               # "louder" / "quieter", of 100
MAX_VOLUME = 60        # the loudest he sets it, however it's asked: anyone (or a TV) can talk to him
HUSH = 0.3             # while someone talks to him, the music goes down to this share of its volume...
HUSH_MIN = 5           # ...but not below this, of 100
ACTIONS = ("play", "change", "play_next", "resume", "pause", "next", "previous", "louder", "quieter", "volume")
# Computer abilities that would also play music (on this computer): not offered while he has the Sonos.
INSTEAD_OF = {"play_music", "now_playing", "media"}
QUICK = {"music"}      # done once it succeeds and he has said his line


class NotDone(Exception):
    """It didn't work; the message goes back to the model."""


class Busy(NotDone):
    """Something is playing, and this one doesn't take over."""


class NoSuchFavorite(NotDone):
    pass


def _words(name: str) -> str:
    """How names are compared: "Ana + Ben", "Ana & Ben" and a spoken "Ana and Ben" or "Ana plus Ben" are the same."""
    words = re.findall(r"\w+", name.casefold())
    return " ".join([w for w in words if w not in ("and", "plus", "n")] or words)


def _people() -> list[str]:
    """The first names of who lives here, for "our playlist"."""
    from . import config
    return [w[0] for w in (_words(n).split() for n in (config.HUMAN_NAME, *config.HOUSEHOLD)) if w]


def pick(asked: str, names: list[str], people: list[str] | None = None) -> str | None:
    """The favorite they mean: the same name, else one with all their words in any order, else the one named after
    `people` for "our playlist", else the nearest spelling."""
    want = _words(asked)
    if not want:
        return None
    by = {_words(n): n for n in reversed(names)}
    if want in by:
        return by[want]
    ours = [n for k, n in by.items() if len(set(people or []) & set(k.split())) >= 2]
    if ours and re.search(r"\b(our|ours)\b", want) and not set(want.split()) - {
            "our", "ours", "the", "music", "playlist", "mix", "blend", "songs", "one", "please"}:
        return ours[-1]
    small = {"some", "the", "a", "my", "music", "our", "playlist", "please"}
    said = [w for w in want.split() if w not in small]
    if said:
        for key, name in reversed(by.items()):
            if set(said) <= set(key.split()):
                return name
    in_order = {" ".join(sorted(k.split())): n for k, n in by.items()}
    near = difflib.get_close_matches(" ".join(sorted(said)), list(in_order), n=1, cutoff=0.75)
    return in_order[near[0]] if near else None


class Sonos:
    def __init__(self, discover=None, hush_file: Path | None = None, any_song: anysong.AnySong | None = None,
                 picker: dj.DJ | None = None) -> None:
        self.any_song = any_song or anysong.service
        self.mix = dj.Program(lambda: self._ask(self._now), self._begin,
                              lambda: self._ask(lambda s: s.pause()), picker)
        self._discover = discover or _discover      # () -> speakers. Tests swap it.
        self.lock = threading.RLock()
        self._speaker = None
        self._favorites: dict[str, object] = {}
        self._read_at = 0.0
        # The speakers turned down while someone talks to him: {uid: [volume before, volume now]}. Kept on disk too,
        # so a restart in the middle can't leave the music quiet.
        self._hushed: dict[str, list[int]] = {}
        self.hush_file = hush_file
        self.used_at = 0.0     # when he was last asked to do something to the music (time.monotonic())

    @staticmethod
    def wanted() -> str:
        name = os.environ.get("SONOS_SPEAKER", "").strip()
        return "" if name.casefold() == "off" else name

    def names(self) -> list[str]:
        return list(self._favorites)

    def start(self) -> None:
        """Find the speaker in the background, so the first "play some jazz" doesn't wait for it."""
        if self.wanted():
            self._recall()
            threading.Thread(target=self._warm_up, daemon=True, name="sonos").start()

    def _warm_up(self) -> None:
        try:
            with self.lock:
                self._read_favorites(self._find())
                print(f"music: Sonos \"{self._speaker.player_name}\", {len(self._favorites)} favorite(s)")
        except Exception as e:   # whatever it is, he works without music and looks again when asked
            print(f"(music: {e})")

    # ── the abilities (called from the brain's worker thread) ──

    def music(self, args: dict) -> str:
        action = str(args.get("action") or "")
        if action not in ACTIONS:
            raise NotDone(f"action must be one of {', '.join(ACTIONS)}")
        self.used_at = time.monotonic()
        try:
            if action in ("change", "play_next") or (action == "play" and self._beyond_favorites(args)):
                return self._told(lambda: self._play_any(action, args))
            if action in ("next", "previous") and self.mix.on():
                return self._told(lambda: self._skip(action))
            if action == "play" and str(args.get("name") or "").strip():
                self.mix.end()
            if action == "pause":
                self.mix.hold(True)        # first: the next song may be on its way
                try:
                    return self._ask(lambda s: self._do(s, action, args))
                except NotDone:
                    if self.mix.busy:      # nothing to pause between two songs; the next one doesn't come
                        return "The music is paused."
                    raise
            if action in ("play", "resume"):
                with self.mix.turn:        # not while the next song of a mix is being started
                    self.mix.hold(False)
                    return self._ask(lambda s: self._do(s, action, args))
            return self._ask(lambda s: self._do(s, action, args))
        finally:
            self.used_at = time.monotonic()      # (it can take a few seconds)

    def _beyond_favorites(self, args: dict) -> bool:
        """Whether to look for it in all of the music: he named a kind of thing, or no favorite fits."""
        name = str(args.get("name") or "").strip()
        if not name or not self.any_song.ready():
            return False
        if str(args.get("kind") or "favorite") != "favorite":
            return True
        return self._ask(lambda s: self._named(s, name[:80]) or "") == ""

    def _play_any(self, action: str, args: dict) -> str:
        if not self.any_song.ready():
            raise NotDone("that needs the Sonos sign-in on the computer. Until then you can only play their favorites")
        kind = str(args.get("kind") or "")
        name, artist = (re.sub(r"\s+", " ", re.sub(r"[\x00-\x1f\x7f]", " ", str(args.get(k) or ""))).strip()[:n]
                        for k, n in (("name", 300), ("artist", 120)))
        if not name:
            raise NotDone("say in name what they want")
        mixed = action == "change" or kind == "mix"
        if mixed and artist and artist.casefold() not in name.casefold():
            name += f" ({artist})"
        kind = kind if kind in anysong.KINDS else "song, artist, album or playlist"
        if action == "play_next" or (action == "change" and args.get("keep") is True):
            if not self._ask(self._now)["on"]:
                raise NotDone("no music is on. Play it instead")
            if mixed:
                return f"This song plays on. After it comes: {self.mix.turn_into(name)}."
            self.mix.play_next({"name": name, "artist": artist, "kind": kind})
            return f"{name} comes after this song."
        self._ask(self._ready_to_start)
        if mixed:
            now = self.mix.start(name, change=action == "change")
            return f"{self._playing(now)} It's the start of your own mix: {self.mix.title()}."
        self.mix.end()
        now = self._begin(name, kind, artist)
        return "Sonos says it started, but the speaker still shows the same song." if now["same"] else self._playing(now)

    def _skip(self, action: str) -> str:
        now = self.mix.skip() if action == "next" else self.mix.back()
        if now is None:
            raise NotDone("there is no song before this one in your mix")
        return self._playing(now)

    @staticmethod
    def _playing(now: dict) -> str:
        return "Playing" + (f" {now['title']}" if now["title"] else "") + " on the Sonos."

    @staticmethod
    def _told(do) -> str:
        """Do it; what goes wrong is put into words for the model that talks to them."""
        try:
            return do()
        except NotDone:
            raise
        except anysong.SignedOut as e:
            raise NotDone(f"{e}. Until then you can only play their favorites. Say that, short") from e
        except anysong.Failed as e:
            raise NotDone(f"that didn't work: {e}. Say so in a few plain words") from e
        except dj.NoIdea as e:
            raise NotDone("you couldn't think of songs for that. Say so and ask for an artist or a style") from e
        except Exception as e:       # the language model's service, or a surprise: the details are for the log
            print(f"(anysong: {type(e).__name__}: {e})")
            raise NotDone("something went wrong while looking for it. Say that") from e

    def _begin(self, name: str, kind: str, artist: str, stop=None) -> dict:
        """Start it through Sonos, and what the speaker then shows ("same": still the song from before)."""
        before = self._ask(lambda s: {"room": s.player_name, **self._now(s)})
        # without the lock: it takes a few seconds, and the volume has to go back up meanwhile
        self.any_song.play(name, kind, artist, room=before["room"], stop=stop)
        end = time.monotonic() + START_S
        while True:       # what the speaker itself says counts, not what the cloud says
            now = self._ask(self._now)
            if now["on"] and (not before["on"] or now["track"] != before["track"]):
                return {**now, "same": False}
            if time.monotonic() > end:
                break
            time.sleep(0.4)
        if now["on"]:
            return {**now, "same": True}
        raise anysong.Failed("Sonos said yes, but no music came on")

    def _ready_to_start(self, s) -> None:
        """The volume is brought down to the limit before they hear something new."""
        if self._hushed:
            for kept in self._hushed.values():
                kept[0] = min(kept[0], MAX_VOLUME)
            self._keep()
        for m in self._together(s):
            if int(m.volume) > MAX_VOLUME:
                m.volume = MAX_VOLUME

    @staticmethod
    def _now(s) -> dict:
        t = s.get_current_track_info()
        title, artist = str(t.get("title") or "")[:100], str(t.get("artist") or "")[:100]
        return {"on": s.get_current_transport_info().get("current_transport_state") == "PLAYING",
                "track": (t.get("uri"), title, artist), "left": _left(t),
                "title": f"\"{title}\"" + (f" by {artist}" if artist else "") if title else ""}

    def playing(self, args: dict) -> str:
        return self._ask(self._what)

    def play_if_quiet(self, asked: str, volume: int | None = None) -> str:
        """Start a favorite, only if nothing is playing, at this volume if one is given: for something that runs by
        itself (arrival.py) or along with other things (home.py). Raises Busy, NoSuchFavorite, or NotDone when the speaker doesn't cooperate."""
        def go(s) -> str:
            if s.get_current_transport_info().get("current_transport_state") not in ("STOPPED", "PAUSED_PLAYBACK",
                                                                                     "NO_MEDIA_PRESENT"):
                raise Busy("Something is already playing on the Sonos, so it was left alone.")
            if self._named(s, asked) is None:
                raise NoSuchFavorite("That isn't one of the Sonos Favorites.")
            for m in self._together(s):
                if volume is not None or int(m.volume) > MAX_VOLUME:
                    m.volume = MAX_VOLUME if volume is None else min(volume, MAX_VOLUME)
            return self._play(s, asked)
        if not self.is_playing():
            self.mix.end()
        return self._ask(go)

    def pause_if_playing(self) -> bool:
        """Pause it; whether anything was on. Looks for the speaker if it hasn't been found yet, and raises NotDone
        when it can't be told."""
        self.mix.end()

        def go(s) -> bool:
            if not self._on(s):
                return False
            s.pause()
            return True
        return self._ask(go)

    # ── quieter while someone talks to him (called from the brain, off its event loop) ──

    @property
    def hushed(self) -> bool:
        return bool(self._hushed)

    def is_playing(self) -> bool:
        """Whether music is on. False when it can't be told: he then listens as he does without music."""
        if not self.wanted() or self._speaker is None:
            return False
        try:
            with self.lock:
                return self._on(self._speaker)
        except Exception as e:
            print(f"(music: {e})")
            return False

    def hush(self) -> bool:
        """Turn the music down while someone talks to him. True when it is down now. It's quick or not at all: no
        search for a speaker that hasn't been found yet."""
        if not self.wanted() or self._speaker is None:
            return False
        try:
            with self.lock:
                if self._hushed:
                    return True
                if not self._on(self._speaker):
                    return False
                plan = {}
                for m in self._together(self._speaker):
                    now = int(m.volume)
                    low = max(HUSH_MIN, round(now * HUSH))
                    if low < now:
                        plan[m.uid] = (m, now, low)
                self._hushed = {uid: [now, low] for uid, (m, now, low) in plan.items()}
                self._keep()       # before anything changes: a crash from here on is put right at the next start
                for m, _, low in plan.values():
                    m.volume = low
                return self.hushed
        except Exception as e:
            print(f"(music: couldn't turn it down: {e})")
            return self.hushed

    def unhush(self) -> bool:
        """Put the volume back. A speaker someone has changed meanwhile keeps what they chose. False: it didn't work,
        so try again."""
        try:
            with self.lock:
                if not self._hushed:
                    return True
                s = self._find()
                by = {m.uid: m for m in s.all_zones}
                for uid, (before, low) in list(self._hushed.items()):
                    if uid in by and int(by[uid].volume) == low:
                        by[uid].volume = before
                    del self._hushed[uid]     # (a speaker that's gone from the WiFi has nothing to put back)
                self._keep()
                return True
        except Exception as e:
            print(f"(music: couldn't turn it back up yet: {e})")
            self._speaker = None         # it may have moved to another address
            return False

    def _recall(self) -> None:
        """What was still turned down when he last stopped (the brain's music_loop then puts it back)."""
        try:
            if self.hush_file is not None and self.hush_file.is_file():
                self._hushed = {str(k): [int(a), int(b)] for k, (a, b) in
                                json.loads(self.hush_file.read_text()).items()}
        except (OSError, ValueError, TypeError, AttributeError) as e:
            print(f"(music: {e})")

    def _keep(self) -> None:
        if self.hush_file is None:
            return
        try:
            if self._hushed:
                self.hush_file.parent.mkdir(parents=True, exist_ok=True)
                self.hush_file.write_text(json.dumps(self._hushed))
            else:
                self.hush_file.unlink(missing_ok=True)
        except OSError as e:
            print(f"(music: {e})")

    @staticmethod
    def _on(s) -> bool:
        lead = s.group.coordinator if s.group else s
        return lead.get_current_transport_info().get("current_transport_state") == "PLAYING"

    @staticmethod
    def _together(s) -> list:
        """The speakers playing along with this one, itself included."""
        return [m for m in s.group.members if m.is_visible] if s.group else [s]

    # ── helpers ──

    def _ask(self, do) -> str:
        """Do it on the speaker. One fresh search if it has moved to another address since."""
        import requests
        import soco
        with self.lock:
            for again in (False, True):
                known = self._speaker is not None
                try:
                    s = self._find()
                    group = s.group      # grouped with other rooms: the group's first speaker takes the commands
                    return do(group.coordinator if group else s)
                except requests.RequestException as e:
                    print(f"(music: {e})")
                    self._speaker = None
                    if again or not known:
                        raise NotDone("the Sonos did not answer. Say that") from e
                except soco.exceptions.SoCoException as e:
                    print(f"(music: {e})")
                    raise NotDone("the Sonos would not do that right now (is something playing on it, and is Spotify "
                                  "signed in in the Sonos app?). Say that, short") from e
        raise NotDone("the Sonos did not answer")

    def _find(self):
        if self._speaker is not None:
            return self._speaker
        want = self.wanted()
        if not want:
            raise NotDone("no Sonos is set up")
        found = sorted(self._discover(), key=lambda s: s.player_name)
        if not found:
            raise NotDone("no Sonos speaker found on the WiFi. Say that")
        if want.casefold() == "auto":
            self._speaker = found[0]
        else:
            self._speaker = next((s for s in found if _words(s.player_name) == _words(want)), None)
            if self._speaker is None:
                raise NotDone("the Sonos speaker you were given isn't on the WiFi. Say that")
        return self._speaker

    def _read_favorites(self, s) -> None:
        self._favorites = {}
        for f in s.music_library.get_sonos_favorites(complete_result=True):
            name = re.sub(r"\s+", " ", re.sub(r"[\x00-\x1f\x7f]", " ", str(f.title))).strip()[:60]
            if name and getattr(f, "resources", None) and len(self._favorites) < MAX_NAMES:
                self._favorites.setdefault(name, f)
        self._read_at = time.monotonic()

    def _do(self, s, action: str, args: dict) -> str:
        if action == "play" and str(args.get("name") or "").strip():
            return self._play(s, str(args["name"])[:80])
        if action in ("play", "resume"):
            s.play()
            return "The music is playing again."
        if action == "pause":
            s.pause()
            return "The music is paused."
        if action in ("next", "previous"):
            getattr(s, action)()
            return f"Done: {action} song."
        if self._hushed:
            return self._volume_after(action, args)
        now = s.group.volume if s.group else s.volume
        if action == "volume":
            try:
                level = round(float(args.get("level")))
            except (TypeError, ValueError, OverflowError):
                raise NotDone("give a level from 0 to 100") from None
        else:
            level = now + (STEP if action == "louder" else -STEP)
            if action == "louder" and now >= MAX_VOLUME:
                raise NotDone(f"it's at {now}% already, as loud as you go; they can turn it up on the speaker")
        level = max(0, min(MAX_VOLUME, level))
        if s.group:
            s.group.volume = level
        else:
            s.volume = level
        return f"The music is at {level}% now."

    def _volume_after(self, action: str, args: dict) -> str:
        """A volume command while the music is down for the conversation: it changes what it goes back up to."""
        loudest = max(before for before, _ in self._hushed.values())
        if action == "volume":
            try:
                level = round(float(args.get("level")))
            except (TypeError, ValueError, OverflowError):
                raise NotDone("give a level from 0 to 100") from None
        else:
            if action == "louder" and loudest >= MAX_VOLUME:
                raise NotDone(f"it's at {loudest}% already, as loud as you go; they can turn it up on the speaker")
            level = loudest + (STEP if action == "louder" else -STEP)
        level = max(0, min(MAX_VOLUME, level))
        for kept in self._hushed.values():
            kept[0] = round(kept[0] * level / loudest) if loudest else level
        self._keep()
        return f"The music goes to {level}% when you're done talking."

    def _named(self, s, asked: str) -> str | None:
        name = pick(asked, self.names(), _people())
        if name is None or time.monotonic() - self._read_at > KEEP_S:   # maybe they just saved it
            self._read_favorites(s)
            name = pick(asked, self.names(), _people())
        return name

    def _play(self, s, asked: str) -> str:
        name = self._named(s, asked)
        if name is None:
            have = ", ".join(self.names()[:8])
            raise NotDone(f"\"{asked}\" isn't one of their Sonos Favorites, and those are all you can play. "
                          + (f"You have: {have}. Offer one or two" if have else "They have none saved yet")
                          + "; they can add more in the Sonos app")
        favorite = self._favorites[name]
        uri = favorite.resources[0].uri
        if s.music_source_from_uri(uri) in ("RADIO", "LINE_IN"):
            s.play_uri(uri, meta=getattr(favorite, "resource_meta_data", ""), title=name)
            return f"Playing {name} on the Sonos."
        item = favorite.reference      # before the queue is cleared: a favorite that can't play leaves it alone
        s.clear_queue()
        s.add_to_queue(item)
        s.play_from_queue(0, start=False)
        s.play_mode = "SHUFFLE" if "playlist" in str(getattr(item, "item_class", "")).casefold() else "NORMAL"
        s.play()
        return f"Playing {name} on the Sonos."

    def _what(self, s) -> str:
        state = s.get_current_transport_info().get("current_transport_state")
        t = s.get_current_track_info()
        title, artist = str(t.get("title") or "")[:100], str(t.get("artist") or "")[:100]
        if not title or state == "STOPPED":
            return "Nothing is playing on the Sonos."
        return f"{'Paused' if state == 'PAUSED_PLAYBACK' else 'Playing'}: \"{title}\"" + (f" by {artist}." if artist else ".") + (
            f" After it: {self.mix.coming()}." if self.mix.coming() else "")


def _left(t: dict) -> float | None:
    """Seconds until the song that's on ends; None when the speaker doesn't say (a station)."""
    try:
        at, whole = (sum(int(n) * k for n, k in zip(t[key].split(":"), (3600, 60, 1), strict=True))
                     for key in ("position", "duration"))
    except (KeyError, ValueError, AttributeError):
        return None
    return float(whole - at) if whole > 0 else None


def _discover() -> list:
    import soco
    soco.config.REQUEST_TIMEOUT = TIMEOUT_S
    return list(soco.discover(timeout=FIND_S) or [])


controller = Sonos(hush_file=Path(os.environ.get("DESK_ROBOT_CACHE", Path.home() / ".cache" / "desk-robot"))
                   / "music-volume.json")
ABILITIES = {"music": controller.music, "music_playing": controller.playing}


def tools(c: Sonos = controller) -> list[dict]:
    """What the model sees; nothing while no speaker is set up."""
    if not c.wanted():
        return []
    names = c.names()
    everything = c.any_song.ready()
    have = ("Their favorites: " + "; ".join(names) + ".") if names else "You find out which they have when you try."
    return [
        {"type": "function", "function": {
            "name": "music",
            "description": "Play and control music on the Sonos speaker in the room. Use it whenever someone asks for "
                           "music, to pause, skip, or make the music louder or quieter. You can do this yourself: it "
                           "needs no computer and no switch. Anyone in the room may ask. " + (
                               "You can play anything: any song, artist, album or playlist, and your own mix for a mood, a "
                               "style or several artists (kind mix). Pass on what they asked for "
                               "and its kind, spelled the way it's really written, with the artist only if they said "
                               "one or you are sure. If they mean one of their favorites (\"our playlist\" is the one "
                               "with their own names in it), kind is favorite. When they want what's on to be different "
                               "(\"more upbeat\", \"older\", \"less singing\", \"no more of this one\", \"more like this\"), "
                               "use change, not a new play. For a mood you don't need to ask back: pick, and they can "
                               "change it. "
                               if everything else
                               "You can only play their saved favorites: pick the one that fits what they ask (\"some "
                               "jazz\"; \"our playlist\" is the one with their own names in it, if there is one). If none "
                               "fits, don't pretend: say so and offer one. ")
                           + have + " \"Louder\" while music plays means the music, not your voice. Say one short line "
                           "as you call it.",
            "parameters": {"type": "object", "properties": {
                "action": {"type": "string", "enum": [
                    a for a in ACTIONS if everything or a not in ("change", "play_next")]},
                "name": {"type": "string", "description": "with play: " + (
                    "what to play" if everything else "the favorite's name") + "; leave out to carry on" + (
                        ". For a mix: everything they said about it, in their words (mood, artists, language, years, "
                        "tempo, what not), plus what you know for sure that they like. With change: only what should be "
                        "different. With play_next: the song, album or artist that comes after this one"
                        if everything else "")},
                **({"kind": {"type": "string", "enum": ["favorite", "mix", *anysong.KINDS], "description": "with play or "
                             "play_next, and a name"},
                    "artist": {"type": "string", "description": "with a song or album: who it's by"},
                    "keep": {"type": "boolean", "description": "with change: true if they like the song that's on "
                             "(\"more like this\"): it plays to its end first"}} if everything else {}),
                "level": {"type": "number", "description": "with volume: 0-100"}}, "required": ["action"]}}},
        {"type": "function", "function": {
            "name": "music_playing",
            "description": "Find out which song is on the Sonos right now. Call it before you answer; never guess.",
            "parameters": {"type": "object", "properties": {}, "required": []}}},
    ]


def beside(others: list[dict], c: Sonos = controller) -> list[dict]:
    """The computer abilities, without the ones that would fight over the music while he has the Sonos."""
    if not c.wanted():
        return others
    out = []
    for t in others:
        f = t["function"]
        if f["name"] in INSTEAD_OF:
            continue
        if f["name"] == "use_computer":
            t = {**t, "function": {**f, "description": f["description"] + " Not for music either: that is your music "
                                                                          "ability."}}
        out.append(t)
    return out


if __name__ == "__main__":
    import sys

    from . import config  # noqa: F401  (reads server/.env)
    os.environ.setdefault("SONOS_SPEAKER", "auto")
    try:
        if sys.argv[1:]:
            print(controller.music({"action": sys.argv[1], "name": " ".join(sys.argv[2:]),
                                    "level": (sys.argv[2:] or [None])[0]}))
        else:
            rooms = sorted(s.player_name for s in _discover())
            print("Speakers:", ", ".join(rooms) or "none found")
            if rooms:
                controller._read_favorites(controller._find())
                print("Favorites:", ", ".join(controller.names()) or "none saved yet")
    except NotDone as e:
        print(e)
