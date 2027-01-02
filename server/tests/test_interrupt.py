"""Stopping when someone talks over him: his own voice, a head around it and a person, all made up. No robot."""

import asyncio
import json
import threading
import time
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np

from brain import config, interrupt, main

SR = interrupt.RATE
RNG = np.random.default_rng(3)


class Speech:
    """A speech detector that takes everything for speech."""
    def reset(self):
        pass

    def __call__(self, chunk):
        return 0.9


def babble(seconds, seed):
    """Noise that comes and goes like syllables, below 4 kHz."""
    r = np.random.default_rng(seed)
    n = int(seconds * SR)
    spec = np.fft.rfft(r.standard_normal(n))
    spec[int(4000 * seconds):] = 0
    out = np.fft.irfft(spec, n) * (0.55 + 0.45 * np.sin(2 * np.pi * 4 * np.arange(n) / SR + seed))
    return (out / np.sqrt(np.mean(out ** 2))).astype(np.float32)


HEAD = RNG.standard_normal(900) * np.exp(-np.arange(900) / 120)


def conversation(over_at=None, over_level=0.05, tv=0.0, his_level=0.3, gap=0, pauses=()):
    """(his voice as sent, what his microphone sends), levels as the ears measure them (with MIC_GAIN)."""
    voice = babble(8, 1) * 0.12
    for a, b in pauses:
        voice[int(a * SR):int(b * SR)] = 0
    echo = np.convolve(voice, HEAD)[:len(voice)]
    echo *= his_level / np.sqrt(np.mean(echo ** 2))
    mic = np.concatenate([np.zeros(1700 + gap), echo])
    if over_at is not None:
        them = babble(2, 9) * over_level
        a = int(over_at * SR)
        mic[a:a + len(them)] += them
    mic += babble(len(mic) / SR + 0.1, 5)[:len(mic)] * tv + RNG.standard_normal(len(mic)) * 0.0005
    to16 = lambda x: (np.clip(x, -1, 1) * 32767).astype(np.int16)
    return to16(voice), to16(mic / config.MIC_GAIN)


def listen(voice, mic, echo=None, tv=0.0, dry=(0, 0), lost=()):
    heard = interrupt.Listener(echo or interrupt.Echo(), Speech(), tv, 0.05)
    sent = 0
    for i in range(0, len(mic) - 1440, 1440):
        while sent < min(len(voice), i + 1440 + 2 * SR):        # sent ahead, as to the robot
            heard.say(voice[sent:sent + 1600].tobytes())
            sent += 1600
        if any(a * SR <= i < b * SR for a, b in lost):
            continue
        played = (i + 480) // 256 * 256
        played -= min(max(0, played - dry[0]), dry[1])      # it stands still while his voice has run dry
        if heard.hear(played, mic[i:i + 1440].tobytes()):
            return i / SR, heard
    return None, heard


class ListenerTests(unittest.TestCase):
    def test_he_does_not_stop_himself(self):
        at, heard = listen(*conversation())
        self.assertIsNone(at)
        self.assertGreater(heard.report()["removed_db"], 15)

    def test_someone_talking_over_him_stops_him_soon(self):
        at, heard = listen(*conversation(over_at=4))
        self.assertIsNotNone(at)
        self.assertTrue(4 < at < 5, at)
        self.assertGreater(interrupt.rms(heard.words()), 0.02)

    def test_a_tv_does_not(self):
        self.assertIsNone(listen(*conversation(tv=0.015), tv=0.015)[0])
        self.assertIsNotNone(listen(*conversation(over_at=4, tv=0.015), tv=0.015)[0])

    def test_between_his_sentences_a_quiet_voice_is_enough(self):
        """His voice too loud and distorted to take away (as on the real robot), and half a second of quiet."""
        voice, _ = conversation()
        voice[4 * SR:int(4.5 * SR)] = 0
        echo = np.tanh(np.convolve(voice / 32768.0, HEAD)[:len(voice)])
        echo *= 0.57 / np.sqrt(np.mean(echo ** 2))
        mic = np.concatenate([np.zeros(1700), echo]) + RNG.standard_normal(len(voice) + 1700) * 0.0005
        to16 = lambda x: (np.clip(x / config.MIC_GAIN, -1, 1) * 32767).astype(np.int16)
        self.assertIsNone(listen(voice, to16(mic))[0])
        them = mic.copy()
        them[int(2.5 * SR):5 * SR] += babble(2.5, 9)[:int(2.5 * SR)] * 0.05
        at, heard = listen(voice, to16(them))
        self.assertTrue(at and 4 < at < 4.8, at)
        self.assertLess(interrupt.rms(heard.words()), 0.1)       # theirs, not his

    def test_his_voice_running_dry_for_a_moment(self):
        voice, mic = conversation()
        cut = 3 * SR
        gap = np.concatenate([mic[:cut + 1700], np.zeros(4000, np.int16), mic[cut + 1700:]])
        self.assertIsNone(listen(voice, gap, dry=(cut, 4000))[0])

    def test_lost_pieces_and_short_gaps_do_not_put_him_out_of_line(self):
        """As on the real robot (2026-12-30): after pieces the robot left out, or his voice standing still for a moment,
        his own voice was looked for in the wrong place, and he stopped for himself."""
        voice, mic = conversation()
        usual = interrupt.Echo()
        listen(voice, mic, usual)
        right = listen(voice, mic, usual)[1].report()["delay_ms"]
        for lost in ([(0.3, 0.6)], [(a / 10, a / 10 + 0.4) for a in range(5, 40, 8)]):
            at, heard = listen(voice, mic, usual, lost=lost)
            self.assertIsNone(at)
            self.assertAlmostEqual(heard.report()["delay_ms"], right, delta=40)
        for n in (600, 960, 1200):
            cut = 3 * SR
            gap = np.concatenate([mic[:cut + 1700], np.zeros(n, np.int16), mic[cut + 1700:]])
            at, heard = listen(voice, gap, usual, dry=(cut, n))
            self.assertIsNone(at)
            self.assertAlmostEqual(heard.report()["delay_ms"], right, delta=40)

    def test_after_a_lost_piece_he_goes_on_as_before(self):
        """On a slow link (2027-01-01) 70 frames were missing in one answer. Each time he began to learn his voice again,
        3 dB of it were taken away, and nobody could stop him."""
        usual = interrupt.Echo()
        listen(*conversation(), usual)
        lost = [(a, a + 0.12) for a in (1.0, 1.7, 2.5, 3.1, 3.8, 4.4, 4.9)]
        at, heard = listen(*conversation(), usual, lost=lost)
        self.assertIsNone(at)
        self.assertGreater(heard.report()["removed_db"], 15)
        at, _ = listen(*conversation(over_at=5.2, over_level=0.05), usual, lost=lost)
        self.assertIsNotNone(at)
        self.assertLess(at, 6.4)

    def test_a_pause_works_right_after_sound_was_lost(self):
        """His voice can't be taken away yet then, but in a pause there's nothing to take away."""
        p = mock.patch.object(interrupt.Listener, "_gap", lambda *a: None)      # (where the sound belongs: can't tell)
        p.start()
        self.addCleanup(p.stop)
        quiet = [(2.5, 3.1), (5.0, 5.6)]
        for over, stops in ((None, False), (4.6, True)):
            voice, mic = conversation(over_at=over, over_level=0.03, pauses=quiet)
            at, heard = listen(voice, mic, lost=[(2.2, 2.4), (4.4, 4.7)])
            self.assertEqual(at is not None, stops, at)
            log = heard.report()["pauses"]
            if stops:
                self.assertTrue(5 < at < 5.8, at)
                self.assertFalse(log[-1]["lined_up"])
                self.assertEqual(log[-1]["why"], "counted")
                self.assertGreater(interrupt.rms(heard.words()), 0.015)
            else:
                self.assertEqual([p["why"] for p in log if p["ms"] > 200], ["nothing loud enough"] * 2)
                self.assertEqual([stayed for _, _, stayed in heard.report()["jumps"]], [True, True])
            json.dumps(heard.report())

    def test_a_count_that_is_off_for_a_moment_changes_nothing(self):
        """The robot stamps the sound late when it's busy: nothing is missing, so he goes on listening as he was."""
        voice, mic = conversation(over_at=4)
        late = [20, 26, 32]
        real = interrupt.Listener.hear
        n = iter(range(10 ** 6))
        with mock.patch.object(interrupt.Listener, "hear",
                               lambda self, at, pcm: real(self, at + (1600 if next(n) in late else 0), pcm)):
            at, heard = listen(voice, mic)
        self.assertTrue(at is not None and 4 < at < 5, at)
        got = heard.report()
        self.assertEqual((got["by"], got["stopped_at_s"] is not None), ("voice", True))
        self.assertAlmostEqual(got["talk_from_s"], 4, delta=0.4)
        self.assertGreater(len(heard.words()) / SR, at - 4.3)          # all they said, from the start

    def test_the_room_is_what_his_pauses_sound_like(self):
        echo = interrupt.Echo()
        listen(*conversation(pauses=[(2.5, 3.2), (5.0, 5.7)]), echo)
        heard = interrupt.Listener(echo, Speech(), 0.1, 0.02)     # somebody was talking just before he was asked
        self.assertLess(heard.pauses.floor * config.MIC_GAIN, 0.01)
        echo.room = (time.time() - 1000, echo.room[1])             # (long ago: it may be louder now)
        self.assertGreater(interrupt.Listener(echo, Speech(), 0.1, 0.02).pauses.floor * config.MIC_GAIN, 0.2)

    def test_a_little_in_two_pauses_in_a_row_is_enough(self):
        echo = interrupt.Echo()
        echo.delay = 1700
        voice = babble(20, 1) * 0.12
        voice[2 * SR:3 * SR] = voice[6 * SR:7 * SR] = voice[17 * SR:18 * SR] = 0
        for second, stops in ((6, True), (17, False)):          # (11 s later: somebody else's word)
            p = interrupt.Pauses(echo, Speech(), 0.001)
            mic = np.zeros(len(voice), dtype=np.float32)
            for a in (2, second):
                mic[int((a + 0.6) * SR):int((a + 0.72) * SR)] = 0.01
            got = [p.hear(i, mic[i:i + 1440], voice, True) for i in range(0, len(mic) - 1440, 1440)]
            self.assertEqual(any(got), stops)
            self.assertEqual(p.log[0]["why"], "too short")

    def test_nothing_stops_him_while_his_voice_cannot_be_taken_away(self):
        voice, _ = conversation()
        _, other = conversation(over_at=4)
        self.assertIsNone(listen(voice[::-1].copy(), other)[0])

    def test_find_delay(self):
        voice = babble(1, 2)
        for d in (0, 700, 2500):
            mic = np.concatenate([np.zeros(d), voice])[interrupt.SEARCH:interrupt.SEARCH + 8000].astype(np.float32)
            self.assertEqual(interrupt.find_delay(mic, voice[:8000 + interrupt.SEARCH]), d)


class Robot:
    def __init__(self):
        self.sent, self.audio = [], 0

    async def send(self, msg):
        if isinstance(msg, bytes):
            self.audio += len(msg) - 1
            return
        msg = json.loads(msg)
        self.sent.append(msg["type"])
        if self.sent[-2:] == ["speak_begin", "speak_end"]:
            main.robot_speak_done.set()


class StoppingTests(unittest.TestCase):
    def test_he_goes_quiet_and_their_words_reach_the_ears(self):
        robot, got = Robot(), []
        ears = SimpleNamespace(muted=threading.Event(), source="robot", talking=False, push_words=got.append)

        async def run():
            reply = main.SpokenReply(asyncio.get_running_loop(), main.Timeline(time.time()))
            for _ in range(100):
                reply.audio.put(b"\0" * 3200)            # 10 s of voice
            reply.audio.put(None)
            playing = asyncio.create_task(reply.play())
            await asyncio.sleep(0.3)
            self.assertTrue(ears.muted.is_set())
            await reply.stop_talking(np.ones(1600, dtype=np.float32))
            self.assertFalse(ears.muted.is_set())
            self.assertTrue(await asyncio.wait_for(playing, 1.5))

        with mock.patch.multiple(main, robot_socket=robot, ears=ears, brain=mock.Mock(), awake_until=0.0,
                                 _called_at=0.0, _stopped_him_at=0.0), \
                mock.patch.object(main.computer.controller, "said"), mock.patch("builtins.print"):
            asyncio.run(run())
            self.assertGreater(main.awake_until, time.time())
        self.assertEqual(len(got), 1)
        self.assertLess(robot.audio, 100 * 3200 / 2)

    def test_talk_before_his_first_sound_holds_him_off_only_if_it_may(self):
        ears = SimpleNamespace(muted=threading.Event(), source="robot", talking=True)

        async def run(hold_off):
            reply = main.SpokenReply(asyncio.get_running_loop(), main.Timeline(time.time()))
            reply._speak = mock.AsyncMock()
            asyncio.get_running_loop().call_later(0.1, reply.audio.put, b"\0" * 320)
            with mock.patch.object(reply, "_abort", lambda: reply.audio.put(None)):
                done = await reply.play(hold_off=hold_off)
            self.assertTrue(reply.interruptible)            # a raised hand stops him either way
            return done, reply._speak.await_count
        with mock.patch.multiple(main, ears=ears, _over_show=False, _last_said=None):
            self.assertEqual(asyncio.run(run(True)), (False, 0))
            self.assertEqual(asyncio.run(run(False)), (True, 1))

    def test_a_hand_held_up_stops_him(self):
        for may, stopped in ((True, 1), (False, 0)):
            reply = SimpleNamespace(interruptible=may, stopped=False, stop_talking=mock.AsyncMock())
            with mock.patch.object(main, "talking_reply", reply), mock.patch("builtins.print"):
                asyncio.run(main.gesture_seen("stop"))
            self.assertEqual(reply.stop_talking.await_count, stopped)

    def test_quiet_between_his_sentences(self):
        def pause(tail):
            reply = main.SpokenReply(mock.Mock(), main.Timeline(time.time()))
            reply.interruptible = True
            sound = np.full(16000, 3000, np.int16).tobytes() + bytes(int(tail * 32000))
            reply.pcm.append(sound)
            reply.track.voiced(sound)
            reply._pause()
            return sum(map(len, reply.pcm[1:])) / 32000
        with mock.patch.object(main, "can_be_interrupted", return_value=True), \
                mock.patch.object(main, "speaker_out", "robot"):
            self.assertAlmostEqual(pause(0), 0.5, places=1)
            self.assertAlmostEqual(pause(0.32), 0.18, places=1)      # his voice left some already
            self.assertEqual(pause(0.8), 0)
        self.assertEqual(pause(0), 0)                                 # nobody can interrupt him: no pauses

    def test_still_talking_as_he_finishes(self):
        now = time.time()
        with mock.patch.object(main, "can_be_interrupted", return_value=True), \
                mock.patch.object(main, "_listened_on", 0.0), mock.patch.object(main, "awake_until", now - 5):
            main._listen_on(now - 30, now - 5)                        # it ran out while he talked
            self.assertGreater(main.awake_until, now + 3)
            was = main.awake_until
            with mock.patch.object(main.time, "time", return_value=was + 9):
                main._listen_on(was - 1, was)                         # only once: not for a TV that goes on
            self.assertEqual(main.awake_until, was)
            main.awake_until = 0.0                                    # put to sleep meanwhile
            main._listen_on(now - 30, now - 5)
            self.assertEqual(main.awake_until, 0.0)
            main.awake_until = now - 40                               # he wasn't listening when he began (a reminder)
            main._listen_on(now - 30, now - 40)
            self.assertEqual(main.awake_until, now - 40)
            main.awake_until = now + 30                               # plenty of time left
            main._listen_on(now - 30, now + 30)
            self.assertEqual(main.awake_until, now + 30)

    def test_the_next_pause_is_longer_once_someone_seems_to_talk(self):
        for talking in (False, True):
            robot = Robot()
            heard = SimpleNamespace(say=lambda pcm: None, pauses=SimpleNamespace(someone=lambda: talking))

            async def run():
                reply = main.SpokenReply(asyncio.get_running_loop(), main.Timeline(time.time()))
                for text in ("One.", "Two."):
                    reply.track.begin(text)
                    reply.track.voiced(b"\1\0" * 1600)
                    reply.track.end()
                for chunk in (reply.BREAK, b"\1\0" * 1600, None):
                    reply.audio.put(chunk)
                await reply._stream_to_robot(b"\1\0" * 1600)
                return reply.track.snapshot()["lines"]

            with mock.patch.multiple(main, robot_socket=robot, over_him=heard), \
                    mock.patch.object(main.robot_speak_done, "wait", mock.AsyncMock()):
                lines = asyncio.run(run())
            more = config.INTERRUPT_PAUSE_MORE_S if talking else 0
            self.assertAlmostEqual(robot.audio / 32000, 0.2 + more, places=2)
            self.assertEqual(lines[0][1:], [0, 0.1])
            self.assertAlmostEqual(lines[1][1], 0.1 + more, places=2)
            self.assertAlmostEqual(lines[1][2], 0.2 + more, places=2)

    def test_only_asking_him_to_stop(self):
        for text, just in (("stop", True), ("okay rocky stop", True), ("that's enough", True), ("no wait", True),
                           ("stop the music", False), ("what about tomorrow", False)):
            self.assertEqual(bool(main._JUST_STOP.fullmatch(main.normalize(text))), just, text)

    def test_the_robot_is_asked_only_when_it_can(self):
        for setting, fw, can in (("off", "0.4.7", False), ("measure", "0.4.7", True), ("on", "0.4.6", False)):
            with mock.patch.object(config, "INTERRUPT", setting), mock.patch.object(main, "robot_fw", fw):
                self.assertEqual(main.can_be_interrupted(), can)


if __name__ == "__main__":
    unittest.main()
