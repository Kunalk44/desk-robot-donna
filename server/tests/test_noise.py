"""Hearing "hey Rocky" over a TV or music, the music going down for it, and not staying up for the TV. No microphone,
robot, speech model or Sonos."""

import asyncio
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

from brain import config, ears, main
from brain.ears import CHUNK_SECONDS, Ears, Segmenter, addressed, almost_his_name, called_by_name, clear_request, crowd_gate, like_his_name
from brain.music import Sonos
from brain.turn import VAD_CHUNK
from tests.test_nearby import ConversationTests as Conversation

TV, THEM = 0.015, 0.05


def sound(level, seconds):
    return [np.full(VAD_CHUNK, level, dtype=np.float32) for _ in range(int(seconds / CHUNK_SECONDS))]


class NameInNoiseTests(unittest.TestCase):
    """The ears' worker, with a VAD that calls every sound speech (a TV that never pauses)."""

    def setUp(self):
        e = self.ears = Ears.__new__(Ears)
        self.names, self.turns, self.starts = [], [], []
        e.on_name, e.on_turn_end, e.transcribing, e._look_at, e._maybe = self.names.append, None, False, 0.0, False
        e._paused_in = e._named_in = 0.0
        e.errors, e.restarts, e._error_at, e._stopping, e._worker = 0, 0, 0.0, False, None
        e._rooms, e._talk, e.voices, e.on_missed = ears.deque(maxlen=8), ears.deque(maxlen=8), None, None
        e.on_utterance = lambda text, t0, t1, level: self.turns.append((text, t0, level))
        e._blocks = ears.queue.Queue()
        e._segmenter = Segmenter(lambda c: 0.9 if c.any() else 0.0, None, lambda: self.starts.append(1))
        self.said = []          # how long each transcribed turn was, in seconds
        self.heard_name = lambda audio: 0.3 < (np.abs(audio) > audio.max() * 0.9).mean() < 0.7
        self.glances = 0

        self.unhinted = "hey Rocky what"

        def glance(audio, hint=True):
            if not hint:
                return self.unhinted
            self.glances += 1
            return "hey Rocky, what" if self.heard_name(audio) else "and in other news"

        def transcribe(audio):
            self.said.append(len(audio) / ears.SAMPLE_RATE)
            return "news hey Rocky what time is it"
        e.transcriber = SimpleNamespace(glance=glance, transcribe=transcribe, language="en")
        for p in (mock.patch.object(ears, "NAME_EVERY_S", 0.0), mock.patch.object(ears, "NAME_BUSY", 1e9),
                  mock.patch("builtins.print")):
            p.start()
            self.addCleanup(p.stop)

    def play(self, *parts):
        for block in (b for part in parts for b in part):
            self.ears._blocks.put(block)
        self.ears._blocks.put(None)
        self.ears._run()

    def test_name_over_a_tv_that_goes_on(self):
        self.play(sound(TV, 6), sound(THEM, 2), sound(TV, 4))
        self.assertEqual(len(self.names), 1)
        self.assertEqual(self.turns[0][1], self.names[0])      # the brain can tell which turn it was
        self.assertLess(self.said[0], 5.5)                     # without the 6 s of TV before it...
        self.assertAlmostEqual(self.ears.background(self.names[0]), TV, places=4)
        self.assertTrue(self.starts)

    def test_not_sure_takes_a_second_look(self):
        self.unhinted = "hey rock star"
        looks = iter([False, True, False, True, True] + [False] * 999)
        self.heard_name = lambda audio: next(looks)
        self.play(sound(TV, 1.5 + 0.032))
        self.play(sound(TV, 5 * 0.032))
        self.assertEqual((len(self.names), self.glances >= 5), (1, True))

    def test_a_tv_as_loud_as_them_still_ends(self):
        self.heard_name = lambda audio: True
        self.play(sound(TV, 14))
        self.assertLessEqual(self.said[0], ears.NAMED_MAX_S + ears.NAME_WINDOW_S + 0.1)

    def test_short_turns_are_not_looked_at_twice(self):
        self.play(sound(THEM, 1.2), [np.zeros(VAD_CHUNK, dtype=np.float32)] * 10)
        self.assertEqual((self.glances, len(self.turns)), (0, 1))

    def test_his_name_shows_at_the_first_pause_while_the_turn_stays_open(self):
        self.ears._segmenter.judge = SimpleNamespace(complete_probability=lambda a: 0.1, last_ms=1)     # "unfinished"
        self.heard_name = lambda audio: True
        quiet = [np.zeros(VAD_CHUNK, dtype=np.float32)]
        heard_at = []
        self.ears.on_name = lambda t0: heard_at.append(self.ears._blocks.qsize())
        self.play(sound(THEM, 0.7), quiet * 40, sound(THEM * 0.2, 1), quiet * 90)
        self.assertEqual(len(heard_at), 1)
        self.assertGreater(heard_at[0], 30 + 31 + 90)          # long before the question began
        self.assertEqual(len(self.turns), 1)                   # name, pause and question: one turn, all of it
        self.assertGreater(self.said[0], 2.9)

    def test_a_soft_question_after_a_loud_call_is_not_cut_off_in_a_quiet_room(self):
        self.ears._segmenter.judge = SimpleNamespace(complete_probability=lambda a: 0.1, last_ms=1)
        self.heard_name = lambda audio: np.abs(audio[:len(audio) // 2]).max() > 0
        quiet = [np.zeros(VAD_CHUNK, dtype=np.float32)]
        with mock.patch.object(self.ears, "_called_already"):               # (his name wasn't caught at a pause)
            self.play(sound(THEM, 1.7), sound(THEM * 0.2, 4), quiet * 90)
        self.assertEqual((len(self.names), len(self.turns)), (1, 1))
        self.assertGreater(self.said[0], 5.5)                              # the call, all of the question, the silence

    def test_a_failing_look_does_not_stop_him_hearing(self):
        self.ears.transcriber.glance = mock.Mock(side_effect=RuntimeError("no"))
        self.play(sound(THEM, 3), [np.zeros(VAD_CHUNK, dtype=np.float32)] * 10)
        self.assertEqual(self.ears.transcriber.glance.call_count, 1)
        self.assertEqual(len(self.turns), 1)

    def test_what_counts_as_his_name(self):
        for text, is_it in (("Hey Rocky, pause", True), ("news. Hi, Rocky!", True), ("got off to a rocky start", False),
                            ("hey rocket man", False), ("the Rocky movies", False)):
            self.assertEqual(called_by_name(text), is_it, text)

    def test_his_name_written_down_as_something_else(self):
        for text, almost, like in (("K. Rocky.", True, True), ("They're Rocky.", True, True), ("They Rocky", True, True), ("Aroccis.", True, False),
                                   ("A rockie", True, True), ("Hierarchy.", True, True), ("He's Rockywood.", False, True),
                                   ("They rock.", False, True), ("Rocky is a robot.", False, True),
                                   ("Hey.", False, False), ("Sorry?", False, False), ("Hey honey!", False, False),
                                   ("the rocky road we took last year", False, False), ("Very pretty.", False, False)):
            self.assertEqual((almost_his_name(text), like_his_name(text)), (almost, like), text)

    def test_rocky_without_the_hey(self):
        for text, asked in (("Rocky, pause the TV.", "pause the TV."), ("Okay Rocky, pause the TV", "pause the TV"),
                            ("Rocky what's the weather?", "what's the weather?"), ("Rocky.", ""), ("Oh, Rocky! Stop.", "Stop."),
                            ("It's late. Rocky, turn it off", "turn it off"), ("Rocky, are you there?", "are you there?"),
                            ("So I said it. Rocky plays some jazz.", "plays some jazz."), ("news tonight Rocky play some jazz", "play some jazz")):
            self.assertEqual(addressed(text), ("begins", asked), text)
        self.assertEqual(addressed("Pause the TV, Rocky."), ("ends", "Pause the TV, Rocky."))
        for text in ("Rocky is asleep.", "Rocky's so cute", "We had a rocky start.", "A rocky start to the year", "The Rocky films",
                     "I watched Rocky.", "Rocky Balboa ran up the stairs", "the rocky coastline stretches for miles", "Rocky is a robot.",
                     "Tell Rocky to stop", "He was great in Rocky, what a film", "Rocky road ice cream", "And, the Rockies."):
            self.assertEqual(addressed(text)[0], "", text)
            self.assertFalse(called_by_name(text), text)
        for text in ("We had a rocky start.", "A rocky start to the year"):
            self.assertFalse(ears.strip_wake_word(text)[0], text)
        with mock.patch.object(config, "MULTILINGUAL", True):
            self.assertEqual(addressed("रॉकी, गाना बजाओ"), ("begins", "गाना बजाओ"))
            self.assertEqual(addressed("रॉकी ने कहा")[0], "")

    def test_the_wrong_language_does_not_lose_his_name(self):
        t = ears.Transcriber.__new__(ears.Transcriber)
        t.multilingual = True
        said = {"hi": "राखी पॉज़", "en": "Rocky, pause."}
        t._words = lambda audio, language: said[language]
        t.glance = mock.Mock(return_value="Rocky, pause.")
        audio = np.zeros(16000, dtype=np.float32)
        for sure, text in ((False, "Rocky, pause."), (True, "Rocky, राखी पॉज़")):
            t.detect = lambda a: ("hi", sure)
            self.assertEqual(t.transcribe(audio), text)
        t.glance = mock.Mock(return_value="Something else.")
        self.assertEqual(t.transcribe(audio), "राखी पॉज़")

    def test_sounds_that_stood_out_are_noted(self):
        scores = iter([0.05] * 1000)
        seg = Segmenter(lambda c: next(scores), None)
        for chunk in sound(0.01, 5) + sound(0.04, 0.6) + sound(0.01, 1) + sound(0.012, 0.6) + sound(0.01, 1):
            self.assertIsNone(seg.push(chunk))
        (seconds, level, background, score), = seg.missed
        self.assertAlmostEqual(seconds, 0.6, delta=0.05)
        self.assertAlmostEqual(level, 0.04, places=3)
        self.assertAlmostEqual(background, 0.01, places=3)
        self.assertEqual(score, 0.05)

    def test_gate(self):
        self.assertEqual(crowd_gate(0.05, 0.001), 0.0)                       # quiet: anything goes, as before
        self.assertTrue(0.015 < crowd_gate(0.05, 0.015) < 0.05)
        self.assertAlmostEqual(crowd_gate(0.02, 0.02), 0.012)                # as loud as them: their level, give or take


class NeverDeafTests(unittest.TestCase):
    """2026-12-31, 00:53: an error ended the listening thread, and he heard nothing until the brain was restarted."""

    setUp = NameInNoiseTests.setUp

    def test_he_speaks_in_the_middle_of_a_turn(self):
        """His microphone is muted while he talks. Then a piece shorter than one step of the VAD comes first."""
        e, clock = self.ears, [1000.0]
        with mock.patch.object(ears, "time", SimpleNamespace(time=lambda: clock[0], monotonic=lambda: clock[0])):
            for chunk in sound(0.02, 2.0):
                clock[0] += CHUNK_SECONDS
                e._hear(chunk)
            self.assertTrue(e._segmenter.speaking)
            clock[0] += 5
            e._hear(np.full(480, 0.02, dtype=np.float32))
            self.assertEqual(len(e._segmenter.newest), 0)
            for chunk in sound(0.02, 1.0):
                clock[0] += CHUNK_SECONDS
                e._hear(chunk)
        self.assertEqual(e.errors, 0)

    def feed(self, *blocks):
        for block in blocks:
            self.ears._blocks.put(block)

    def wait(self, what):
        end = time.time() + 5
        while not what() and time.time() < end:
            time.sleep(0.01)
        self.assertTrue(what())

    def test_an_error_costs_a_sentence_not_his_hearing(self):
        e = self.ears
        said = iter([RuntimeError("no"), RuntimeError("no"), "and now?"])

        def transcribe(audio):
            if isinstance(what := next(said), Exception):
                raise what
            return what
        e.transcriber.transcribe = transcribe
        e._segmenter.judge = SimpleNamespace(complete_probability=lambda audio: 1.0, last_ms=0)
        turn = sound(0.02, 1.0) + sound(0.0, 1.0)
        with mock.patch.object(ears.traceback, "print_exc") as trace:
            e._start_worker()
            self.feed(*turn, *turn, *turn)
            self.wait(lambda: self.turns)
        self.assertEqual([t[0] for t in self.turns], ["and now?"])
        self.assertEqual((e.errors, trace.call_count, e.alive, e.transcribing), (2, 1, True, False))    # (logged once in 10 s)
        e._blocks.put(None)

    def test_a_dead_thread_is_started_again(self):
        e = self.ears
        self.assertFalse(e.revive())            # never started
        with mock.patch.object(e, "_run", lambda: None):
            e._start_worker()
            e._worker.join()
        self.assertFalse(e.alive)
        self.feed(*sound(0.02, 1.0))
        self.assertTrue(e.revive())
        self.assertTrue(e.alive)
        self.assertFalse(e.revive())
        self.assertEqual(e.restarts, 1)
        with mock.patch.object(e, "_close"):
            e.stop()                            # on purpose: it stays off
        e._worker.join(5)
        self.assertFalse(e.alive)
        self.assertFalse(e.revive())


class StayingUpTests(Conversation):
    """(what test_nearby checks still holds, too)"""

    def setUp(self):
        super().setUp()
        for name, value in (("_named_turn", -1.0), ("_crowd_floor", 0.0), ("_music_down_until", 0.0)):
            p = mock.patch.object(main, name, value)
            p.start()
            self.addCleanup(p.stop)

    def test_talk_without_his_name_does_not_keep_him_up(self):
        with mock.patch.object(config, "NEARBY_LEVEL", 0.0):
            self.hear("Hey Rocky, what's nine times nine?", THEM)
            until = main.awake_until
            for s in range(10, 60, 10):
                self.hear("In other news tonight.", TV, later=s)
            self.assertEqual(main.awake_until, until)
            self.assertFalse(self.model.call_args.kwargs["keep_up"])
            asked = len(self.asked())
            self.hear("And now the weather.", TV, later=config.AWAKE_SECONDS + 1)
            self.assertEqual(len(self.asked()), asked)

    def test_called_over_the_tv_only_their_voice_follows_up(self):
        with mock.patch.object(config, "NEARBY_LEVEL", 0.0), mock.patch.object(main, "_background", lambda t: TV):
            self.hear("Hey Rocky, what's nine times nine?", THEM)
            self.hear("In other news tonight.", TV, later=5)
            self.hear("And ten times ten?", THEM * 0.8, later=20)
        self.assertEqual(self.asked(), ["what's nine times nine?", "And ten times ten?"])

    def test_a_turn_the_ears_caught_his_name_in_counts(self):
        now = time.time()
        with mock.patch.object(main, "_named_turn", now):
            asyncio.run(main._handle_heard(("news a rockie what time is it", now, now, now, THEM)))
        self.assertEqual(len(self.asked()), 1)

    def test_song_words_are_ignored_unless_the_music_is_down(self):
        c = mock.Mock(hushed=False, used_at=0.0, is_playing=lambda: True, wanted=lambda: "auto", hush=lambda: True)
        with mock.patch.object(main.music, "controller", c):
            self.hear("Hey Rocky, who sings this?", THEM)
            self.hear("Baby don't go", THEM, later=20)
            self.assertEqual(self.asked(), ["who sings this?"])
            c.hushed = True
            self.hear("And what year?", THEM, later=21)
        self.assertEqual(self.asked()[-1], "And what year?")

    def over_music(self, *said, seconds=0.6, tv=False):
        """Sentences, 3 s apart or (sentence, when), over his music while he's asleep: what the music did."""
        c = mock.Mock(hushed=False, used_at=0.0, is_playing=lambda: True, wanted=lambda: "auto")
        c.hush = mock.Mock(side_effect=lambda: setattr(c, "hushed", True) or True)
        fake = Ears.__new__(Ears)
        fake._segmenter = mock.Mock()
        fake.talk, fake.background, fake.source = lambda t: (seconds, 0.9), lambda t: TV, "robot"
        start = time.time()
        with mock.patch.multiple(main, ears=fake, _checking_until=0.0, _check_after=0.0, _checks=0, awake_until=0.0,
                                 _over_show=tv, look_at_tv=mock.AsyncMock(return_value=tv)), \
                mock.patch.object(main.music, "controller", c), mock.patch("builtins.print") as log:
            for i, (text, at) in enumerate((x if isinstance(x, tuple) else (x, 3 * i)) for i, x in enumerate(said)):
                if at > 9:
                    c.hushed = False
                with mock.patch.object(main.time, "time", return_value=start + at):
                    asyncio.run(main._handle_heard((text, start + at, start + at + 0.6, start + at + 1, THEM)))
            awake = main.awake_until > start
        self.log = " ".join(str(a) for call in log.call_args_list for a in call.args)
        return c.hush.call_count, awake

    def test_something_like_his_name_turns_the_music_down(self):
        self.assertEqual(self.over_music("They rock."), (1, False))
        self.assertIn("near miss, asleep", self.log)
        self.assertEqual(self.over_music("They rock.", "Hey Rocky."), (2, True))
        self.assertEqual(self.over_music("They rock.", "He's Rockywood."), (2, True))     # twice in a row: it is his name
        self.assertEqual(self.over_music("They rock.", ("They rock.", 20), ("They rock.", 40)), (2, False))   # (not all the time)
        many = [("They rock.", 40 * i) for i in range(12)]
        self.assertEqual(self.over_music(*many), (3, False))                              # after three for nothing, a long rest

    def test_singing_and_talk_leave_the_music_alone(self):
        self.assertEqual(self.over_music("Pass me the salt.", "Hey.", "I love this song."), (0, False))
        self.assertEqual(self.over_music("They rock.", seconds=4.0), (0, False))
        self.assertEqual(self.over_music("They rock.", "A rockie.", tv=True), (0, False))    # a show: only his name counts

    def test_a_misheard_call_counts(self):
        self.assertEqual(self.over_music("K. Rocky."), (1, True))
        self.assertEqual(self.over_music("A rockie.", seconds=4.0), (0, False))

    def test_rocky_wakes_him_without_the_hey(self):
        for show in (False, True):
            with mock.patch.multiple(main, look_at_tv=mock.AsyncMock(return_value=show), _over_show=show):
                for text, wakes in (("Rocky, what's nine times nine?", True), ("Rocky is asleep.", False), ("We had a rocky start.", False),
                                    ("What's nine times nine, Rocky?", not show)):
                    self.model.reset_mock()
                    with mock.patch.object(main, "awake_until", 0.0):
                        self.hear(text, THEM * 0.3)
                        self.assertEqual(self.asked(), ["what's nine times nine?" if text.startswith("Rocky,") else text]
                                         if wakes else [], (text, show))

    def test_a_faint_name_after_other_words_does_not_wake_him(self):
        """2026-12-31, 1:15 at night: "I'm Alex. Rocky." at 0.0036, and then he answered a remark."""
        for text, level, show, wakes in (("I'm Alex. Rocky.", 0.0036, False, False), ("I'm Alex. Rocky.", 0.0088, False, True),
                                         ("I'm Alex. Rocky.", 0.0088, True, False), ("Pause the TV. Rocky.", 0.0036, False, True),
                                         ("Rocky.", 0.0036, False, True), ("Rocky, pause.", 0.0036, True, True)):
            with mock.patch.multiple(main, look_at_tv=mock.AsyncMock(return_value=show), _over_show=show, awake_until=0.0,
                                     _weak_at=-1e9), mock.patch.object(main.ears, "source", "robot"):
                self.hear(text, level)
                self.assertEqual(main.awake_until > 0, wakes, (text, level, show))

    def test_a_faint_name_not_found_again_does_not_wake_him(self):
        for doubt, awake_until, wakes in ((True, 0.0, False), (False, 0.0, True), (True, time.time() + 60, True)):
            self.model.reset_mock()
            fake = mock.Mock(spec=Ears, source="robot", hearing=False, transcribing=False)
            fake.name_in_doubt.return_value, fake.background.return_value, fake.talk.return_value = doubt, 0.003, (1.0, 0.9)
            with mock.patch.multiple(main, ears=fake, awake_until=awake_until, _called_at=0.0, _weak_at=-1e9,
                                     look_at_tv=mock.AsyncMock(return_value=False)):
                self.hear("Rocky, what's nine times nine?", 0.004)
                self.assertEqual(self.asked(), ["what's nine times nine?"] if wakes else [], (doubt, awake_until))

    def test_after_a_faint_name_only_a_request_counts(self):
        for call, level, said, answers in (("Rocky.", 0.0036, "It's late.", False), ("Rocky.", 0.0036, "What time is it?", True),
                                           ("Rocky.", 0.0036, "Turn off the lights.", True), ("Rocky.", 0.0036, "गाना बजाओ", True),
                                           ("Rocky.", 0.0088, "It's late.", True), ("Hey Rocky.", 0.0036, "It's late.", True)):
            self.model.reset_mock()
            with mock.patch.multiple(main, awake_until=0.0, _weak_at=-1e9, _called_at=0.0, look_at_tv=mock.AsyncMock(return_value=False)), \
                    mock.patch.object(main.ears, "source", "robot"):
                self.hear(call, level)
                self.hear(said, level * 0.7, later=4)
                self.assertEqual(self.asked()[-1:] == [said], answers, (call, level, said))

    def test_clear_requests(self):
        for text in ("What time is it", "Okay, play some jazz", "Can you help me?", "I want some music", "And turn it down", "I'm home"):
            self.assertTrue(clear_request(text), text)
        for text in ("It's late.", "I'm Alex.", "Thank you.", "We should sleep.", "Yeah, good point."):
            self.assertFalse(clear_request(text), text)

    def test_go_to_sleep_while_he_thinks(self):
        async def go():
            main.heard = asyncio.Queue()
            now = time.time()
            main.heard.put_nowait(("no, go to sleep", now, now, now, NEAR))
            await main._handle_heard(("Hey Rocky, tell me a story", now, now, now, NEAR))
        NEAR = THEM
        self.model.return_value = False           # cut off while thinking
        with mock.patch.object(main, "heard", None), mock.patch.object(main, "fall_asleep", mock.AsyncMock()) as bed:
            asyncio.run(go())
        bed.assert_awaited()
        self.assertEqual((main.awake_until, self.model.call_count), (0.0, 1))


class SleepSticksTests(unittest.TestCase):
    def run_answer(self, during=None, text="", **kw):
        class Reply:
            pcm = []

            def __init__(self, *a): self.text = text
            passed = False

            def think_and_speak(self, *a): pass

            async def play(self, interruptible, hold_off=True):
                if during:
                    await during()
                return True
        send = mock.AsyncMock()
        with mock.patch.object(main, "SpokenReply", Reply), mock.patch.object(main, "send_to_robot", send), \
                mock.patch.object(main, "awake_until", 0.0), mock.patch("builtins.print"):
            asyncio.run(main.converse("hi", **kw))
            return main.awake_until - time.time()

    def test_what_he_remembers_of_an_answer(self):
        """A line of his own (focus, watching) has no voice asking; and who asked is a name, only when he's sure."""
        with mock.patch.object(main.memory.notebook, "heard") as heard:
            self.run_answer(text="Done.")
            with mock.patch.object(main, "sure_speaker", return_value="Alex"), \
                    mock.patch.object(main, "voice_turn", mock.AsyncMock(return_value=None)):
                self.run_answer(text="Done.", spoken_at=time.time())
        self.assertEqual([c.args for c in heard.call_args_list], [(None, "hi", "Done."), ("Alex", "hi", "Done.")])

    def test_a_real_reply_by_someone_who_lives_here_keeps_him_up(self):
        """2026-12-30, 20:10: he fell asleep 4 s after an answer, in the middle of a talk."""
        at = time.time()
        crew = {"alex": {"name": "Alex", "home": True}, "pat": {"name": "Pat", "home": False}}
        for name, how, in_talk, stays in (("Alex", "voice", True, True), ("Alex", "voice, face", True, True),
                                          ("Alex", "face", True, False), ("Alex", "said so", True, False),
                                          ("Pat", "voice", True, False), (None, "a voice he can't place", True, False),
                                          ("Alex", "voice", False, False)):
            s = SimpleNamespace(name=name, how=how, started_at=at, confidence=0.9, maybe=None)
            with mock.patch.object(main, "_in_talk", in_talk), \
                    mock.patch.object(main.people, "roster", lambda: crew), \
                    mock.patch.object(main, "voice_turn", mock.AsyncMock(return_value=None)), \
                    mock.patch.object(main.who.asker, "hear", lambda *a: s), \
                    mock.patch.object(main.who.asker, "note", lambda s: ""), \
                    mock.patch.object(main.who.asker, "learn", lambda *a: None), \
                    mock.patch.object(main.memory, "notebook", mock.Mock()), \
                    mock.patch.object(main.memory, "store", mock.Mock()), \
                    mock.patch.object(main.opener, "talked", lambda *a: None), \
                    mock.patch.object(main.who.asker, "current", lambda: s):
                left = self.run_answer(keep_up=False, spoken_at=at)
                self.assertEqual(left > config.AWAKE_SECONDS - 2, stays, (name, how, in_talk))
                self.assertLess(self.run_answer(main.fall_asleep, keep_up=False, spoken_at=at), 0)

    def test_a_search_the_model_asked_for_comes_after_the_answer(self):
        with mock.patch.object(main, "_search_next", None), mock.patch.object(main, "start_search") as start:
            self.run_answer()
            start.assert_not_called()

            async def meanwhile():
                main.search_after(follow=True)
            self.run_answer(meanwhile)
            start.assert_called_once_with(True, who=None, other=False)

    def test_put_to_sleep_during_an_answer(self):
        self.assertGreater(self.run_answer(), config.AWAKE_SECONDS - 2)
        self.assertLess(self.run_answer(main.fall_asleep), 0)
        self.assertLess(self.run_answer(keep_up=False), 0)


class Room:
    def __init__(self, uid, volume, state="PLAYING"):
        self.uid, self.volume, self.state, self.is_visible, self.player_name = uid, volume, state, True, uid
        self.group, self.all_zones = None, {self}

    def get_current_transport_info(self):
        return {"current_transport_state": self.state}


class HushTests(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.file = Path(d.name) / "volume.json"
        self.den, self.hall = Room("den", 40), Room("hall", 20)
        for r in (self.den, self.hall):
            r.group = SimpleNamespace(coordinator=self.den, members={self.den, self.hall})
            r.all_zones = {self.den, self.hall}
        for p in (mock.patch.dict("os.environ", {"SONOS_SPEAKER": "auto"}), mock.patch("builtins.print")):
            p.start()
            self.addCleanup(p.stop)
        self.c = self.sonos()

    def sonos(self):
        c = Sonos(discover=lambda: [self.den, self.hall], hush_file=self.file)
        c._speaker = self.den
        return c

    def volumes(self):
        return self.den.volume, self.hall.volume

    def test_down_and_back(self):
        self.assertTrue(self.c.hush())
        self.assertTrue(self.c.hush())                 # said his name again: not down twice
        self.assertEqual(self.volumes(), (12, 6))
        self.assertTrue(self.c.unhush())
        self.assertEqual(self.volumes(), (40, 20))
        self.assertFalse(self.file.exists() or self.c.hushed)

    def test_nothing_playing_or_quiet_already(self):
        self.den.state = "STOPPED"
        self.assertFalse(self.c.hush())
        self.den.state, self.den.volume, self.hall.volume = "PLAYING", 5, 3
        self.assertFalse(self.c.hush())
        self.assertEqual(self.volumes(), (5, 3))

    def test_a_hand_on_the_speaker_wins(self):
        self.c.hush()
        self.den.volume = 25
        self.c.unhush()
        self.assertEqual(self.volumes(), (25, 20))

    def test_a_restart_in_the_middle(self):
        self.c.hush()
        again = self.sonos()
        with mock.patch.object(threading.Thread, "start"):
            again.start()
        self.assertTrue(again.hushed)
        again.unhush()
        self.assertEqual(self.volumes(), (40, 20))

    def test_the_speaker_is_away_for_a_moment(self):
        self.c.hush()
        with mock.patch.object(self.c, "_find", side_effect=OSError("gone")):
            self.assertFalse(self.c.unhush())
        self.assertTrue(self.c.hushed)
        self.assertTrue(self.c.unhush())
        self.assertEqual(self.volumes(), (40, 20))

    def test_louder_while_it_is_down(self):
        self.c.hush()
        self.assertIn("20%", self.c._do(self.den, "volume", {"level": 20}))
        self.assertEqual(self.volumes(), (12, 6))
        self.c.unhush()
        self.assertEqual(self.volumes(), (20, 10))


del Conversation      # (its own tests run in test_nearby)

if __name__ == "__main__":
    unittest.main()
