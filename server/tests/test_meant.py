"""Is a sentence without his name for him, or are people talking to each other in the next room? Played through his real
listening code; the camera's findings, his voice and his model are faked."""

import asyncio
import time
import unittest
from collections import deque
from types import SimpleNamespace
from unittest import mock

import numpy as np

from brain.ears import asks_quiet, asks_sleep
from brain import config, main
from brain.tracker import turned_here
from tests.test_nearby import FakeEars

REAL_SLEEP = time.sleep
LEVEL = 0.009      # the kitchen, and a question from across the room, sound the same


class Listening(unittest.TestCase):
    def setUp(self):
        self.now = time.time()
        self.printed, self.answered = [], []
        self.view = deque()
        self.tracker = SimpleNamespace(turned=self.view, tracking=False, judging=True, attending=False, enabled=False, who=None,
                                       last_seen=0.0, known_at=0.0, note_pose=lambda **k: None)
        self.cut_off = []        # what's heard while he thinks

        async def nothing(*a, **k):
            return True

        async def converse(question, *a, keep_up=True, hold_off=True, **k):
            if self.cut_off and hold_off:
                main.heard.put_nowait(self.cut_off.pop(0))
                return False
            self.answered.append(question)
            self.now += 3                                          # he talks
            if not main._guessing:                                 # (as SpokenReply._speak does)
                main._reply_until = self.now + config.REPLY_S
            if keep_up:
                main.awake_until = max(main.awake_until, self.now + config.AWAKE_SECONDS)
            return True

        for target, name, value in (
                (main, "converse", converse), (main, "say", nothing), (main, "send_to_robot", nothing),
                (main, "wake_up", nothing), (main, "fall_asleep", nothing), (main, "_question_first", nothing),
                (main, "music_down", nothing), (main, "_music_talking", mock.AsyncMock(return_value=False)),
                (main, "ears", FakeEars()), (main, "tracker", self.tracker), (main, "finder", None),
                (main, "awake_until", 0.0), (main, "_call_until", 0.0), (main, "_call_floor", 0.0),
                (main, "_crowd_floor", 0.0), (main, "_called_at", 0.0), (main, "_reply_until", 0.0), (main, "_spoke_from", 0.0), (main, "_visitors_until", 0.0), (main, "_strange_at", (0.0, 0.0)),
                (main, "_stopped_him_at", 0.0), (main, "_unsure", False), (main, "_replies", 0), (main, "_asked_until", 0.0), (main, "_answer_turn", -1.0),
                (main, "_guessing", False), (main, "_in_talk", False), (main, "_named_turn", -1.0), (main, "drawing_until", 0.0),
                (config, "NEARBY_LEVEL", 0.0), (config, "FOLLOW_UPS", "signs"),
                (main.time, "time", lambda: self.now),
                (main.opener, "answers", lambda at: False)):
            p = mock.patch.object(target, name, value)
            p.start()
            self.addCleanup(p.stop)
        p = mock.patch("builtins.print", lambda *a, **k: self.printed.append(" ".join(map(str, a))))
        p.start()
        self.addCleanup(p.stop)

    def look(self, seconds, face=False, turned=False):
        """The camera sees this for the next seconds, five pictures a second."""
        for i in range(int(seconds * 5)):
            self.view.append((self.now + i / 5, face, turned))

    def hear(self, *texts, wait=1.0, seconds=2.0, face=False, turned=False):
        async def go():
            main.heard = asyncio.Queue()
            for text in texts:
                self.look(wait + seconds, face, turned)
                self.now += wait
                began = self.now
                self.now += seconds
                await main._handle_heard((text, began, self.now, self.now, LEVEL))
        with mock.patch.object(main, "heard", None):
            asyncio.run(go())


class MeantTests(Listening):
    # ── the kitchen ──
    def test_the_kitchen_after_a_question(self):
        self.hear("Hey Rocky, play some jazz.", turned=True, face=True)
        self.hear("Did you buy the onions?", wait=12)
        up = main.awake_until
        self.assertLessEqual(up, self.now + config.UNSEEN_S)       # nobody in view: he dozes off soon
        self.hear("Yes, and the bread.", "Great, let's start then.", "Can you pass me that?")
        self.assertEqual(self.answered, ["play some jazz."])
        self.assertLessEqual(main.awake_until, up)
        self.assertNotIn("onions", " ".join(self.printed))

    def test_the_kitchen_right_after_his_answer_gets_one_answer_at_most(self):
        self.hear("Hey Rocky, play some jazz.")
        self.now += main.CALLED_S
        main._reply_until = self.now + 5
        self.hear("Did you buy the onions?", "Yes, and the bread.", "Great.", "Can you pass me that?")
        self.assertEqual(self.answered[1:], ["Did you buy the onions?"])

    def test_which_talk_can_keep_him_up(self):
        """(with the voice of someone who lives here: main.converse)"""
        self.hear("Hey Rocky, hello.")
        self.hear("And ten times ten?", wait=20, face=True, turned=True)
        self.assertTrue(main._in_talk)
        self.hear("Did you buy the onions?", wait=20)          # not for him
        self.assertFalse(main._in_talk)
        self.assertLessEqual(main.awake_until, self.now + config.UNSEEN_S)
        self.view.clear()
        with mock.patch.object(self.tracker, "turned", deque()):       # no camera: anything passes
            main.awake_until = self.now + 30
            self.assertEqual(main._meant("did you buy the onions", self.now, self.now + 1), "he can't see")
        with mock.patch.object(config, "FOLLOW_UPS", "any"):
            self.hear("Did you buy the onions?")
            self.assertFalse(main._in_talk)

    def test_people_in_view_talking_to_each_other(self):
        self.hear("Hey Rocky, play some jazz.")
        self.hear("Did you buy the onions?", wait=12, face=True)
        self.assertEqual(len(self.answered), 1)
        self.assertGreater(main.awake_until, self.now + 20)        # they're here: he stays up

    def test_others_talking_while_he_thinks(self):
        began = self.now + 30
        self.cut_off = [("Did you buy the onions?", began, began + 1, began + 1, LEVEL)]
        for i in range(400):
            self.view.append((self.now + i / 5, False, False))
        self.hear("Hey Rocky, play some jazz.")
        self.assertEqual(self.answered, ["play some jazz."])

    def test_what_others_said_while_he_was_thinking_is_no_reply_to_him(self):
        self.hear("Hey Rocky, play some jazz.")
        main._call_until, main._spoke_from, main._reply_until = 0.0, self.now - 1, self.now + 5
        for i in range(20):
            self.view.append((self.now - 3 + i / 5, False, False))
        self.assertEqual(main._meant("did you buy the onions", self.now - 2, self.now - 1.5), "")
        self.assertEqual(main._meant("and some blues", self.now + 1, self.now + 2), "a reply")

    def test_a_loud_visitor_after_the_question_is_left_out_even_facing_him(self):
        began = self.now + 4
        him, guest = (main.voices.Turn(0, 0, 2.0, np.eye(2)[i], main.voices.Guess("Alex", score, False, False), True)
                      for i, score in enumerate((0.45, 0.05)))
        self.cut_off = [("So how was the trip?", began, began + 1, began + 1, LEVEL)] * 2
        for i in range(100):
            self.view.append((self.now + i / 5, True, True))
        with mock.patch.object(main.voices.recognizer, "turn", lambda at, wait=0: guest if at == began else him):
            self.hear("Hey Rocky, play some jazz.")
        self.assertEqual((self.answered, len(self.cut_off)), (["play some jazz."], 1))

    def test_someone_he_knows_but_hears_badly_is_no_visitor(self):
        turns = [main.voices.Turn(0, 0, 2.0, np.eye(2)[i], main.voices.Guess("Alex", score, False, False), True)
                 for i, score in enumerate((0.45, 0.05))]
        for view, strange in ((([], 0), True), ((["Alex"], 0), True), ((["Alex", "Sandra"], 0), False), ((["Alex", "Sandra"], 1), True)):
            with mock.patch.object(main.people.recognizer, "during", lambda *a: view), \
                    mock.patch.object(main.memory.store, "may_keep", lambda name: True):
                self.assertEqual(main._strangers_voice(*turns), strange)

    def test_a_visitor_who_calls_him_gets_an_answer(self):
        guest = main.voices.Turn(0, 0, 2.0, np.eye(2)[1], main.voices.Guess("Alex", 0.05, False, False), True)
        main._visitors_until = self.now + 600
        with mock.patch.object(main.voices.recognizer, "turn", lambda at, wait=0: guest):
            self.hear("Hey Rocky, play some jazz.")
        self.assertEqual(self.answered, ["play some jazz."])

    def test_his_name_told_to_someone_else(self):
        self.hear("If you say hey Rocky, he wakes up.", "You just say, hey Rocky.", turned=True, face=True)
        self.assertEqual((self.answered, main.awake_until <= self.now), ([], True))
        self.hear("Hey Rocky, hello.")
        main._named_turn = self.now + 1          # (the ears caught it in the middle of the sentence)
        self.hear("When you say hey Rocky, he looks at you.", turned=True, face=True)
        self.assertEqual(self.answered, ["hello."])
        self.hear("Just say hey Rocky. Hey Rocky, play some jazz.")
        self.assertEqual(self.answered[1:], ["play some jazz."])
        self.hear("I said, hey Rocky, lamp on!")
        self.assertEqual(self.answered[2:], ["lamp on!"])

    def test_nothing_of_visitors_is_kept(self):
        turn = lambda score: main.voices.Turn(1.0, 3.0, 2.0, np.ones(2), main.voices.Guess("Alex", score, False, False), True)
        book = main.memory.Notebook(main.memory.store)
        with mock.patch.object(main.memory, "notebook", book), mock.patch.object(main.memory, "SUMMARIES", True), \
                mock.patch.object(main.voices.recognizer, "turn", lambda at, wait=0: turn(at)), \
                mock.patch.object(main.memory.store, "may_keep", lambda name: name == "Alex"), \
                mock.patch.object(main.who.asker, "current", lambda: None):
            self.assertFalse(main.visitor_spoke(0.3, None))         # not sure who, but no sign of anyone else
            book.heard("Alex", "I like jazz.", "Good."), book.heard(None, "I work at a bank.", "Good.")
            self.assertTrue(main.visitor_spoke(0.06, None))         # once may be someone he knows, badly heard ...
            self.assertTrue(main.visitor_spoke(0.06, None))         # (the same sentence again)
            self.assertFalse(main.visitor_spoke(0.3, None))         # ... so the rest is still kept
            self.assertEqual(len(book.turns), 2)
            with mock.patch.object(main.people.recognizer, "during", lambda *a: ({"Alex"}, 0)):
                self.assertTrue(main.visitor_spoke(0.07, None))     # only Alex in view: no sign of visitors
                self.assertFalse(main.visitor_spoke(0.3, None))
            self.assertTrue(main.visitor_spoke(0.05, None))
            self.assertEqual([t[0] for t in book.turns], ["Alex"])  # what nobody in particular said goes, too
            self.assertTrue(main.visitor_spoke(0.3, None))          # they're here: he keeps only what he's sure of
            self.assertFalse(main.visitor_spoke(0.3, "Alex"))
            self.now += main.VISITORS_S + 1
            self.assertFalse(main.visitor_spoke(0.3, None))

    # ── for him ──
    def test_facing_him_needs_no_name_even_much_later(self):
        self.hear("Hey Rocky, what's nine times nine?")
        self.hear("And ten times ten?", wait=20, face=True, turned=True)
        self.hear("And eleven?", wait=15, face=True, turned=True)
        self.assertEqual(self.answered[1:], ["And ten times ten?", "And eleven?"])

    def test_from_the_side_or_in_the_dark(self):
        self.hear("Hey Rocky.")
        self.hear("What's nine times nine?", wait=5)               # called, a pause, the question
        self.now += main.CALLED_S
        main._reply_until = self.now + 5
        self.hear("And ten times ten?", wait=2)                    # a reply to him
        self.assertEqual(self.answered, ["What's nine times nine?", "And ten times ten?"])
        self.hear("Hey Rocky, and eleven?", wait=30)               # his name always works
        self.assertEqual(self.answered[-1], "and eleven?")

    def test_his_name_without_the_hey(self):
        self.hear("Hey Rocky, hello.")
        self.hear("Rocky, turn up the heat.", wait=30)
        self.assertEqual(self.answered[-1], "turn up the heat.")
        self.assertTrue(main._meant("what do you think rocky", self.now, self.now))
        with mock.patch.object(main, "_reply_until", 0.0):
            self.now += 20
            self.look(5)
            self.assertFalse(main._meant("they say rocky roads are fun", self.now + 1, self.now + 3))

    def test_asked_to_sleep_or_only_mentioned(self):
        for text in ("Go to sleep.", "Okay, go to sleep now please.", "No, go to sleep", "Good night!", "Can you go to sleep?",
                     "Good night, everyone.", "Stop listening.", "Turn off the lights and go to sleep.",
                     "That's all, thanks. Go to sleep.", "Rocky sleep", "Good night, Rocky, turn everything off please"):
            for named in (False, True):
                self.assertTrue(asks_sleep(text, named), text)
        for text in ("Rocky, I'm tired. Go to sleep.", "You can go to sleep now, Rocky.", "Time to sleep, Rocky",
                     "I'm going to bed, good night Rocky"):
            self.assertTrue(asks_sleep(text, True), text)
        for text in ("I feed the cat, and then I'm going to go to sleep.", "I want to go to sleep.", "Did Leo go to sleep?",
                     "I go to sleep at ten", "Tell me a story before I go to sleep.", "It was a good night.",
                     "Turn off the lights. How do cats go to sleep?", "I need more sleep", "Say good night to Alex",
                     "How did you sleep?", "Remind me to go to sleep at ten.", "Let's watch this and then go to sleep"):
            for named in (False, True):
                self.assertFalse(asks_sleep(text, named), text)
        self.assertFalse(asks_sleep("You can go to sleep, I clean up.", False))

    def test_sleep_without_his_name_after_another_word(self):
        for text in ("Nothing. Just go to sleep for now.", "Not you. Go to sleep.", "Sorry, never mind, go to sleep."):
            self.assertTrue(asks_sleep(text, False), text)
            self.hear("Hey Rocky, hello.", wait=90)
            before = len(self.answered)
            self.hear(text, wait=3, face=True, turned=True)
            self.assertEqual((len(self.answered), main.awake_until), (before, 0.0), text)

    def test_told_to_be_quiet_or_that_it_was_the_tv(self):
        """He goes quiet without a word."""
        for text in ("Be quiet.", "Shut up, Rocky!", "Rocky, stop talking please.", "Rocky, that's the TV. You're listening to the TV.",
                     "It was just the TV.", "I'm not talking to you.", "Never mind.", "Nothing.", "Rocky, that's not me. Stop talking.",
                     "No, we're not talking to you", "Nobody called you.", "I didn't call you, Rocky."):
            self.assertTrue(asks_quiet(text, True), text)
            self.hear("Hey Rocky, hello.", wait=90)
            before = len(self.answered)
            with mock.patch.object(main, "say", mock.AsyncMock()) as say, \
                    mock.patch.object(main.online.controller, "hush") as no_more:
                self.hear(text, wait=3, face=True, turned=True)
            no_more.assert_called_once()                     # nor what he was looking up
            self.assertEqual((len(self.answered), main.awake_until, say.call_count), (before, 0.0, 0), text)
        for text in ("Never mind. What time is it?", "That's the TV. Can you turn it down?", "Nothing, just play some jazz.",
                     "Why are you so quiet?", "The baby should be quiet", "Turn off the TV", "Rocky", "Rocky, that's not Ann.",
                     "Is that the TV?", "Did I not call you?"):
            self.assertFalse(asks_quiet(text, True), text)
        for text in ("Never mind.", "Nothing.", "It's the TV."):          # (to each other, maybe)
            self.assertFalse(asks_quiet(text, False), text)

    def test_he_keeps_his_word_when_he_says_he_sleeps(self):
        for asked, said, yes in (("Maybe it's time for a nap, buddy", "Okay. I go quiet now.", True),
                                 ("You should really sleep", "Yes yes. I sleep now.", True),
                                 ("Do you sleep?", "I sleep. Eridians sleep long.", False),
                                 ("Play something so we can sleep", "I play soft music.", False),
                                 ("Could you be more quiet", "I sleep, question?", False),
                                 ("What's two and two?", "Four. Good night.", False)):
            self.assertEqual(main.promised_sleep(asked, said), yes, asked)

    def called_from_the_sofa(self, looks_for, found, then, show=False, level=LEVEL, slept=False):
        """"Rocky." He looks round this long, and finds them or not; they speak `then` s after he stopped looking."""
        began, ends = self.now, self.now + 1 + looks_for
        finder = type("Finder", (), {"active": property(lambda f: began < self.now < ends), "ended_at": 0.0, "failed_at": -1e9, "stop": lambda f: None,
                                     "facing": lambda f: found and self.now >= ends, "spoken_to": lambda f, called: None})()
        nap = asyncio.sleep

        async def sleep(s):
            self.now += s
            await nap(0)

        async def go():
            with mock.patch.object(main.asyncio, "sleep", sleep):
                await main._handle_heard(("Rocky.", self.now, self.now + 0.5, self.now + 0.5, LEVEL))
                if slept:
                    main.awake_until = 0.0
                self.now += 0.5
                if main._waiting is not None:
                    await main._waiting
            self.now = max(self.now, ends) + then
            await main._handle_heard(("What should we cook tonight?", self.now, self.now + 2, self.now + 2, level))
        with mock.patch.multiple(main, finder=finder, _waiting=None, _over_show=show, stop_search=lambda: False,
                                 look_at_tv=mock.AsyncMock(return_value=show), home_look_first=mock.AsyncMock()), \
                mock.patch.object(config, "FACE_TALKER", True):
            asyncio.run(go())
        return self.answered[-1:] == ["What should we cook tonight?"]

    def test_the_time_for_the_question_begins_when_he_has_found_them(self):
        """(2027-01-01: called, he looked round, found them, and the sentence they had waited with didn't count.)"""
        for show in (False, True):
            for looks_for, found, then, counts in ((14, True, 3, True), (14, True, 11, True), (14, True, 14, False),
                                                   (14, False, 2, True), (14, False, 8, False), (2, False, 6, True)):
                with self.subTest(show=show, looks_for=looks_for, found=found, then=then):
                    self.answered.clear()
                    main.awake_until = main._called_at = main._call_until = main._reply_until = 0.0
                    self.view.clear()
                    self.look(60)
                    self.assertEqual(self.called_from_the_sofa(looks_for, found, then, show), counts)
                    self.now += 300
        self.answered.clear()
        self.assertFalse(self.called_from_the_sofa(14, True, 3, slept=True))

    def test_yes_to_his_question_counts_over_the_tv(self):
        """"Say yes, I search now." "Yes." Dropped on 2027-01-01: two pictures, no face in them."""
        for text in ("You want cozy mode, question?", "Say yes, I search now.", "Which one?"):
            self.assertTrue(main._ASKS_BACK.search(text), text)
        for text in ("I say yes to jazz. Playing.", "They say no more snow.", "Lamp blue."):
            self.assertFalse(main._ASKS_BACK.search(text), text)
        with mock.patch.multiple(main, _over_show=True, look_at_tv=mock.AsyncMock(return_value=True), _caller_level=LEVEL), \
                mock.patch.object(main, "_background", lambda at: self.room):
            for room, seconds, asked, counts in ((LEVEL / 3, 0.8, True, True), (LEVEL / 3, 0.8, False, False),
                                                 (LEVEL / 1.5, 0.8, True, False), (LEVEL / 3, 6.0, True, False)):
                self.answered.clear()
                self.room, main.awake_until, main._reply_until = room, self.now + 60, 0.0
                main._called_at = main._call_until = 0.0
                main._asked_until = self.now + main.ASKED_S if asked else 0.0
                self.hear("Yes.", "Yes.", wait=1, seconds=seconds)
                self.assertEqual(self.answered, ["Yes."] if counts else [], (room, seconds, asked))     # (only one)
                if counts:
                    turn = main._answer_turn
                    self.assertTrue(main.home_everyday(turn))                   # a lamp on, yes ...
                    with mock.patch.object(main, "home_known", lambda *a: False):
                        self.assertFalse(main.home_allowed(turn, "Yes."))       # ... everything off, no
                self.now += 100

    def test_no_i_said_lamp_on(self):
        """The corrected words are the request itself, without his name too; what harms nobody needs no voice for it."""
        self.hear("Hey Rocky, live on.")
        self.now += 20
        with mock.patch.object(main.phrases.phrases, "add"), mock.patch.object(main.clips.store, "correct"):
            self.hear("No, I said lamp on.", face=True, turned=True)
            self.assertEqual(self.answered[-1].lower().strip("."), "lamp on")
            self.assertFalse(main._unsure)
            self.assertTrue(main.home_everyday(main._corrected_turn))
            self.assertFalse(main.home_everyday(main._corrected_turn + 1))

    def test_a_phrase_lesson_ignores_the_tv_and_ends_with_sleep(self):
        tries, lesson = [], main.phrases.Lesson()

        async def heard(text):
            tries.append(text)
        with mock.patch.multiple(main, phrase_lesson=lesson, phrase_heard=heard, _caller_level=LEVEL * 3, _over_show=True,
                                 look_at_tv=mock.AsyncMock(return_value=True)):
            main.awake_until = self.now + 60
            lesson.begin("cozy mode", "")
            self.hear("Closing the door.")              # a third as loud as the call was
            self.assertEqual((tries, lesson.active), ([], True))
            self.hear("Rocky, cosy mowed.")
            self.assertEqual(len(tries), 1)
            self.hear("Rocky, go to sleep.")
            self.assertEqual((len(tries), lesson.active, main.awake_until), (1, False, 0.0))

    def test_no_question_of_his_own_on_what_may_be_the_show(self):
        with mock.patch.object(main.knowing.ability, "hint", return_value="Ask."):
            with mock.patch.object(main, "_unsure", True):
                self.assertEqual(main.wants_to_ask(), "")
            with mock.patch.object(main, "_unsure", False):
                self.assertEqual(main.wants_to_ask(), "Ask.")

    def test_no_view_of_his_own_on_what_may_be_the_show(self):
        with mock.patch.object(main.memory.store, "select", return_value=[{"text": "I like rain."}]), \
                mock.patch.object(main.learning.mind, "hint", return_value="Say it."):
            with mock.patch.object(main, "_unsure", True):
                self.assertEqual(main.speak_mind(), "")
            with mock.patch.object(main, "_unsure", False):
                self.assertIn("Say it.", main.speak_mind())

    def test_his_own_questions_do_not_keep_a_talk_between_others_going(self):
        """A question of his waits longer for its answer (converse, ASKED_S), but not for ever."""
        sure = mock.Mock(guess=main.voices.Guess("Alex", 0.6, True, True))
        self.hear("Hey Rocky, hello.")
        self.assertTrue(main.may_ask_on())
        self.now += main.CALLED_S
        with mock.patch.object(main.voices.recognizer, "turn", lambda *a, **k: sure), \
                mock.patch.object(main.people, "roster", lambda: {"alex": {"home": True}}):
            for want in (True, True, False):
                main._reply_until = self.now + config.REPLY_S
                self.hear("And then we went to the sea.", wait=2)
                self.assertEqual((main._guessing, main.may_ask_on()), (True, want))
        self.hear("Hey Rocky, hello.")
        self.now += main.CALLED_S
        main._reply_until = self.now + config.REPLY_S
        self.hear("And then we went to the sea.", wait=2)             # a voice he doesn't know: not once
        self.assertFalse(main.may_ask_on())

    def test_a_home_request_after_his_name_is_never_passed_over(self):
        self.hear("Hey Rocky.")
        self.hear("Turn on cozy mode.", wait=3)
        self.assertEqual(self.answered[-1], "Turn on cozy mode.")
        self.assertFalse(main._unsure)

    def test_a_guess_without_the_tv_may_also_be_passed_over(self):
        self.hear("Hey Rocky, hello.")
        self.assertFalse(main._unsure)
        self.hear("And the other one of?", wait=20, face=True, turned=True)
        self.assertTrue(main._unsure)
        self.hear("Hey Rocky.")
        self.hear("And the other one of?", wait=3)
        self.assertTrue(main._unsure)
        sure = mock.Mock(guess=main.voices.Guess("Alex", 0.6, True, True))
        with mock.patch.object(main.voices.recognizer, "turn", lambda *a, **k: sure), \
                mock.patch.object(main.people, "roster", lambda: {"alex": {"home": True}}):
            self.hear("And what else?", wait=5, face=True, turned=True)
        self.assertFalse(main._unsure)

    def test_go_to_sleep_from_anywhere(self):
        self.hear("Hey Rocky, hello.")
        self.hear("Okay, go to sleep.", wait=30)
        self.assertEqual(main.awake_until, 0.0)

    def test_the_rest_of_a_question_still_counts(self):
        began = self.now + 4
        self.cut_off = [("and some blues", began, began + 1, began + 1, LEVEL)]
        self.hear("Hey Rocky, play some jazz")
        self.assertEqual(self.answered, ["play some jazz and some blues"])

    def interrupt(self):
        """Someone talks over him while he says something, with nobody in view: SpokenReply.stop_talking, for real."""
        class Reply:
            stopped, track, cancel, audio = False, mock.Mock(), mock.Mock(), mock.Mock()
        with mock.patch.object(main, "brain", mock.Mock()), \
                mock.patch.object(main.ears, "muted", mock.Mock(), create=True), \
                mock.patch.object(main.ears, "push_words", mock.Mock(), create=True):
            asyncio.run(main.SpokenReply.stop_talking(Reply(), np.zeros(0)))

    def test_what_someone_says_over_him_is_for_him(self):
        for guessing in (False, True):               # whatever he was saying
            main.awake_until = self.now + 1
            main._called_at = main._call_until = main._reply_until = 0.0
            main._guessing = guessing
            self.answered.clear()
            self.interrupt()
            self.assertEqual(main._reply_until, self.now + config.REPLY_S)      # from when he stopped
            self.look(12)
            stopped = self.now
            self.now += 3
            with mock.patch.object(main, "heard", None):                        # (they began before he stopped)
                asyncio.run(main._handle_heard(("No, the other one.", stopped - 2, self.now, self.now, LEVEL)))
            self.assertEqual(self.answered, ["No, the other one."])
            self.now += 60

    def test_and_so_is_the_rest_of_it_when_they_pause(self):
        main.awake_until = self.now + 1
        self.interrupt()
        main._reply_until = 0.0
        began = self.now + 5
        self.cut_off = [("with the piano", began, began + 1, began + 1, LEVEL)]
        for i in range(60):
            self.view.append((self.now + i / 5, False, False))
        self.hear("No, the other one")
        self.assertEqual(self.answered, ["No, the other one with the piano"])

    # ── when he can't tell ──
    def test_without_a_camera_or_switched_off_everything_counts(self):
        self.assertEqual(main._meant("did you buy the onions", self.now, self.now + 1), "he can't see")
        self.look(3)
        self.assertEqual(main._meant("did you buy the onions", self.now, self.now + 1), "")
        with mock.patch.object(config, "FOLLOW_UPS", "any"):
            self.assertTrue(main._meant("did you buy the onions", self.now, self.now + 1))
        main.ears.source = "mac"
        self.assertTrue(main._meant("did you buy the onions", self.now, self.now + 1))
        main.ears.source = "robot"

    def test_one_glance_is_not_facing_him(self):
        self.look(3)
        self.view[5] = (self.view[5][0], True, True)
        self.assertEqual(main._meant("did you buy the onions", self.now, self.now + 2), "")


    def test_the_log_says_what_he_went_by(self):
        for i in range(4):
            self.view.append((self.now + i / 5, True, i > 0, [0.5 - i / 10, 0.9]))
        self.assertEqual(main._view_log(self.now, self.now + 1), "4 pictures, 4 with a face, 3 turned to him, at most 2 at "
                         "once, squarest face off by 0.40 (middle), 0.50 (most); 1.0 s of talk")


class OverAShowTests(Listening):
    """The Apple TV is on. The levels are from an evening with a show on: calls 0.015 to 0.032, requests after a call
    0.0140 and 0.0152, the show 0.0054 to 0.0108."""

    def setUp(self):
        super().setUp()
        self.awake = mock.Mock(return_value=True)
        for target, name, value in ((main.appletv, "wanted", lambda: True), (main.appletv.controller, "awake", self.awake),
                                    (main, "_over_show", False), (main, "_tv_look", None), (main, "_caller_level", 0.0),
                                    (main, "_doubts", 0), (main, "_unsure", False)):
            p = mock.patch.object(target, name, value)
            p.start()
            self.addCleanup(p.stop)

    def say(self, text, level, wait=1.0, turned=0, looks=10, room=0.0, voice=None):
        """`turned` of the `looks` pictures taken meanwhile have a face turned to him, the others one turned away.
        voice: (whose it's most like, how much)."""
        self.now += wait
        began = self.now
        self.view.extend((began + i * 0.1, True, i < turned) for i in range(looks))
        self.now += looks * 0.1
        guess = main.voices.Guess(*(voice or (None, 0.0)), False, True)
        with mock.patch.object(main, "_background", lambda t: room), \
                mock.patch.object(main.people, "roster", lambda: {"alex": {"home": True}, "nora": {"home": False}}), \
                mock.patch.object(main.voices.recognizer, "turn", lambda *a, **k: mock.Mock(guess=guess)):
            asyncio.run(main._handle_heard((text, began, self.now, self.now, level)))
        main._tv_look = None           # (each run has its own event loop)

    def counted(self, *a, **k):
        before = len(self.answered)
        self.say(*a, **k)
        return len(self.answered) > before

    def test_that_evening(self):
        self.say("Hey Rocky.", 0.0317)
        self.say("Can you pause the TV?", 0.0152, wait=3)
        self.say("Hey Rocky.", 0.0233, wait=20)
        self.say("Pause the TV.", 0.0140, wait=3)
        self.say("Hey Rocky, turn the volume up a lot.", 0.0258, wait=10)
        asked = ["Pause the TV.", "Pause the TV.", "turn the volume up a lot."]
        self.assertEqual(self.answered, asked)
        for wait, level, turned, looks in ((1, 0.0092, 2, 11), (3, 0.0054, 0, 9), (4, 0.0083, 0, 8)):
            self.say("You never told me about Paris!", level, wait=wait, turned=turned, looks=looks)
        self.assertEqual(self.answered, asked)
        self.assertNotIn("Paris", " ".join(self.printed))
        self.say("Rocky, turn it down again.", 0.0215)
        self.assertEqual(self.answered[-1], "turn it down again.")
        self.say("Rocky, go to sleep.", 0.0215)
        self.assertEqual(main.awake_until, 0.0)

    def test_what_was_dropped_later_that_evening(self):
        for level, room, turned, looks, voice, recent, want in (
                (0.0228, 0.004, 2, 10, None, False, False), (0.0162, 0.004, 0, 11, None, False, False),
                (0.0144, 0.004, 11, 11, None, False, True),                 # (not known who that was)
                (0.0274, 0.004, 3, 8, ("Alex", 0.38), False, True),         # one of the home, just introduced to him...
                (0.0309, 0.004, 1, 5, ("Alex", 0.34), True, True),          # ... and going on
                (0.0309, 0.004, 1, 5, None, True, True),                    # (the same if he couldn't tell the voice)
                (0.0103, 0.0104, 3, 9, None, False, False),
                (0.0100, 0.0016, 15, 20, None, False, True),                # spoken to him, facing him
                (0.0054, 0.0074, 5, 5, None, False, False)):                # softer than the show itself
            with self.subTest(level=level, turned=turned, recent=recent):
                self.say("Hey Rocky, hello.", 0.025, wait=30)
                self.assertEqual(self.counted("What do you think of it?", level, wait=2 if recent else 15, turned=turned,
                                              looks=looks, room=room, voice=voice), want)

    def test_a_talk_goes_on_with_someone_he_knows_or_who_says_his_name(self):
        self.say("Hey Rocky, hello.", 0.025)
        for _ in range(4):
            self.assertTrue(self.counted("And what else?", 0.012, wait=2, voice=("Alex", 0.4)))
        self.assertEqual(main.awake_until, self.now + config.AWAKE_SECONDS)      # he stays with them
        self.assertFalse(self.counted("And what else?", 0.012, wait=2, voice=("Nora", 0.4)))
        self.assertFalse(self.counted("Pass me the salt.", 0.012, wait=15, voice=("Alex", 0.6)))   # to each other

    def test_a_voice_only_a_bit_like_theirs_needs_a_face(self):
        self.say("Hey Rocky, hello.", 0.025)
        self.assertFalse(self.counted("And then the other", 0.02, wait=2, looks=0, voice=("Alex", 0.44)))
        self.assertTrue(self.counted("And what else?", 0.02, wait=1, looks=0, voice=("Alex", 0.55)))
        self.assertFalse(main._unsure)
        self.assertTrue(self.counted("And what else?", 0.02, wait=2, turned=5, voice=("Alex", 0.34)))
        self.assertTrue(main._unsure)                     # so he may find it wasn't for him, by its words
        for turned, unsure in ((9, True), (1, True)):
            self.say("Hey Rocky, hello.", 0.025, wait=30)
            self.assertFalse(main._unsure)
            self.assertTrue(self.counted("The other one?", 0.02, wait=2, turned=turned))
            self.assertTrue(main._unsure)

    def test_going_to_sleep_oneself_does_not_put_him_to_sleep(self):
        self.say("Hey Rocky, hello.", 0.025)
        text = "I wash the dishes, I feed the cat, and then I'm going to go to sleep."
        self.assertTrue(self.counted(text, 0.0287, wait=2, turned=10, voice=("Alex", 0.64)))
        self.assertGreater(main.awake_until, self.now)

    def test_a_show_cannot_keep_a_talk_going(self):
        for turned, most in ((10, 2), (2, 1)):       # they watch TV with their faces to him, or away; it's a loud scene
            self.say("Hey Rocky, hello.", 0.025, wait=30)
            got = sum(self.counted("You never told me about Paris!", 0.02, wait=2, turned=turned) for _ in range(8))
            self.assertEqual(got, most)
        self.say("Hey Rocky, hello.", 0.025, wait=30)
        self.assertTrue(self.counted("And what else?", 0.02, wait=2, turned=10))         # his name starts afresh
        self.counted("And what else?", 0.02, wait=2, turned=10)
        for _ in range(30):
            self.counted("You never told me about Paris!", 0.02, wait=2, turned=10)
        self.assertLess(main.awake_until, self.now)                                       # and he falls asleep

    def test_the_show_does_not_take_the_place_of_the_question(self):
        self.say("Hey Rocky.", 0.0238)
        self.say("You never told me about Paris!", 0.0083)
        self.say("Pause the TV.", 0.0140)
        self.say("You never told me about Paris!", 0.0140)
        self.assertEqual(self.answered, ["Pause the TV."])

    def test_the_show_does_not_interrupt_him(self):
        reply = mock.Mock(interruptible=True, stopped=False)
        with mock.patch.multiple(main, talking_reply=reply, over_him=mock.Mock(hear=lambda *a: True), _over_show=True), \
                mock.patch.object(config, "INTERRUPT", "on"):
            main.heard_while_talking(0, b"")
        reply.stop_talking.assert_not_called()

    def test_off_or_not_known_he_listens_as_always(self):
        for state in (False, None):
            self.awake.return_value = state
            self.say("Hey Rocky, hello.", 0.02)
            self.say("And ten times ten?", 0.02, wait=20, turned=5)
            self.assertEqual(self.answered[-1], "And ten times ten?")

    def test_an_apple_tv_that_does_not_answer_holds_nothing_up_for_long(self):
        async def go():
            began = time.monotonic()
            self.assertFalse(await main.look_at_tv(0.05))
            return time.monotonic() - began
        self.awake.side_effect = lambda: REAL_SLEEP(0.4)
        self.assertLess(asyncio.run(go()), 0.3)


class TurnedTests(unittest.TestCase):
    def row(self, yaw, roll=0.0, size=15.0):
        """A face's landmarks as the detector gives them, for a head turned that far (degrees)."""
        y, r = np.radians(yaw), np.radians(roll)
        points = [(-0.5 * np.cos(y), 0), (0.5 * np.cos(y), 0), (0.6 * np.sin(y), 0.55)]
        spin = np.array([[np.cos(r), -np.sin(r)], [np.sin(r), np.cos(r)]])
        flat = [v * size / 2 + 50 for p in points for v in spin @ p]
        return [40, 40, size, size, *flat]

    def test_turned(self):
        for yaw, roll, want in ((0, 0, True), (20, 0, True), (-20, 0, True), (45, 0, False), (-60, 0, False),
                                (0, 25, True), (55, 0, False)):
            self.assertEqual(turned_here(self.row(yaw, roll)), want, (yaw, roll))


if __name__ == "__main__":
    unittest.main()
