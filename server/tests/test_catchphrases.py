"""His head moves with his catchphrases, on the word, and never in the quiet between his sentences."""

import asyncio
import contextlib
import io
import time
import unittest
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from brain import body as body_mod, catchphrases, config
from brain.body import Body
from brain.main import SpeechTrack
from brain.tracker import Motion
from tests.test_body import FakeTracker


def kinds(text):
    return [(k, n) for _, k, n in catchphrases.find(text)]


class FindTests(unittest.TestCase):
    def test_finds_them(self):
        self.assertEqual(kinds("Amaze amaze!"), [("amaze", 2)])
        self.assertEqual(kinds("Amaze, amaze, amaze, amaze!"), [("amaze", 3)])
        self.assertEqual(kinds("Yes yes yes. It work. Fist my bump!"), [("yes", 3), ("bump", 1)])
        self.assertEqual(kinds("Bad, bad, bad. Solder bridge."), [("bad", 3)])
        self.assertEqual(kinds("Problem, problem!"), [("bad", 2)])
        self.assertEqual(kinds("Question: what is weekend?"), [("ask", 1)])
        self.assertEqual(kinds("हाँ हाँ हाँ!"), [("yes", 3)])
        self.assertEqual(kinds("ਹਾਂ ਹਾਂ ਹਾਂ! ਚੱਲਿਆ!"), [("yes", 3)])

    def test_leaves_ordinary_words_alone(self):
        for text in ("I am amazed.", "Amazement!", "Is good.", "No.", "That is bad.", "Good question.", "yesterday",
                     "No problem, human.", "हाँडी"):
            self.assertEqual(kinds(text), [], text)

    def test_where(self):
        at, kind, _ = catchphrases.find("New circuit board. Amaze!")[0]
        self.assertAlmostEqual(at, 19 / 25)

    def test_every_move_ends_at_rest_and_stays_small(self):
        moves = list(body_mod.GESTURES.values()) + body_mod.SMALL + [
            body_mod.phrase_moves(k, n) for k in catchphrases._WORDS for n in (1, 2, 3)]
        for m in moves:
            self.assertEqual(m[-1][:2], (0, 0))
            self.assertLessEqual(max(abs(t) for _, t, _ in m), body_mod.MOST_DEG)


def sound(seconds):
    n = int(seconds * 16000)
    return (8000 * np.sin(np.arange(n) * 0.1)).astype(np.int16).tobytes()


def make_track(lines, gap=0.5):
    """lines: (text, seconds). All voiced, playing from now, `gap` s of quiet between them."""
    t = SpeechTrack()
    for i, (text, seconds) in enumerate(lines):
        if i:
            t.voiced(bytes(int(gap * 16000) * 2))
        t.begin(text)
        t.voiced(sound(seconds))
        t.end()
    t.play_from(0, time.time(), t.made)
    return t


class TrackTests(unittest.TestCase):
    def test_sounding_for(self):
        t = make_track([("One.", 1.0), ("Two.", 1.0)])
        self.assertTrue(t.sounding_for(0.5))
        self.assertFalse(t.sounding_for(1.2), "a pause comes first")
        t.play_from(0, time.time() - 1.2, t.made)
        self.assertFalse(t.sounding_for(0.1), "in the pause")
        t.play_from(0, time.time() - 1.6, t.made)
        self.assertTrue(t.sounding_for(0.5))
        self.assertFalse(t.sounding_for(1.0), "not voiced that far")
        t.play_from(0, time.time() + 0.2, t.made)
        self.assertFalse(t.sounding_for(0.1), "not audible yet")

    def test_a_breath_is_no_pause(self):
        self.assertTrue(make_track([("One,", 1.0), ("two.", 1.0)], gap=0.16).sounding_for(1.3))

    def test_stopped(self):
        t = make_track([("Amaze amaze.", 2.0)])
        t.hush()
        self.assertFalse(t.sounding_for(0.1))
        self.assertIsNone(t.next_phrase(0))

    def test_when_a_phrase_comes(self):
        t = make_track([("One.", 1.0), ("Amaze!", 1.0)])
        self.assertAlmostEqual(t.next_phrase(0)[0], 1.5, delta=0.1)
        self.assertEqual(t.next_phrase(0)[1:], ("amaze", 1))
        self.assertIsNone(t.next_phrase(1))

    def test_a_line_that_is_still_being_voiced(self):
        t = SpeechTrack()
        t.begin("New circuit board. Amaze!")
        t.voiced(sound(0.5))
        t.play_from(0, time.time(), t.made)
        self.assertIsNone(t.next_phrase(0))
        t.voiced(sound(1.5))
        self.assertAlmostEqual(t.next_phrase(0)[0], 19 / 12, delta=0.15)


class TalkTests(unittest.TestCase):
    def talk(self, lines, emotion="neutral", gap=0.5, during=None, tilt=10.0, locked=False, **set):
        """What he sends, as (seconds into his talk, axis, degrees), and the track."""
        sent = []

        async def go():
            tracker = FakeTracker(tilt=tilt)
            tracker.tilt_locked = locked

            async def send(m):
                sent.append((time.time() - began, m["type"], m["deg"]))
            b = Body(send, tracker)
            for k, v in set.items():
                setattr(b, k, v)
            track = make_track(lines, gap)
            began = time.time()
            b.speaking(emotion, track)
            if during is not None:
                await during(b)
            await asyncio.sleep(track.made / 32000 - (time.time() - began))
            b.quiet()
            await asyncio.sleep(0.4)
            self.assertIsNone(b._sent)
        asyncio.run(go())
        return sent

    def test_hops_on_amaze_amaze(self):
        sent = self.talk([("I look now.", 1.0), ("Amaze amaze! Is board.", 2.4)])
        hops = [t for t, axis, deg in sent if deg == 18.0]
        self.assertEqual(len(hops), 2)
        self.assertAlmostEqual(hops[0], 1.5, delta=0.25)
        self.assertEqual(sent[-1][2], 10.0)

    def test_two_hops_when_it_is_two_sentences(self):
        for word, gap in ((0.4, 0.3), (0.6, 0.5), (1.1, 0.5)):
            sent = self.talk([("Amaze!", word), ("Amaze!", word)], "surprised", gap)
            self.assertEqual([d for _, _, d in sent], [18.0, 10.0, 18.0, 10.0], (word, gap))

    def test_a_longer_pause_before_it_moves_it_along(self):
        t = make_track([("I look now.", 1.0), ("Amaze!", 0.6), ("Amaze!", 1.0)])
        before, join = t._quiet(), t.joins[0]
        more = 10 * t.STEP
        t.wait_here(t.lines[1][1], more)        # someone talked in his last pause (interrupt.py)
        self.assertEqual(t.joins, [join + more])
        self.assertEqual(sum(t._quiet()), sum(before) + 10)      # the gap between the two still doesn't count

    def test_one_long_pause_is_still_a_pause(self):
        t = make_track([("Amaze!", 0.6), ("Is good.", 1.0)])
        self.assertFalse(t.follows_on("Amaze!"))
        self.assertFalse(make_track([("Amaze!", 0.6)]).follows_on("Bad bad bad."))
        self.assertFalse(t.sounding_for(0.7))
        self.assertTrue(make_track([("Amaze!", 0.6), ("Amaze!", 1.0)]).sounding_for(0.7))

    def test_the_log_tells_what_he_did_and_why_not(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.talk([("Amaze amaze, human.", 2.0)])
            self.talk([("Amaze amaze, human.", 1.0)], allowed=lambda: False, why=lambda: "asleep")
        log = out.getvalue()
        self.assertIn('"amaze" x2 at 0.0 s: made, 4 of 4 moves', log)
        self.assertIn("4 moves; gestures: 1 made", log)
        self.assertIn("keeping still while he talks: asleep", log)
        self.assertIn("1 not reached", log)

    def test_looking_up_high_he_never_hops_higher(self):
        for emotion in ("happy", "excited", "surprised"):
            sent = self.talk([("Amaze amaze! New board, human.", 2.6)], emotion, tilt=30.0)
            self.assertEqual([d for _, _, d in sent][:4], [22.0, 30.0, 22.0, 30.0])
            self.assertLessEqual(max(d for _, _, d in sent), 30.0)

    def test_nothing_while_tilt_is_locked(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(self.talk([("Amaze amaze, human.", 1.5)], locked=True, allowed=lambda: False), [])
        self.assertIn("keeping still while he talks: tilt is locked", out.getvalue())

    def test_the_phrase_wins_over_the_emotion(self):
        sent = self.talk([("Yes yes yes. It work, human.", 2.6)], "happy")
        self.assertEqual([d for _, _, d in sent][:2], [3.0, 12.0])
        self.assertEqual(sum(d == 3.0 for _, _, d in sent), 3)

    def test_the_head_is_still_in_his_pauses(self):
        lines = [("Amaze!", 0.6), ("Bad bad bad.", 1.1), ("Yes yes.", 0.7), ("It is a long line here.", 3.0),
                 ("Fist my bump!", 0.9)]
        with ThreadPoolExecutor() as pool:
            talks = list(pool.map(lambda e: (e, self.talk(lines, e)), ("excited", "sad", "neutral")))
        for emotion, sent in talks:
            self.assertGreater(len(sent), 4)
            m, i = Motion(config.TRACK_TILT_SPEED, config.TRACK_TILT_ACCEL), 0
            m.pos = m.target = m.head = 10.0
            start = m.t
            pauses, at = [], 0.0
            for _, s in lines[:-1]:
                pauses.append((at + s, at + s + 0.5))
                at += s + 0.5
            for t, _, deg in sent:
                if t > at + lines[-1][1]:
                    break                    # (done talking)
                m.set_target(deg, start + t)
                over = t + m.arrival_in(start + t)
                for a, b in pauses:
                    self.assertFalse(t < b - 0.05 and over > a, (emotion, t, over, a, b))

    def test_small_moves_in_a_long_answer(self):
        sent = self.talk([("A long line without any of them.", 5.5)])
        self.assertGreaterEqual(len(sent), 2)
        self.assertTrue(all(axis == "tilt" for _, axis, _ in sent))
        self.assertEqual(self.talk([("A long line without any of them.", 5.5)], hot=lambda: True), [])

    def test_moves_again_once_he_found_who_is_talking(self):
        async def look_round(b):
            async with b.hold(looked=False):
                await asyncio.sleep(0.8)
        sent = self.talk([("I hear you.", 1.0), ("Amaze amaze, human.", 2.0)], during=look_round)
        self.assertEqual(sum(d == 18.0 for _, _, d in sent), 2)
        self.assertGreater(sent[0][0], 0.8)

    def test_comes_back_though_the_tracker_was_turning_just_then(self):
        async def turn(b):
            real = b.tracker.lean
            seen = []

            def lean(dpan, dtilt, home=False):
                seen.append(dtilt)
                return None if 2 <= len(seen) <= 4 and not home else real(dpan, dtilt, home)   # (after the first hop)
            b.tracker.lean = lean
        sent = self.talk([("Amaze amaze, it is a long line for a human.", 4.0)], during=turn)
        self.assertEqual(sent[0][2], 18.0)
        self.assertEqual(sent[1][2], 10.0)
        self.assertLess(sent[1][0], 2.5, "not left up until he's done talking")

    def turning_for(self, seconds, lines):
        """He's still turning toward someone for so long into his talk. What he sends, and the log."""
        async def turn(b):
            real, began = b.tracker.lean, time.time()
            b.tracker.lean = lambda dpan, dtilt, home=False: (
                None if time.time() - began < seconds and not home else real(dpan, dtilt, home))
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            sent = self.talk(lines, during=turn)
        return sent, out.getvalue()

    def test_a_hop_waits_for_the_turn_toward_someone(self):
        sent, log = self.turning_for(1.3, [("Amaze amaze! It is a long line for a human.", 4.0)])
        self.assertEqual([d for _, _, d in sent][:4], [18.0, 10.0, 18.0, 10.0])
        self.assertAlmostEqual(sent[0][0], 1.35, delta=0.25)
        self.assertIn('"amaze" x2 at 0.0 s: made, 4 of 4 moves', log)

    def test_but_not_for_long(self):
        sent, log = self.turning_for(9, [("Amaze amaze! It is a long line for a human.", 4.5)])
        self.assertEqual(sent, [])
        self.assertIn('"amaze" x2 at 0.0 s: skipped, 0 of 4 moves (the head was turning after someone)', log)


if __name__ == "__main__":
    unittest.main()
