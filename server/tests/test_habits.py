"""Habits (brain/habits.py): what's logged, what counts as a routine, when he brings one up, and forgetting."""

import importlib
import json
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from brain import habits, memory
from brain.habits import Habits, Recorder, label
from brain.memory import Context

DAY = 86400


def at(days_ago: int, hour: int, minute: int = 0, base: float | None = None) -> float:
    """A local time `days_ago` days before `base` (a Wednesday at noon), at hour:minute."""
    base = base or time.mktime((2027, 1, 13, 12, 0, 0, 0, 0, -1))
    lt = time.localtime(base - days_ago * DAY)
    return time.mktime((lt.tm_year, lt.tm_mon, lt.tm_mday, hour, minute, 0, 0, 0, -1))


NOW = at(0, 19, 0)   # Wednesday 7 PM


class Base(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        for p in (mock.patch.object(habits, "ENABLED", True), mock.patch("builtins.print")):
            p.start()
            self.addCleanup(p.stop)
        self.h = Habits(Path(self.dir.name))

    def weekdays(self, n):
        """The last n weekdays before NOW, as days-ago numbers."""
        out, d = [], 1
        while len(out) < n:
            if time.localtime(at(d, 12)).tm_wday < 5:
                out.append(d)
            d += 1
        return out


class Labels(unittest.TestCase):
    def test_what_is_logged(self):
        self.assertEqual(label("home", {"action": "cozy", "only": ["lights"]}), "home: cozy lights")
        self.assertEqual(label("music", {"action": "play", "name": "Jazz Vibes"}), "music: play Jazz Vibes")
        self.assertEqual(label("weather", {"when": "tomorrow"}), "weather")
        self.assertEqual(label("search_web", {"query": "cheap flights to somewhere"}), "search_web")   # no words
        self.assertIsNone(label("look", {"direction": "left"}))
        self.assertIsNone(label("memory", {"action": "remember", "fact": "x"}))
        self.assertIsNone(label("pictionary", {"action": "guess", "guess": "a cat"}))
        self.assertIsNone(label("run_shortcut", {"name": "Pay the bank bill"}))   # sensitive: not logged


class Routines(Base):
    def test_three_weekdays_around_the_same_time_is_a_routine(self):
        for d, m in zip(self.weekdays(3), (5, 20, 50)):
            self.h.did("Ann", "home: cozy", at(d, 18, m))
        rs = self.h.routines(NOW)
        self.assertEqual([(r["who"], r["what"], r["weekend"], r["days"]) for r in rs], [("Ann", "home: cozy", False, 3)])
        self.assertIn("Ann usually asks you for home: cozy around 6:20 PM on weekdays", self.h.describe(rs[0]))

    def test_two_days_or_scattered_times_are_not(self):
        for d in self.weekdays(2):
            self.h.did("Ann", "weather", at(d, 8))
        for d, hour in zip(self.weekdays(5)[2:], (7, 13, 21)):
            self.h.did("Ann", "music: play Jazz", at(d, hour))
        self.assertEqual(self.h.routines(NOW), [])

    def test_nobody_in_particular_is_anyone(self):
        for d in self.weekdays(3):
            self.h.did(None, "weather", at(d, 7, 30))
        self.assertEqual([r["who"] for r in self.h.routines(NOW)], [None])

    def test_arrivals_once_a_day(self):
        for d in self.weekdays(3):
            self.h.arrived("Ben", at(d, 17, 40))
            self.h.arrived("Ben", at(d, 20, 10))   # later the same day: not a second arrival
        rs = self.h.routines(NOW)
        self.assertEqual(len(rs), 1)
        self.assertIn("Ben usually shows up around 5:40 PM on weekdays", self.h.describe(rs[0]))

    def test_old_things_drop_out(self):
        for d in (40, 41, 42):
            self.h.did("Ann", "weather", at(d, 8))
        self.assertEqual(self.h.routines(NOW), [])


class RightNow(Base):
    def setUp(self):
        super().setUp()
        for d in self.weekdays(4):
            self.h.did("Ann", "home: cozy", at(d, 19, 10))

    def test_in_his_prompt_near_the_time_with_them_here(self):
        p = self.h.prompt(Context("Ann", ["Ann"]), NOW)
        self.assertIn("Ann usually asks you for home: cozy around 7:10 PM on weekdays", p)
        self.assertIn("Never do anything on your own", p)
        self.assertEqual(self.h.prompt(Context("Ben", ["Ben"]), NOW), "")       # not her
        self.assertEqual(self.h.prompt(Context("Ann", ["Ann"]), at(0, 11)), "")  # not the time

    def test_stop_offering_mutes_it_for_good(self):
        gone = self.h.mute_like("cozy", "Ann", NOW)
        self.assertEqual(len(gone), 1)
        self.assertEqual(self.h.prompt(Context("Ann", ["Ann"]), NOW), "")
        again = Habits(self.h.folder)
        again.load()
        self.assertEqual(again.prompt(Context("Ann", ["Ann"]), NOW), "")

    def test_the_memory_ability_reaches_it(self):
        ctx = Context("Ann", ["Ann"])
        ab = memory.Abilities(memory.Memory(self.h.folder), ctx)
        ab.stop_offering = lambda what, who: [self.h.describe(r) for r in self.h.mute_like(what, who, NOW)]
        with mock.patch.object(memory, "ENABLED", True):
            self.assertIn("won't bring these up", ab({"action": "stop_offering", "what": "cozy mode"})[0])

    def test_forget_everything_about_me_takes_the_log_too(self):
        self.h.did("Ben", "weather", NOW - 100)
        self.assertEqual(self.h.forget_person("Ann"), 4)
        self.assertEqual([e["who"] for e in self.h.events], ["Ben"])
        ctx = Context("Ben", ["Ben"])
        with mock.patch.object(memory, "ENABLED", True):
            ab = memory.Abilities(memory.Memory(self.h.folder), ctx)
            ab.forgot_person = self.h.forget_person
            self.assertIn("1 entries of what they asked", ab({"action": "forget", "everything": True})[0])


class Logging(Base):
    def test_only_labels_on_disk_never_words(self):
        r = Recorder()
        abilities = r.wrap({"home": lambda a: ("ok", None), "search_web": lambda a: ("ok", None),
                            "look": lambda a: ("ok", None)})
        abilities["home"]({"action": "cozy"})
        abilities["search_web"]({"query": "a private question"})
        abilities["look"]({"direction": "left"})
        self.assertEqual(r.flush("Ann", self.h, NOW), ["home: cozy", "search_web"])
        on_disk = (self.h.folder / habits.FILE).read_text()
        self.assertNotIn("private question", on_disk)
        self.assertEqual([e["what"] for e in json.loads(on_disk)["events"]], ["home: cozy", "search_web"])
        self.assertEqual(r.flush("Ann", self.h, NOW), [])   # emptied

    def test_off_keeps_nothing(self):
        with mock.patch.object(habits, "ENABLED", False):
            self.h.did("Ann", "weather", NOW)
            self.assertEqual(self.h.prompt(Context("Ann", ["Ann"]), NOW), "")
        self.assertEqual(self.h.events, [])

    def test_sixty_days_kept(self):
        self.h.did("Ann", "weather", NOW - 61 * DAY)
        self.h.did("Ann", "weather", NOW)
        self.assertEqual(len(self.h.events), 1)


class Wiring(Base):
    def test_main_records_abilities_and_arrivals(self):
        from brain import main
        m = memory.Memory(self.h.folder)
        m.seed({"ann": {"name": "Ann", "relation": "", "home": True, "human": True}})
        import asyncio
        with mock.patch.object(main.habits, "store", self.h), mock.patch.object(main.habits, "ENABLED", True), \
                mock.patch.object(main.memory, "store", m), mock.patch.object(main, "robot_socket", None):
            asyncio.run(main.person_arrived("Ann"))
            asyncio.run(main.person_arrived("Stranger"))
        self.assertEqual([(e["who"], e["what"]) for e in self.h.events], [("Ann", "arrived")])


class Lessons(unittest.TestCase):
    def test_lessons_are_kept_and_shown_as_lessons(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.object(memory, "ENABLED", True):
            m = memory.Memory(Path(d))
            m.add("When they say cozy mode, they mean the living room lights", memory.HOUSEHOLD, kind="lesson")
            m.add("Ann likes tea", "Ann")
            p = m.prompt(Context("Ann", ["Ann"]))
            self.assertIn("Lessons from your own mistakes", p)
            self.assertIn("- When they say cozy mode, they mean the living room lights", p)
            self.assertNotIn("About the household: When they say", p)

    def test_a_summary_can_teach_a_lesson(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.object(memory, "ENABLED", True), \
                mock.patch.object(memory, "SUMMARIES", True):
            m = memory.Memory(Path(d))
            nb = memory.Notebook(m)
            nb.heard("Ann", "no, I said cozy mode, not cool mode", "Sorry! Cozy now.")
            prompts = []
            kept = nb.summarize(lambda pr: prompts.append(pr) or json.dumps({"summary": "", "notes": [
                {"about": "Ann", "text": "When Ann says cozy mode, she means the cozy lights, not cooling",
                 "kind": "lesson"}]}))
            self.assertEqual(kept["notes"][0]["kind"], "lesson")
            self.assertIn('a note of kind "lesson"', prompts[0])


if __name__ == "__main__":
    unittest.main()
