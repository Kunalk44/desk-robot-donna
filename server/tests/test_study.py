"""The nightly study session (brain/study.py): what the day's record keeps, what a night makes of it, what he uses."""

import datetime
import json
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from brain import memory, study
from brain.study import Day, Study

NOON = time.mktime((2027, 1, 4, 12, 0, 0, 0, 0, -1))      # a Monday
NEXT_2AM = time.mktime((2027, 1, 5, 2, 0, 0, 0, 0, -1))
NEXT_4AM = time.mktime((2027, 1, 5, 4, 0, 0, 0, 0, -1))


class Base(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.folder = Path(self.dir.name)
        # (long memory off here, so lessons stay in the study's own list, as they do then; MemoryLessons below)
        for p in (mock.patch.object(study, "ENABLED", True), mock.patch("builtins.print"),
                  mock.patch.object(memory, "store", memory.Memory(self.folder)),
                  mock.patch.object(memory, "ENABLED", False)):
            p.start()
            self.addCleanup(p.stop)
        self.day = Day(self.folder, keep_words=True)
        self.study = Study(self.folder)
        self.study.load()

    def record(self):
        return json.loads((self.folder / "study" / "day-2027-01-04.json").read_text())


class TheDay(Base):
    def test_a_good_exchange_is_counted_and_its_words_are_not_kept(self):
        self.assertIsNone(self.day.turn("Alex", "what is the weather", "Cold today, bring coat.", now=NOON))
        r = self.record()
        self.assertEqual((r["counts"]["requests"], r["counts"]["sure_who"], r["by_hour"]), (1, 1, {"12": 1}))
        self.assertEqual(r["trouble"], [])
        self.assertNotIn("weather", json.dumps(r))

    def test_a_correction_is_kept_with_its_words(self):
        self.assertEqual(self.day.turn(None, "No, I said cozy mode", "Ah! Cozy. I do it.", now=NOON), "correction")
        r = self.record()
        self.assertEqual((r["counts"]["corrections"], r["counts"]["unsure_who"]), (1, 1))
        self.assertEqual(r["trouble"][0]["said"], "No, I said cozy mode")

    def test_the_same_thing_asked_again_soon_is_a_repeat_but_not_later(self):
        self.day.turn("Alex", "turn on cozy mode", "Is nice idea.", now=NOON)
        self.assertEqual(self.day.turn("Alex", "turn on the cozy mode", "Done.", now=NOON + 10), "repeat")
        self.assertIsNone(self.day.turn("Alex", "turn on cozy mode", "Done.", now=NOON + 600))

    def test_not_understood_is_trouble(self):
        self.assertEqual(self.day.turn("Alex", "play the blue one", "Rocky not understand, question?", now=NOON),
                         "not_understood")

    def test_sensitive_trouble_is_counted_but_never_written(self):
        self.day.turn("Alex", "no, I said my doctor is at nine", "Sorry!", now=NOON)
        r = self.record()
        self.assertEqual((r["counts"]["corrections"], r["trouble"]), (1, []))

    def test_no_words_at_all_when_summaries_are_off(self):
        day = Day(self.folder, keep_words=False)
        day.turn("Alex", "no, I said jazz", "Ah, jazz.", now=NOON)
        self.assertEqual((self.record()["counts"]["corrections"], self.record()["trouble"]), (1, []))

    def test_a_wake_nobody_followed_up_is_a_wake_by_mistake(self):
        self.day.woke(NOON)
        self.day.woke(NOON + 1)      # (already awake: not a second wake)
        self.day.slept(NOON + 60)
        self.day.woke(NOON + 100)
        self.day.turn("Alex", "hello", "Hello!", now=NOON + 105)
        self.day.slept(NOON + 200)
        self.day.slept(NOON + 201)
        c = self.record()["counts"]
        self.assertEqual((c["wakes"], c["empty_wakes"]), (2, 1))

    def test_senseless_bits_and_the_brains_own_notes(self):
        self.day.turn(None, "and then the dragon", "", passed=True, now=NOON)
        self.assertIsNone(self.day.turn(None, "(Alex just came into view)", "Hello Alex!", now=NOON))
        c = self.record()["counts"]
        self.assertEqual((c["passed"], c["requests"]), (1, 0))

    def test_a_restart_carries_on_the_same_day_and_trouble_is_capped(self):
        for i in range(study.MAX_TROUBLE + 5):
            self.day.turn(None, f"no that is wrong {i}", "Sorry.", now=NOON + i * 100)
        again = Day(self.folder, keep_words=True)
        again.turn("Alex", "hello there", "Hello!", now=NOON + 9000)
        r = self.record()
        self.assertEqual(r["counts"]["requests"], study.MAX_TROUBLE + 6)
        self.assertEqual(len(r["trouble"]), study.MAX_TROUBLE)

    def test_off_keeps_nothing(self):
        with mock.patch.object(study, "ENABLED", False):
            self.day.woke(NOON)
            self.day.turn("Alex", "no, wrong", "Sorry.", now=NOON)
        self.assertFalse((self.folder / "study").exists())


class RepairedMishearings(Base):
    def test_a_word_nobody_was_heard_to_say(self):
        r = study.repaired
        self.assertEqual(r("can you make the lamp boil", [("home", {"device": "lamp", "color": "blue"})]), "home(color=blue)")
        self.assertEqual(r("make the lamp blue", [("home", {"device": "lamp", "color": "blue"})]), "")
        self.assertEqual(r("turn on the lights", [("home", {"device": "light", "on": True, "level": 40})]), "")
        self.assertEqual(r("remember I like tea", [("memory", {"action": "remember", "fact": "Alex likes tea"})]),
                         "memory(action=remember)"[:0])     # (an action named as he was asked: heard "remember")
        self.assertEqual(r("what is the weather in Paris", [("weather", {"query": "Boston forecast today"})]), "")
        self.assertEqual(r("anything", None), "")

    def test_it_is_kept_for_the_night_with_what_he_did_and_does_not_count_as_wrong(self):
        kind = self.day.turn("Alex", "can you make the lamp boil", "Lamp blue.", now=NOON,
                             calls=[("home", {"device": "lamp", "color": "blue"})])
        self.assertEqual(kind, "repaired")
        r = self.record()
        self.assertEqual(r["counts"]["repaired"], 1)
        self.assertEqual(r["trouble"][0]["did"], "home(color=blue)")
        self.assertIn("1 of 1 requests went right", study.plain_score(r["counts"]))
        asked = []
        self.study.run(lambda p: asked.append(p) or json.dumps(
            {"heard_as": [{"heard": "lamp boil", "meant": "lamp blue"}]}), "2027-01-04", NEXT_4AM)
        self.assertIn('(repaired) they said: "can you make the lamp boil" / Rocky said: "Lamp blue." / he did: home(color=blue)', asked[0])
        self.assertIn('"lamp boil" = "lamp blue"', self.study.prompt())


class TheAnswersInNumbers(Base):
    def test_length_speed_and_what_came_next_without_words(self):
        self.day.turn("Alex", "what is the weather", "Cold. Bring coat.", now=NOON,
                      numbers={"words": 37, "seconds": 15.9, "first_sound": 2.2, "limit": "3", "bad": True})
        self.day.then("cut_off")
        self.day.then("silence")                        # (only the first thing that came next counts)
        self.day.turn(None, "and tomorrow", "Warm.", now=NOON + 30, numbers={"words": 11, "seconds": 6.0, "first_sound": 8.6})
        turns = self.record()["turns"]
        self.assertEqual(turns[0], {"h": 12, "sure": True, "words": 37, "seconds": 15.9, "first_sound": 2.2,
                                    "limit": "3", "then": "cut_off"})
        self.assertNotIn("then", turns[1])
        self.assertNotIn("weather", json.dumps(turns))
        line = study.answers_line(turns)
        self.assertIn("2 answers, 24 words and 10.9 s on average", line)
        self.assertIn("first sound 5.4 s after their last word on average, 8.6 s at worst", line)
        self.assertIn("met with: cut_off 1", line)
        asked = []
        self.study.run(lambda p: asked.append(p) or "{}", "2027-01-04", NEXT_4AM)
        self.assertIn("His answers: 2 answers, 24 words", asked[0])
        self.assertEqual(study.answers_line([]), "no numbers kept")


ANSWER = json.dumps({
    "score": "11 of 12 requests went right; one mishearing of cozy mode.",
    "lessons": ["When someone asks for cozy mode, use the home ability at once.", "My doctor is nice."],
    "heard_as": [{"heard": "cosy mowed", "meant": "cozy mode"}, {"heard": "same", "meant": "Same"}],
    "suggestions": ["Move him a little closer to the sofa: he was unsure who spoke most of the time."]})


class TheNight(Base):
    def a_day(self):
        self.day.woke(NOON)
        self.day.turn("Alex", "turn on cosy mowed", "Rocky not understand, question?", now=NOON)
        self.day.turn("Alex", "no, I said cozy mode", "Ah! Cozy. I do it.", now=NOON + 8)

    def test_waits_until_the_morning_after(self):
        self.a_day()
        self.assertEqual(self.study.waiting(NOON + 3600), [])
        self.assertEqual(self.study.waiting(NEXT_2AM), [])
        self.assertEqual(self.study.waiting(NEXT_4AM), ["2027-01-04"])

    def test_a_night_keeps_lessons_and_deletes_the_words(self):
        self.a_day()
        asked = []
        report = self.study.run(lambda p: asked.append(p) or ANSWER, "2027-01-04", NEXT_4AM)
        self.assertIn("cosy mowed", asked[0])
        self.assertIn("2 requests answered", asked[0])
        self.assertEqual(report["score"], "11 of 12 requests went right; one mishearing of cozy mode.")
        self.assertEqual([x["text"] for x in self.study.lessons],
                         ["When someone asks for cozy mode, use the home ability at once."])   # never health
        self.assertEqual([(x["heard"], x["meant"]) for x in self.study.heard_as], [("cosy mowed", "cozy mode")])
        self.assertEqual(len(report["suggestions"]), 1)
        self.assertEqual(self.record()["trouble"], [])
        self.assertEqual(self.study.waiting(NEXT_4AM), [])            # not twice
        again = Study(self.folder)
        again.load()
        self.assertEqual(len(again.lessons), 1)

    def test_the_same_lesson_is_not_kept_twice(self):
        self.a_day()
        self.study.run(lambda p: ANSWER, "2027-01-04", NEXT_4AM)
        self.day.turn("Alex", "no, that is wrong", "Sorry.", now=NOON + 86400)
        self.study.run(lambda p: ANSWER, "2027-01-05", NEXT_4AM + 86400)
        self.assertEqual((len(self.study.lessons), len(self.study.heard_as), len(self.study.reports)), (1, 1, 2))

    def test_no_model_still_gives_a_score_and_the_words_still_go(self):
        self.a_day()
        def down(prompt):
            raise ConnectionError("secret words")
        report = self.study.run(down, "2027-01-04", NEXT_4AM)
        self.assertEqual(report["score"], "0 of 2 requests went right, 0 wakes by mistake, sure who spoke 2 of 2 times.")
        self.assertEqual(self.record()["trouble"], [])

    def test_an_empty_day_costs_no_call(self):
        self.day.woke(NOON)
        self.day.slept(NOON + 30)
        report = self.study.run(lambda p: self.fail("asked"), "2027-01-04", NEXT_4AM)
        self.assertIn("1 wakes by mistake", report["score"])

    def test_a_missing_day_and_nonsense_from_the_model(self):
        self.assertIsNone(self.study.run(lambda p: ANSWER, "2026-01-01"))
        self.a_day()
        report = self.study.run(lambda p: "I'd rather chat", "2027-01-04", NEXT_4AM)
        self.assertEqual((report["lessons"], self.study.lessons), ([], []))

    def test_old_days_are_tidied_away(self):
        self.a_day()
        self.study.tidy(NOON + 3 * 86400)
        self.assertTrue((self.folder / "study" / "day-2027-01-04.json").exists())
        self.study.tidy(NOON + (study.KEEP_DAYS + 2) * 86400)
        self.assertFalse((self.folder / "study" / "day-2027-01-04.json").exists())


class WhatHeUses(Base):
    def test_nothing_learned_nothing_in_his_prompt(self):
        self.assertEqual(self.study.prompt(), "")

    def test_lessons_and_misheard_words_in_his_prompt_and_deletable(self):
        self.day.turn("Alex", "no, I said cozy mode", "Ah!", now=NOON)
        self.study.run(lambda p: ANSWER, "2027-01-04", NEXT_4AM)
        text = self.study.prompt()
        self.assertIn("use the home ability at once", text)
        self.assertIn('"cosy mowed" = "cozy mode"', text)
        self.assertIn("11 of 12 requests went right", text)
        status = self.study.status()
        self.assertTrue(self.study.delete(status["lessons"][0]["id"]))
        self.assertTrue(self.study.delete(status["heard_as"][0]["id"]))
        self.assertFalse(self.study.delete("nope"))
        self.assertNotIn("home ability", self.study.prompt())
        with mock.patch.object(study, "ENABLED", False):
            self.assertEqual(self.study.prompt(), "")

    def test_lessons_are_capped(self):
        for i in range(study.MAX_LESSONS + 4):
            date = (datetime.date(2027, 1, 4) + datetime.timedelta(days=i)).isoformat()
            self.day.turn("Alex", "no, wrong", "Sorry.", now=NOON + i * 86400)
            self.study.run(lambda p: json.dumps({"lessons": [f"Lesson number {i}"]}), date, NOON + (i + 1) * 86400)
        self.assertEqual(len(self.study.lessons), study.MAX_LESSONS)
        self.assertEqual(self.study.lessons[-1]["text"], f"Lesson number {study.MAX_LESSONS + 3}")


class TogetherTests(unittest.TestCase):
    """With the habits (habits.py) and the lessons kept by day (memory.py)."""

    def test_the_night_knows_the_lessons_of_the_day(self):
        notes = [{"text": "Cozy means the lamps.", "kind": "lesson"}, {"text": "Secret rule.", "kind": "lesson", "private": True},
                 {"text": "Alex likes tea.", "kind": "like"}]
        asked = []
        with tempfile.TemporaryDirectory() as d, mock.patch.object(memory.store, "notes", notes):
            s = study.Study(Path(d))
            (Path(d) / study.FOLDER).mkdir()
            (Path(d) / study.FOLDER / "day-2027-01-02.json").write_text('{"counts": {"requests": 3}}')
            s.run(lambda prompt: asked.append(prompt) or "{}", "2027-01-02")
        self.assertIn("Cozy means the lamps.", asked[0])
        self.assertNotIn("Secret rule", asked[0])
        self.assertNotIn("likes tea", asked[0])

    def test_forget_everything_about_me_reaches_both(self):
        from brain import main
        with mock.patch.object(main.knowing.ability, "forget") as known, \
                mock.patch.object(main.habits.store, "forget_person", return_value=4) as asked:
            self.assertEqual(main.forgot_person("Alex"), 4)
        known.assert_called_once_with("Alex")
        asked.assert_called_once_with("Alex")




class MemoryLessons(Base):
    """With long memory on, lessons live there (notes of kind "lesson"), in one list with its dashboard delete."""

    def test_a_nights_lessons_go_into_long_memory(self):
        with mock.patch.object(memory, "ENABLED", True):
            self.day.turn("Alex", "no, wrong", "Sorry.", now=NOON)
            report = self.study.run(lambda p: json.dumps({"lessons": ["Use the home ability for cozy mode"]}),
                                    "2027-01-04", NOON + 86400)
        self.assertEqual(self.study.lessons, [])
        kept = memory.store.select(kind="lesson")
        self.assertEqual([(n["text"], n["about"], n["source"]) for n in kept],
                         [("Use the home ability for cozy mode", memory.HOUSEHOLD, "study")])
        self.assertEqual(report["lessons"][0]["id"], kept[0]["id"])

    def test_older_lessons_move_over_once(self):
        self.study.lessons = [{"id": "x1", "text": "Say less at night", "from": "2027-01-03", "created": NOON}]
        self.study._save()
        with mock.patch.object(memory, "ENABLED", True):
            again = Study(self.folder)
            again.load()
        self.assertEqual(again.lessons, [])
        self.assertEqual([n["text"] for n in memory.store.select(kind="lesson")], ["Say less at night"])
        self.assertNotIn("Say less at night", (self.folder / "study" / study.LESSONS).read_text())


class GrowsIntoMemory(Base):
    """The night's lines about himself, through memory.py's real page (kind "self")."""

    def test_new_and_changed_lines(self):
        with mock.patch.object(memory, "ENABLED", True), mock.patch.object(study, "SELF", True):
            kept = study.grow([{"text": "Rain on the window is my favorite sound", "because": "said so twice"}],
                              "2027-01-04")
            self.assertEqual(len(kept), 1)
            mine = memory.store.select(about=memory.ROCKY, kind="self")
            self.assertEqual(mine[0]["reason"], "2027-01-04: said so twice")
            kept = study.grow([{"text": "Rain is good, snow is better", "because": "first snow today",
                                "revises": mine[0]["id"]}], "2027-01-05")
            self.assertEqual(kept[0]["was"], "Rain on the window is my favorite sound")
            now = memory.store.select(about=memory.ROCKY, kind="self")[0]
            self.assertEqual((now["text"], [w["text"] for w in now["was"]]),
                             ("Rain is good, snow is better", ["Rain on the window is my favorite sound"]))
            self.assertIn("Rain is good, snow is better", memory.store.prompt(memory.Context(None, [])))


if __name__ == "__main__":
    unittest.main()


class FakePage:
    """Memory's side of the "who I am" page, as agreed: select, add(kind="self", reason=...), revise."""
    def __init__(self):
        self.page = [{"id": "aa11", "text": "I like jazz on Sundays.", "about": "rocky", "kind": "self"}]
        self.added, self.revised = [], []

    def select(self, about=None, kind=None):
        return [dict(n) for n in self.page if (about is None or n["about"] == about) and (kind is None or n["kind"] == kind)]

    def add(self, text, about, source="told", kind="fact", reason=None, **_):
        note = {"id": f"n{len(self.added)}", "text": text, "about": about, "kind": kind, "reason": reason}
        self.added.append(note)
        return "kept", note

    def revise(self, note_id, text, reason):
        self.revised.append((note_id, text, reason))
        return {"id": note_id, "text": text}


class WhoHeBecomes(unittest.TestCase):
    def setUp(self):
        self.page = FakePage()
        for target, name, value in ((study, "SELF", True), (study.memory, "ROCKY", "rocky")):
            p = mock.patch.object(target, name, value, create=True)
            p.start()
            self.addCleanup(p.stop)
        for name in ("select", "add", "revise"):
            p = mock.patch.object(study.memory.store, name, getattr(self.page, name), create=True)
            p.start()
            self.addCleanup(p.stop)

    def test_a_new_line_is_kept_with_where_it_came_from(self):
        kept = study.grow([{"text": "I think the lamp looks best in amber.", "because": "they kept it amber all evening"}],
                          "2027-01-01")
        self.assertEqual(len(kept), 1)
        self.assertEqual(self.page.added[0]["kind"], "self")
        self.assertEqual(self.page.added[0]["about"], "rocky")
        self.assertEqual(self.page.added[0]["reason"], "2027-01-01: they kept it amber all evening")

    def test_at_most_two_a_night(self):
        kept = study.grow([{"text": f"Opinion number {i} of mine.", "because": "today"} for i in range(5)], "2027-01-01")
        self.assertEqual(len(kept), 2)

    def test_a_changed_mind_revises_the_old_line(self):
        kept = study.grow([{"text": "I like jazz any evening.", "because": "asked for on a Tuesday", "revises": "aa11"}],
                          "2027-01-01")
        self.assertEqual(self.page.revised, [("aa11", "I like jazz any evening.", "2027-01-01: asked for on a Tuesday")])
        self.assertEqual(kept[0]["was"], "I like jazz on Sundays.")
        self.assertEqual(self.page.added, [])

    def test_an_unknown_id_changes_nothing(self):
        self.assertEqual(study.grow([{"text": "Something else.", "because": "today", "revises": "zz99"}], "2027-01-01"), [])
        self.assertEqual(self.page.added + self.page.revised, [])

    def test_nothing_about_them_as_a_couple_or_a_side_between_them(self):
        for text in ("I think Alex should listen to Sandra more.", "Their marriage is a happy one.",
                     "Sandra was right about the heating.", "They argue about the TV."):
            self.assertEqual(study.grow([{"text": text, "because": "today"}], "2027-01-01"), [], text)
        self.assertEqual(self.page.added, [])

    def test_nothing_without_a_source_or_twice(self):
        self.assertEqual(study.grow([{"text": "I like rain."}], "2027-01-01"), [])
        self.assertEqual(study.grow([{"text": "i like jazz on sundays", "because": "again"}], "2027-01-01"), [])

    def test_off_or_no_page_in_memory_means_no_change(self):
        with mock.patch.object(study, "SELF", False):
            self.assertEqual(study.grow([{"text": "I like rain.", "because": "today"}], "2027-01-01"), [])
        with mock.patch.object(study.memory, "ROCKY", None, create=True):
            self.assertEqual(study.grow([{"text": "I like rain.", "because": "today"}], "2027-01-01"), [])
            self.assertEqual(study.self_notes(), [])

    def test_only_that_days_summaries_and_never_a_private_one(self):
        day = datetime.datetime(2027, 1, 1, 20).timestamp()
        rows = [{"text": "They played a quiz with him.", "at": day},
                {"text": "A surprise is planned.", "at": day, "private": True},
                {"text": "The day before.", "at": day - 86400}]
        with mock.patch.object(study.memory.store, "summaries", rows):
            self.assertEqual(study.happened("2027-01-01"), "- They played a quiz with him.")


class AsksToGetBetter(Base):
    def night(self, questions):
        self.day.turn("Alex", "lamp boil", "Lamp is blue now.", now=NOON)
        return self.study.run(lambda prompt: json.dumps({"score": "ok", "questions": questions}), "2027-01-04", now=NEXT_4AM)

    def test_the_night_leaves_a_question_and_he_may_ask_it_by_day(self):
        r = self.night([{"ask": "When you say cozy, do you want music too?", "why": "so cozy mode does what you mean"}])
        self.assertEqual(len(r["questions"]), 1)
        line = self.study.ask(now=NEXT_4AM)
        self.assertIn("do you want music too", line)
        self.assertIn("kind lesson", line)

    def test_at_most_two_a_night_and_none_without_a_reason_or_about_them(self):
        r = self.night([{"ask": "Is this too long?"}, {"ask": "Do you two argue a lot?", "why": "to know"},
                        {"ask": "One?", "why": "a"}, {"ask": "Two?", "why": "b"}, {"ask": "Three?", "why": "c"}])
        self.assertEqual(r["questions"], [])      # only the first two are read, and both are refused
        r = Study(self.folder)
        r.load()
        self.assertEqual(r.questions, [])

    def test_only_a_few_answers_a_day_carry_it(self):
        self.night([{"ask": "Are my answers too long in the evening?", "why": "to fit the moment"}])
        lines = [self.study.ask(now=NEXT_4AM) for _ in range(6)]
        self.assertEqual(sum(bool(x) for x in lines), study.ASK_A_DAY)

    def test_after_two_days_he_lets_it_go(self):
        self.night([{"ask": "Are my answers too long in the evening?", "why": "to fit the moment"}])
        day = 86400
        self.assertTrue(self.study.ask(now=NEXT_4AM))
        self.assertTrue(self.study.ask(now=NEXT_4AM + day))
        self.assertEqual(self.study.ask(now=NEXT_4AM + 2 * day), "")
        self.assertEqual(self.study.status()["questions"], [])

    def test_a_question_can_be_deleted(self):
        r = self.night([{"ask": "Are my answers too long in the evening?", "why": "to fit the moment"}])
        self.assertTrue(self.study.delete(r["questions"][0]["id"]))
        self.assertEqual(self.study.ask(now=NEXT_4AM), "")


class TheNightsModel(unittest.TestCase):
    """main._ask_for_study: a stronger STUDY_MODEL is asked without "reasoning off"; if it fails, the everyday one."""
    def setUp(self):
        from brain import main
        self.main = main
        self.calls = []
        self.fail = False

        def create(**kw):
            self.calls.append(kw)
            if self.fail and kw["model"] == "strong":
                raise RuntimeError("no")
            return mock.Mock(choices=[mock.Mock(message=mock.Mock(content='{"score": "ok"}'))])
        brain = mock.Mock(_extra={"reasoning": {"enabled": False}})
        brain.client.chat.completions.create = create
        for p in (mock.patch.object(main, "brain", brain), mock.patch.object(main.config, "MODEL", "everyday"),
                  mock.patch("builtins.print")):
            p.start()
            self.addCleanup(p.stop)

    def test_the_strong_model_gets_room_to_think_and_no_reasoning_switch(self):
        with mock.patch.object(self.main.config, "STUDY_MODEL", "strong"):
            self.assertEqual(self.main._ask_for_study("p"), '{"score": "ok"}')
        self.assertEqual([c["model"] for c in self.calls], ["strong"])
        self.assertNotIn("extra_body", self.calls[0])
        self.assertGreaterEqual(self.calls[0]["max_tokens"], 4000)

    def test_if_it_cannot_be_reached_the_everyday_model_studies(self):
        self.fail = True
        with mock.patch.object(self.main.config, "STUDY_MODEL", "strong"):
            self.assertEqual(self.main._ask_for_study("p"), '{"score": "ok"}')
        self.assertEqual([c["model"] for c in self.calls], ["strong", "everyday"])
        self.assertIn("extra_body", self.calls[1])

    def test_without_one_nothing_changes(self):
        with mock.patch.object(self.main.config, "STUDY_MODEL", ""):
            self.main._ask_for_study("p")
        self.assertEqual([c["model"] for c in self.calls], ["everyday"])


class WhatHeMissed(Base):
    def test_a_miss_is_a_number_by_the_hour_and_nothing_else(self):
        self.day.missed("faint_name", now=NOON)
        self.day.missed("faint_name", now=NOON)
        self.day.missed("unknown_face", now=NOON)
        self.day.missed("something_else", now=NOON)
        self.assertEqual(self.record()["missed"], {"faint_name": {"12": 2}, "unknown_face": {"12": 1}})

    def test_you_did_not_answer_me_is_counted(self):
        for said in ("Rocky, you didn't answer me", "are you listening?", "hello?"):
            self.day.turn("Alex", said, "Sorry, here now.", now=NOON)
        self.day.turn("Alex", "did you hear about the storm coming tomorrow over the whole east coast tonight", "No.", now=NOON)
        self.assertEqual(self.record()["missed"]["said_ignored"], {"12": 3})

    def test_the_night_is_told_and_a_day_of_only_misses_is_still_studied(self):
        for _ in range(11):
            self.day.missed("speech_almost", now=NOON)
        seen = []
        r = self.study.run(lambda prompt: seen.append(prompt) or '{"score": "He missed a lot at noon."}', "2027-01-04",
                           now=NEXT_4AM)
        self.assertIn("11 times the speech detector nearly took a sound for speech", seen[0])
        self.assertIn("12h: 11", seen[0])
        self.assertEqual(r["missed"], {"speech_almost": 11})
        self.assertEqual(r["score"], "He missed a lot at noon.")


class MissesSeenByTheBrain(unittest.TestCase):
    """main.py's part: which sounds and turns count as missed."""
    def setUp(self):
        from brain import main, voices
        self.main, self.voices = main, voices
        self.counted = []
        for p in (mock.patch.object(main.study.day, "missed", lambda kind, *a, **k: self.counted.append(kind)),
                  mock.patch.object(main, "_log_missed", lambda *a, **k: None), mock.patch.object(main, "_missed_at", 0.0),
                  mock.patch.object(main, "tracker", None)):
            p.start()
            self.addCleanup(p.stop)

    def test_only_a_sound_the_detector_nearly_took_for_speech(self):
        for seconds, score in ((0.4, 0.34), (0.2, 0.34), (0.6, 0.1), (0.6, 0.45)):
            self.main.sound_missed((seconds, 0.01, 0.005, score))
        self.assertEqual(self.counted, ["speech_almost"])

    def turn(self, score):
        return self.voices.Turn(100.0, 102.0, 1.5, None, self.voices.Guess("Alex", score, False), True)

    def test_no_answer_only_while_awake_and_in_a_voice_like_someone_from_home(self):
        with mock.patch.object(self.main, "awake_until", 200.0):
            with mock.patch.object(self.main.voices.recognizer, "turn", lambda *a, **k: self.turn(0.2)):
                self.main._missed_answer(100.0)
            self.assertEqual(self.counted, [])
            with mock.patch.object(self.main.voices.recognizer, "turn", lambda *a, **k: self.turn(0.4)):
                self.main._missed_answer(100.0)
                self.assertEqual(self.counted, ["no_answer"])
                self.main._missed_answer(300.0)         # asleep by then: not a missed answer
        self.assertEqual(self.counted, ["no_answer"])


LAMP_ON = [("home", {"device": "lamp", "power": "on"})]


class WhatWorkedAndWhatItTook(Base):
    def test_a_request_he_acted_on_is_a_way_of_asking_that_works(self):
        for _ in range(2):
            self.day.turn("Alex", "Lamp on.", "Lamp is on.", now=NOON, calls=LAMP_ON)
        self.day.turn("Alex", "what do you think of the weather we have had this whole long week", "Cold.", now=NOON)
        r = self.record()
        self.assertEqual(r["worked"], {"lamp on": {"did": "home(device=lamp, power=on)", "n": 2}})
        self.assertEqual(r["counts"]["worked"], 2)

    def test_tries_before_it_worked_are_a_chain_with_their_true_words(self):
        self.day.turn("Alex", "lamb one", "", passed=True, now=NOON, spoken_at=11.0)
        self.day.turn("Alex", "my boss", "Your boss? Who is that?", now=NOON + 10, spoken_at=22.0)
        self.day.turn("Alex", "lamp on", "Lamp is on.", now=NOON + 20, calls=LAMP_ON, spoken_at=33.0)
        r = self.record()
        self.assertEqual(r["counts"]["retried"], 1)
        self.assertEqual(r["retries"][0]["worked"], "lamp on")
        self.assertEqual([t["said"] for t in r["retries"][0]["tries"]], ["lamb one", "my boss"])
        self.assertIn("not for him", r["retries"][0]["tries"][0]["why"])
        self.assertEqual(self.day.fixed(), [(11.0, "lamp on")])      # "my boss" was answered: may have been meant
        self.assertEqual(self.day.fixed(), [])

    def test_a_sentence_he_let_pass_that_looks_nothing_like_it_is_only_counted(self):
        self.day.turn(None, "and that is why the detective never came back", "", passed=True, now=NOON, spoken_at=11.0)
        self.day.turn("Alex", "lamp on", "Lamp is on.", now=NOON + 20, calls=LAMP_ON, spoken_at=33.0)
        r = self.record()
        self.assertEqual((r.get("retries", []), r["counts"]["retried"], r["counts"]["passed_before"]), ([], 0, 1))
        self.assertEqual(self.day.fixed(), [])

    def test_said_to_him_by_name_it_is_a_try_but_its_clip_is_not_relabelled_unless_alike(self):
        self.day.turn("Alex", "Rocky, my mom", "", passed=True, now=NOON, spoken_at=11.0)
        self.day.turn("Alex", "lamp on", "Lamp is on.", now=NOON + 20, calls=LAMP_ON, spoken_at=33.0)
        self.assertEqual([t["said"] for t in self.record()["retries"][0]["tries"]], ["Rocky, my mom"])
        self.assertEqual(self.day.fixed(), [])

    def test_a_question_he_did_not_understand_does_not_get_another_questions_words(self):
        self.day.turn("Alex", "how tall is the tower", "I do not understand.", now=NOON, spoken_at=11.0)
        self.day.turn("Alex", "lamp on", "Lamp is on.", now=NOON + 20, calls=LAMP_ON, spoken_at=33.0)
        self.assertEqual(self.day.fixed(), [])

    def test_nothing_that_switches_off_is_done_on_a_likeness(self):
        self.study.worked = {"lamp off": {"did": "home(device=lamp, power=off)", "n": 5, "last": "2027-01-04"},
                             "good night": {"did": "home(scene=night)", "n": 5, "last": "2027-01-04"},
                             "lamp blue": {"did": "home(device=lamp, color=blue)", "n": 2, "last": "2027-01-04"}}
        line = self.study.prompt()
        self.assertIn("lamp blue", line)
        self.assertNotIn("lamp off", line)
        self.assertNotIn("good night", line)

    def test_something_said_long_before_is_not_a_try(self):
        self.day.turn("Alex", "lamb one", "", passed=True, now=NOON)
        self.day.turn("Alex", "lamp on", "Lamp is on.", now=NOON + study.TRY_S + 5, calls=LAMP_ON)
        self.assertEqual(self.record().get("retries", []), [])

    def test_the_wrong_thing_done_and_then_corrected_is_a_chain_too(self):
        self.day.turn("Alex", "lamp off", "Lamp is off.", now=NOON, calls=[("home", {"device": "lamp", "power": "off"})])
        self.day.turn("Alex", "no, I said lamp on", "Lamp is on.", now=NOON + 8, calls=LAMP_ON)
        r = self.record()
        self.assertEqual(r["retries"][0]["tries"], [{"said": "lamp off", "why": "the wrong thing done, then corrected"}])

    def test_the_night_says_why_the_first_try_failed_and_keeps_what_worked(self):
        self.day.turn("Alex", "my boss", "Your boss?", now=NOON)
        for i in range(2):
            self.day.turn("Alex", "lamp on", "Lamp is on.", now=NOON + 20 + i, calls=LAMP_ON)
        seen = []
        answer = {"score": "ok", "first_try": [{"said": "my boss", "meant": "lamp on", "why": "written_wrong"},
                                               {"said": "x", "meant": "y", "why": "because"}]}
        r = self.study.run(lambda prompt: seen.append(prompt) or json.dumps(answer), "2027-01-04", now=NEXT_4AM)
        self.assertIn('"my boss" (answered, but nothing done); then "lamp on" worked: he did home(device=lamp, power=on)', seen[0])
        self.assertIn('"lamp on" -> home(device=lamp, power=on) (2)', seen[0])
        self.assertEqual(r["first_try"], [{"said": "my boss", "meant": "lamp on", "why": "written_wrong"}])
        self.assertEqual(self.record()["retries"], [])           # the words are gone from the day once studied
        self.assertEqual(self.record()["worked"], {})
        self.assertIn('"lamp on" = home(device=lamp, power=on)', self.study.prompt())
        again = Study(self.folder)
        again.load()
        self.assertEqual(again.worked["lamp on"]["n"], 2)

    def test_nothing_sensitive_and_no_words_when_memory_keeps_none(self):
        day = Day(self.folder, keep_words=False)
        day.turn("Alex", "my boss", "Your boss?", now=NOON, spoken_at=1.0)
        day.turn("Alex", "lamp on", "Lamp is on.", now=NOON + 5, calls=LAMP_ON)
        r = self.record()
        self.assertEqual((r.get("retries", []), r.get("worked", {}), day.fixed()), ([], {}, []))
        self.assertEqual(r["counts"]["retried"], 1)


class PairsFromRetries(Base):
    def test_the_phrase_lessons_hear_of_a_pair_only_the_second_day_and_never_for_everything_off(self):
        from brain import phrases
        with mock.patch.object(phrases.phrases, "correct", return_value=True) as correct:
            self.study._seen_twice("cosy mowed", "cozy mode", "2027-01-04")
            self.study._seen_twice("cosy mowed", "cozy mode", "2027-01-04")
            correct.assert_not_called()
            self.study._seen_twice("cosy mowed", "cozy mode", "2027-01-05")
            correct.assert_called_once_with("cosy mowed", "cozy mode", "")
            self.study._seen_twice("cosy mowed", "cozy mode", "2027-01-06")
            self.assertEqual(correct.call_count, 1)
            for day in ("2027-01-04", "2027-01-05"):
                self.study._seen_twice("turn every thin of", "turn everything off", day)
            self.assertEqual(correct.call_count, 1)
