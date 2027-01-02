"""Long memory (brain/memory.py): what he keeps, under whom, who hears it, and what he never keeps."""

import importlib
import json
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from brain import config, memory
from brain.memory import HOUSEHOLD, Abilities, Context, Memory, Notebook


class Base(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        # (the launcher's tests load the brain's modules afresh: patch the config the code imports now, too)
        for p in (mock.patch.object(memory, "ENABLED", True), mock.patch.object(memory, "SUMMARIES", True),
                  mock.patch.object(config, "HUMAN_NAME", "Alex"),
                  mock.patch.object(importlib.import_module("brain.config"), "HUMAN_NAME", "Alex"),
                  mock.patch("builtins.print")):
            p.start()
            self.addCleanup(p.stop)
        self.folder = Path(self.dir.name)
        self.m = Memory(self.folder)
        self.m.load()
        self.ctx = Context()
        self.ability = Abilities(self.m, self.ctx)

    def say(self, speaker, in_view=None, **args):
        self.ctx.speaker, self.ctx.in_view = speaker, in_view if in_view is not None else ([speaker] if speaker else [])
        return self.ability(args)[0]


class Keeping(Base):
    def test_kept_under_a_sure_speaker_and_survives_a_restart(self):
        out = self.say("Alex", action="remember", fact="Alex likes his coffee black")
        self.assertIn("under Alex", out)
        again = Memory(self.folder)
        again.load()
        self.assertEqual([(n["about"], n["text"]) for n in again.notes], [("Alex", "Alex likes his coffee black")])

    def test_not_sure_who_spoke_is_the_households(self):
        out = self.say(None, action="remember", fact="The Wi-Fi router lives in the hall closet")
        self.assertIn("whole household", out)
        self.assertEqual(self.m.notes[0]["about"], HOUSEHOLD)

    def test_private_needs_a_sure_speaker(self):
        out = self.say(None, action="remember", fact="a surprise party on Friday", private=True)
        self.assertIn("Not kept", out)
        self.assertEqual(self.m.notes, [])

    def test_never_health_money_or_passwords(self):
        for fact in ("my doctor's appointment is Tuesday", "the bank account number is 1234",
                     "the Wi-Fi password is hunter2", "I paid $300 for it", "my salary went up",
                     "the garage code is 4455"):
            out = self.say("Alex", action="remember", fact=fact)
            self.assertIn("never keep", out, fact)
        self.assertEqual(self.m.notes, [])

    def test_ordinary_things_are_not_mistaken_for_sensitive(self):
        for fact in ("Sandra loves jazz", "Leo's birthday is May 5", "we watch movies on Fridays",
                     "Alex prints Rocky parts on the AnkerMake"):
            self.assertFalse(memory.sensitive(fact), fact)

    def test_the_same_thing_twice_is_one_note(self):
        self.say("Alex", action="remember", fact="Alex likes jazz")
        out = self.say("Alex", action="remember", fact="Alex likes jazz.")
        self.assertIn("knew that already", out)
        self.assertEqual(len(self.m.notes), 1)

    def test_a_broken_file_is_kept_aside_not_overwritten(self):
        (self.folder / memory.FILE).write_text("{not json")
        m = Memory(self.folder)
        m.load()
        m.add("Sandra loves jazz", "Sandra")
        self.assertTrue((self.folder / (memory.FILE + ".broken")).exists())
        self.assertEqual(json.loads((self.folder / memory.FILE).read_text())["notes"][0]["text"], "Sandra loves jazz")


class Forgetting(Base):
    def test_forget_that_is_the_last_one_kept(self):
        self.say("Alex", action="remember", fact="Alex likes jazz")
        self.say("Alex", action="remember", fact="Alex starts work at 9")
        out = self.say("Alex", action="forget", what="that")
        self.assertIn("starts work at 9", out)
        self.assertEqual([n["text"] for n in self.m.notes], ["Alex likes jazz"])

    def test_forget_by_words(self):
        self.say("Sandra", action="remember", fact="Sandra's favorite tea is masala chai")
        self.say("Sandra", action="remember", fact="Sandra runs on Saturday mornings")
        self.say("Sandra", action="forget", what="my tea")
        self.assertEqual([n["text"] for n in self.m.notes], ["Sandra runs on Saturday mornings"])

    def test_cannot_forget_someone_elses(self):
        self.say("Sandra", action="remember", fact="Sandra's favorite tea is masala chai")
        out = self.say("Alex", action="forget", what="masala chai")
        self.assertIn("Found nothing", out)
        self.assertEqual(len(self.m.notes), 1)

    def test_forget_everything_about_me(self):
        self.say("Alex", action="remember", fact="Alex likes jazz")
        self.say("Alex", action="remember", fact="a gift for Sandra is hidden in the closet", private=True)
        self.say("Sandra", action="remember", fact="Sandra likes chai")
        self.say(None, action="remember", fact="trash day is Tuesday")
        self.say("Alex", action="forget", everything=True)
        self.assertEqual(sorted(n["text"] for n in self.m.notes), ["Sandra likes chai", "trash day is Tuesday"])

    def test_forget_everything_takes_shared_summaries_that_name_them(self):
        self.m.add("Sandra loves the Jazz Vibes playlist", HOUSEHOLD)      # kept when he wasn't sure who said it
        self.m.add("trash day is Tuesday", HOUSEHOLD)
        self.m.add_summary("Alex and Sandra planned dinner.", ["Alex", "Sandra"])
        self.m.add_summary("Alex asked about the weather; Sandra's tea came up.", ["Alex"])
        self.m.add_summary("Alex fixed the printer.", ["Alex"])
        out = self.say("Sandra", action="forget", everything=True)
        self.assertIn("1 notes and 2 summaries", out)
        self.assertEqual([n["text"] for n in self.m.notes], ["trash day is Tuesday"])
        self.assertEqual([x["text"] for x in self.m.summaries], ["Alex fixed the printer."])
        self.assertIn("nothing kept", self.say("Sandra", action="forget", everything=True))

    def test_forget_with_everything_does_not_hang(self):
        import threading
        self.m.add("Ann likes tea", "Ann")
        out = []
        t = threading.Thread(target=lambda: out.append(self.m.forget("", "Ann", True, None)), daemon=True)
        t.start()
        t.join(2)
        self.assertFalse(t.is_alive())
        self.assertEqual([n["text"] for n in out[0]], ["Ann likes tea"])
        self.assertEqual(self.m.forget("", None, True, None), [])

    def test_forget_everything_needs_a_sure_speaker(self):
        self.say("Alex", action="remember", fact="Alex likes jazz")
        out = self.say(None, action="forget", everything=True)
        self.assertIn("aren't sure who", out)
        self.assertEqual(len(self.m.notes), 1)

    def test_the_dashboard_deletes_by_id(self):
        _, note = self.m.add("Sandra likes chai", "Sandra")
        self.assertTrue(self.m.delete(note["id"]))
        self.assertFalse(self.m.delete(note["id"]))
        self.assertEqual(self.m.notes, [])


class WhoHearsWhat(Base):
    def setUp(self):
        super().setUp()
        self.m.add("Alex likes jazz", "Alex")
        self.m.add("the gift for Sandra is in the closet", "Alex", private=True)
        self.m.add("Sandra likes chai", "Sandra")
        self.m.add("trash day is Tuesday", HOUSEHOLD)

    def test_private_only_to_its_person_alone(self):
        alone = self.m.prompt(Context("Alex", ["Alex"]))
        self.assertIn("gift for Sandra", alone)
        self.assertNotIn("gift for Sandra", self.m.prompt(Context("Alex", ["Alex", "Sandra"])))   # she's there too
        self.assertNotIn("gift for Sandra", self.m.prompt(Context("Sandra", ["Sandra"])))
        self.assertNotIn("gift for Sandra", self.m.prompt(Context(None, ["Alex"])))               # not sure it's him

    def test_shared_things_reach_everyone(self):
        p = self.m.prompt(Context(None, []))
        for text in ("Alex likes jazz", "Sandra likes chai", "trash day is Tuesday"):
            self.assertIn(text, p)
        self.assertIn("not sure who is talking", p)

    def test_what_do_you_know_about_me(self):
        out = self.say("Sandra", action="list")
        self.assertIn("Sandra likes chai", out)
        self.assertIn("trash day", out)
        self.assertNotIn("jazz", out)
        self.assertNotIn("gift", out)
        self.assertIn("gift for Sandra", self.say("Alex", action="list"))
        self.assertNotIn("gift for Sandra", self.say("Alex", ["Alex", "Sandra"], action="list"))
        self.assertNotIn("Sandra likes chai", self.say(None, action="list"))

    def test_the_dashboard_hides_private_words(self):
        st = self.m.status()
        private = [n for n in st["notes"] if n["private"]]
        self.assertEqual([(n["about"], n["text"]) for n in private], [("Alex", "(private)")])
        self.assertNotIn("closet", json.dumps(st))
        self.assertIn("Sandra likes chai", json.dumps(st))
        self.assertTrue(self.m.delete(private[0]["id"]))

    def test_he_says_plainly_that_he_remembers(self):
        p = self.m.prompt(Context("Sandra", ["Sandra"]))
        self.assertIn("You remember things from one day to the next", p)
        self.assertIn("never recordings", p)
        self.assertIn("Never invent a memory", p)

    def test_the_prompt_stays_short(self):
        for i in range(300):
            self.m.add(f"Alex fact number {i} about printing parts on the printer", "Alex")
        p = self.m.prompt(Context("Alex", ["Alex"]))
        self.assertLess(len(p), memory.PROMPT_CHARS + 1200)
        self.assertIn("fact number 299", p)   # the newest first

    def test_off_means_nothing(self):
        with mock.patch.object(memory, "ENABLED", False):
            self.assertEqual(self.m.prompt(Context("Alex", ["Alex"])), "")
            self.assertIn("switched off", self.say("Alex", action="remember", fact="Alex likes jazz"))


class Summaries(Base):
    def setUp(self):
        super().setUp()
        self.nb = Notebook(self.m)

    def reply(self, data):
        self.prompts = []

        def ask(prompt):
            self.prompts.append(prompt)
            return "Here you go:\n" + json.dumps(data)
        return ask

    def test_quiet_then_summarized_and_no_transcript_on_disk(self):
        self.nb.heard("Alex", "I'm printing the new feet on Friday", "Amaze! Friday print.", now=1000)
        self.nb.heard("Alex", "(Alex just came into view)", "Hello!", now=1001)   # the brain's own note: not kept
        self.assertFalse(self.nb.due(now=1010))
        self.assertTrue(self.nb.due(now=1000 + memory.QUIET_S))
        kept = self.nb.summarize(self.reply({
            "summary": "Alex is printing new feet for Rocky on Friday.", "private": False,
            "notes": [{"about": "Alex", "text": "Alex prints Rocky parts on Fridays", "private": False}]}),
            now=1200)
        self.assertEqual(kept["summary"]["people"], ["Alex"])
        self.assertEqual([n["text"] for n in kept["notes"]], ["Alex prints Rocky parts on Fridays"])
        self.assertNotIn("came into view", self.prompts[0])
        on_disk = (self.folder / memory.FILE).read_text()
        self.assertNotIn("I'm printing the new feet", on_disk)   # his words aren't kept, only the summary
        self.assertEqual(self.nb.turns, [])
        self.assertIn("printing new feet", self.m.prompt(Context("Alex", ["Alex"])))

    def test_notes_go_under_a_person_only_if_sure(self):
        self.nb.heard(None, "Sandra loves the Jazz Vibes playlist", "Noted!")
        kept = self.nb.summarize(self.reply({"summary": "", "notes": [
            {"about": "Sandra", "text": "Sandra loves the Jazz Vibes playlist"},
            {"about": "Sandra", "text": "Sandra's surprise is in the drawer", "private": True}]}))
        self.assertEqual([(n["about"], n["text"]) for n in kept["notes"]],
                         [(HOUSEHOLD, "Sandra loves the Jazz Vibes playlist")])   # shared, and the private one dropped
        self.assertNotIn("Sandra,", self.prompts[0].split("Rules:")[0])           # only household offered

    def test_summaries_drop_sensitive_things(self):
        self.nb.heard("Alex", "my doctor said to rest", "Rest is good.")
        kept = self.nb.summarize(self.reply({"summary": "Alex talked about what his doctor said.",
                                             "notes": [{"about": "Alex", "text": "Alex's doctor visit was Monday"}]}))
        self.assertIsNone(kept["summary"])
        self.assertEqual(kept["notes"], [])

    def test_a_private_summary_is_only_for_its_one_person(self):
        self.nb.heard("Alex", "just between us, I'm planning a trip for Sandra's birthday", "Secret safe.")
        self.nb.summarize(self.reply({"summary": "Alex is planning a birthday trip for Sandra.", "private": True,
                                      "notes": []}))
        self.assertIn("birthday trip", self.m.prompt(Context("Alex", ["Alex"])))
        self.assertNotIn("birthday trip", self.m.prompt(Context("Sandra", ["Sandra"])))
        self.assertNotIn("birthday trip", self.m.prompt(Context(None, [])))

    def test_asked_only_keeps_no_conversation(self):
        with mock.patch.object(memory, "SUMMARIES", False):
            self.nb.heard("Alex", "I'm printing on Friday", "Amaze!")
            self.assertFalse(self.nb.due(now=10 ** 10))
            self.assertIn("only what someone asks you to remember", self.m.prompt(Context("Alex", ["Alex"])))
        self.assertIn("summaries of your talks", self.m.prompt(Context("Alex", ["Alex"])))

    def test_no_internet_loses_only_that_summary(self):
        self.nb.heard("Alex", "hello", "Hello!")

        def broken(prompt):
            raise ConnectionError("offline")
        self.assertEqual(self.nb.summarize(broken), {"summary": None, "notes": []})
        self.assertEqual(self.nb.turns, [])

    def test_nothing_worth_keeping(self):
        self.nb.heard("Alex", "what's 2 plus 2", "Four.")
        kept = self.nb.summarize(lambda p: '{"summary": "", "private": false, "notes": []}')
        self.assertEqual(kept, {"summary": None, "notes": []})
        self.assertEqual(self.m.summaries, [])


class Wiring(unittest.TestCase):
    def test_main_offers_the_ability_and_only_sure_speakers(self):
        from brain import main, who
        self.assertIs(main.ABILITIES["memory"], main.memory.ability)
        now = time.time()

        def sure(name, confidence, asked=now):
            asker = who.Asker()
            asker.last = who.Speaker(name, confidence, None, "", now, now)
            with mock.patch.object(who, "asker", asker):
                return main.sure_speaker(asked)
        self.assertEqual(sure("Sandra", 0.9), "Sandra")
        self.assertIsNone(sure("Sandra", 0.75))               # they only said so, or a likely voice
        self.assertIsNone(sure("Sandra", 0.9, now - 5))       # that was another question
        self.assertIsNone(sure("Sandra", 0.9, None))          # typed
        with mock.patch.object(main.people.recognizer, "hides", lambda n: n == "Sandra"):
            self.assertIsNone(sure("Sandra", 0.9))            # before the first hello: nobody


ROSTER = {"alex": {"name": "Alex", "relation": "", "home": True, "human": True},
          "sandra": {"name": "Sandra", "relation": "wife", "home": True, "human": False},
          "leo": {"name": "Leo", "relation": "uncle", "home": False, "human": False}}
REVEAL = 1798656780.0   # 2026-12-30 14:53 ET


class Profiles(Base):
    def setUp(self):
        super().setUp()
        self.m.seed(ROSTER, {"Sandra": (REVEAL, "at your first hello")})

    def test_everyone_in_the_settings_has_one_and_sandra_is_met(self):
        self.assertEqual({k: p["kind"] for k, p in self.m.profiles.items()},
                         {"alex": "owner", "sandra": "household", "leo": "family"})
        self.assertEqual(self.m.profile("Sandra")["first_met"], REVEAL)
        self.assertIsNone(self.m.profile("Leo")["first_met"])
        p = self.m.prompt(Context("Sandra", ["Sandra"]))
        self.assertIn("Sandra (Alex's wife): met you Wed Dec 30 2026 (at your first hello)", p)
        self.assertIn("Alex (your human)", p)
        self.assertIn("Leo (Alex's uncle), not met yet", p)
        self.assertIn("never treat someone here as new", p)

    def test_seeding_again_keeps_what_he_knows(self):
        self.m.talked("Leo", now=REVEAL + 100)
        self.m.seed(ROSTER, {"Sandra": (REVEAL + 999, "again")})
        again = Memory(self.folder)
        again.load()
        self.assertEqual(again.profile("Sandra")["first_met"], REVEAL)
        self.assertEqual(again.profile("Leo")["first_met"], REVEAL + 100)   # met the first time they talked
        self.assertEqual(again.profile("Leo")["last_talked"], REVEAL + 100)

    def test_likes_and_follow_ups_are_in_the_profile(self):
        self.say("Sandra", action="remember", fact="Sandra loves masala chai", kind="like")
        self.say("Sandra", action="remember", fact="Sandra's trip to Goa in January", kind="follow_up")
        p = self.m.prompt(Context("Sandra", ["Sandra"]))
        self.assertIn("likes: Sandra loves masala chai", p)
        self.assertIn("to ask about some time: Sandra's trip to Goa in January", p)
        self.assertEqual(p.count("masala chai"), 1)
        later = self.m.prompt(Context("Sandra", ["Sandra"]), now=self.m.notes[-1]["created"] + 15 * 86400)
        self.assertNotIn("Goa", later)   # old follow-ups drop out

    def test_a_guest_only_with_their_name_and_a_yes(self):
        self.assertIn("Nothing kept", self.say(None, [], action="meet", name="Priya", agreed=False))
        self.assertFalse(self.m.known("Priya"))
        self.assertIn("need their name", self.say(None, [], action="meet", name="", agreed=True))
        out = self.say(None, [], action="meet", name="priya", relation="Sandra's coworker", agreed=True)
        self.assertIn("remember Priya", out)
        self.assertEqual(self.m.profile("Priya")["kind"], "guest")
        self.assertIn("know Sandra already", self.say(None, [], action="meet", name="Sandra", agreed=True))
        p = self.m.prompt(Context(None, []))
        self.assertIn("Priya (a guest: Sandra's coworker)", p)
        self.assertIn("Never ask a child", p)

    def test_the_summary_is_told_who_has_a_profile(self):
        nb = Notebook(self.m)
        nb.heard("Alex", "my friend Joe came over", "Nice!")
        prompts = []
        nb.summarize(lambda pr: prompts.append(pr) or '{"summary": "", "notes": []}')
        self.assertIn("Nothing about visitors who aren't one of: Alex, Sandra, Leo", prompts[0])

    def test_a_like_from_a_summary(self):
        nb = Notebook(self.m)
        nb.heard("Alex", "I love jazz", "Amaze!")
        kept = nb.summarize(lambda pr: json.dumps({"summary": "", "notes": [
            {"about": "Alex", "text": "Alex loves jazz", "kind": "like"},
            {"about": "Alex", "text": "Alex has a desk robot", "kind": "fact, like or follow_up"}]}))
        self.assertEqual([n["kind"] for n in kept["notes"]], ["like", "fact"])

    def test_deleting_a_person(self):
        self.say("Sandra", action="remember", fact="Sandra loves masala chai", kind="like")
        self.m.add_summary("Sandra and Alex talked about tea.", ["Sandra", "Alex"])
        p, notes, summaries = self.m.delete_person("Sandra")
        self.assertEqual((p["name"], len(notes), len(summaries)), ("Sandra", 1, 1))
        self.assertFalse(self.m.known("Sandra"))
        self.m.seed(ROSTER)   # in the settings: an empty profile again at the next start
        self.assertTrue(self.m.known("Sandra"))
        self.assertIsNone(self.m.profile("Sandra")["first_met"])

    def test_the_dashboard_lists_people_with_their_face_and_voice(self):
        people = memory.people   # (the one memory.py uses, even after the launcher's tests load the brain afresh)
        with mock.patch.object(people, "PEOPLE_DIR", self.folder / "people"):
            folder = people._folder("Sandra")
            folder.mkdir(parents=True)
            (folder / "1.jpg").write_bytes(b"x")
            (folder / "voice.npz").write_bytes(b"x")
            st = {p["name"]: p for p in self.m.status()["people"]}
        self.assertEqual((st["Sandra"]["face_photos"], st["Sandra"]["voice"]), (1, True))
        self.assertEqual((st["Leo"]["face_photos"], st["Leo"]["voice"]), (0, False))


class MainProfiles(Base):
    def test_first_hello_counts_as_meeting_her(self):
        from brain import main
        with mock.patch.object(main.first_hello, "name", "Sandra"), mock.patch.object(main.first_hello, "done_at", REVEAL), \
                mock.patch.object(main.config, "FIRST_HELLO_GIFT", "Christmas"), \
                mock.patch.object(main.config, "HUMAN_NAME", "Alex"):
            met = main.first_meetings()
        self.assertEqual(met["Sandra"][0], REVEAL)
        self.assertIn("Alex's Christmas gift", met["Sandra"][1])
        with mock.patch.object(main.first_hello, "done_at", 0.0):
            self.assertEqual(main.first_meetings(), {})

    def test_deleting_a_guest_takes_their_voice_and_learned_face(self):
        from brain import main
        people = main.people
        with mock.patch.object(main.memory, "store", self.m), mock.patch.object(main.people, "PEOPLE_DIR", self.folder / "p"), \
                mock.patch.object(main.voices.recognizer.voices, "forget", return_value=True) as forget_voice:
            self.m.seed(ROSTER)
            self.m.meet("Priya", agreed=True)
            folder = people._folder("Priya")
            folder.mkdir(parents=True)
            (folder / people.LEARNED).write_bytes(b"x")
            (folder / "photo.jpg").write_bytes(b"x")
            (folder / "rocky-1.jpg").write_bytes(b"x")
            (folder / "auto-1.jpg").write_bytes(b"x")
            out = main.delete_person("Priya")
            self.assertEqual((out["voice"], out["face_learned"]), (True, True))
            self.assertEqual([f.name for f in folder.iterdir()], ["photo.jpg"])   # photos put there by hand stay
            forget_voice.assert_called_once_with("Priya")
            main.delete_person("Sandra")                                # someone in the settings: memories only
            forget_voice.assert_called_once()
            with self.assertRaises(ValueError):
                main.delete_person("Nobody")


class CarryingOver(Base):
    def test_old_notes_carry_over_with_a_backup_first(self):
        old = {"notes": [{"id": "a1", "text": "Alex likes jazz", "about": "Alex", "private": False,
                          "source": "told", "said_by": "Alex", "created": 1.0, "confirmed": 1.0}],
               "summaries": [{"id": "s1", "text": "Alex set up Rocky.", "people": ["Alex"], "about": None,
                              "private": False, "at": 2.0}]}
        (self.folder / memory.FILE).write_text(json.dumps(old))
        m = Memory(self.folder)
        m.load()
        m.seed(ROSTER, {"Sandra": (REVEAL, "at your first hello")})
        first = self.folder / "memory.before-profiles.json"
        self.assertEqual(json.loads(first.read_text()), old)                      # untouched copy, made first
        now = json.loads((self.folder / memory.FILE).read_text())
        self.assertEqual(now["notes"], old["notes"])                              # nothing lost or changed
        self.assertEqual(now["summaries"], old["summaries"])
        self.assertIn("alex", now["profiles"])
        self.assertIn("Alex likes jazz", m.prompt(Context("Alex", ["Alex"])))  # an old note has no kind: a fact
        m2 = Memory(self.folder)
        m2.load()                                                                 # next start: only the .bak changes
        self.assertEqual(json.loads(first.read_text()), old)
        self.assertIn("profiles", json.loads((self.folder / (memory.FILE + ".bak")).read_text()))


class VoiceGate(Base):
    def test_a_guest_teaches_a_voice_only_with_a_profile(self):
        import asyncio
        from brain import main
        said = []

        async def voice_say(key, name="", face="happy"):
            said.append((key, name))
        turn = mock.Mock(print=None, guess=main.voices.NO_GUESS)
        with mock.patch.object(main.memory, "store", self.m), mock.patch.object(main.memory, "ENABLED", True), \
                mock.patch.object(main, "voice_say", voice_say), mock.patch.object(main.lesson, "begin") as begin, \
                mock.patch.object(main.voices.recognizer.voices, "like", return_value=None), \
                mock.patch.object(main, "send_to_robot", mock.AsyncMock()), \
                mock.patch.object(main.asyncio, "create_task", lambda c: c.close()):
            asyncio.run(main.voice_learn("Priya", turn))
            self.assertEqual(said, [("guest", "Priya")])
            begin.assert_not_called()
            self.m.meet("Priya", agreed=True)
            asyncio.run(main.voice_learn("Priya", turn))
            self.assertEqual(said[-1], ("start", "Priya"))
            begin.assert_called_once()

    def test_his_ears_know_a_guests_name_once_they_have_a_profile(self):
        from brain import main
        with mock.patch.object(main.memory, "store", self.m), mock.patch.object(main.memory, "ENABLED", True), \
                mock.patch.object(main.people, "PEOPLE_DIR", self.folder / "people"):
            self.assertIsNone(main.voices.name_in("learn my voice i'm priya"))
            self.m.meet("Priya", agreed=True)
            self.assertEqual(main.voices.name_in("learn my voice i'm priya"), "Priya")


class RockysOwn(Base):
    def test_his_own_notes_are_kind_self_never_private_or_about_the_couple(self):
        result, n = self.m.add("I like the hum of the radiator at night", memory.ROCKY, source="study", kind="self",
                               reason="2027-01-02: mentioned it three times")
        self.assertEqual((result, n["kind"], n["reason"], n["was"]), ("kept", "self", "2027-01-02: mentioned it three times", []))
        self.assertEqual(self.m.add("a secret of mine", memory.ROCKY, private=True, kind="self")[0], "sensitive")
        self.assertEqual(self.m.add("their marriage seems happy", memory.ROCKY, kind="self")[0], "sensitive")
        self.assertEqual(self.m.add("the doctor visit went fine", memory.ROCKY, kind="self")[0], "sensitive")
        self.assertEqual(self.m.add("I like jazz", memory.ROCKY, kind="fact")[0], "empty")      # his are kind self
        self.assertEqual(self.m.add("Ann likes jazz", "Ann", kind="self")[0], "empty")          # and only his
        self.assertEqual([x["text"] for x in self.m.select(about=memory.ROCKY, kind="self")],
                         ["I like the hum of the radiator at night"])

    def test_a_changed_opinion_keeps_its_earlier_words(self):
        _, n = self.m.add("Jazz is too slow for me", memory.ROCKY, kind="self", reason="day 1")
        got = self.m.revise(n["id"], "Jazz grew on me: slow is good at night", "day 9: asked for it again")
        self.assertEqual(got["text"], "Jazz grew on me: slow is good at night")
        self.assertEqual([w["text"] for w in got["was"]], ["Jazz is too slow for me"])
        self.assertIsNone(self.m.revise(n["id"], "the money talk was boring", "x"))
        self.assertIsNone(self.m.revise("nope", "anything", "x"))
        _, other = self.m.add("Ann likes jazz", "Ann")
        self.assertIsNone(self.m.revise(other["id"], "Ann hates jazz", "x"))                  # only his own

    def test_who_he_has_become_comes_first_and_stays_short(self):
        for i in range(12):
            self.m.add(f"Opinion number {i} about the window light in the afternoon", memory.ROCKY, kind="self",
                       now=1000 + i)
        for i in range(300):
            self.m.add(f"household fact {i} about the printer and the desk and the shelves", HOUSEHOLD)
        p = self.m.prompt(Context(None, []))
        self.assertIn("Who you've become by living here", p)
        self.assertIn("Opinion number 11", p)
        self.assertNotIn("Opinion number 0 ", p)
        block = p.split("Who you've become")[1].split("\n- About")[0]
        self.assertLessEqual(block.count("Opinion number"), memory.PROMPT_SELF)
        self.assertNotIn("About rocky", p)

    def test_no_one_can_forget_his_by_voice_except_what_names_them(self):
        self.m.add("Ann's puns are the best in the house", memory.ROCKY, kind="self")
        self.m.add("Mornings here are quiet", memory.ROCKY, kind="self")
        self.assertNotIn("Mornings", self.say("Ann", action="list"))
        self.say("Ann", action="forget", everything=True)
        self.assertEqual([n["text"] for n in self.m.select(about=memory.ROCKY)], ["Mornings here are quiet"])

    def test_at_most_forty_of_his_own(self):
        for i in range(45):
            self.m.add(f"view {i} on the rain outside", memory.ROCKY, kind="self", now=1000 + i)
        mine = self.m.select(about=memory.ROCKY)
        self.assertEqual(len(mine), memory.SELF_MAX)
        self.assertEqual(mine[0]["text"], "view 5 on the rain outside")


class Snapshots(Base):
    def test_a_copy_each_day_and_only_fourteen_kept(self):
        self.m.add("Ann likes tea", "Ann")
        path = self.folder / memory.FILE
        for d in range(20):
            Memory._snapshot(path, path.read_text(), now=1798848000 + d * 86400)
        names = Memory(self.folder).snapshots()
        self.assertEqual(len(names), memory.SNAPSHOT_DAYS)
        self.assertIn("Ann likes tea", (self.folder / "snapshots" / names[-1]).read_text())

    def test_loading_keeps_todays_copy(self):
        self.m.add("Ann likes tea", "Ann")
        m = Memory(self.folder)
        m.load()
        self.assertEqual(len(m.snapshots()), 1)
        self.assertIn("snapshots", m.status())

    def _copies_text(self):
        base = self.folder
        files = sorted((base / "snapshots").glob("*.json")) + [base / (memory.FILE + ".bak")]
        return " ".join(f.read_text() for f in files if f.exists())

    def _day_old_copies(self):
        """Yesterday's copy and the start-up backup, both holding everything kept so far."""
        path = self.folder / memory.FILE
        Memory._snapshot(path, path.read_text(), now=time.time() - 86400)
        (self.folder / (memory.FILE + ".bak")).write_text(path.read_text())

    def test_forget_everything_leaves_nothing_in_the_copies(self):
        self.m.add("Ann likes tea", "Ann")
        self.m.add("Ben likes coffee", "Ben")
        self.m.add_summary("Ann talked about her trip.", ["Ann"])
        self.m.add("Ann's laugh makes the room warmer", memory.ROCKY, kind="self", reason="a good day")
        self._day_old_copies()
        self.m.forget("", "Ann", everything=True)
        left = self._copies_text()
        for gone in ("Ann likes tea", "her trip", "Ann's laugh"):
            self.assertNotIn(gone, left)
        self.assertIn("Ben likes coffee", left)

    def test_a_deleted_note_and_a_deleted_person_leave_the_copies(self):
        _, tea = self.m.add("Ann likes tea", "Ann")
        self.m.add("Ann likes rain", "Ann")
        self.m.meet("Ann", agreed=True)
        self._day_old_copies()
        self.assertTrue(self.m.delete(tea["id"]))
        self.assertNotIn("Ann likes tea", self._copies_text())
        self.assertIn("Ann likes rain", self._copies_text())
        self.m.delete_person("Ann")
        for f in [*(self.folder / "snapshots").glob("*.json"), self.folder / (memory.FILE + ".bak")]:
            data = json.loads(f.read_text())
            self.assertNotIn("ann", data.get("profiles") or {})
            self.assertFalse(data["notes"])

    def test_clear_removes_the_copies(self):
        self.m.add("Ann likes tea", "Ann")
        self._day_old_copies()
        self.m.clear()
        self.assertEqual((self.m.snapshots(), (self.folder / (memory.FILE + ".bak")).exists()), ([], False))


class Modes(unittest.TestCase):
    def test_full_by_default(self):
        self.assertEqual([memory.mode(v) for v in (None, "", "full", "on", "asked", " Asked ", "off", "0")],
                         ["full", "full", "full", "full", "asked", "asked", "off", "off"])


class Loop(unittest.TestCase):
    def test_a_failed_summary_doesnt_stop_the_loop(self):
        import asyncio
        from brain import main
        calls = {"n": 0}

        def boom(ask):
            calls["n"] += 1
            raise RuntimeError("Sandra said something private")
        real_sleep = asyncio.sleep
        sleeps = {"n": 0}

        async def sleep(_):
            sleeps["n"] += 1
            if calls["n"] >= 2 or sleeps["n"] > 10:   # (never hang the suite)
                raise asyncio.CancelledError
            await real_sleep(0)
        with mock.patch.object(main.asyncio, "sleep", sleep), mock.patch.object(main, "thinking", False), \
                mock.patch.object(main.memory.notebook, "due", lambda: True), \
                mock.patch.object(main.memory.notebook, "summarize", boom), mock.patch("builtins.print") as said:
            with self.assertRaises(asyncio.CancelledError):
                asyncio.run(main.memory_loop())
        self.assertEqual(calls["n"], 2)                       # it carried on after the first failure
        self.assertNotIn("Sandra", str(said.call_args_list))   # and no one's words in the log


if __name__ == "__main__":
    unittest.main()
