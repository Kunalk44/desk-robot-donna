""""Turn on cozy mode", written down as something else, and never the opposite of what was asked."""

import asyncio
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from brain import devices, home, main, phrases


class MisheardTests(unittest.TestCase):
    def test_cozy_mode_as_it_was_really_written_down(self) -> None:
        for said in ("Rocky, turn on closing mode.", "Rocky, turn on Cosney mode", "Rocky, turn on call.", "Hey Rocky, turn on cosy mode!",
                     "Rocky turns on cozy mold.", "rocky, turn on cozy"):
            self.assertRegex(phrases.fix(said), r"(?i)rocky,? turn on cozy mode\.$", said)
        self.assertEqual(phrases.fix("Closing mode, please."), "Turn on cozy mode please.")
        self.assertEqual(phrases.fix("Turn on closing mode"), "Turn on cozy mode.")

    def test_a_name_of_the_household_in_its_place(self) -> None:
        names = phrases.config._STT_NAMES
        if names:
            self.assertEqual(phrases.fix(f"Rocky turn on {names[0]}."), "Rocky turn on cozy mode.")
            self.assertEqual(phrases.fix(f"Call {names[0]}."), f"Call {names[0]}.")

    def test_everything_else_stays(self) -> None:
        for said in ("The store is closing more", "Rocky, closing time.", "Rocky, turn on focus mode.", "Turn on the lights.", "Turn off closing mode",
                     "Call Sam.", "Rocky, turn on cozy mode.", "Rocky, turn on movie mode", "I like a cozy mood in winter.", "Turn on cool mode",
                     "Rocky, turn off everything.", "What is closing mode?", "रॉकी, लाइट बंद करो", ""):
            self.assertEqual(phrases.fix(said), said)


class NeverOffTests(unittest.TestCase):
    """2027-01-01, 18:11: "turn on closing mode" switched the lights and the heating off."""

    def setUp(self) -> None:
        self.home = home.Home(mock.Mock(), mock.Mock(), sonos=mock.Mock(), nearby=mock.Mock(), tv=mock.Mock())
        self.home.off = mock.Mock(return_value=home.Result({"lights": "the lights are off"}, [], []))
        self.home.cozy = mock.Mock(return_value=home.Result({"lights": "the lights are cozy"}, [], []))

    def ask(self, said: str, action: str = "off") -> str:
        self.home.new_turn(True, said=said)
        return self.home.ability({"action": action})[1]

    def test_turn_on_never_switches_off(self) -> None:
        for said in ("Rocky, turn on closing mode.", "Turn on the closing", "Put the whatever on"):
            self.assertEqual(self.ask(said), home.LINES["on"])
        self.home.off.assert_not_called()

    def test_nor_does_what_comes_right_after(self) -> None:
        self.ask("Turn on closing mode")
        self.assertEqual(self.ask("Yes."), home.LINES["on"])
        self.home.off.assert_not_called()
        with mock.patch.object(home.time, "monotonic", return_value=home.time.monotonic() + home.ON_S + 1):
            self.ask("Yes.")
        self.home.off.assert_called_once()

    def test_the_model_may_still_do_the_right_thing_then(self) -> None:
        self.ask("Turn on closing mode")
        self.home.ability({"action": "cozy"})
        self.home.cozy.assert_called_once()

    def test_asked_for_off_it_goes_off(self) -> None:
        self.ask("Turn on the lights")
        for n, said in enumerate(("Turn everything off.", "Good night.", "We're leaving, kill the lights", "लाइट बंद करो",
                                  "Turn on the lamp and turn the rest off"), 1):
            self.ask(said)
            self.assertEqual(self.home.off.call_count, n, said)

    def test_one_light_neither(self) -> None:
        d = devices.Devices(self.home)
        self.home.new_turn(True, said="turn on the floor lamp")
        self.assertEqual(d.ability({"changes": [{"device": "floor lamp", "power": "off"}]})[1], home.LINES["on"])


class LearningTests(unittest.TestCase):
    def setUp(self) -> None:
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.file = Path(self.folder.name) / "phrases.local.json"
        self.known = phrases.Phrases(self.file)

    def test_he_asks_until_he_has_it(self) -> None:
        lesson = phrases.Lesson()
        lesson.begin("cozy mode", "Alex")
        said = ["Rocky, turn on causey boat.", "Turn on causey boat", "Tomorrow it will rain in the north.", "Causey boat.", "Turn on causey boat", "Cozy mode"]
        self.assertEqual([lesson.hear(t, self.known) for t in said], ["next", "next", "odd", "next", "next", "done"])
        again = phrases.Phrases(self.file)                  # after a restart
        self.assertEqual(again.fix("Rocky, turn on causey boat."), "Rocky, turn on cozy mode")
        self.assertEqual(again.fix("The causey boat is red."), "The causey boat is red.")
        self.assertTrue(again.forget("cozy mode"))
        self.assertEqual(phrases.Phrases(self.file).learned, {})

    def test_what_means_something_itself_is_never_learned(self) -> None:
        lesson = phrases.Lesson()
        lesson.begin("good night", "")
        for said in ("Good morning.", "Turn on the lights.", "Yes."):
            self.assertEqual(lesson.hear(said, self.known), "odd", said)
        self.assertEqual(self.known.learned, {})

    def test_asking_for_it(self) -> None:
        for said, want in (("learn how i say cozy mode", ("learn", "cozy mode")), ("learn how i say closing mode", ("learn", "cozy mode")),
                           ("forget how i say good night", ("forget", "good night")), ("learn my voice", None),
                           ("remember the word apple", None), ("remember my face", None)):
            self.assertEqual(phrases.asked(said), want, said)

    def test_corrections(self) -> None:
        for said, before, want in (("No, I said lamp on.", "live on", "lamp on"), ("I said turn on cozy mode", "turn on closing mode", "turn on cozy mode"),
                                   ("I said that to her.", "hello", None), ("No.", "hello", None), ("No, I said no.", "hello", None)):
            self.assertEqual(phrases.correction(said, before), want, said)
        self.assertTrue(self.known.correct("Rocky, turn on causey boat", "turn on cozy mode"))
        self.assertFalse(self.known.correct("Rocky, lamp on", "lamp off"))       # (not a phrase: the next "lamp on" is one)
        self.assertEqual(self.known.fix("turn on causey boat"), "turn on cozy mode")


class TalkTests(unittest.TestCase):
    def test_a_correction_is_carried_out(self) -> None:
        with mock.patch.object(main, "_last_question", ("live on", 100.0)), mock.patch.object(main.phrases.phrases, "add"), mock.patch("builtins.print"):
            self.assertEqual(main.corrected("No, I said lamp on.", 110.0), "lamp on")
            self.assertIsNone(main.corrected("No, I said lamp on.", 200.0))

    def test_a_lesson(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            known, said = phrases.Phrases(Path(folder) / "p.json"), []

            async def say(line):
                said.append(line)

            async def go():
                await main.phrase_talk("learn how i say cozy mode", 1.0)
                for t in ("Causey boat", "It will rain tomorrow in the north", "A show goes on and on", "Causey boat", "Causey boat", "Causey boat", "Cozy mode"):
                    await main.phrase_heard(t)
            with mock.patch.multiple(main, say=say, wake_up=mock.AsyncMock(), send_to_robot=mock.AsyncMock(), voice_turn=mock.AsyncMock(return_value=None),
                                     awake_until=0.0), mock.patch.object(phrases, "phrases", known), mock.patch("builtins.print"):
                asyncio.run(go())
            self.assertIn("cozy mode", said[0])
            self.assertEqual(len(said), 1 + 4 + 1 + 1)           # (the show gets one answer, not two)
            self.assertEqual(said[-1], main.personality.PHRASE_LINES["done"].format(phrase="cozy mode"))
            self.assertFalse(main.phrase_lesson.active)


if __name__ == "__main__":
    unittest.main()
