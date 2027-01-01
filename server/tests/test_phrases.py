""""Turn on cozy mode", written down as something else, and never the opposite of what was asked."""

import unittest
from unittest import mock

from brain import devices, home, phrases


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


if __name__ == "__main__":
    unittest.main()
