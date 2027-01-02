"""What counts as telling him where to turn (directions.py). The turning itself: test_finder.py."""

import unittest

from brain.directions import Direction as D, parse


class DirectionsTests(unittest.TestCase):
    def test_what_he_is_told(self):
        for said, want in (
                ("Turn left.", D("side", -1)), ("Rocky, turn to your left!", D("side", -1)), ("Look to my left.", D("side", 1)),
                ("Can you turn your head to the right, please?", D("side", 1)), ("Turn all the way to the left.", D("side", -1, "all")),
                ("Look right a little bit.", D("side", 1, "bit")), ("Turn left 30 degrees.", D("side", -1, 30.0)),
                ("Turn ninety degrees to the right", D("side", 1, 90.0)), ("Rocky turned all the way.", D("side", 0, "all")),
                ("Turn around.", D("behind")), ("Look behind you.", D("behind")), ("Turn all the way around.", D("behind")),
                ("Look up.", D("tilt", 1)), ("Head down a bit.", D("tilt", -1, "bit")), ("Look straight ahead.", D("ahead")),
                ("I'm on your left!", D("search", -1)), ("We're over to your right.", D("search", 1)),
                ("To your left.", D("side", -1, bare=True)), ("A bit more.", D("side", 0, "bit", True))):
            self.assertEqual(parse(said), want, said)

    def test_what_they_are_often_taken_for(self):
        for said, want in (("Turned left.", D("side", -1)), ("Look lift.", D("side", -1)), ("Torn right", D("side", 1)),
                           ("Turn write", D("side", 1)), ("Turn a round.", D("behind"))):
            self.assertEqual(parse(said), want, said)

    def test_other_talk_is_left_alone(self):
        for said in ("Turn it up.", "Turn down.", "Turn off.", "Turn left at the light.", "What's on your left?", "All right.",
                     "That's right.", "Right now.", "Let it go.", "Go ahead.", "Write.", "Bright.", "Look around.", "Look at me.",
                     "Look right at me.", "Turn around the picture.", "It's on the left.", "Look up the weather.", "Move on.", "", "Rocky"):
            self.assertIsNone(parse(said), said)


if __name__ == "__main__":
    unittest.main()
