"""Which questions take a camera picture (main.wants_camera): questions about seeing, not everyday words."""

import unittest
from unittest import mock

from brain import online
from brain.main import wants_camera


class CameraWordsTests(unittest.TestCase):
    def test_about_seeing(self):
        for q in ["What do you see?", "Hey Rocky, what can you see right now?", "Tell me what you see.",
                  "What am I holding?", "Rocky, look at this.", "Take a look at my desk.", "How do I look?",
                  "Who is that behind me?", "What color is this?", "Can you read the whiteboard?",
                  "What's on my screen?", "Do you notice anything different?", "How many fingers am I holding up?",
                  "Describe what's in front of you.", "What is this?", "Rocky, what's this?", "Do you like my outfit?",
                  "Is my hair okay?", "What's behind me?", "What do you think of this?", "Is anyone here?"]:
            self.assertTrue(wants_camera(q), q)

    def test_looking_at_things_to_buy_is_online(self):
        for q in ["Look at three quiet air purifiers on this $200.", "Rocky, look at flights to Denver in May",
                  "Can you take a look at the best headphones under 100 dollars?", "Look at four good robot vacuums",
                  "Look at reviews of this one online", "Look at my shirt's price on Amazon"]:
            self.assertTrue(online.looks_online(q), q)
            self.assertFalse(wants_camera(q.replace("my shirt", "the shirt")), q)
        for q in ["Look at this $200 lamp", "Look at the three boxes on my desk", "Look at me", "Look at my three plants",
                  "Look at these tickets", "Look at the door", "Look at the tickets on the kitchen table", "Look at the cat",
                  "Look up, Rocky", "Look at three books on the shelf"]:
            self.assertFalse(online.looks_online(q), q)
        self.assertTrue(wants_camera("Look at two options and tell me what am I holding"))
        with mock.patch.object(online, "available", return_value=True):
            self.assertIn("go_online", online.hint("look at three air purifiers under $200"))
            self.assertEqual(online.hint("look at this"), "")

    def test_everyday_words_are_not(self):
        for q in ["Who is Grace?", "How many legs does a spider have?", "See you later, Rocky.",
                  "Let me see, what was I saying?", "Look, I had a rough day.", "I'm watching a movie tonight.",
                  "What is the view like on Erid?", "Who's your best friend?", "Can you notice a pattern here?",
                  "What is a weekend?", "What do you think about that?", "I'm looking at a new job.",
                  "Who made this song?", "That is adorable.", "Is anyone coming over?"]:
            self.assertFalse(wants_camera(q), q)


if __name__ == "__main__":
    unittest.main()
