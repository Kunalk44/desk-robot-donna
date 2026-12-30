"""Which way someone's head is, from the part of them in the picture. No model."""

import unittest

from brain.bodies import Bodies, head_from

W, H = 480, 640


class HeadTests(unittest.TestCase):
    def test_waist_only_is_up(self):
        across, up = head_from((120, 0, 260, 640), W, H)
        self.assertAlmostEqual(across, 0, delta=3)
        self.assertGreater(up, 30)

    def test_an_arm_at_the_side_is_that_way(self):
        self.assertLess(head_from((0, 250, 90, 300), W, H)[0], -30)
        self.assertGreater(head_from((400, 250, 80, 300), W, H)[0], 30)
        self.assertGreater(head_from((400, 250, 80, 300), W, H)[1], 10)      # and higher than the arm

    def test_a_shoulder_in_the_corner_is_both(self):
        across, up = head_from((380, 0, 100, 640), W, H)
        self.assertGreater(across, 30)
        self.assertGreater(up, 30)

    def test_all_in_view_is_the_top_of_them(self):
        across, up = head_from((300, 200, 120, 400), W, H)
        self.assertAlmostEqual(across, 19, delta=3)
        self.assertAlmostEqual(up, 10, delta=4)

    def test_close_up_across_the_whole_picture(self):
        across, up = head_from((0, 0, 480, 640), W, H)
        self.assertAlmostEqual(across, 0, delta=1)
        self.assertGreater(up, 30)

    def test_nothing_before_the_model_is_there(self):
        self.assertEqual(Bodies().people(None), [])


if __name__ == "__main__":
    unittest.main()
