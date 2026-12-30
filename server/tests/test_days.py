"""Counting days (brain/days.py): done by code, for the next time a date comes round or for one particular year."""

import datetime
import unittest

from brain import days, main, personality

TODAY = datetime.date(2026, 12, 30)


class DaysTests(unittest.TestCase):
    def count(self, month, day, year=None, today=TODAY):
        return days.count({"month": month, "day": day, **({"year": year} if year else {})}, today)

    def test_until(self):
        self.assertEqual(self.count(1, 1), "Friday, January 1, 2027 is 2 days from today.")
        self.assertEqual(self.count(12, 31), "Thursday, December 31, 2026 is 1 day from today.")
        self.assertEqual(self.count(12, 30), "Wednesday, December 30, 2026 is today.")
        self.assertIn("2027 is 364 days (52 weeks) from today", self.count(12, 29))
        self.assertIn("2027 is 15 days (2 weeks and 1 day) from today", self.count(1, 14))
        self.assertIn("2027 is 14 days (2 weeks) from today", self.count(1, 13))

    def test_since(self):
        self.assertEqual(self.count(12, 25, 2026), "Friday, December 25, 2026 was 5 days ago.")

    def test_leap_day(self):
        self.assertIn("Tuesday, February 29, 2028", self.count(2, 29))

    def test_not_a_date(self):
        for args in ({}, {"month": 2, "day": 30}, {"month": "May", "day": 1}, {"month": 1, "day": 1, "year": 10 ** 30}):
            self.assertIn("not a real date", days.count(args, TODAY))

    def test_he_has_it_and_is_told_to_use_it(self):
        self.assertIn("from today", main.ABILITIES["count_days"]({"month": 1, "day": 2, "year": 9999})[0])
        self.assertIn("count_days", personality.SYSTEM_PROMPT)


if __name__ == "__main__":
    unittest.main()
