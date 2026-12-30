"""How many days until or since a date, counted here: left to count on his own, he said New Year was four days away on
December 30."""

from __future__ import annotations

import datetime

TOOL = {"type": "function", "function": {
    "name": "count_days",
    "description": "Count the days from today to a date, or since one, and get its day of the week. Always call it when "
                   "someone asks how many days or weeks until or since something, how long until a holiday or birthday, "
                   "or what weekday a date is; never work it out yourself, and say nothing before calling it. Never use "
                   "it when nobody asked. If you don't know the date, ask them for it instead of guessing.",
    "parameters": {"type": "object", "properties": {
        "month": {"type": "integer", "description": "1 to 12"},
        "day": {"type": "integer", "description": "1 to 31"},
        "year": {"type": "integer", "description": "only for one particular year, or a date in the past. Leave it out "
                                                   "for the next time that date comes round (New Year, a birthday)."},
    }, "required": ["month", "day"]}}}


def _next(month: int, day: int, today: datetime.date) -> datetime.date:
    for year in range(today.year, today.year + 9):    # February 29 can be 8 years off
        try:
            date = datetime.date(year, month, day)
        except ValueError:
            continue
        if date >= today:
            return date
    raise ValueError("no such date")


def count(args: dict, today: datetime.date | None = None) -> str:
    """The ability: the count, in words he can say as they are."""
    today = today or datetime.date.today()
    try:
        month, day = int(args["month"]), int(args["day"])
        date = datetime.date(int(args["year"]), month, day) if args.get("year") else _next(month, day, today)
    except (KeyError, TypeError, ValueError, OverflowError):
        return "That is not a real date. Ask them which date they mean. Do not guess a count."
    name = f"{date:%A, %B} {date.day}, {date.year}"
    n = (date - today).days
    if n == 0:
        return f"{name} is today."
    size = f"{abs(n)} day{'' if abs(n) == 1 else 's'}"
    if abs(n) >= 14:
        weeks, rest = divmod(abs(n), 7)
        size += f" ({weeks} weeks" + (f" and {rest} day{'' if rest == 1 else 's'})" if rest else ")")
    return f"{name} is {size} from today." if n > 0 else f"{name} was {size} ago."
