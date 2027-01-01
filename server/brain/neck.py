"""Did the head really turn? The camera rides on it, so the room in the picture says.

The servos don't report back: after `pan 40` the brain only assumes the head is at 40. With a loose gear it stops short,
and with a stuck one it doesn't move at all while everything that aims (following a face, looking for who's talking)
goes on from an angle that isn't true. turned() compares a picture from before a move with one from after it and gives
the degrees the head really turned.

measure() is a check to run with someone watching him: small turns and back (dashboard API: POST /api/neck_check,
{"reach": 20}), then a report of how far each one really went, how much play the neck has, and the camera's field of
view, which following a face depends on (config.TRACK_HFOV / TRACK_VFOV).
"""

from __future__ import annotations

import asyncio
import math
from collections.abc import Awaitable, Callable

import numpy as np

from . import config

MIN_MATCHES = 14      # this many details of the room must agree on the turn ...
AGREE_DEG = 2.5       # ... to within this
STUCK_FROM = 20.0     # deg: only turns at least this big say whether the neck works (small ones vanish in its play)
FOVS = np.arange(40.0, 121.0, 1.0)


def pan_fov() -> float:
    """Degrees the picture spans side to side. Turned 90 degrees (CAMERA_ROTATE), that's the sensor's short side."""
    return config.TRACK_VFOV if config.CAMERA_ROTATE % 180 else config.TRACK_HFOV


def tilt_fov() -> float:
    return config.TRACK_HFOV if config.CAMERA_ROTATE % 180 else config.TRACK_VFOV


def bearing(x, width: float, fov: float):
    """Degrees off the middle of the picture (+ = right) for a pixel column (or row: + = down)."""
    return np.degrees(np.arctan((np.asarray(x, float) / (width / 2) - 1) * math.tan(math.radians(fov / 2))))


def match(before, after) -> tuple[np.ndarray, np.ndarray, int] | None:
    """The same details of the room in two grayscale pictures: their columns in each, and the picture's width."""
    m = _match(before, after)
    return None if m is None else (m[0][:, 0], m[1][:, 0], before.shape[1])


def _match(before, after) -> tuple[np.ndarray, np.ndarray] | None:
    import cv2
    if before is None or after is None or before.shape != after.shape:
        return None
    orb = cv2.ORB_create(900, fastThreshold=10)
    ka, da = orb.detectAndCompute(before, None)
    kb, db = orb.detectAndCompute(after, None)
    if da is None or db is None:
        return None
    found = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(da, db)
    if len(found) < MIN_MATCHES:
        return None
    return np.array([ka[m.queryIdx].pt for m in found]), np.array([kb[m.trainIdx].pt for m in found])


def _agreed(turns: np.ndarray) -> float | None:
    """The turn most details agree on (people moving about and wrong matches don't)."""
    votes = (np.abs(turns[:, None] - turns[None, :]) <= AGREE_DEG).sum(axis=0)
    best = int(votes.argmax())
    if votes[best] < max(MIN_MATCHES, 0.15 * len(turns)):
        return None
    return float(np.median(turns[np.abs(turns - turns[best]) <= AGREE_DEG]))


def turned(before, after, fov: float | None = None) -> float | None:
    """How far the head turned between two grayscale pictures (deg, + = his right), or None if they don't tell: too
    dark, too plain, or too little in common (past about 45 degrees they hardly overlap)."""
    m = moved(before, after, fov)
    return None if m is None else m[0]


def moved(before, after, fov: float | None = None) -> tuple[float, float] | None:
    """How far it turned and how far it tilted (+ = up), as in turned()."""
    m = _match(before, after)
    if m is None:
        return None
    (a, b), (h, w) = m, before.shape
    fov = fov or pan_fov()
    turns = bearing(a[:, 0], w, fov) - bearing(b[:, 0], w, fov)
    turn = _agreed(turns)
    if turn is None:
        return None
    # The few details that match can be on him (the edge of his dome, a smudge) or chance. So check the whole
    # picture: turned by that much, does the one from before look like the one from after?
    f = w / 2 / math.tan(math.radians(fov / 2))
    agree = np.abs(turns - turn) <= AGREE_DEG
    up = math.radians(float(np.median(np.degrees(np.arctan((b[agree, 1] - h / 2) / f))
                                      - np.degrees(np.arctan((a[agree, 1] - h / 2) / f)))))
    if not _looks_turned(before, after, math.radians(turn), up, f):
        return None
    return turn * config.TRACK_PAN_SIGN, math.degrees(up) * config.TRACK_TILT_SIGN


def _looks_turned(before, after, right: float, up: float, f: float) -> bool:
    import cv2
    h, w = before.shape
    k = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]])
    pan = np.array([[math.cos(right), 0, -math.sin(right)], [0, 1, 0], [math.sin(right), 0, math.cos(right)]])
    tilt = np.array([[1, 0, 0], [0, math.cos(up), math.sin(up)], [0, -math.sin(up), math.cos(up)]])
    warp = k @ tilt @ pan @ np.linalg.inv(k)
    seen = cv2.warpPerspective(np.full(before.shape, 255, np.uint8), warp, (w, h)) > 250
    inner = np.zeros(before.shape, bool)
    inner[h // 10:h * 9 // 10, w // 10:w * 9 // 10] = True      # (not his own edges)
    seen &= inner
    if seen.mean() < 0.12:
        return False
    a = cv2.GaussianBlur(cv2.warpPerspective(before, warp, (w, h)), (0, 0), 5)
    return _like(a[seen], cv2.GaussianBlur(after, (0, 0), 5)[seen]) > 0.6


def _like(a, b) -> float:
    a, b = a.astype(np.float32) - a.mean(), b.astype(np.float32) - b.mean()
    size = math.sqrt(float((a * a).sum()) * float((b * b).sum()))
    return float((a * b).sum()) / size if size > 0 else 0.0


SAME = 0.90          # two pictures this much alike were taken with the head pointing the same way
PLAIN = 5.0          # less light and shade than this: too dark or bare to compare
DETAIL = 1.5         # ... and less fine detail than this
SAME_DETAIL = 0.75   # the details have to be alike too


def same(a, b) -> bool | None:
    """Do two grayscale pictures show the same view? None if there's too little in them to say. Light and shade alone
    don't count: a plain wall looks alike wherever he points, and the dark edge of his lens is always there."""
    import cv2
    if a is None or b is None or a.shape != b.shape:
        return None
    h, w = a.shape
    room = _room(a) & _room(b)
    room = room[13:-13, 10:-10]
    a, b = (cv2.GaussianBlur(cv2.resize(p, (96, 128), interpolation=cv2.INTER_AREA), (0, 0), 1.0)[13:-13, 10:-10]
            for p in (a, b))
    if room.mean() < 0.2 or min(a[room].std(), b[room].std()) < PLAIN:
        return None
    if _like(a[room], b[room]) < SAME:
        return False
    a, b = (p.astype(np.float32) - cv2.GaussianBlur(p.astype(np.float32), (0, 0), 5.0) for p in (a, b))
    a, b = a[room], b[room]
    if max(a.std(), b.std()) < DETAIL:
        return None
    return _like(a, b) >= SAME_DETAIL


def _room(img) -> np.ndarray:
    """Which parts of a picture (at 96 x 128) show the room: not the dark round edge of the lens in its corners."""
    import cv2
    small = cv2.GaussianBlur(cv2.resize(img, (96, 128), interpolation=cv2.INTER_AREA), (0, 0), 1.5)
    dark = (small < 0.45 * np.median(small)).astype(np.uint8)
    _, parts = cv2.connectedComponents(dark)
    corners = {int(parts[y, x]) for y in (0, -1) for x in (0, -1) if dark[y, x]}
    edge = np.isin(parts, list(corners)).astype(np.uint8)
    return cv2.dilate(edge, np.ones((9, 9), np.uint8)) == 0


CLEAR_MATCHES = 20    # moved_clearly(): at least this many details agree ...
CLEAR_SHARE = 0.3     # ... and this share of all that seem to match ...
CLEAR_CELLS = 4       # ... in this many different parts of the picture (of 48)


def moved_clearly(before, after, people=()) -> tuple[float, float] | None:
    """Like moved(), to say that the neck failed: only what the room itself shows without a doubt. people: boxes to leave
    out (someone in both pictures, or walking through). None: it can't tell."""
    import cv2
    if before is None or after is None or before.shape != after.shape:
        return None
    h, w = before.shape
    room = cv2.resize((_room(before) & _room(after)).astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) * 255
    room[:h // 25] = room[-(h // 25):] = 0
    room[:, :w // 25] = room[:, -(w // 25):] = 0
    for x, y, pw, ph in people:
        room[max(0, y - ph // 10):y + ph + ph // 10, max(0, x - pw // 6):x + pw + pw // 6] = 0
    orb = cv2.ORB_create(900, fastThreshold=10)
    (ka, da), (kb, db) = (orb.detectAndCompute(cv2.GaussianBlur(p, (0, 0), 1.0), room) for p in (before, after))
    if da is None or db is None:
        return None
    found = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(da, db)
    if len(found) < CLEAR_MATCHES:
        return None
    a, b = np.array([ka[m.queryIdx].pt for m in found]), np.array([kb[m.trainIdx].pt for m in found])
    turns = bearing(a[:, 0], w, pan_fov()) - bearing(b[:, 0], w, pan_fov())
    turn = _agreed(turns)
    if turn is None:
        return None
    agree = np.abs(turns - turn) <= AGREE_DEG
    ups = bearing(b[agree, 1], h, tilt_fov()) - bearing(a[agree, 1], h, tilt_fov())
    up = float(np.median(ups))
    sure = np.abs(ups - up) <= AGREE_DEG + 1.0
    cells = {(int(x * 6 / w), int(y * 8 / h)) for x, y in a[agree][sure]}
    if sure.sum() < max(CLEAR_MATCHES, CLEAR_SHARE * len(found)) or len(cells) < CLEAR_CELLS:
        return None
    return turn * config.TRACK_PAN_SIGN, up * config.TRACK_TILT_SIGN


RICH = 150            # elsewhere(): a picture with at least this many details ...
RICH_CELLS = 12       # ... in this many parts of it (of 48) would be known again


def elsewhere(before, after) -> bool:
    """Do two pictures surely show different parts of the room? Both are full of details, and hardly any of them is where it
    was. (Not alike isn't enough: lights that fade, or one that goes out, change every picture.)"""
    import cv2
    if before is None or after is None or before.shape != after.shape:
        return False
    h, w = before.shape
    room = cv2.resize((_room(before) & _room(after)).astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) * 255
    room[:h // 25] = room[-(h // 25):] = 0
    room[:, :w // 25] = room[:, -(w // 25):] = 0
    orb = cv2.ORB_create(900, fastThreshold=10)
    (ka, da), (kb, db) = (orb.detectAndCompute(cv2.GaussianBlur(p, (0, 0), 1.0), room) for p in (before, after))
    for keys in (ka, kb):
        if len(keys) < RICH or len({(int(k.pt[0] * 6 / w), int(k.pt[1] * 8 / h)) for k in keys}) < RICH_CELLS:
            return False
    found = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(da, db)
    near = w * 3 / pan_fov()                   # (about 3 deg)
    stayed = sum(math.dist(ka[m.queryIdx].pt, kb[m.trainIdx].pt) < near for m in found)
    return stayed < CLEAR_MATCHES / 2


MARKS = 300           # landmarks(): this many details of a picture at most


def landmarks(img, people=()) -> tuple[np.ndarray, np.ndarray] | None:
    """The details of a picture by which he knows this view again: where each is (degrees from the middle, and its place in
    the picture), and its code. No picture can be made from it. None: hardly any."""
    import cv2
    h, w = img.shape
    room = cv2.resize(_room(img).astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) * 255
    room[:h // 25] = room[-(h // 25):] = 0
    room[:, :w // 25] = room[:, -(w // 25):] = 0
    for x, y, pw, ph in people:
        room[max(0, y):max(0, y + ph), max(0, x):max(0, x + pw)] = 0
    keys, codes = cv2.ORB_create(MARKS, fastThreshold=10).detectAndCompute(cv2.GaussianBlur(img, (0, 0), 1.0), room)
    if codes is None or len(keys) < 2 * CLEAR_MATCHES:
        return None
    at = np.array([k.pt for k in keys], np.float32)
    return np.stack([bearing(at[:, 0], w, pan_fov()), bearing(at[:, 1], h, tilt_fov()),
                     at[:, 0] * 6 // w, at[:, 1] * 8 // h], axis=1).astype(np.float32), codes


def shift(before, after) -> tuple[float, float] | None:
    """How far the head turned and tilted between two landmarks(), as moved_clearly() does for pictures."""
    import cv2
    (a, da), (b, db) = before, after
    found = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(da, db)
    if len(found) < CLEAR_MATCHES:
        return None
    a, b = a[[m.queryIdx for m in found]], b[[m.trainIdx for m in found]]
    turn = _agreed(a[:, 0] - b[:, 0])
    if turn is None:
        return None
    agree = np.abs(a[:, 0] - b[:, 0] - turn) <= AGREE_DEG
    ups = (b[:, 1] - a[:, 1])[agree]
    up = float(np.median(ups))
    sure = np.abs(ups - up) <= AGREE_DEG + 1.0
    if sure.sum() < max(CLEAR_MATCHES, CLEAR_SHARE * len(found)) or len({tuple(c) for c in a[agree][sure][:, 2:]}) < CLEAR_CELLS:
        return None
    return turn * config.TRACK_PAN_SIGN, up * config.TRACK_TILT_SIGN


def stuck(expected: float, real: float | None) -> bool:
    """A turn that clearly fell short: more than the neck's play explains. Not known (None) isn't stuck."""
    if real is None or abs(expected) < STUCK_FROM:
        return False
    return real * math.copysign(1, expected) < 0.75 * abs(expected) - 8.0


def fit_fov(pairs: list[tuple[tuple[np.ndarray, np.ndarray, int], float]]) -> float | None:
    """The field of view with which turns of a known size come out that size."""
    best = None
    for fov in FOVS:
        errors = []
        for (xa, xb, width), size in pairs:
            t = _agreed((bearing(xa, width, fov) - bearing(xb, width, fov)) * config.TRACK_PAN_SIGN)
            if t is None:
                break
            errors.append(abs(t - size))
        if len(errors) == len(pairs) and pairs and (best is None or np.mean(errors) < best[0]):
            best = (float(np.mean(errors)), float(fov))
    return best[1] if best else None


TILT_STEP = 15.0          # each time out goes this much further than the last ...
TILT_STAGE = 30.0         # ... in moves of at most this much, so that the pictures overlap
LOOK_AGAIN_S = 2.5        # before the second look (at level the servo has let go by then: config.TILT_AGAIN_S)
LEVEL_DEG = 6.0           # this close to where it was is back


async def measure_tilt(go: Callable[[float], Awaitable[object]], down: float = 30.0, up: float = 30.0,
                       rest: Callable[[float], Awaitable[None]] = asyncio.sleep) -> dict:
    """Tilt out and back to level, a step further each time, first down and then up. go(tilt) works like measure()'s
    go(pan). On the way out each move has to go at least halfway; the way back is one move (high up, small ones get
    lost in the play), and the picture has to be the one from the start again. Stops at the first that fails, or that
    the pictures don't show, but looks twice first: someone moving close to him upsets a picture. ok: all of it worked.
    moved: False only if he clearly didn't move. again: times he came back only at the second "level". down, up: the furthest he went and came back from."""
    steps: list[dict] = []
    result = {"ok": False, "steps": steps, "down": 0.0, "up": 0.0, "again": 0}

    def step(at: float, to: float, m) -> None:
        steps.append({"from": round(at, 1), "to": round(to, 1), "turned": None if m is None else round(m[1], 1)})

    level = await go(0.0)
    for side, sign, far in (("down", -1, down), ("up", 1, up)):
        n = max(1, math.ceil(far / TILT_STEP - 1e-6))
        for out in (sign * far * i / n for i in range(1, n + 1)):
            stages = math.ceil(abs(out) / TILT_STAGE - 1e-6)
            last, at = level, 0.0
            for tilt in (out * i / stages for i in range(1, stages + 1)):
                picture = await go(round(tilt, 1))
                m = moved(last, picture)
                if m is None or m[1] / (tilt - at) < 0.5:
                    await rest(LOOK_AGAIN_S)
                    picture = await go(round(tilt, 1))
                    m = moved(last, picture)
                step(at, tilt, m)
                if m is None or m[1] / (tilt - at) < 0.5:
                    result.update(moved=None if m is None else False,
                                  why="the pictures don't tell" if m is None else "it didn't tilt as far as told")
                    return result
                last, at = picture, tilt
            back = await go(0.0)
            m = moved(level, back)
            if m is None or abs(m[1]) > LEVEL_DEG:
                await rest(LOOK_AGAIN_S)
                back = await go(0.0)
                first, m = m, moved(level, back)
                result["again"] += first is not None and m is not None and abs(m[1]) <= LEVEL_DEG
            step(at, 0.0, None if m is None else (m[0], m[1] - at))
            if m is None or abs(m[1]) > LEVEL_DEG:
                stayed = moved(last, back)
                stuck = stayed is not None and abs(stayed[1]) < abs(at) / 2      # (still as it was out there)
                result.update(moved=False if stuck else None,
                              why=f"it didn't come all the way back from {at:+.0f} deg" if stuck
                              else "the pictures don't tell")
                return result
            result[side] = round(abs(out), 1)
    result["ok"] = True
    return result


FREE_PATH = (-5.0, 0.0, -10.0, 0.0, -15.0, 0.0)     # (the tilt servo goes quiet by itself between -15 and 1)
FREE_SPEED, FREE_ACCEL = 20.0, 60.0                 # deg/s, deg/s^2: slow
FREE_REST_S = 3.0                                   # between moves: the servo lets go after 1.5 s


async def free_tilt(go: Callable[[float], Awaitable[object]], rest: Callable[[float], Awaitable[None]]) -> dict:
    """The head is stuck: small slow tilts, with a rest after each, until the camera sees two in a row really happen.
    Never far, and once through at most. ok: it moves again (then do measure_tilt)."""
    steps: list[dict] = []
    last, at, good = await go(0.0), 0.0, 0
    for tilt in FREE_PATH:
        await rest(FREE_REST_S)
        picture = await go(tilt)
        m = moved(last, picture)
        steps.append({"from": at, "to": tilt, "turned": None if m is None else round(m[1], 1)})
        good = good + 1 if m is not None and 0.5 <= m[1] / (tilt - at) <= 2.0 else 0
        last, at = picture, tilt
        if good >= 2 and tilt == 0.0:
            return {"ok": True, "steps": steps}
    return {"ok": False, "steps": steps, "why": "it still doesn't tilt"}


async def measure(go: Callable[[float], Awaitable[object]], reach: float = 20.0) -> dict:
    """Turn in steps to his right, all the way over to his left, and back to the middle, comparing the still picture
    from each stop with the one before. go(pan) turns there and returns the settled grayscale picture (None: none).
    Stops, without turning back, as soon as the head clearly isn't following."""
    n = max(2, math.ceil(reach / 15.0))        # steps from the middle to one side
    size = reach / n
    path = [i * size for i in range(1, n + 1)] + [i * size for i in range(n - 1, -n - 1, -1)] + \
           [i * size for i in range(-n + 1, 1)]
    steps: list[dict] = []
    result: dict = {"ok": False, "steps": steps}
    last, at, way, since = await go(0.0), 0.0, 0, 0
    clean, over = [], []                       # steps free of play; the long way over, right to left
    for pan in path:
        picture = await go(pan)
        m, real = match(last, picture), turned(last, picture)
        steps.append({"from": round(at, 1), "to": round(pan, 1), "turned": None if real is None else round(real, 1)})
        if m is None or real is None:
            result["why"] = "the pictures don't tell (too dark or plain, or none came)"
            return result
        now_way = 1 if pan > at else -1
        since = since + 1 if now_way == way else 0
        if since >= 1 and since * size >= 20.0:   # the turn-round's play (up to ~20 deg) is used up by now
            if real * now_way < 0.35 * size:
                result["why"] = (f"the head isn't following: told to go from {at:.0f} to {pan:.0f}, it turned "
                                 f"{real:.0f} (the steps before count too)")
                return result
            clean.append((m, now_way * size))
        if now_way < 0:
            over.append(m)
        last, at, way = picture, pan, now_way
    fov = fit_fov(clean) or pan_fov()
    went = [_agreed(bearing(xa, w, fov) - bearing(xb, w, fov)) for xa, xb, w in over]
    play = None if None in went else 2 * reach - abs(sum(went))
    result.update(ok=True, play=None if play is None else round(play, 1), fov=fov, fov_now=pan_fov())
    return result
