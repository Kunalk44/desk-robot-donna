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


def same(a, b) -> bool | None:
    """Do two grayscale pictures show the same view? None if there's too little in them to say."""
    import cv2
    if a is None or b is None or a.shape != b.shape:
        return None
    h, w = a.shape
    a, b = (cv2.GaussianBlur(cv2.resize(p[h // 10:h * 9 // 10, w // 10:w * 9 // 10], (96, 128),
                                        interpolation=cv2.INTER_AREA), (0, 0), 1.0) for p in (a, b))
    if min(a.std(), b.std()) < PLAIN:
        return None
    return _like(a, b) >= SAME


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


async def measure_tilt(go: Callable[[float], Awaitable[object]], reach: float = 30.0) -> dict:
    """Tilt up in steps, down past level and back to level, comparing pictures as in measure(). go(tilt) works like its
    go(pan). ok: every step went at least halfway."""
    path = [reach / 2, reach, reach / 2, 0.0, -reach / 2, -reach, -reach / 2, 0.0]
    steps: list[dict] = []
    last, at = await go(0.0), 0.0
    for tilt in path:
        picture = await go(tilt)
        m = moved(last, picture)
        steps.append({"from": round(at, 1), "to": round(tilt, 1), "turned": None if m is None else round(m[1], 1)})
        last, at = picture, tilt
    known = [(s["to"] - s["from"], s["turned"]) for s in steps if s["turned"] is not None]
    result = {"ok": len(known) == len(steps) and all(real / want >= 0.5 for want, real in known), "steps": steps}
    if not result["ok"]:
        result["why"] = "the pictures don't tell" if len(known) < len(steps) else "it didn't tilt as far as told"
    return result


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
