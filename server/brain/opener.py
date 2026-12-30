"""Openers: someone looks at him for a couple of seconds without a word, and he starts the conversation.

Gaze says whether a face is turned to him; Opener counts the seconds and holds him back when it would be annoying.
main.py does the talking (opener_loop).

    OPENERS          on or off (dashboard, or "hey Rocky, stop starting conversations")
    OPENERS_ASLEEP   also while he's asleep. His camera is off then, because it heats him, so he peeks: on for
                     PEEK_FOR seconds every PEEK_EVERY, and longer only while someone is looking back

He keeps quiet: before the first hello (first_hello.py) has happened; for TALK_S after a talk with him (from
TOPIC_AFTER_S he may go on with that talk, nothing else), and QUIET_S after any other voice; for GAP_S after his last opener, twice as long each time nobody answered it; until you look away and back; at
night (the dashboard's night hours); while music plays; once told to be quiet (HUSH_S) or to sleep (until you say his name); and when hot.
"""

from __future__ import annotations

import math
import random
import time
from collections import deque

from . import config, memory, people

LOOK_S = 2.0          # a look this long ...
LOOKS = 4             # ... with at least this many pictures of it ...
SHARE = 0.7           # ... this much of them looking at him: one blink or bad picture doesn't undo it
LOST_S = 1.0          # no look at him for this long: that look is over
AWAY_S = 0.8          # pictures of nobody looking for this long: they really did look away
QUIET_S = 30.0        # since he last heard a voice, whoever it was for
TALK_S = 300.0        # since they last talked with him: a pause isn't an invitation
TOPIC_AFTER_S, TOPIC_S = 90.0, 1800.0   # between these two after a talk, he opens with what it was about
GAP_S = 600.0         # between openers
GAP_MAX_S = 7200.0    # ... however many went unanswered
ANSWER_S = 40.0       # no answer in this long: it went unanswered
LISTEN_S = 25.0       # woken by a look, he listens this long for an answer, then goes back to sleep
HUSH_S = 3600.0       # "be quiet"
PEEK_EVERY, PEEK_FOR = 12.0, 2.0   # the robot turns the camera off 2 s after the last picture, so it's on for ~4 s
PEEK_FPS = 4
PEEK_MOST = 6.0       # s a look that isn't settling can keep the camera on
PEEK_HOT_C, PEEK_COOL_C = 70.0, 67.0   # no peeking from the first until down to the second
OPEN_HOT_C = 73.0     # and no openers from here: talking keeps him awake, and warm

# What he opens with: one of these, a different one each time ...
IDEAS = [
    "Ask them one curious question about humans or Earth, the kind only an alien engineer would think of.",
    "Tell them one small, true, surprising fact about science or space, and why it delights you.",
    "Ask what they are working on, and offer to be useful.",
    "Give them a tiny puzzle or riddle that can be answered in a few words.",
    "Say one funny thing about being a small robot on a desk.",
    "Ask what they think about something small and fun: a would-you-rather, or a silly choice.",
]
# ... unless they talked a while ago, or something about this person fits better.
TOPIC = ("You talked with them about {} ago. Pick up the last thing you two talked about: offer to go on with it if "
         "it felt unfinished, or ask or add one thing about it, and make clear what you mean. Don't bring up anything "
         "unrelated, and no random facts.")
FOLLOW_UP = 'You know this about them, to ask about some time: "{}". Ask how it went or is going, if the time is right for it.'
LIKE = 'You know this about them: "{}". Say or ask one small thing that goes with it.'
NEW = "You have not talked with them before: say how glad you are to meet them, and ask them one easy, fun question."
STRANGER = ("You don't recognize them, so they may be a guest, a child, or someone you know in bad light. Say a short, "
            "friendly hello and who you are. Don't ask for their name, their age or anything personal, and don't offer "
            "to remember them.")
STRANGERS_S = 10.0    # a face he can't place was in view this recently: nothing personal


def idea_for(names: list[str], stranger_near: bool, raised: set[str], now: float) -> str | None:
    """Something that fits the one person looking at him, from their profile, or None. Never a private note, and
    nothing personal with someone he doesn't know around. raised: notes he has opened with already."""
    if len(names) != 1 or not memory.ENABLED:
        return None
    p = memory.store.profile(names[0])
    if p is not None and p.get("kind") == "family" and not p.get("first_met"):
        return NEW
    if stranger_near:
        return None
    about = [n for n in memory.store.mine(names[0], include_household=False)
             if not n.get("private") and n["id"] not in raised]
    for kind, text, oldest in (("follow_up", FOLLOW_UP, now - memory.FOLLOW_UP_DAYS * 86400), ("like", LIKE, 0.0)):
        fits = [n for n in about if n.get("kind") == kind and n["created"] >= oldest]
        if fits:
            raised.add(fits[-1]["id"])
            return text.format(fits[-1]["text"])
    return None


def note(idea: str, names: list[str]) -> str:
    """What the model is told, in place of a question."""
    who = " and ".join(people.describe(n) for n in names) or "Someone"
    return (f"(Nobody said anything. {who} turned to you and is waiting quietly, so you start the "
            f"conversation. {idea} One or two short lines, warm, in your own way. Don't say you were asked to, don't "
            "make them feel watched, and don't invent a memory. Use no abilities.)")


# ── is a face turned to him? ─────────────────────────────────────────────────

MIN_WIDTH = 0.055     # of the picture: under 2 m away. Smaller faces are guesswork
STRANGER_WIDTH = 0.10 # about 1 m: he only talks to a face he doesn't know from here (it may be on a TV further off)
EYES_WIDTH = 0.10     # from here the eyes are sharp enough to count; further off, only the head
MAX_ANGLE = 10.0      # degrees off him in all, for someone straight in front of him ...
MAX_ANGLE_SIDE = 7.0  # ... and at the edge of the picture: from there he's easily just near what they're looking at
EYE_YAW, EYE_PITCH = 35.0, 30.0   # degrees at an eye's full swing (the face model's scores run 0..1)


def gaze(matrix, shapes: dict[str, float], eyes: bool) -> tuple[float, float]:
    """(sideways, up) in degrees between where someone is looking and the camera, from the face model's answer for a
    picture cropped around the face: seen square on in it = turned to the camera, wherever in the room they are."""
    x, y, z = (float(matrix[i][2]) for i in range(3))   # the way the face points
    yaw, pitch = math.degrees(math.atan2(x, z)), math.degrees(math.atan2(y, math.hypot(x, z)))
    if eyes:
        s = lambda k: shapes.get("eyeLook" + k, 0.0)
        yaw += EYE_YAW * (s("OutLeft") + s("InRight") - s("InLeft") - s("OutRight")) / 2
        pitch += EYE_PITCH * (s("UpLeft") + s("UpRight") - s("DownLeft") - s("DownRight")) / 2
    return yaw, pitch


def at_him(yaw: float, pitch: float, side: float) -> bool:
    """Is that gaze meant for him? side: how far from the middle of the picture the face is, 0..1 (the edge)."""
    return math.hypot(yaw, pitch) <= MAX_ANGLE - (MAX_ANGLE - MAX_ANGLE_SIDE) * min(1.0, side)


class Gaze:
    """Finds faces with the tracker's small detector, then gives the face model a crop of each: on the whole picture it
    misses any face further than about half a metre through his wide lens."""

    def __init__(self) -> None:
        self._det = None
        self._size = (0, 0)
        self.last = ""     # the last reading, for the log

    def looking(self, img, landmarker) -> tuple[tuple[float, float], float] | None:
        """Who in this picture (BGR) is looking at him: the middle of their face, and how wide it is as a share of the
        picture. None: nobody. landmarker: perception's face model."""
        import cv2
        import mediapipe as mp
        import numpy as np

        from .tracker import MODEL
        h, w = img.shape[:2]
        if self._size != (w, h):
            self._det, self._size = cv2.FaceDetectorYN.create(str(MODEL), "", (w, h), score_threshold=0.6), (w, h)
        _, rows = self._det.detect(img)
        rows = [r for r in (rows if rows is not None else []) if r[2] >= MIN_WIDTH * w]
        for x, y, fw, fh in (r[:4] for r in sorted(rows, key=lambda r: -r[2] * r[3])[:2]):
            half = int(max(fw, fh) * 1.1)
            cx, cy = int(x + fw / 2), int(y + fh / 2)
            # a border where the crop runs off the picture, so the face stays in the middle of it
            pad = cv2.copyMakeBorder(img[max(0, cy - half):cy + half, max(0, cx - half):cx + half],
                                     max(0, half - cy), max(0, cy + half - h), max(0, half - cx), max(0, cx + half - w),
                                     cv2.BORDER_CONSTANT)
            crop = cv2.cvtColor(cv2.resize(pad, (256, 256)), cv2.COLOR_BGR2RGB)
            res = landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(crop)))
            if not res.face_landmarks or not res.facial_transformation_matrixes:
                continue
            shapes = {c.category_name: c.score for c in res.face_blendshapes[0]} if res.face_blendshapes else {}
            if min(shapes.get("eyeBlinkLeft", 0), shapes.get("eyeBlinkRight", 0)) > 0.6:
                continue   # eyes closed
            yaw, pitch = gaze(res.facial_transformation_matrixes[0], shapes, fw >= EYES_WIDTH * w)
            side = abs(float(x + fw / 2) / w * 2 - 1)
            self.last = (f"{yaw:+.0f} deg sideways, {pitch:+.0f} up, face {fw / w:.0%} of the picture, "
                         f"{side:.0%} of the way to its edge")
            if at_him(yaw, pitch, side):
                return (float(x + fw / 2), float(y + fh / 2)), float(fw / w)
        return None


def name_at(spot: tuple[float, float], labels: list[tuple[tuple[int, int, int, int], str]]) -> str:
    """Whose face is there, from the last look for people he knows (people.recognizer.labels). "": he can't tell."""
    x, y = spot
    for (bx, by, w, h), name in labels:
        if bx <= x <= bx + w and by <= y <= by + h:
            return "" if name == "?" else name
    return ""


# ── when to say something ────────────────────────────────────────────────────

class Opener:
    def __init__(self) -> None:
        self.opening = False          # saying one now
        self.misses = 0               # openers in a row nobody answered
        self._looks: deque[tuple[float, bool]] = deque(maxlen=60)
        self._since = 0.0             # when this look began (0: nobody is looking)
        self._last = 0.0              # when someone was last seen looking
        self._used = False            # he has answered this look: look away first
        self._away = (0.0, 0.0)       # the latest run of pictures with nobody looking: its first and last
        self._opened_at = 0.0
        self._waiting = False         # for an answer to it
        self._sound_at = 0.0
        self._talk_at = 0.0           # when they last talked with him, or he talked
        self._topic = (0.0, "")       # the last answer he gave: when, and to whom ("": can't tell)
        self._hush_until = 0.0
        self._too_warm = False
        self._ideas: list[str] = []
        self._raised: set[str] = set()   # notes about people he has opened with
        self._names: dict[str, int] = {}   # who has been looking, in how many pictures
        self._near = False            # and whether they're close enough to talk to a stranger

    # ── what he notices ──

    def look(self, looking: bool, now: float, name: str = "", width: float = 1.0) -> None:
        """One picture: is someone looking at him, and who? (perception's thread)"""
        if self._last and now - self._last > LOST_S:
            self._since = self._last = 0.0
        if looking:
            self._away = (0.0, 0.0)
            if not self._since:
                self._looks.clear()
                self._names, self._near = {}, False
                self._since = now
            if name:
                self._names[name] = self._names.get(name, 0) + 1
            self._near = self._near or width >= STRANGER_WIDTH
            self._last = now
        else:
            first, last = self._away
            self._away = (first if first and now - last <= LOST_S else now, now)
            if now - self._away[0] >= AWAY_S:   # seen, not just the camera being off between two peeks
                self._used = False
        if self._since:
            self._looks.append((now, looking))

    def who(self) -> list[str]:
        """Who has been looking at him, of the people he knows."""
        return sorted(self._names)

    def held(self, now: float) -> bool:
        """Someone has been looking at him for LOOK_S, and still is."""
        looks = [on for t, on in list(self._looks) if now - t <= LOOK_S + 0.5]
        return (bool(self._since) and not self._used and self._last - self._since >= LOOK_S
                and (bool(self._names) or self._near) and now - self._last <= LOST_S and len(looks) >= LOOKS and sum(looks) >= SHARE * len(looks))

    def sound(self, now: float) -> None:
        """Someone (or he) is talking."""
        self._sound_at = now

    def talking(self, now: float) -> None:
        """He's thinking or talking."""
        self._sound_at = self._talk_at = now

    def talked(self, now: float, name: str) -> None:
        """He has answered something they said. name: who, or "" if he can't tell."""
        self.talking(now)
        self._topic = (now, name)

    def _last_topic(self, names: list[str], stranger_near: bool, now: float) -> str | None:
        """The last talk to go on with, if it was with the one person looking at him and nobody else is around."""
        at, name = self._topic
        if not at or now - at > TOPIC_S or stranger_near or names != [name]:
            return None
        minutes = max(1, round((now - at) / 60))
        return TOPIC.format(f"{minutes} minute{'s' if minutes > 1 else ''}")

    def answers(self, started_at: float) -> bool:
        """Is what someone began to say then the answer to his opener? It needs no name."""
        return self._waiting and self._opened_at <= started_at <= self._opened_at + LISTEN_S

    def heard(self, now: float, by_name: bool) -> None:
        """Something said to him: an answer, if he just opened. His name ends "go to sleep"."""
        self.talking(now)
        if self._waiting:
            self._waiting, self.misses = False, 0
        if by_name and self._hush_until == math.inf:
            self._hush_until = 0.0

    def unhush(self) -> None:
        self._hush_until = 0.0

    def hush(self, now: float, seconds: float = HUSH_S) -> None:
        self._hush_until = max(self._hush_until, now + seconds)

    # ── may he? ──

    def resting(self, now: float) -> bool:
        """Too soon, or told to be quiet: no point in looking either."""
        if self._waiting and now - self._opened_at > ANSWER_S:
            self._waiting = False
            self.misses += 1
        gap = min(GAP_MAX_S, GAP_S * 2 ** min(self.misses, 10))
        return now < self._hush_until or bool(self._opened_at) and now - self._opened_at < gap

    def _quiet(self, now: float, talk: float = TALK_S) -> bool:
        return now - self._sound_at >= QUIET_S and now - self._talk_at >= talk

    def _may_go_on(self, now: float) -> bool:
        """Sooner after a talk than TALK_S: is it one he can go on with, with whoever is looking?"""
        return self._quiet(now, TOPIC_AFTER_S) and self._last_topic(self.who(), self._stranger_near(now), now) is not None

    @staticmethod
    def _stranger_near(now: float) -> bool:
        return now - people.recognizer.strangers_at < STRANGERS_S

    def ready(self, now: float) -> bool:
        return not self.opening and not self.resting(now) and self.held(now) and (self._quiet(now) or self._may_go_on(now))

    def peek(self, now: float, temperature: float | None) -> bool:
        """Asleep: should the camera be on right now?"""
        if temperature is None:
            return False       # no reading, so nothing would stop him
        if temperature >= PEEK_HOT_C:
            self._too_warm = True
        elif temperature <= PEEK_COOL_C:
            self._too_warm = False
        if self._too_warm or self.resting(now) or not self._quiet(now):
            return False
        checking = self._since and now - self._last <= LOST_S and now - self._since <= PEEK_MOST
        return bool(checking) or now % PEEK_EVERY < PEEK_FOR

    # ── saying it ──

    def began(self, now: float) -> str:
        """He's opening: what the model is told."""
        names = self.who()
        stranger_near = self._stranger_near(now)
        idea = STRANGER
        if names:
            idea = self._last_topic(names, stranger_near, now) or idea_for(names, stranger_near, self._raised, now)
        self._topic = (0.0, "")       # each talk once
        self.opening = self._used = True
        self._opened_at = now
        if idea is None:
            if not self._ideas:
                self._ideas = random.sample(IDEAS, len(IDEAS))
            idea = self._ideas.pop()
        return note(idea, names)

    def ended(self, now: float) -> None:
        self.opening, self._waiting = False, True
        self._opened_at = now
        self.sound(now)

    def status(self, now: float) -> dict:
        """For the dashboard's /status, and the heat check."""
        ago = lambda t: round(now - t) if t else None
        return {"on": config.OPENERS, "asleep_too": config.OPENERS_ASLEEP, "too_warm_to_peek": self._too_warm,
                "resting": self.resting(now), "looking": self.who() if self._last and now - self._last < LOST_S else None,
                "opened_ago": ago(self._opened_at), "sound_ago": ago(self._sound_at), "talk_ago": ago(self._talk_at)}


def at_night(screen: dict, now: float | None = None) -> bool:
    """In the dashboard's night hours (settings, "screen")?"""
    t = time.strftime("%H:%M", time.localtime(now))
    start, end = screen["night_start"], screen["night_end"]
    return start <= t < end if start <= end else t >= start or t < end
