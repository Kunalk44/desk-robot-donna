"""Learning from his own days: models trained overnight on this computer, from what happened at home.

Three kinds, all on numbers only (never sound, never pictures, never anyone's words):

Supervised (`Task`): a decision he makes many times a day by a fixed rule, such as "was that sentence meant for me?".
Each time, the numbers the rule went by are kept with what the rule decided (`watch`). What happened next is the
label (`label`): he answered and it made sense, the model let it pass as senseless, someone had to call his name
right after he ignored them. Overnight (`train`) a small model (logistic regression) is fitted on the older examples
and tested on the newest quarter, which it never saw. It takes over from the model before it only if it beats both
that model and the fixed rule on those held-back examples by MARGIN; the one before is kept (`rollback`), and a
model that falls behind the rule on fresh examples is retired by itself. Until a task is listed in LEARN_LIVE
(server/.env) the model only watches ("shadow"): the rule still decides, and the morning report says how the model
would have done. The fixed rule is always the fallback.

Reinforcement (`Bandit`): a choice among a few allowed options, scored by what happens next (Thompson sampling, one
Beta count per situation and option). Only options handed to it when it is made can ever be chosen: what must never
be tried out (switching things off, temperatures) is simply never on a bandit's list.

Unsupervised (`Groups`): sorting unlabeled number vectors into groups of alike ones, with no names given (leader
clustering on cosine likeness).

Everything is in server/memory/learn/ (never committed). LEARN=off in server/.env turns it all off.

How many examples it takes, honestly: a model here has about ten numbers to weigh, so it needs some 80 labeled
examples with at least 15 of each outcome before it is even tried (MIN_EXAMPLES, MIN_EACH), and a few hundred before
it is steady. Two people at home give perhaps 10 to 40 such sentences a day: a first model after one to two weeks.
"""

from __future__ import annotations

import json
import math
import os
import random
import re
import threading
import time
import uuid
from pathlib import Path

import numpy as np

from . import memory

FOLDER = "learn"
MAX_EXAMPLES = 5000       # per task; oldest go first
MIN_EXAMPLES = 80         # before a first model is tried
MIN_EACH = 15             # of each outcome, in the part trained on
HELD_BACK = 0.25          # the newest share, never trained on: the test
MIN_HELD_EACH = 4         # of each outcome in the held-back part, or the test says nothing
MARGIN = 0.03             # a new model must beat the rule, and the model before it, by this much
MAX_REPORTS = 30

ENABLED = memory.ENABLED and (os.environ.get("LEARN") or "").strip().lower() not in ("off", "0", "false", "no")
# Which learned things act, not only watch. Unset: the two that can only make him quieter (shorter answers, fewer
# questions of his own). "for_him" decides whether he answers at all, so it acts only when listed here by hand.
LIVE = {t.strip() for t in (os.environ["LEARN_LIVE"] if "LEARN_LIVE" in os.environ else "answer_length,ask_today,speak_mind"
                            ).split(",") if t.strip()}
USUAL_HEAD_START = 4      # today's way starts as if it had gone well this many times: change comes in small steps


def _dir(folder: Path | None) -> Path:
    return (folder or memory.MEMORY_DIR) / FOLDER


def _write(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    tmp.write_text(json.dumps(data))
    tmp.replace(path)


def _read(path: Path, default):
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return default


# ── supervised ────────────────────────────────────────────────────────────────

def balanced(pred: np.ndarray, y: np.ndarray) -> float:
    """Balanced accuracy: the mean of how many yeses and how many noes were got right. Plain accuracy flatters a rule
    that always says no when most sentences aren't for him."""
    yes, no = y == 1, y == 0
    if not yes.any() or not no.any():
        return float("nan")
    return float(((pred[yes] == 1).mean() + (pred[no] == 0).mean()) / 2)


class Logistic:
    """Logistic regression on standardized numbers, fitted by gradient descent. Small on purpose: with a hundred
    examples anything bigger would learn the examples by heart."""

    def __init__(self, features: list[str]) -> None:
        self.features = list(features)
        self.mean = np.zeros(len(features))
        self.std = np.ones(len(features))
        self.w = np.zeros(len(features))
        self.b = 0.0

    def _x(self, rows: list[dict]) -> np.ndarray:
        return np.array([[float(r.get(f, 0.0) or 0.0) for f in self.features] for r in rows], dtype=float).reshape(
            len(rows), len(self.features))

    def fit(self, rows: list[dict], y: list[int], l2: float = 1.0, steps: int = 400, rate: float = 0.3) -> "Logistic":
        x, t = self._x(rows), np.array(y, dtype=float)
        self.mean, self.std = x.mean(axis=0), x.std(axis=0)
        self.std[self.std < 1e-9] = 1.0
        z = (x - self.mean) / self.std
        weight = np.where(t == 1, 0.5 / max(1.0, t.sum()), 0.5 / max(1.0, (1 - t).sum()))   # both outcomes count alike
        self.w, self.b = np.zeros(z.shape[1]), 0.0
        for _ in range(steps):
            p = 1 / (1 + np.exp(-(z @ self.w + self.b)))
            g = (p - t) * weight
            self.w -= rate * (z.T @ g + l2 * self.w / len(t))
            self.b -= rate * g.sum()
        return self

    def proba(self, rows: list[dict]) -> np.ndarray:
        z = (self._x(rows) - self.mean) / self.std
        return 1 / (1 + np.exp(-(z @ self.w + self.b)))

    def dump(self) -> dict:
        return {"features": self.features, "mean": self.mean.tolist(), "std": self.std.tolist(),
                "w": self.w.tolist(), "b": float(self.b)}

    @classmethod
    def load(cls, data: dict) -> "Logistic":
        m = cls(list(data["features"]))
        m.mean, m.std = np.array(data["mean"], dtype=float), np.array(data["std"], dtype=float)
        m.w, m.b = np.array(data["w"], dtype=float), float(data["b"])
        if not (len(m.mean) == len(m.std) == len(m.w) == len(m.features)):
            raise ValueError("a model file that doesn't fit its own features")
        return m


class Task:
    """One yes/no decision: its examples, its model, and whether the model or the rule decides."""

    def __init__(self, name: str, features: list[str], folder: Path | None = None, pending_s: float = 12.0) -> None:
        self.name, self.features, self.folder = name, list(features), folder
        self.pending_s = pending_s
        self.lock = threading.Lock()
        self.pending: dict[str, dict] = {}     # id -> example waiting for what happens next (RAM only)
        self.current: str | None = None        # the one he is answering now
        self.model: Logistic | None = None
        self.info: dict = {}
        self.loaded = False

    def _file(self, kind: str) -> Path:
        return _dir(self.folder) / f"{self.name}.{kind}"

    def load(self) -> None:
        data = _read(self._file("model.json"), None)
        with self.lock:
            self.model, self.info = None, {}
            if isinstance(data, dict) and data.get("model"):
                try:
                    model = Logistic.load(data["model"])
                    if model.features == self.features:      # (the features changed in an update: start over)
                        self.model, self.info = model, {k: v for k, v in data.items() if k != "model"}
                except (KeyError, TypeError, ValueError):
                    pass
            self.loaded = True

    @property
    def live(self) -> bool:
        return ENABLED and self.name in LIVE and self.model is not None

    # ── during the day ─────────────────────────────────────────────────────
    def predict(self, x: dict) -> float | None:
        with self.lock:
            model = self.model
        if model is None:
            return None
        try:
            return float(model.proba([x])[0])
        except (TypeError, ValueError):
            return None

    def watch(self, x: dict, rule: bool, now: float | None = None) -> tuple[bool, str | None]:
        """The rule decided `rule` on these numbers. Returns (what counts, the example's id): the rule's decision,
        or the model's once this task is live. Never raises."""
        if not ENABLED:
            return rule, None
        now = now or time.time()
        try:
            x = {f: float(x.get(f, 0.0) or 0.0) for f in self.features}
            p = self.predict(x)
            decided = (p >= 0.5) if self.live and p is not None else rule
            key = uuid.uuid4().hex[:10]
            with self.lock:
                self._expire(now)
                self.pending[key] = {"x": x, "rule": int(bool(rule)), "p": None if p is None else round(p, 3),
                                     "did": int(bool(decided)), "at": now}
                if decided:
                    self.current = key
            return bool(decided), key
        except Exception as e:   # a learning hiccup must never cost him an answer
            print(f"(learning: {self.name}: {type(e).__name__}; going by the rule)")
            return rule, None

    def label(self, key: str | None, y: bool, now: float | None = None) -> bool:
        """What happened: the example is complete, and kept."""
        with self.lock:
            e = self.pending.pop(key, None) if key else None
            if self.current == key:
                self.current = None
        if e is None:
            return False
        self._keep(dict(e, y=int(bool(y))))
        return True

    def outcome(self, y: bool) -> None:
        """For the one he is answering now (if the decision was his own to make)."""
        self.label(self.current, y)

    def called(self, now: float | None = None) -> int:
        """His name was called: anything he let pass in the last `pending_s` was meant for him after all."""
        now = now or time.time()
        with self.lock:
            keys = [k for k, e in self.pending.items() if not e["did"] and now - e["at"] <= self.pending_s]
        return sum(self.label(k, True) for k in keys)

    def _expire(self, now: float) -> None:
        """(lock held) What he let pass and nobody called him over: it wasn't for him. What he took up and never
        heard the end of is dropped: nothing is known about it."""
        for k, e in list(self.pending.items()):
            if now - e["at"] > self.pending_s and not e["did"]:
                self.pending.pop(k)
                threading.Thread(target=self._keep, args=(dict(e, y=0),), daemon=True).start()
            elif now - e["at"] > 600:
                self.pending.pop(k)
                if self.current == k:
                    self.current = None

    def _keep(self, e: dict) -> None:
        try:
            path = self._file("jsonl")
            path.parent.mkdir(parents=True, exist_ok=True)
            with self.lock, path.open("a") as f:
                f.write(json.dumps(e) + "\n")
        except OSError as err:
            print(f"(learning: {self.name}: couldn't keep an example: {type(err).__name__})")

    def examples(self) -> list[dict]:
        try:
            lines = self._file("jsonl").read_text().splitlines()
        except OSError:
            return []
        out = []
        for line in lines:
            try:
                e = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(e, dict) and isinstance(e.get("x"), dict) and e.get("y") in (0, 1):
                out.append(e)
        out.sort(key=lambda e: e.get("at", 0))
        if len(out) > MAX_EXAMPLES:
            out = out[-MAX_EXAMPLES:]
            try:
                with self.lock:
                    tmp = self._file("jsonl.part")
                    tmp.write_text("".join(json.dumps(e) + "\n" for e in out))
                    tmp.replace(self._file("jsonl"))
            except OSError:
                pass
        return out

    # ── at night ───────────────────────────────────────────────────────────
    def train(self, now: float | None = None) -> dict:
        """Fit on the older examples, test on the newest quarter, and switch only if it's better. Returns the night's
        report for this task."""
        now = now or time.time()
        with self.lock:
            self._expire(now)
        ex = self.examples()
        n = len(ex)
        report = {"task": self.name, "examples": n, "yes": sum(e["y"] for e in ex), "live": self.live,
                  "has_model": self.model is not None, "changed": "", "rule": None, "model": None, "new": None}
        if n < MIN_EXAMPLES:
            report["note"] = f"{n} of {MIN_EXAMPLES} examples needed before a first model"
            return report
        cut = n - max(1, int(n * HELD_BACK))
        old, new = ex[:cut], ex[cut:]
        y_old, y_new = [e["y"] for e in old], np.array([e["y"] for e in new])
        if min(sum(y_old), len(y_old) - sum(y_old)) < MIN_EACH \
                or min(int(y_new.sum()), len(y_new) - int(y_new.sum())) < MIN_HELD_EACH:
            report["note"] = "too few examples of one outcome to learn from, or to test on"
            return report
        rule = balanced(np.array([e["rule"] for e in new]), y_new)
        challenger = Logistic(self.features).fit([e["x"] for e in old], y_old)
        fresh = balanced((challenger.proba([e["x"] for e in new]) >= 0.5).astype(int), y_new)
        with self.lock:
            champion = self.model
        held = balanced((champion.proba([e["x"] for e in new]) >= 0.5).astype(int), y_new) if champion else None
        report.update(rule=round(rule, 3), new=round(fresh, 3), model=None if held is None else round(held, 3),
                      held_back=len(new))
        if fresh >= rule + MARGIN and (held is None or fresh >= held + MARGIN):
            self._switch(challenger, {"trained_at": now, "examples": cut, "score": round(fresh, 3),
                                      "rule_score": round(rule, 3), "held_back": len(new)})
            report["changed"] = "a new model took over" if held is not None else "a first model"
        elif held is not None and held < rule - MARGIN:
            self.retire()
            report["changed"] = "the model fell behind the rule and was retired"
        report["has_model"], report["live"] = self.model is not None, self.live
        return report

    def _switch(self, model: Logistic, info: dict) -> None:
        path = self._file("model.json")
        try:
            if path.exists():
                path.replace(self._file("prev.json"))      # the way back
            _write(path, dict(info, model=model.dump()))
        except OSError as e:
            print(f"(learning: {self.name}: couldn't save the model: {type(e).__name__})")
            return
        with self.lock:
            self.model, self.info = model, info

    def rollback(self) -> bool:
        """Back to the model before this one (or to the rule alone, if there was none)."""
        prev, path = self._file("prev.json"), self._file("model.json")
        try:
            if prev.exists():
                prev.replace(path)
            elif path.exists():
                path.unlink()
            else:
                return False
        except OSError:
            return False
        self.load()
        return True

    def retire(self) -> None:
        """The rule decides again; the model is kept aside as the one before."""
        try:
            if self._file("model.json").exists():
                self._file("model.json").replace(self._file("prev.json"))
        except OSError:
            pass
        with self.lock:
            self.model, self.info = None, {}

    def status(self) -> dict:
        with self.lock:
            return {"task": self.name, "has_model": self.model is not None, "live": self.live, **self.info}


# ── reinforcement ─────────────────────────────────────────────────────────────

class Bandit:
    """Which of a few allowed options works best in which situation, learned from what happens next."""

    def __init__(self, name: str, folder: Path | None = None, seed: int | None = None) -> None:
        self.name, self.folder = name, folder
        self.lock = threading.Lock()
        self.counts: dict[str, list[float]] = {}     # "situation|option" -> [times it went well, times it didn't]
        self.rng = random.Random(seed)
        self.loaded = False

    def _file(self) -> Path:
        return _dir(self.folder) / f"{self.name}.bandit.json"

    def load(self) -> None:
        data = _read(self._file(), {})
        with self.lock:
            self.counts = {k: [float(v[0]), float(v[1])] for k, v in (data if isinstance(data, dict) else {}).items()
                           if isinstance(v, list) and len(v) == 2}
            self.loaded = True

    def choose(self, situation: str, allowed: list[str], usual: str | None = None) -> str:
        """One of `allowed`, and never anything else. `usual` is today's way: it is what he does when this is off,
        and it starts with a head start, so the others are tried now and then and win only by doing better."""
        if not allowed:
            raise ValueError("nothing is allowed here")
        if usual is not None and usual not in allowed:
            raise ValueError("the usual way must be one of the allowed ones")
        if not ENABLED or len(allowed) == 1:
            return usual or allowed[0]
        with self.lock:
            draws = [(self.rng.betavariate(1 + a + (USUAL_HEAD_START if option == usual else 0), 1 + b), option)
                     for option in allowed for a, b in [self.counts.get(f"{situation}|{option}", (0.0, 0.0))]]
        return max(draws)[1]

    def worth(self, situation: str, option: str, at_least: float) -> bool:
        """Is this option worth doing here, against doing nothing? A draw from what's known of how often it goes well
        must reach `at_least`: tried freely while little is known, then less and less where it keeps going badly."""
        if not ENABLED:
            return True
        with self.lock:
            a, b = self.counts.get(f"{situation}|{option}", (0.0, 0.0))
            return self.rng.betavariate(1 + a, 1 + b) >= at_least

    def reward(self, situation: str, option: str, good: bool) -> None:
        if not ENABLED:
            return
        with self.lock:
            c = self.counts.setdefault(f"{situation}|{option}", [0.0, 0.0])
            c[0 if good else 1] += 1
            try:
                _write(self._file(), self.counts)
            except OSError:
                pass

    def rate(self, situation: str, option: str) -> tuple[float, int]:
        """(how often it went well so far, out of how many tries)."""
        with self.lock:
            a, b = self.counts.get(f"{situation}|{option}", (0.0, 0.0))
        return ((a / (a + b)) if a + b else float("nan")), int(a + b)

    def status(self) -> dict:
        with self.lock:
            return {k: {"good": int(a), "bad": int(b)} for k, (a, b) in sorted(self.counts.items())}


_QUIET = re.compile(r"\b(?:be quiet|quiet|too long|too much|shorter|short answers?|stop talking|shut up|enough|"
                    r"you talk too much|less talking|zip it|okay okay|ok ok)\b", re.IGNORECASE)
_MORE = re.compile(r"\b(?:tell me more|go on|what else|more detail|in detail|explain more|say more|elaborate|"
                   r"keep going|continue|and then what)\b", re.IGNORECASE)
_ASKS = re.compile(r"^(?:what|who|when|where|why|how|which|is|are|was|were|do|does|did|can|could|will|would|should)\b",
                   re.IGNORECASE)


def kind(question: str, request: bool = False) -> str:
    """What sort of thing was said, as far as answer length goes: a request to do something, a question, or chat."""
    q = (question or "").strip()
    return "request" if request else "question" if q.endswith("?") or _ASKS.match(q) else "chat"


def reaction(question: str | None, stopped: bool, gap: float | None) -> str:
    """What came after an answer, in one word: cut_off (talked over), quiet ("too long", "be quiet"), more ("go
    on"), follow_up (they went on within a minute), or silence."""
    if stopped:
        return "cut_off"
    if question and _QUIET.search(question) and len(question.split()) <= 8:
        return "quiet"
    if question and _MORE.search(question):
        return "more"
    return "follow_up" if question and gap is not None and gap <= 60 else "silence"


def lengths(usual: float) -> list[str]:
    """The answer lengths he may try, in seconds to say: today's, and two shorter. Never longer."""
    return sorted({str(max(2, round(usual * f))) for f in (0.45, 0.7, 1.0)}, key=int)


class Length:
    """How long an answer may take to say at most, learned per person and kind of thing asked. Never longer than
    today's setting: the options are that and two shorter ones (`lengths`). An answer that was talked over or met
    with "too long" counts against the length it was given; one that met "go on" counts against it too (too short);
    anything else counts for it."""

    NAME = "answer_length"

    def __init__(self, bandit: Bandit) -> None:
        self.bandit = bandit
        self.lock = threading.Lock()
        self.next_up: tuple[str, float] | None = None   # (situation, today's seconds) for the answer being thought up
        self.chosen: tuple[str, str] | None = None      # (situation, option) of that answer
        self.waiting: tuple[str, str, float, bool] | None = None   # ... of the last answer given, when, talked over

    @property
    def live(self) -> bool:
        return ENABLED and self.NAME in LIVE

    def asked(self, who: str | None, what: str, usual: float) -> None:
        with self.lock:
            self.next_up, self.chosen = (f"{(who or 'someone').lower()}|{what}", float(usual)), None

    def limit(self) -> float | None:
        """For the answer being thought up (thinking.py asks once per answer), in seconds. None: today's setting."""
        with self.lock:
            up = self.next_up
        if up is None or not self.live:
            return None
        options = lengths(up[1])
        if len(options) < 2:
            return None
        pick = self.bandit.choose(up[0], options, usual=options[-1])
        with self.lock:
            self.chosen = (up[0], pick)
        return float(pick)

    def said(self, stopped: bool, now: float | None = None) -> None:
        """The answer is out (or was talked over)."""
        with self.lock:
            if self.chosen is not None:
                self.waiting = (*self.chosen, now or time.time(), bool(stopped))
            self.next_up = self.chosen = None

    def then(self, question: str | None, now: float | None = None) -> str | None:
        """What came next (the next thing said to him, or None when he goes to sleep). Settles the last answer."""
        with self.lock:
            w, self.waiting = self.waiting, None
        if w is None:
            return None
        what = reaction(question, w[3], (now or time.time()) - w[2])
        self.bandit.reward(w[0], w[1], what in ("follow_up", "silence"))
        return what


_ANNOYED = re.compile(
    r"\b(?:(?:stop|enough|quit|no more)\b.{0,20}\bopinions?|keep (?:your|the) (?:opinions?|views?) to yourself|"
    r"(?:didn'?t|did not|nobody|no one) ask(?:ed)?(?: for)? (?:you|your opinion|what you think)|"
    r"(?:that'?s|that is|you'?re|you are|it'?s|getting|so) (?:really |very |a bit |kind of )?annoying|"
    r"too (?:many|much) opinions?|not (?:asking|interested in) (?:what you think|your opinion))\b", re.IGNORECASE)


class Opinions:
    """When to say what he thinks without being asked. He may (they said so); whether a moment is one for it he
    learns from what comes next, per person and kind of thing asked: they go on talking = it went well; he's talked
    over or told to be quiet = it didn't. Told that it's annoying, he keeps his views to himself for HUSH_S and that
    counts three times against it. At most one answer in EVERY carries the invitation, so he never does it each time.
    He only gets a line in his prompt: what he then says is his own. Whether he really voiced a view isn't known, so
    the invitation is what's scored."""

    NAME = "speak_mind"
    EVERY = 4                 # answers between two invitations, at least
    HUSH_S = 24 * 3600.0      # after "that's annoying"
    SAY = ("One of your own views may fit what was just said. If one does, add it in one short sentence, unasked, "
           "kindly, and without flattering. If none fits, say nothing of the kind.")
    KEEP = "Keep your own views to yourself in this answer, unless you are asked for them."

    def __init__(self, bandit: Bandit) -> None:
        self.bandit = bandit
        self.lock = threading.Lock()
        self.next_up: str | None = None                 # the situation of the answer being thought up
        self.chosen: tuple[str, str] | None = None      # (situation, "say" | "keep") of that answer
        self.waiting: tuple[str, str, float, bool] | None = None
        self.since = self.EVERY                         # answers since the last invitation
        self.hush_until = 0.0

    @property
    def live(self) -> bool:
        return ENABLED and self.NAME in LIVE

    def asked(self, who: str | None, what: str) -> None:
        with self.lock:
            self.next_up, self.chosen = f"{(who or 'someone').lower()}|{what}", None

    def hint(self, has_views: bool = True, now: float | None = None) -> str:
        """The line for this answer's prompt ("" = nothing to add). Asked several times for one answer, it says the
        same each time."""
        with self.lock:
            up, chosen = self.next_up, self.chosen
            hushed = (now or time.time()) < self.hush_until
            due = self.since >= self.EVERY
        if up is None or not self.live or not has_views:
            return ""
        if chosen is None:
            pick = "keep" if hushed or not due else self.bandit.choose(up, ["keep", "say"], usual="say")
            with self.lock:
                self.chosen = chosen = (up, pick)
        return self.SAY if chosen[1] == "say" else self.KEEP

    def said(self, stopped: bool, now: float | None = None) -> None:
        with self.lock:
            if self.chosen is not None:
                self.waiting = (*self.chosen, now or time.time(), bool(stopped))
                self.since = 0 if self.chosen[1] == "say" else self.since + 1
            self.next_up = self.chosen = None

    def then(self, question: str | None, now: float | None = None) -> str | None:
        """What came next settles the last answer. Returns "annoyed" when they said it's too much."""
        now = now or time.time()
        with self.lock:
            w, self.waiting = self.waiting, None
        if question and _ANNOYED.search(question):
            with self.lock:
                self.hush_until = now + self.HUSH_S
            situation = w[0] if w else None
            for _ in range(3 if situation else 0):
                self.bandit.reward(situation, "say", False)
            return "annoyed"
        if w is None:
            return None
        what = reaction(question, w[3], now - w[2])
        if what in ("follow_up", "more"):
            self.bandit.reward(w[0], w[1], True)
        elif what in ("cut_off", "quiet"):
            self.bandit.reward(w[0], w[1], False)
        return what                                      # silence proves nothing either way


# ── unsupervised ──────────────────────────────────────────────────────────────

class Groups:
    """Unlabeled vectors sorted into groups of alike ones. A vector joins the group whose middle it is most like
    (cosine), if that's at least `alike`; otherwise it starts a new group. Past `most` groups, it joins the nearest."""

    def __init__(self, alike: float = 0.6, most: int = 12) -> None:
        self.alike, self.most = alike, most
        self.middles: list[np.ndarray] = []
        self.sizes: list[int] = []

    def add(self, v) -> int:
        v = np.asarray(v, dtype=float)
        norm = float(np.linalg.norm(v))
        if not norm or not math.isfinite(norm):
            raise ValueError("a vector with no direction")
        v = v / norm
        if self.middles:
            likeness = [float(m @ v / (np.linalg.norm(m) or 1.0)) for m in self.middles]
            best = int(np.argmax(likeness))
            if likeness[best] >= self.alike or len(self.middles) >= self.most:
                self.middles[best] = (self.middles[best] * self.sizes[best] + v) / (self.sizes[best] + 1)
                self.sizes[best] += 1
                return best
        self.middles.append(v)
        self.sizes.append(1)
        return len(self.middles) - 1

    def fit(self, vectors) -> list[int]:
        return [self.add(v) for v in vectors]


# ── the night ─────────────────────────────────────────────────────────────────

# Was a sentence without his name meant for him? (main._meant is the rule.) All numbers about the moment, none about
# what was said beyond its length.
FOR_HIM = ["pictures", "with_face", "turned", "turned_share", "level_over_room", "level_over_call", "just_replied",
           "over_show", "words", "seconds", "voice_score", "voice_from_home", "asks_something"]

for_him = Task("for_him", FOR_HIM)
ask_today = Bandit("ask_today")          # knowing.py: is now a good moment for a get-to-know question?
length = Length(Bandit("answer_seconds")) # how long an answer may take to say, per person and kind of thing asked
mind = Opinions(Bandit(Opinions.NAME))   # when to say what he thinks, unasked
TASKS = [for_him]
BANDITS = [ask_today, length.bandit, mind.bandit]


def load(folder: Path | None = None) -> None:
    for t in TASKS:
        t.load()
    for b in BANDITS:
        b.load()


def sentence(report: dict) -> str:
    """One task's night in plain words, for the morning."""
    name = {"for_him": "Knowing when you talk to me"}.get(report["task"], report["task"])
    if report.get("note"):
        return f"{name}: still collecting ({report['note']})."
    pct = lambda v: "no score" if v is None or v != v else f"{round(v * 100)}%"
    now = "the model decides" if report["live"] else "the rule decides, the model only watches" \
        if report["has_model"] else "the rule decides, no model is good enough yet"
    return (f"{name}: on the {report.get('held_back', 0)} newest examples the rule was right {pct(report['rule'])}, "
            f"tonight's model {pct(report['new'])}"
            + (f", the model so far {pct(report['model'])}" if report["model"] is not None else "")
            + (f". Change: {report['changed']}" if report["changed"] else ". No change") + f". Now {now}.")


def night(folder: Path | None = None, now: float | None = None) -> list[dict]:
    """Train every task. Returns their reports, and keeps them for the dashboard."""
    if not ENABLED:
        return []
    now = now or time.time()
    reports = []
    for t in TASKS:
        try:
            r = t.train(now)
        except Exception as e:   # one task's bad night isn't the others'
            print(f"(learning: {t.name}: training failed: {type(e).__name__})")
            continue
        r["says"], r["at"] = sentence(r), now
        reports.append(r)
    path = _dir(folder) / "reports.json"
    try:
        _write(path, (_read(path, []) + reports)[-MAX_REPORTS:])
    except OSError:
        pass
    return reports


def status(folder: Path | None = None) -> dict:
    reports = _read(_dir(folder) / "reports.json", [])
    latest = {}
    for r in reports if isinstance(reports, list) else []:
        if isinstance(r, dict) and r.get("task"):
            latest[r["task"]] = r
    return {"on": ENABLED, "tasks": [dict(t.status(), says=latest.get(t.name, {}).get("says", ""),
                                          examples=latest.get(t.name, {}).get("examples")) for t in TASKS],
            "choices": {b.name: b.status() for b in BANDITS}}
