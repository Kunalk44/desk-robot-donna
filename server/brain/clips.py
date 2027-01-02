"""Sound clips to learn from: short recordings of the people who live here talking to him.

Kept only when all of this holds:
- the sentence was said to him and he answered it (never talk he let pass, never the TV),
- he knows who said it, and that person lives here (the owner or the household in the settings): never a guest.
  "Knows" is one of: sure by voice and face as for everything personal; the only face in view during the sentence,
  recognized, with nobody unknown beside it; they said who they are; or (`settle`) a sentence he answered without
  knowing whose it was turns out, within HOLD_S, to be in the same voice as one he is sure of (SAME_VOICE). Without
  one of these it is dropped. The index says which it was (`by`), so training can weigh the sure ones more.
- it isn't about health, money or codes (`memory.sensitive`), and it's no longer than MAX_SECONDS.
Every sentence he hears waits in memory (RAM) for at most HOLD_S; if nothing has said "keep" by then, it's gone.
Nothing is written before that.

What's kept, in server/memory/clips/ on this computer (never committed, never sent anywhere):
- <person>/<time>.wav: the sound as his microphone gave it, 16 kHz, unfiltered but for the rumble filter.
- index.jsonl: per clip who spoke, when, how loud, what the speech model wrote, what it was corrected to, and,
  if someone later said "no, I said ...", what was really meant (`correct`). Those are the labels a model trains on.

Limits: MAX_MB in all and KEEP_DAYS per clip; the oldest go first. CLIPS=off in server/.env keeps nothing. The dashboard
shows how many there are per person and deletes one person's or all of them.
"""

from __future__ import annotations

import json
import os
import queue
import shutil
import threading
import time
import wave
from pathlib import Path

import numpy as np

from . import memory

FOLDER = "clips"
INDEX = "index.jsonl"
RATE = 16000
HOLD_S = 90.0             # a sentence waits this long in RAM for the word to keep it
HOLD_MOST = 12            # and no more than this many wait at once
MAX_SECONDS = 15.0
MIN_SECONDS = 0.4
SAME_VOICE = 0.50         # a voice print as alike as this to a sure sentence's: the same person (as who.SAME_VOICE)
MAX_MB = float(os.environ.get("CLIPS_MAX_MB") or 300)
KEEP_DAYS = float(os.environ.get("CLIPS_DAYS") or 30)

ENABLED = memory.ENABLED and (os.environ.get("CLIPS") or "").strip().lower() not in ("off", "0", "false", "no")


def _safe(name: str) -> str:
    return "".join(c for c in name.lower() if c.isalnum() or c in "-_")[:40]


class Clips:
    def __init__(self, folder: Path | None = None, threaded: bool = True) -> None:
        self.folder = folder
        self.lock = threading.Lock()              # the waiting sentences
        self.disk = threading.Lock()              # the files and the index
        self.waiting: dict[float, tuple[np.ndarray, dict, float]] = {}   # started_at -> (sound, info, heard at)
        self.jobs: queue.Queue = queue.Queue()
        self.threaded = threaded
        self._worker: threading.Thread | None = None

    def _dir(self) -> Path:
        return (self.folder or memory.MEMORY_DIR) / FOLDER

    # ── from the listening thread: only take note ──────────────────────────
    def heard(self, sound, info: dict, now: float | None = None) -> None:
        """Ears' hook (`ears.on_clip`): a turn has ended. Nothing is written here; it waits for `keep`."""
        if not ENABLED:
            return
        try:
            started_at = float(info["started_at"])
            sound = np.asarray(sound, dtype=np.float32).reshape(-1)
        except (KeyError, TypeError, ValueError):
            return
        if not MIN_SECONDS * RATE <= len(sound) <= MAX_SECONDS * RATE or info.get("source", "robot") != "robot":
            return
        now = now or time.time()
        with self.lock:
            self._drop_old(now)
            self.waiting[started_at] = (sound.copy(), dict(info), now)
            while len(self.waiting) > HOLD_MOST:
                self.waiting.pop(min(self.waiting))

    def _drop_old(self, now: float) -> None:
        for key in [k for k, (_, _, at) in self.waiting.items() if now - at > HOLD_S]:
            self.waiting.pop(key)

    # ── from the brain: this one was for him, and he knows whose it is ─────
    def hold(self, started_at: float | None, print_, text: str = "", try_: bool = False) -> bool:
        """He answered it but doesn't know whose it was. With a voice print it may wait (its HOLD_S from when it was
        heard) for a sure sentence in the same voice; without one it is dropped now."""
        if started_at is None:
            return False
        with self.lock:
            held = self.waiting.get(started_at)
            if held is None:
                return False
            if print_ is None or not ENABLED:
                self.waiting.pop(started_at)
                return False
            held[1]["_print"], held[1]["_text"] = np.asarray(print_, dtype=np.float32), text
            held[1]["_try"] = bool(try_)   # a sentence he let pass: kept only if a later request shows it was a try (fix)
        return True

    def fix(self, started_at: float | None, meant: str, who: str | None, print_, lives_here: bool,
            now: float | None = None) -> bool:
        """A request that worked shows that the sentence at `started_at`, shortly before, was a try at the same
        thing. If its clip is kept already, it gets its true words. If he had let it pass and it still waits, it is
        kept now, with those words: only when he is sure who made the later request, they live here, and the try
        is in the same voice. Otherwise it stays as it was (and goes when its time is up)."""
        meant = " ".join((meant or "").split())[:200]
        if started_at is None or not meant or memory.sensitive(meant):
            return False
        with self.lock:
            held = self.waiting.get(started_at)
            waits = held is not None and held[1].get("_try") and held[1].get("_print") is not None
        if not waits:
            return self.correct(started_at, meant)
        if print_ is None or not who or not lives_here:
            return False
        mine = np.asarray(print_, dtype=np.float32)
        if held[1]["_print"].shape != mine.shape or float(held[1]["_print"] @ mine) < SAME_VOICE:
            return False
        return self.keep(started_at, who, lives_here, "", now, by="a try, put right by a later request", meant=meant)

    def settle(self, who: str, print_, lives_here: bool, now: float | None = None) -> int:
        """He is sure `who` just spoke, in this voice: answered sentences still waiting that sound the same are
        theirs. Returns how many were kept."""
        if print_ is None or not who:
            return 0
        now = now or time.time()
        mine = np.asarray(print_, dtype=np.float32)
        with self.lock:
            self._drop_old(now)
            same = [k for k, (_, info, _) in self.waiting.items()
                    if info.get("_print") is not None and not info.get("_try") and info["_print"].shape == mine.shape
                    and float(info["_print"] @ mine) >= SAME_VOICE]
        return sum(self.keep(k, who, lives_here, "", now, by="the same voice as a sure sentence") for k in same)

    def keep(self, started_at: float | None, who: str | None, lives_here: bool, text: str = "",
             now: float | None = None, by: str = "sure", meant: str = "") -> bool:
        """He answered the sentence that began at `started_at`, and is sure `who` said it. Queued for writing if
        they live here and it isn't sensitive; in every other case the sound is dropped now."""
        if started_at is None:
            return False
        with self.lock:
            held = self.waiting.pop(started_at, None)
        if held is None or not ENABLED or not who or not lives_here or not _safe(who):
            return False
        sound, info, _ = held
        text = text or info.get("_text") or ""
        words = " ".join(str(info.get(k) or "") for k in ("written", "text")) + " " + text
        if memory.sensitive(words):
            return False
        meta = {"who": who, "at": started_at, "seconds": round(len(sound) / RATE, 2),
                "level": info.get("level"), "score": info.get("score"), "written": info.get("written") or "",
                "text": info.get("text") or text or "", "how": info.get("how") or "", "meant": meant, "by": by}
        self.jobs.put((sound, meta, now or time.time()))
        if self.threaded:
            self._start()
        else:
            self.work()
        return True

    def _start(self) -> None:
        if self._worker is None or not self._worker.is_alive():
            self._worker = threading.Thread(target=self.work, daemon=True)
            self._worker.start()

    def work(self) -> None:
        """Write what's queued (off the listening and answering threads)."""
        while True:
            try:
                sound, meta, now = self.jobs.get_nowait()
            except queue.Empty:
                return
            try:
                self._write(sound, meta, now)
            except OSError as e:
                print(f"(clips: couldn't save one: {type(e).__name__})")

    def _write(self, sound: np.ndarray, meta: dict, now: float) -> None:
        name = time.strftime("%Y%m%d-%H%M%S", time.localtime(meta["at"])) + f"-{int(meta['at'] * 1000) % 1000:03d}.wav"
        folder = self._dir() / _safe(meta["who"])
        with self.disk:
            folder.mkdir(parents=True, exist_ok=True)
            pcm = (np.clip(sound, -1.0, 1.0) * 32767).astype("<i2")
            with wave.open(str(folder / name), "wb") as f:
                f.setnchannels(1)
                f.setsampwidth(2)
                f.setframerate(RATE)
                f.writeframes(pcm.tobytes())
            meta = dict(meta, file=f"{_safe(meta['who'])}/{name}", bytes=(folder / name).stat().st_size)
            with (self._dir() / INDEX).open("a") as f:
                f.write(json.dumps(meta, ensure_ascii=False) + "\n")
            self._trim(now)

    # ── the index ──────────────────────────────────────────────────────────
    def index(self) -> list[dict]:
        try:
            lines = (self._dir() / INDEX).read_text().splitlines()
        except OSError:
            return []
        out = []
        for line in lines:
            try:
                e = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(e, dict) and e.get("file"):
                out.append(e)
        return out

    def _save_index(self, entries: list[dict]) -> None:
        path = self._dir() / INDEX
        tmp = path.with_name(INDEX + ".part")
        tmp.write_text("".join(json.dumps(e, ensure_ascii=False) + "\n" for e in entries))
        tmp.replace(path)

    def _trim(self, now: float) -> None:
        """(disk lock held) Past KEEP_DAYS or MAX_MB: the oldest go."""
        entries = sorted(self.index(), key=lambda e: e.get("at", 0))
        total = sum(int(e.get("bytes") or 0) for e in entries)
        keep = []
        for e in entries:
            if now - e.get("at", 0) > KEEP_DAYS * 86400 or total > MAX_MB * 1e6:
                total -= int(e.get("bytes") or 0)
                try:
                    (self._dir() / e["file"]).unlink()
                except OSError:
                    pass
            else:
                keep.append(e)
        if len(keep) != len(entries):
            self._save_index(keep)

    def correct(self, started_at: float, meant: str) -> bool:
        """Someone said what they had really said ("no, I said ..."): the clip's true words, for training."""
        meant = " ".join((meant or "").split())[:200]
        if not meant or memory.sensitive(meant):
            return False
        with self.disk:
            entries = self.index()
            hit = [e for e in entries if abs(e.get("at", 0) - started_at) < 0.01]
            if not hit:
                return False
            hit[0]["meant"] = meant
            self._save_index(entries)
        return True

    def delete(self, who: str | None = None) -> int:
        """The dashboard's delete: one person's clips, or all of them (who None). Returns how many went."""
        with self.lock:
            self.waiting.clear()
        with self.disk:
            entries = self.index()
            if who is None:
                gone = len(entries)
                shutil.rmtree(self._dir(), ignore_errors=True)
                return gone
            key = _safe(who)
            if not key:
                return 0
            stay = [e for e in entries if _safe(e.get("who", "")) != key]
            shutil.rmtree(self._dir() / key, ignore_errors=True)
            if len(stay) != len(entries):
                self._save_index(stay)
            return len(entries) - len(stay)

    def status(self) -> dict:
        with self.disk:
            entries = self.index()
        people: dict[str, dict] = {}
        for e in entries:
            p = people.setdefault(e.get("who", "?"), {"clips": 0, "seconds": 0.0, "corrected": 0})
            p["clips"] += 1
            p["seconds"] = round(p["seconds"] + float(e.get("seconds") or 0), 1)
            p["corrected"] += bool(e.get("meant"))
        return {"on": ENABLED, "people": people, "mb": round(sum(int(e.get("bytes") or 0) for e in entries) / 1e6, 1),
                "max_mb": MAX_MB, "keep_days": KEEP_DAYS}


store = Clips()
