"""Updates Rocky's brain, only to versions his human has agreed to, and puts the old one back if the new one fails.

The rule: the branch `rocky-approved` on GitHub is the one place updates come from. It is moved only after his human
says yes to that exact version. Nothing said to Rocky can name another branch, version or address.

The launcher (launcher.py) runs this, not the brain: the brain is what gets replaced. One update goes like this:
  check     fetch the approved branch; refuse anything that isn't a plain step forward from what runs now
  rehearse  load the new version in a temporary folder, while the old one keeps running
  switch    stop the brain, move the files forward, start the brain
  test      the brain runs, the robot is back, and sound from its microphone arrives, steadily
  watch     two more minutes: if the brain dies by itself, that counts as failing too
A failure at `test` or `watch` puts the old version back, and that version isn't offered again.

Git only touches files it tracks. A version that would change your keys, settings, photos or characters is refused.
Where it is (and which versions failed) is kept in .git/rocky-update.json, so an update cut off half way, by a power
cut say, is undone the next time the launcher starts. Standard library only.
"""

from __future__ import annotations

import io
import json
import os
import shutil
import subprocess
import tarfile
import tempfile
import threading
import time
from collections.abc import Callable
from pathlib import Path

BRANCH = "rocky-approved"
REF = f"refs/remotes/origin/{BRANCH}"
NOTES = "server/whats_new.json"     # [{"id": 1, "says": "one short line, in his words"}, ...]

# Yours, never an update's: a version that adds, changes or removes any of these is refused.
PRIVATE = ("server/.env", "server/settings.json", "server/people/", "server/characters/", "server/faces/custom/",
           "server/debug/", "server/.venv/", "firmware/include/secrets.h")
PRIVATE_OK = ("server/.env.example",)
# Can't be swapped (or put back) by restarting the brain alone: done at the computer.
BY_HAND = ("server/launcher.py", "server/updater.py", "server/requirements.txt", "server/install_launcher.sh")

HEALTH_WAIT = 150.0     # s for the new brain to load, the robot to reconnect and its sound to arrive
HEALTH_STEADY = 8.0     # s all of it must hold without a break
MIC_FRESH = 3.0         # s: sound from the robot's microphone this recent counts as arriving
WATCH_FOR = 120.0       # s after that in which the brain dying by itself still undoes the update


class UpdateError(Exception):
    """Something git or the files said no to; the text is for the log."""


class GitError(UpdateError):
    """Git itself doesn't work on this computer, or isn't let in at GitHub: trying later won't help."""


GITS = ("/opt/homebrew/bin/git", "/usr/local/bin/git", "/usr/bin/git")   # a launcher started at login has a bare PATH
NOT_LET_IN = ("could not read username", "authentication failed", "repository not found", "permission denied")
_git = ""       # the one that worked last


def find_git() -> str:
    """A git that really runs. Being there isn't enough: Apple's /usr/bin/git refuses everything until the Xcode
    license is accepted."""
    global _git
    if _git and os.path.exists(_git):
        return _git
    why = "git isn't installed"
    on_path = [os.path.join(d, "git") for d in os.environ.get("PATH", "").split(os.pathsep) if d]
    for cand in dict.fromkeys((*on_path, *GITS, shutil.which("git"))):
        if not cand or not os.path.exists(cand):
            continue
        try:
            p = subprocess.run([cand, "--version"], capture_output=True, text=True, timeout=10,
                               stdin=subprocess.DEVNULL)
        except (OSError, subprocess.TimeoutExpired) as e:
            why = f"{cand} doesn't run: {type(e).__name__}"
            continue
        if p.returncode == 0:
            _git = cand
            return cand
        why = f"{cand} doesn't run: " + " ".join((p.stderr or p.stdout).split())[:200]
    raise GitError(why)


def _under(path: str, places: tuple[str, ...]) -> bool:
    return any(path == p or (p.endswith("/") and path.startswith(p)) for p in places)


def healthy(status: dict | None, before: dict) -> bool:
    """Whether the brain is as well as it was `before`: whatever worked then works now. Sound is judged by what the
    robot really sends, not by what it says about itself: he once sat there connected and deaf."""
    if status is None:
        return False
    if before.get("listening", True) and not status.get("listening"):
        return False
    if before.get("robot", True):
        if not status.get("robot"):
            return False
        if before.get("mic", "robot") == "robot":
            ago = status.get("robot_mic_ago")
            if status.get("mic") != "robot" or not isinstance(ago, (int, float)) or ago > MIC_FRESH:
                return False
    return True


class Updater:
    """`brain` is the launcher's Brain; status() is the brain's /status (None if it doesn't answer); tell(result,
    says) passes the outcome to the running brain, for him to say."""

    def __init__(self, repo: Path, brain, python: Callable[[], str], status: Callable[[], dict | None],
                 tell: Callable[[str, list[str]], None], env: dict | None = None,
                 files_changed: Callable[[], None] = lambda: None) -> None:
        self.repo, self.brain, self.python = Path(repo), brain, python
        self.status, self.tell, self.env = status, tell, dict(env if env is not None else os.environ)
        self.files_changed = files_changed      # after the files moved, forward or back (may raise)
        self.busy = threading.Lock()    # one check, update or restart at a time

    # ── git and the notebook ──
    def git(self, *args: str, timeout: float = 20, raw: bool = False):
        cmd = [find_git(), "-c", "core.hooksPath=/dev/null", "-C", str(self.repo), *args]
        try:
            p = subprocess.run(cmd, capture_output=True, timeout=timeout, stdin=subprocess.DEVNULL,
                               env={**self.env, "GIT_TERMINAL_PROMPT": "0", "LC_ALL": "C"})
        except (OSError, subprocess.TimeoutExpired) as e:
            raise UpdateError(f"git {args[0]}: {type(e).__name__}") from e
        if p.returncode:
            raise UpdateError(f"git {args[0]}: {p.stderr.decode(errors='replace').strip()[:300]}")
        return p.stdout if raw else p.stdout.decode(errors="replace").strip()

    def _is_ancestor(self, a: str, b: str) -> bool:
        try:
            self.git("merge-base", "--is-ancestor", a, b)
            return True
        except UpdateError:
            return False

    @property
    def _book(self) -> Path:
        return Path(self.git("rev-parse", "--absolute-git-dir")) / "rocky-update.json"

    def _read(self) -> dict:
        try:
            data = json.loads(self._book.read_text())
            return data if isinstance(data, dict) else {}
        except (OSError, ValueError, UpdateError):
            return {}

    def _note(self, **changes) -> None:
        book = self._book
        data = {**self._read(), **changes, "at": round(time.time())}
        tmp = book.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2) + "\n")
        os.replace(tmp, book)

    def log(self, text: str) -> None:
        self.brain.log(f"── update: {text} ──")

    # ── looking for one ──
    def _whats_new(self, commit: str) -> dict[int, str]:
        try:
            entries = json.loads(self.git("show", f"{commit}:{NOTES}"))
            return {int(e["id"]): " ".join(str(e["says"]).split())[:160] for e in entries}
        except (UpdateError, ValueError, TypeError, KeyError):
            return {}

    def plan(self) -> dict:
        """What the approved branch (as last fetched) means for the version running now. `result`: "none",
        "available" (with `commit` and `says`), or "blocked" (with `why`, for the log and the dashboard)."""
        head = self.git("rev-parse", "HEAD")
        try:
            tip = self.git("rev-parse", "--verify", "--quiet", REF + "^{commit}")
        except UpdateError:
            return {"result": "none", "why": "nothing has been approved yet"}
        if self._is_ancestor(tip, head):
            return {"result": "none"}

        def blocked(why: str) -> dict:
            return {"result": "blocked", "why": why, "commit": tip}

        if tip in self._read().get("failed", []):
            return blocked("the newest approved version was tried and failed: it needs a fix first")
        if not self._is_ancestor(head, tip):
            return blocked("the approved version doesn't include everything running now")
        if self.git("status", "--porcelain", "--untracked-files=no"):
            return blocked("someone is in the middle of changing his files")
        changed = self.git("diff", "--name-status", "--no-renames", "-z", head, tip).split("\0")
        for kind, path in zip(changed[::2], changed[1::2]):
            if _under(path, PRIVATE) and path not in PRIVATE_OK:
                return blocked(f"it would touch a private file ({path})")
            if path in BY_HAND:
                return blocked(f"it changes {path}, which has to be done at the computer")
            if kind == "A" and os.path.lexists(self.repo / path):
                return blocked(f"it would overwrite a file that's only on this computer ({path})")
        old = self._whats_new(head)
        says = [line for i, line in sorted(self._whats_new(tip).items()) if i not in old]
        return {"result": "available", "commit": tip, "says": says[-3:]}

    def check(self) -> dict:
        """Ask GitHub, then plan(). Changes nothing that runs."""
        if not self.busy.acquire(blocking=False):
            return {"result": "busy"}
        try:
            try:
                self.git("fetch", "--quiet", "--no-tags", "--prune", "origin", f"+refs/heads/{BRANCH}*:{REF}*",
                         timeout=25)
            except UpdateError as e:
                if isinstance(e, GitError) or any(w in str(e).lower() for w in NOT_LET_IN):
                    raise
                self.log(f"couldn't reach GitHub ({e})")
                return {"result": "offline"}
            out = self.plan()
        except UpdateError as e:
            out = {"result": "broken", "why": str(e)}
        finally:
            self.busy.release()
        self.log("checked: " + out["result"] + (f", {out['why']}" if out.get("why") else ""))
        return out

    # ── doing it ──
    def begin(self, commit: str | None) -> bool:
        """Start an update to `commit`, or with None a plain restart, in the background. False if one is under way,
        or the brain wasn't started here."""
        if not self.brain.running() or not self.busy.acquire(blocking=False):
            return False

        def run() -> None:
            try:
                self._restart() if commit is None else self._install(commit)
            except Exception as e:      # never take the launcher down; recover() tidies up after a half-done one
                self.log(f"stopped by an error: {type(e).__name__}: {e}")
            finally:
                self.busy.release()

        threading.Thread(target=run, daemon=True).start()
        return True

    def _rehearse(self, commit: str) -> None:
        """Load the new brain in a temporary folder. Catches a version that can't even start, with no downtime."""
        with tempfile.TemporaryDirectory(prefix="rocky-update-") as tmp:
            with tarfile.open(fileobj=io.BytesIO(self.git("archive", commit, "server", timeout=60, raw=True))) as tar:
                tar.extractall(tmp, filter="data")
            try:
                p = subprocess.run([self.python(), "-B", "-c", "import brain.main, launcher"], cwd=Path(tmp) / "server",
                                   env=self.env, capture_output=True, text=True, timeout=120,
                                   stdin=subprocess.DEVNULL)
            except (OSError, subprocess.TimeoutExpired) as e:
                raise UpdateError(f"the new version didn't load: {type(e).__name__}") from e
        if p.returncode:
            raise UpdateError("the new version doesn't load: " + (p.stderr.strip().splitlines() or ["?"])[-1][:300])

    def _wait_healthy(self, before: dict) -> bool:
        proc, started, good_since = self.brain.proc, time.monotonic(), None
        while time.monotonic() - started < HEALTH_WAIT:
            if self.brain.proc is not proc or proc.poll() is not None:
                return False
            now = time.monotonic()
            if healthy(self.status(), before):
                good_since = good_since or now
                if now - good_since >= HEALTH_STEADY:
                    return True
            else:
                good_since = None
            time.sleep(0.5)
        return False

    def _install(self, commit: str) -> None:
        plan = self.plan()
        if plan["result"] != "available" or plan["commit"] != commit:   # exactly what was offered, or nothing
            self.log(f"not installed: {plan.get('why') or 'not the version that was offered'}")
            return self.tell("not_installed", [])
        old, before = self.git("rev-parse", "HEAD"), self.status() or {}
        self.log(f"{old[:7]} to {commit[:7]}: trying it out first")
        try:
            self._rehearse(commit)
        except UpdateError as e:
            self.log(f"not installed: {e}")
            self._note(phase="done", result="not_installed", failed=self._failed(commit))
            return self.tell("not_installed", [])
        with self.brain.control:        # nobody else starts or stops him while the files change
            self._note(phase="switching", old=old, new=commit, result=None)
            self.brain.stop()
            self._keep_settings()
            try:
                self.git("merge", "--ff-only", "--quiet", commit, timeout=60)
                self.files_changed()
            except Exception as e:
                self.log(f"{type(e).__name__}: {e}")
                return self._undo(old, commit, before, "the files couldn't be changed")
            self._note(phase="checking")
            self.brain.start()
        if not self._wait_healthy(before):
            return self._undo(old, commit, before, "the new version didn't come back healthy")
        self._note(phase="watching")
        self.log(f"now running {commit[:7]}: robot connected, its sound arrives")
        self.tell("updated", plan["says"])
        proc, until = self.brain.proc, time.monotonic() + WATCH_FOR
        while time.monotonic() < until:
            if self.brain.proc is not proc or self.brain.stopping:
                break                   # someone restarted or stopped him: not the update's doing
            if proc.poll() is not None:
                return self._undo(old, commit, before, "the new version stopped by itself")
            time.sleep(0.5)
        self._note(phase="done", result="updated")

    def _failed(self, commit: str) -> list[str]:
        return [*self._read().get("failed", []), commit][-20:]

    def _back(self, old: str, new: str) -> None:
        """Files back to `old`. --keep refuses, rather than lose anything someone changed meanwhile."""
        head = self.git("rev-parse", "HEAD")
        if head == old:
            return
        if head != new:
            raise UpdateError("his files moved on since the update: not touching them")
        self.git("reset", "--keep", "--quiet", old, timeout=60)
        kept = self._book.with_name("rocky-settings-before.json")
        if kept.exists():       # in case the new version rewrote them in a way the old one can't read
            shutil.copy2(kept, self.repo / "server" / "settings.json")
        self.files_changed()

    def _keep_settings(self) -> None:
        now, kept = self.repo / "server" / "settings.json", self._book.with_name("rocky-settings-before.json")
        kept.unlink(missing_ok=True)
        if now.exists():
            shutil.copy2(now, kept)

    def _undo(self, old: str, new: str, before: dict, why: str) -> None:
        self.log(f"{why}: going back to {old[:7]}")
        with self.brain.control:
            self.brain.stop()
            try:
                self._back(old, new)
            except Exception as e:
                self.log(f"COULDN'T GO BACK, needs a person: {e}")
                self._note(phase="stuck", result="stuck", failed=self._failed(new))
                self.brain.start()
                return
            self._note(phase="done", result="rolled_back", failed=self._failed(new))
            self.brain.start()
        if self._wait_healthy(before):
            self.log(f"back on {old[:7]}, all working")
            self.tell("rolled_back", [])
        else:
            self.log(f"back on {old[:7]}, but he isn't fully back: check his power and WiFi")

    def _restart(self) -> None:
        before = self.status() or {}
        self.brain.restart()
        if self._wait_healthy(before):
            self.log("restarted, all working")
            self.tell("restarted", [])
        else:
            self.log("restarted, but he isn't fully back: check his power and WiFi")

    def recover(self) -> None:
        """At launcher start, before the brain: undo an update that was cut off before it had passed its test. It
        isn't marked as failed, since the interruption may have had nothing to do with it."""
        book = self._read()
        if book.get("phase") not in ("switching", "checking"):
            return
        try:
            self._back(book["old"], book["new"])
            self._note(phase="done", result="interrupted")
            self.log(f"the last one was interrupted: back on {book['old'][:7]}")
        except Exception as e:
            self.log(f"the last one was interrupted and COULDN'T be undone, needs a person: {e}")

    def state(self) -> dict:
        book = self._read()
        return {"busy": self.busy.locked(), "phase": book.get("phase"), "result": book.get("result"),
                "at": book.get("at")}
