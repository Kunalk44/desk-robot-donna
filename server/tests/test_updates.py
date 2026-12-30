"""Updating by voice: what counts as asking (brain/updates.py), and the update itself (updater.py) on real git
repositories in a temporary folder, with a small stand-in for the brain."""

import asyncio
import json
import os
import plistlib
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

import updater
from brain import main, people, updates
from brain.ears import normalize

GOOD = {"listening": True, "robot": True, "mic": "robot", "robot_mic_ago": 0.1}


class PhraseTests(unittest.TestCase):
    def test_asking(self):
        for text, want in {
            "check for updates": {"check"}, "can you check for updates please": {"check"},
            "do you have any updates": {"check"}, "any new updates": {"check"}, "update yourself": {"check"},
            "see if there's a new update": {"check"}, "restart": {"restart"}, "please restart yourself": {"restart"},
            "restart and check for updates": {"check", "restart"},
            "can you just restart and check for updates": {"check", "restart"},
        }.items():
            self.assertEqual(updates.asked(text, called=True), want, text)

    def test_not_asking(self):
        for text in ("how do i restart my router", "restart the song", "any updates on the weather",
                     "check my email for updates", "what is an update", "update my calendar", "", "check"):
            self.assertEqual(updates.asked(text, called=True), set(), text)

    def test_a_bare_restart_needs_his_name_and_no_game(self):
        self.assertEqual(updates.asked("restart", called=False), set())
        self.assertEqual(updates.asked("restart", called=True, playing=True), set())
        self.assertEqual(updates.asked("restart yourself", called=False), {"restart"})
        self.assertEqual(updates.asked("rocky restart", called=False), {"restart"})      # without the "hey"
        self.assertEqual(updates.asked("rocky check for updates", called=False), {"check"})
        self.assertEqual(updates.asked("rocky restart", called=False, playing=True), set())
        self.assertEqual(updates.asked("rocky how do i restart my router", called=False), set())

    def test_the_answer(self):
        now = time.time()
        for text, want in {"yes": "yes", "yes please install it": "yes", "install it": "yes", "sure": "yes",
                           "no": "no", "yes but not now": "no", "ok wait": "no", "don't": "no",
                           "what's the weather": None,
                           "ok so tell me again what the weather was like on tuesday": None}.items():
            o = updates.Offer()
            o.make("abc")
            self.assertEqual(o.answer(text, now + 1), want, text)
            self.assertEqual(o.take(), "abc" if want == "yes" else None)
            self.assertIsNone(o.answer("yes", now + 2), text)     # only the next thing you say can take it

    def test_a_yes_too_late_or_with_no_offer(self):
        o = updates.Offer()
        self.assertIsNone(o.answer("yes", time.time()))
        o.make("abc")
        self.assertIsNone(o.answer("yes", time.time() + updates.OFFER_S + 5))

    def test_who_may(self):
        roster = {"ann": {"human": True, "home": True}, "bo": {"human": False, "home": True},
                  "cy": {"human": False, "home": False}}
        ok = lambda rule, *here: updates.allowed(rule, list(here), roster)
        self.assertTrue(ok("household", "Ann") and ok("household", "Bo") and ok("anyone") and ok("owner", "Ann"))
        self.assertFalse(ok("household", "Cy") or ok("household") or ok("owner", "Bo") or ok("household", "Zed"))


class ConversationTests(unittest.TestCase):
    """What you say, through his real listening code; the launcher, his voice and his model are faked."""

    def setUp(self):
        self.said, self.asked, self.here = [], [], ["Ann"]
        self.found = {"result": "available", "commit": "abc", "says": ["Songs."]}
        settings = main.settings.defaults()

        async def say(line, face="neutral"):
            self.assertIn(face, main.config.EMOTIONS)
            self.said.append(line)

        async def nothing(*args, **kwargs):
            return True

        def launcher(what, body=None):
            self.asked.append((what, body))
            return self.found if what == "check" else {"ok": True}

        self.model = mock.AsyncMock(return_value=True)
        roster = {"ann": {"human": True, "home": True}}
        for target, name, value in ((main, "update_say", say), (main, "wake_up", nothing), (main, "converse", self.model),
                                    (main, "send_to_robot", nothing), (updates, "launcher", launcher),
                                    (main, "current_settings", settings), (main, "update_offer", updates.Offer()),
                                    (people, "roster", lambda: roster), (main, "awake_until", 0.0),
                                    # nothing left over from other tests: a game still on makes "restart" mean the game
                                    (main, "game", main.pictionary.Game()), (main, "focus", main.focus_mode.Focus()),
                                    (main, "watcher", main.watch_mode.Watcher()), (main, "_called_at", 0.0),
                                    (main, "first_hello", main.FirstHello("")),
                                    (people.recognizer, "here", lambda: self.here)):
            p = mock.patch.object(target, name, value)
            p.start()
            self.addCleanup(p.stop)
        p = mock.patch("builtins.print")
        p.start()
        self.addCleanup(p.stop)

    def hear(self, *texts):
        async def go():
            for text in texts:
                now = time.time()
                await main._handle_heard((text, now, now, now, 1.0))
        asyncio.run(go())

    def test_check_then_yes(self):
        self.hear("Hey Rocky, check for updates.", "Yes, install it!")
        self.assertEqual(self.asked, [("check", None), ("install", {"commit": "abc"})])
        self.assertIn("Songs.", self.said[0])
        self.assertEqual(self.said[1], updates.LINES["installing"])
        self.model.assert_not_called()

    def test_check_then_no_or_something_else(self):
        self.hear("Hey Rocky, check for updates.", "No, later.")
        self.assertEqual(self.said[-1], updates.LINES["later"])
        self.hear("Hey Rocky, check for updates.", "What's nine times nine?", "Yes.")
        self.assertNotIn("install", [w for w, _ in self.asked])

    def test_a_stranger_cannot_say_yes(self):
        self.here = ["Zed"]
        real = main.update_allowed
        with mock.patch.object(main, "update_allowed", lambda: real(wait=0)):
            self.hear("Hey Rocky, check for updates.", "Yes.")
        self.assertEqual(self.said[-1], updates.LINES["who"])
        self.assertEqual([w for w, _ in self.asked], ["check"])

    def test_restart_and_both(self):
        self.hear("Hey Rocky, restart.")
        self.assertEqual(self.asked, [("restart", None)])
        self.asked.clear()
        self.found = {"result": "none"}
        self.hear("Hey Rocky, restart and check for updates.")
        self.assertEqual([w for w, _ in self.asked], ["check", "restart"])

    def test_not_talking_to_him(self):
        self.hear("Check for updates.", "Restart yourself.")
        self.assertEqual(self.asked, [])

    def test_every_outcome_has_a_line(self):
        for result in ("none", "offline", "busy", "blocked", "broken"):
            self.said.clear()
            self.found = {"result": result}
            self.hear("Hey Rocky, check for updates.")
            self.assertEqual(self.said, [updates.LINES[result]])
        self.assertEqual(normalize("Don't."), "don't")      # the _NO pattern relies on the apostrophe staying


class HealthTests(unittest.TestCase):
    def test_deaf_is_not_healthy(self):
        self.assertTrue(updater.healthy(GOOD, GOOD))
        for change in ({"robot_mic_ago": None}, {"robot_mic_ago": 20}, {"robot": False}, {"listening": False},
                       {"mic": "mac"}):
            self.assertFalse(updater.healthy({**GOOD, **change}, GOOD), change)
        self.assertFalse(updater.healthy(None, GOOD))

    def test_what_was_off_before_may_stay_off(self):
        self.assertTrue(updater.healthy({"listening": True, "robot": False}, {"listening": True, "robot": False}))


class FakeProc:
    code = None

    def poll(self):
        return self.code


class FakeBrain:
    """The launcher's Brain, as far as the updater is concerned. What it's like depends on the files it starts from."""

    def __init__(self, repo):
        self.repo, self.control, self.stopping, self.proc, self.lines = repo, threading.RLock(), False, None, []
        self.starts = 0
        self.start()

    def running(self):
        return self.proc is not None and self.proc.poll() is None

    def start(self):
        self.stopping, self.proc = False, FakeProc()
        self.starts += 1
        self.kind = (self.repo / "server/brain/kind.txt").read_text().strip()
        if self.kind == "dies":
            self.proc.code = 1

    def stop(self):
        self.stopping, self.proc.code = True, 0

    def restart(self):
        self.stop()
        self.start()

    def log(self, text):
        self.lines.append(text)

    def status(self):
        if not self.running():
            return None
        return {**GOOD, "robot_mic_ago": None} if self.kind == "deaf" else dict(GOOD)


@unittest.skipIf(os.name == "nt", "a shell script")
class InstallerTests(unittest.TestCase):
    """install_launcher.sh, with stand-ins for the Mac's own commands."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.home, self.stubs, server = self.dir / "home", self.dir / "stubs", self.dir / "server"
        (server / ".venv/bin").mkdir(parents=True)
        self.home.mkdir()
        (server / ".venv/bin/python").symlink_to(sys.executable)
        self.script = server / "install_launcher.sh"
        self.script.write_text((Path(updater.__file__).parent / "install_launcher.sh").read_text())
        # launchctl and curl as they'd be with a login item that starts fine: loaded or not is a file
        on = f"'{self.dir}/loaded'"
        self.command(self.stubs, "uname", "echo Darwin")
        self.command(self.stubs, "curl", f"[ -e {on} ]")
        self.command(self.stubs, "launchctl", f'case "$1" in print) [ -e {on} ];; bootstrap) touch {on};; '
                                              f"bootout) rm -f {on};; esac")
        self.plist = self.home / "Library/LaunchAgents/com.desk-robot.launcher.plist"
        self.app = self.home / "Applications/Rocky.app"

    def command(self, folder, name, body):
        folder.mkdir(exist_ok=True)
        (folder / name).write_text(f"#!/bin/sh\n{body}\n")
        (folder / name).chmod(0o755)
        return folder

    def make_app(self, starts):
        (self.app / "Contents/MacOS").mkdir(parents=True, exist_ok=True)
        self.command(self.app / "Contents/MacOS", "Rocky", f"# starts {starts}")
        (self.app / "Contents/Info.plist").write_bytes(plistlib.dumps({"CFBundleIdentifier": "com.example.rocky"}))

    def run_it(self, *extra_path, args=("--start-brain",), ok=True):
        p = subprocess.run(["sh", str(self.script), *args], capture_output=True, text=True,
                           env={"HOME": str(self.home), "PATH": ":".join([str(self.stubs), *map(str, extra_path),
                                                                          "/usr/bin", "/bin"])})
        self.assertEqual(p.returncode == 0, ok, p.stdout + p.stderr)
        return plistlib.loads(self.plist.read_bytes()) if self.plist.exists() else None

    def test_the_git_of_your_shell_is_kept_when_run_again_without_it(self):
        refuses = self.command(self.dir / "apple", "git", "exit 69")
        works = self.command(self.dir / "mini & conda", "git", "echo git version 2")
        path = self.run_it(refuses, works)["EnvironmentVariables"]["PATH"].split(":")
        self.assertIn(str(works), path)
        self.assertNotIn(str(refuses), path)
        again = self.run_it()["EnvironmentVariables"]["PATH"].split(":")     # from another shell
        self.assertEqual(again, path)

    def test_a_login_item_that_works_is_kept_as_it_is(self):
        self.make_app(self.script.parent)
        works = self.command(self.dir / "conda", "git", "echo git version 2")
        mine = {"Label": "com.desk-robot.launcher", "ProgramArguments": [str(self.app / "Contents/MacOS/Rocky")],
                "AssociatedBundleIdentifiers": ["com.example.rocky"], "WorkingDirectory": str(self.script.parent),
                "EnvironmentVariables": {"ROCKY_START_BRAIN": "1", "PATH": f"{works}:/opt/homebrew/bin:/usr/bin:/bin"},
                "RunAtLoad": True, "KeepAlive": {"SuccessfulExit": False}, "ProcessType": "Interactive",
                "StandardOutPath": str(self.home / "Library/Logs/desk-robot-launcher.log"),
                "StandardErrorPath": str(self.home / "Library/Logs/desk-robot-launcher.log")}
        self.plist.parent.mkdir(parents=True)
        self.plist.write_bytes(plistlib.dumps(mine))
        (self.dir / "loaded").touch()
        before = (self.app / "Contents/MacOS/Rocky").stat().st_mtime_ns
        for args in ((), ("--start-brain",)):
            self.assertEqual(self.run_it(args=args), mine)
        self.assertEqual((self.app / "Contents/MacOS/Rocky").stat().st_mtime_ns, before)

    def test_the_app_is_used_even_after_an_uninstall(self):
        self.make_app(self.script.parent)
        self.run_it()
        self.run_it(args=("--uninstall",))
        self.assertFalse(self.plist.exists())
        self.assertEqual(self.run_it()["ProgramArguments"], [str(self.app / "Contents/MacOS/Rocky")])

    def test_it_never_falls_back_to_python_by_itself(self):
        self.make_app(self.script.parent)
        item = self.run_it()
        self.make_app("/another/place/server")
        self.assertEqual(self.run_it(ok=False), item)
        shutil.rmtree(self.app)
        self.assertEqual(self.run_it(ok=False), item)
        self.assertTrue((self.dir / "loaded").exists())       # and he's still running

    def test_without_an_app_it_runs_python(self):
        item = self.run_it(args=())
        self.assertEqual(item["ProgramArguments"][1:], ["-u", str(self.script.parent / "launcher.py")])
        self.assertEqual(item["EnvironmentVariables"]["ROCKY_START_BRAIN"], "0")


class UpdateTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        base = Path(tmp.name)
        self.hub, self.dev, self.live = base / "hub.git", base / "dev", base / "live"
        self.env = {**os.environ, "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_SYSTEM": os.devnull,
                    **{f"GIT_{w}_{k}": v for w in ("AUTHOR", "COMMITTER") for k, v in
                       (("NAME", "t"), ("EMAIL", "t@example.com"))}}
        self.git(base, "init", "-q", "--bare", str(self.hub))
        self.git(base, "init", "-q", "-b", "work", str(self.dev))
        self.git(self.dev, "remote", "add", "origin", str(self.hub))
        self.old = self.release({"server/brain/__init__.py": "", "server/brain/main.py": "", "server/launcher.py": "",
                                 "server/brain/kind.txt": "good", ".gitignore": "server/.env\nserver/settings.json\n",
                                 updater.NOTES: '[{"id": 1, "says": "First."}]'}, approve=False)
        self.git(base, "clone", "-q", "-b", "work", str(self.hub), str(self.live))
        (self.live / "server/.env").write_text("KEY=secret")
        (self.live / "server/settings.json").write_text('{"mine": 1}')
        self.told, self.reloads = [], 0
        self.brain = FakeBrain(self.live)
        self.up = updater.Updater(self.live, self.brain, lambda: sys.executable, self.brain.status,
                                  lambda result, says: self.told.append((result, says)), self.env, self.reloaded)
        for name, value in (("HEALTH_WAIT", 1.5), ("HEALTH_STEADY", 0.3), ("WATCH_FOR", 0.8)):
            p = mock.patch.object(updater, name, value)
            p.start()
            self.addCleanup(p.stop)

    def reloaded(self):
        self.reloads += 1

    def git(self, where, *args):
        return subprocess.run(["git", "-C", str(where), *args], env=self.env, check=True, capture_output=True,
                              text=True).stdout.strip()

    def release(self, files, approve=True, amend=False):
        for name, text in files.items():
            p = self.dev / name
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(text)
        self.git(self.dev, "add", "-Af")
        self.git(self.dev, "commit", "-qm", "x", *(["--amend"] if amend else []))
        self.git(self.dev, "push", "-qf", "origin", "work", *(["work:rocky-approved"] if approve else []))
        return self.git(self.dev, "rev-parse", "HEAD")

    def head(self):
        return self.git(self.live, "rev-parse", "HEAD")

    def install(self, commit, during=None):
        self.assertTrue(self.up.begin(commit))
        if during:
            during()
        self.assertTrue(self.up.busy.acquire(timeout=30))
        self.up.busy.release()

    def wait_phase(self, phase):
        until = time.time() + 10
        while self.up.state()["phase"] != phase and time.time() < until:
            time.sleep(0.02)
        self.assertEqual(self.up.state()["phase"], phase)

    def test_nothing_approved(self):
        self.release({"a.txt": "not approved"}, approve=False)
        self.assertEqual(self.up.check()["result"], "none")

    def test_a_good_one(self):
        new = self.release({"a.txt": "1", updater.NOTES: '[{"id": 1, "says": "First."}, {"id": 2, "says": "Songs."}]'})
        found = self.up.check()
        self.assertEqual(found, {"result": "available", "commit": new, "says": ["Songs."]})
        self.assertEqual(self.head(), self.old)     # looking changes nothing
        self.install(new)
        self.assertEqual((self.head(), self.told, self.reloads), (new, [("updated", ["Songs."])], 1))
        self.assertEqual((self.live / "server/.env").read_text(), "KEY=secret")
        self.assertEqual((self.live / "server/settings.json").read_text(), '{"mine": 1}')
        self.assertEqual(self.up.check()["result"], "none")

    def test_ones_that_come_back_broken_are_undone_and_not_offered_again(self):
        for kind in ("deaf", "dies"):
            with self.subTest(kind):
                self.told.clear()
                bad = self.release({"server/brain/kind.txt": kind})
                self.assertEqual(self.up.check()["result"], "available")
                self.install(bad)
                self.assertEqual((self.head(), self.told), (self.old, [("rolled_back", [])]))
                self.assertTrue(self.brain.running() and self.brain.kind == "good")
                self.assertEqual(self.up.check()["result"], "blocked")
        fixed = self.release({"server/brain/kind.txt": "good\n"})       # the next one is offered as usual
        self.assertEqual(self.up.check()["commit"], fixed)

    def test_settings_the_bad_version_rewrote_come_back(self):
        bad = self.release({"server/brain/kind.txt": "deaf"})
        self.up.check()

        def rewrite():
            self.wait_phase("checking")
            (self.live / "server/settings.json").write_text("{}")
        self.install(bad, rewrite)
        self.assertEqual((self.live / "server/settings.json").read_text(), '{"mine": 1}')

    def test_dying_soon_after_undoes_it_too(self):
        new = self.release({"a.txt": "1"})
        self.up.check()

        def die():
            self.wait_phase("watching")
            self.brain.proc.code = 1
        self.install(new, die)
        self.assertEqual((self.head(), [r for r, _ in self.told]), (self.old, ["updated", "rolled_back"]))

    def test_stopping_him_yourself_soon_after_does_not(self):
        new = self.release({"a.txt": "1"})
        self.up.check()

        def stop():
            self.wait_phase("watching")
            self.brain.stop()
        self.install(new, stop)
        self.assertEqual(self.head(), new)

    def test_one_that_cannot_load_never_stops_him(self):
        bad = self.release({"server/brain/main.py": "import nonsense_xyz"})
        self.up.check()
        self.install(bad)
        self.assertEqual((self.head(), self.told, self.brain.starts), (self.old, [("not_installed", [])], 1))

    def test_refused(self):
        def why():
            found = self.up.check()
            self.assertEqual(found["result"], "blocked", found)
            return found["why"]
        self.release({"server/.env": "KEY=theirs"})
        self.assertIn("private", why())
        self.git(self.dev, "reset", "-q", "--hard", self.old)
        self.release({"server/requirements.txt": "x"})
        self.assertIn("at the computer", why())
        self.git(self.dev, "reset", "-q", "--hard", self.old)
        self.release({"mine.txt": "theirs"})
        (self.live / "mine.txt").write_text("mine")
        self.assertIn("only on this computer", why())
        (self.live / "mine.txt").unlink()
        (self.live / "server/brain/main.py").write_text("# half done")
        self.assertIn("in the middle", why())
        self.git(self.live, "checkout", "-q", ".")
        self.release({"a.txt": "rewritten"}, amend=True)
        self.assertEqual(self.up.check()["result"], "available")
        self.git(self.live, "commit", "-q", "--allow-empty", "-m", "only here")
        self.assertIn("doesn't include everything", why())

    def test_only_the_version_that_was_offered(self):
        first = self.release({"a.txt": "1"})
        self.up.check()
        for other in (self.release({"a.txt": "2"}, approve=False), "main", "--force", "0" * 40):
            self.told.clear()
            self.install(other)
            self.assertEqual((self.head(), self.told), (self.old, [("not_installed", [])]))
        self.assertEqual(self.up.plan()["commit"], first)

    def test_cut_off_half_way(self):
        new = self.release({"a.txt": "1"})
        self.up.check()
        self.up._note(phase="switching", old=self.old, new=new)
        self.git(self.live, "merge", "-q", "--ff-only", new)     # and then the power went
        self.up.recover()
        self.assertEqual(self.head(), self.old)
        self.assertEqual(self.up.check()["result"], "available")   # not its fault: still on offer

    def test_no_github(self):
        self.git(self.live, "remote", "set-url", "origin", str(self.hub) + "-gone")
        self.assertEqual(self.up.check()["result"], "offline")

    def fake_git(self, name, script):
        p = self.live.parent / name
        p.write_text("#!/bin/sh\n" + script)
        p.chmod(0o755)
        return str(p)

    def test_a_git_that_is_there_but_refuses_is_passed_over(self):
        refuses = self.fake_git("apple-git", "echo 'You have not agreed to the Xcode license' >&2; exit 69\n")
        bad, good = self.live.parent / "bad", self.live.parent / "good"
        for folder, target in ((bad, refuses), (good, updater.shutil.which("git"))):
            folder.mkdir()
            (folder / "git").symlink_to(target)
        with mock.patch.object(updater, "_git", ""), mock.patch.object(updater, "GITS", ()):
            with mock.patch.dict(os.environ, {"PATH": f"{bad}:{good}"}):    # further along the PATH counts too
                self.assertEqual(updater.find_git(), str(good / "git"))
        with mock.patch.object(updater, "_git", ""), mock.patch.object(updater, "GITS", ()):
            with mock.patch.dict(os.environ, {"PATH": str(bad)}):
                found = self.up.check()
        self.assertEqual(found["result"], "broken")
        self.assertIn("Xcode license", found["why"])

    def test_not_let_in_is_not_offline(self):
        real = self.up.git

        def git(*args, **kwargs):
            if args[0] == "fetch":
                raise updater.UpdateError("git fetch: fatal: could not read Username for 'https://github.com'")
            return real(*args, **kwargs)
        with mock.patch.object(self.up, "git", git):
            self.assertEqual(self.up.check()["result"], "broken")

    def test_restart(self):
        self.install(None)
        self.assertEqual((self.told, self.brain.starts, self.head()), ([("restarted", [])], 2, self.old))

    def test_whats_new_file_is_readable(self):
        entries = json.loads((Path(updater.__file__).parent / "whats_new.json").read_text())
        self.assertEqual(len({e["id"] for e in entries}), len(entries))
        self.assertTrue(all(0 < len(e["says"]) <= 160 for e in entries))


if __name__ == "__main__":
    unittest.main()
