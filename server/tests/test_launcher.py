"""The launcher's start / stop / restart (launcher.py): two restarts at once must not start two brains. No real
brain: the process is faked."""

import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

import launcher


class FakeProc:
    started = []

    def __init__(self, *args, **kwargs):
        self.code = None
        self.ended = threading.Event()
        self.stdin = mock.Mock()
        self.stdout = iter(())
        FakeProc.started.append(self)
        time.sleep(0.05)   # starting takes a moment: the window two restarts used to slip through together

    def poll(self):
        return self.code

    def wait(self, timeout=None):
        if timeout is None:            # the launcher's reader thread: until it's stopped
            self.ended.wait()
        elif self.code is None:        # stop() after "quit": it quits
            self.end(0)
        return self.code

    def end(self, code):
        self.code = code
        self.ended.set()

    def terminate(self):
        self.end(-15)

    kill = terminate


class RestartTests(unittest.TestCase):
    def setUp(self):
        FakeProc.started = []
        for target, name, value in ((launcher.subprocess, "Popen", FakeProc),
                                    (launcher.Brain, "external", lambda self: False)):
            patcher = mock.patch.object(target, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_two_restarts_at_once_leave_one_brain_running(self):
        b = launcher.Brain()
        b.start()
        threads = [threading.Thread(target=b.restart) for _ in range(2)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        running = [p for p in FakeProc.started if p.poll() is None]
        self.assertEqual(len(running), 1)
        self.assertIs(running[0], b.proc)   # the one it can stop is the one running
        self.assertEqual(len(FakeProc.started), 3)   # the first, then one per restart, one after the other

    def test_two_starts_at_once_start_one(self):
        b = launcher.Brain()
        results = []
        threads = [threading.Thread(target=lambda: results.append(b.start())) for _ in range(2)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(sorted(results), ["already running", "started"])
        self.assertEqual(len(FakeProc.started), 1)


class NewFilesTests(unittest.TestCase):
    """His files change while the launcher runs: it must know the new settings, not refuse or drop them. In a process
    and a copy of its own, as it swaps modules."""

    SCRIPT = """
import sys
from pathlib import Path
from unittest import mock
import launcher
from brain import settings as first
path = Path(first.__file__)
text = path.read_text()
mark = '        "awake_seconds":'
def ways():
    launcher.settings.update({"rocky": {"brand_new": True}})
    return launcher.settings.load()["rocky"]["brand_new"]
with mock.patch.object(launcher.subprocess, "Popen", side_effect=OSError), \\
        mock.patch.object(launcher.Brain, "external", lambda self: False):
    def start():
        try:
            launcher.brain.start()
        except OSError:
            pass
    start()
    assert launcher.settings is first                      # nothing changed: nothing reloaded
    (path.parent / "helper_new.py").write_text("DEFAULT = False")
    path.write_text(text.replace("from . import computer", "from . import computer, helper_new").replace(
        mark, '        "brand_new": (helper_new.DEFAULT, "bool", None),\\n' + mark))
    start()
    assert ways() and launcher.config._settings is launcher.settings
    good = launcher.settings
    path.write_text("this is not python")
    start()
    assert launcher.settings is good and ways()            # a broken file: it keeps what works
    from brain import settings as now
    assert now is good
    assert any("don't load" in line for _, line in launcher.brain.lines)
print("fine")
"""

    def test_new_settings_are_known_at_the_next_start(self):
        with tempfile.TemporaryDirectory() as tmp:
            here = Path(launcher.__file__).parent
            shutil.copytree(here / "brain", Path(tmp) / "brain", ignore=shutil.ignore_patterns("__pycache__"))
            shutil.copytree(here / "faces", Path(tmp) / "faces", ignore=shutil.ignore_patterns("custom"))
            for name in ("launcher.py", "updater.py"):
                shutil.copy(here / name, tmp)
            p = subprocess.run([sys.executable, "-B", "-c", self.SCRIPT], cwd=tmp, capture_output=True, text=True)
            self.assertEqual(p.stdout.strip().splitlines()[-1:], ["fine"], p.stderr)


if __name__ == "__main__":
    unittest.main()
