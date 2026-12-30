#!/bin/sh
# Start Rocky's dashboard (server/launcher.py) at login, so http://localhost:8766/ is always there and the brain
# server is one click away. macOS: a LaunchAgent for your user. Nothing runs as root.
#
#   server/install_launcher.sh             install (or update) and start it now
#   server/install_launcher.sh --start-brain   same, and also start the brain server whenever the launcher starts
#                                          (remembered: running this again without it keeps it on)
#   server/install_launcher.sh --uninstall     stop it and remove it
#
# If you have a Rocky app (~/Applications/Rocky.app, a small background app that starts launcher.py), the login item runs
# that instead of Python, so macOS gives its permissions (local network, microphone, folder) to "Rocky". This script
# never changes the app itself: rebuilding it would make macOS ask for all of them again.
#
# Linux: run `python3 server/launcher.py` from your desktop's autostart, or a systemd user service with
#   ExecStart=<repo>/server/.venv/bin/python <repo>/server/launcher.py   and   Restart=on-failure
set -e

LABEL="com.desk-robot.launcher"
PLIST="$HOME/Library/LaunchAgents/$LABEL.plist"
HERE="$(cd "$(dirname "$0")" && pwd)"

if [ "$(uname)" != "Darwin" ]; then
  echo "This script sets up macOS. On Linux, see the note at the top of $0."
  exit 1
fi

if [ "$1" = "--uninstall" ]; then
  launchctl bootout "gui/$(id -u)/$LABEL" 2>/dev/null || true
  rm -f "$PLIST"
  echo "Removed. The dashboard no longer starts at login."
  exit 0
fi

PY="$HERE/.venv/bin/python"
if [ ! -x "$PY" ]; then
  echo "No server/.venv yet. Set up the brain server first (see the README), then run this again."
  exit 1
fi

# Someone's hand-started launcher holds the same port: the new one couldn't start next to it.
if ! launchctl print "gui/$(id -u)/$LABEL" >/dev/null 2>&1 && curl -s -o /dev/null -m 3 http://localhost:8766/launcher/state; then
  echo "Rocky's launcher is already running, started by hand. Stop that one first, then run this again."
  exit 1
fi

START_BRAIN=keep
[ "$1" = "--start-brain" ] && START_BRAIN=1
# The log lives in your Library: launchd itself may not write to the Desktop or Documents.
LOG="$HOME/Library/Logs/desk-robot-launcher.log"
mkdir -p "$HOME/Library/LaunchAgents" "$HOME/Library/Logs"

# Writes the login item, keeping what the installed one has worked out: the app, the PATH with a git that runs, and
# whether the brain starts too. Stops here, with nothing changed, if it can't.
"$PY" - "$LABEL" "$PLIST" "$HERE" "$PY" "$LOG" "$START_BRAIN" "$HOME/Applications/Rocky.app" <<'PYEOF'
import os
import plistlib
import subprocess
import sys
from pathlib import Path

label, plist, here, py, log, start_brain, app = sys.argv[1:]
plist, app = Path(plist), Path(app)
try:
    old = plistlib.loads(plist.read_bytes())
except (OSError, plistlib.InvalidFileException, ValueError):
    old = {}
old_env = old.get("EnvironmentVariables", {})

# What it runs. The app has the folder it starts built in: one made for another folder would start the wrong Rocky.
item = {"Label": label}
runs = app / "Contents/MacOS/Rocky"
if os.access(runs, os.X_OK):
    folder = os.path.join(os.path.basename(os.path.dirname(here)), "server")
    if folder.encode() not in runs.read_bytes():
        sys.exit(f"{app} starts a Rocky in another folder than {here}. Nothing was changed.\n"
                 "Rebuild the app for this folder, or move it away to run Python directly.")
    item["ProgramArguments"] = [str(runs)]
    item["AssociatedBundleIdentifiers"] = [plistlib.loads((app / "Contents/Info.plist").read_bytes())["CFBundleIdentifier"]]
    print(f"Runs through {app}.")
elif ".app/" in (old.get("ProgramArguments") or [""])[0]:
    sys.exit(f"The login item runs {old['ProgramArguments'][0]}, which is gone. Nothing was changed.\n"
             "Put the app back, or run this with --uninstall first to go back to Python.")
else:
    item["ProgramArguments"] = [py, "-u", f"{here}/launcher.py"]

# Voice updates need a git that really runs. Apple's own refuses until the Xcode license is accepted, and a login item
# doesn't look in Homebrew's or Miniconda's folders unless told to.
usual = ["/opt/homebrew/bin", "/usr/local/bin", "/usr/bin", "/bin", "/usr/sbin", "/sbin"]


def folders(path: str) -> list[str]:
    return [d for d in dict.fromkeys(path.split(":")) if d.startswith("/")]


def git_in(places: list[str]) -> str | None:
    for d in places:
        git = os.path.join(d, "git")
        try:
            if os.access(git, os.X_OK) and subprocess.run([git, "--version"], capture_output=True, timeout=10,
                                                          stdin=subprocess.DEVNULL).returncode == 0:
                return d
        except (OSError, subprocess.TimeoutExpired):
            pass
    return None


path = folders(old_env.get("PATH", ""))
if git_in(path) is None:
    found = git_in(folders(os.environ.get("PATH", "")) + usual)
    path = usual + ([found] if found and found not in usual else [])
    if found is None:
        print("Note: no working git on this Mac, so voice updates won't work (everything else will).\n"
              "Install one with 'brew install git', or accept Apple's license with 'sudo xcodebuild -license'.")

item.update({
    "WorkingDirectory": here,
    "EnvironmentVariables": {**old_env, "PATH": ":".join(path),
                             "ROCKY_START_BRAIN": old_env.get("ROCKY_START_BRAIN", "0") if start_brain == "keep"
                             else start_brain},
    "RunAtLoad": True,
    "KeepAlive": {"SuccessfulExit": False},
    "ProcessType": "Interactive",
    "StandardOutPath": log,
    "StandardErrorPath": log,
})
new = plist.with_suffix(".new")
new.write_bytes(plistlib.dumps(item))
os.replace(new, plist)
if item["EnvironmentVariables"]["ROCKY_START_BRAIN"] == "1":
    print("The brain server starts with it.")
PYEOF

launchctl bootout "gui/$(id -u)/$LABEL" 2>/dev/null || true
n=0
while launchctl print "gui/$(id -u)/$LABEL" >/dev/null 2>&1 && [ "$n" -lt 20 ]; do   # the old one is still stopping
  n=$((n + 1))
  sleep 1
done
launchctl bootstrap "gui/$(id -u)" "$PLIST"
launchctl kickstart "gui/$(id -u)/$LABEL"   # RunAtLoad doesn't always start it straight away
n=0
until curl -s -o /dev/null -m 2 http://localhost:8766/launcher/state; do
  n=$((n + 1))
  if [ "$n" -ge 30 ]; then
    echo "Installed, but it isn't answering. Last lines of $LOG:"
    tail -5 "$LOG" 2>/dev/null || true
    echo "If they say \"Operation not permitted\", macOS is keeping it out of this folder: allow Rocky (or Python) under"
    echo "System Settings > Privacy & Security > Files and Folders (or Full Disk Access), then run this again."
    exit 1
  fi
  sleep 1
done
echo "Installed and running. It starts at login: http://localhost:8766/"
echo "The first time the brain uses the microphone, macOS asks for permission for Rocky (or Python): allow it."
