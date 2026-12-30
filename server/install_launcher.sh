#!/bin/sh
# Start Rocky's dashboard (server/launcher.py) at login, so http://localhost:8766/ is always there and the brain
# server is one click away. macOS: a LaunchAgent for your user. Nothing runs as root.
#
#   server/install_launcher.sh             install (or update) and start it now
#   server/install_launcher.sh --start-brain   same, and also start the brain server whenever the launcher starts
#   server/install_launcher.sh --uninstall     stop it and remove it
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

# Rocky's updates need a git that really runs. Apple's own refuses until the Xcode license is accepted, and a login
# item doesn't look in Homebrew's folders (or anywhere else, like Miniconda) unless told to. Looked for where the login
# item has it now, then on this shell's PATH, then in the usual places; its folder goes on the login item's PATH.
AGENT_PATH="/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin"
OLD_PATH="$("$PY" -c 'import plistlib, sys
print(plistlib.load(open(sys.argv[1], "rb"))["EnvironmentVariables"]["PATH"])' "$PLIST" 2>/dev/null || true)"
GIT_OK=0
LOOK_IN="${OLD_PATH#"$AGENT_PATH"}:$PATH:$AGENT_PATH"   # (a folder added earlier comes first)
OLD_IFS="$IFS"; IFS=:
for d in $LOOK_IN; do
  case "$d" in /*) ;; *) continue ;; esac
  if [ -x "$d/git" ] && "$d/git" --version >/dev/null 2>&1; then
    GIT_OK=1
    case ":$AGENT_PATH:" in *":$d:"*) ;; *) AGENT_PATH="$AGENT_PATH:$d" ;; esac
    break
  fi
done
IFS="$OLD_IFS"
AGENT_PATH="$(printf '%s' "$AGENT_PATH" | sed 's/&/\&amp;/g; s/</\&lt;/g')"   # it goes into XML
if [ "$GIT_OK" = 0 ]; then
  echo "Note: no working git on this Mac, so voice updates won't work (everything else will)."
  echo "Install one with 'brew install git', or accept Apple's license with 'sudo xcodebuild -license'."
fi

START_BRAIN=0
[ "$1" = "--start-brain" ] && START_BRAIN=1
# The log lives in your Library: launchd itself may not write to the Desktop or Documents.
LOG="$HOME/Library/Logs/desk-robot-launcher.log"
mkdir -p "$HOME/Library/LaunchAgents" "$HOME/Library/Logs"

cat > "$PLIST" <<PLISTEOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key><string>$LABEL</string>
  <key>ProgramArguments</key>
  <array><string>$PY</string><string>-u</string><string>$HERE/launcher.py</string></array>
  <key>WorkingDirectory</key><string>$HERE</string>
  <key>EnvironmentVariables</key>
  <dict><key>PATH</key><string>$AGENT_PATH</string><key>ROCKY_START_BRAIN</key><string>$START_BRAIN</string></dict>
  <key>RunAtLoad</key><true/>
  <key>KeepAlive</key><dict><key>SuccessfulExit</key><false/></dict>
  <key>ProcessType</key><string>Interactive</string>
  <key>StandardOutPath</key><string>$LOG</string>
  <key>StandardErrorPath</key><string>$LOG</string>
</dict>
</plist>
PLISTEOF

launchctl bootout "gui/$(id -u)/$LABEL" 2>/dev/null || true
launchctl bootstrap "gui/$(id -u)" "$PLIST"
launchctl kickstart "gui/$(id -u)/$LABEL"   # RunAtLoad doesn't always start it straight away
n=0
until curl -s -o /dev/null -m 2 http://localhost:8766/launcher/state; do
  n=$((n + 1))
  if [ "$n" -ge 30 ]; then
    echo "Installed, but it isn't answering. Last lines of $LOG:"
    tail -5 "$LOG" 2>/dev/null || true
    echo "If they say \"Operation not permitted\", macOS is keeping it out of this folder: allow Python under"
    echo "System Settings > Privacy & Security > Files and Folders (or Full Disk Access), then run this again."
    exit 1
  fi
  sleep 1
done
echo "Installed and running. It starts at login: http://localhost:8766/"
[ "$START_BRAIN" = 1 ] && echo "The brain server starts with it."
echo "The first time the brain uses the microphone, macOS asks for permission for Python: allow it."
