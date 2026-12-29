#!/bin/sh
# Rocky on your iPhone: double-click this in Finder, once. It makes a private link from your iPhone to Rocky on this
# Mac (through Tailscale: only your own devices can open it, nothing is put on the internet), then starts him.
# Run it again any time: it changes nothing that's already right.   --off takes the link away.
cd "$(dirname "$0")" || exit 1
PY=.venv/bin/python
if [ ! -x "$PY" ]; then
  echo "Rocky's server isn't set up in this folder yet (see the README)."
  exit 1
fi
exec "$PY" phone_setup.py "$@"
