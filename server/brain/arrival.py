"""Music when you come home: a phone shortcut on the home WiFi can start one of your Sonos Favorites.

    POST http://<this computer>.local:8768/play
    Authorization: Bearer <ARRIVAL_TOKEN>
    {"name": "Dinner Jazz"}
    -> {"ok": true, "message": "Playing Dinner Jazz on the Sonos."}

It has its own port, because everything else he serves (the dashboard, the camera) answers this computer only, and
must stay that way. This port knows one request. It is off, with nothing listening, until ARRIVAL_TOKEN is set in
server/.env. The token is never printed. Music that is already playing is left alone.

    python -m brain.arrival token          make a token if there is none, and copy it (to paste in the shortcut)
    python -m brain.arrival token --new    replace it
    python -m brain.arrival                the address for the shortcut
"""

from __future__ import annotations

import hmac
import ipaddress
import json
import os
import re
import secrets
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from . import music

PORT = 8768
TOKEN_MIN = 32         # a short one someone typed could be guessed: refused
BODY_MAX = 1000        # bytes
TIMEOUT_S = 5.0        # for a phone that connects and then says nothing
ENV_FILE = Path(__file__).resolve().parent.parent / ".env"


def token() -> str:
    return os.environ.get("ARRIVAL_TOKEN", "").strip()


def at_home(address: str) -> bool:
    """A home network's address (192.168.x, 10.x, 172.16-31.x) or this computer: never one from the internet."""
    try:
        return ipaddress.ip_address(address).is_private
    except ValueError:
        return False


class Handler(BaseHTTPRequestHandler):
    timeout = TIMEOUT_S
    server_version, sys_version = "arrival", ""     # don't tell strangers what runs here

    def do_POST(self) -> None:
        if not at_home(self.client_address[0]):
            return self._reply(403, "Not from here.")
        given = self.headers.get("Authorization") or ""
        # Checked before anything else about the request, so a stranger learns nothing. Web pages (Origin) never.
        if self.headers.get("Origin") or not hmac.compare_digest(given.encode("utf-8", "replace"),
                                                                 f"Bearer {self.server.token}".encode()):
            self.server.refused()
            return self._reply(401, "The token is missing or wrong.")
        if self.path != "/play":
            return self._reply(404, "Only /play works here.")
        try:
            size = int(self.headers.get("Content-Length") or "")
        except ValueError:
            size = -1
        if not 0 < size <= BODY_MAX:
            return self._reply(400, "Send a short JSON body with the favorite's name.")
        try:
            name = json.loads(self.rfile.read(size))["name"]
        except (ValueError, KeyError, TypeError, RecursionError):
            name = None
        if not isinstance(name, str) or not name.strip():
            return self._reply(400, "Send a short JSON body with the favorite's name.")
        try:
            said = self.server.play(name)
        except music.Busy as e:
            return self._reply(409, str(e))
        except music.NoSuchFavorite as e:
            return self._reply(404, str(e))
        except Exception as e:      # the speaker, the WiFi, or a surprise: the details are for the log
            print(f"(arrival: {e})")
            return self._reply(503, "The Sonos didn't answer or wouldn't play.")
        print(f"arrival: {said}")
        self._reply(200, said)

    def _reply(self, code: int, message: str) -> None:
        body = json.dumps({"ok": code == 200, "message": message}).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args) -> None:     # nothing a caller sent goes in the log
        pass


class Server(HTTPServer):
    """One request at a time: it's one phone, and a flood can't start more than one thread."""

    def __init__(self, address, secret: str, play) -> None:
        self.token, self.play = secret, play
        self._told = 0.0
        super().__init__(address, Handler)

    def server_bind(self) -> None:      # HTTPServer's looks this computer's name up, which can take many seconds
        import socketserver
        socketserver.TCPServer.server_bind(self)
        self.server_name, self.server_port = "arrival", self.server_address[1]

    def refused(self) -> None:
        if time.monotonic() - self._told > 60 or not self._told:
            self._told = time.monotonic()
            print("(arrival: refused a request without the right token)")

    def handle_error(self, request, client_address) -> None:    # a phone that hung up: no traceback
        print(f"(arrival: {type(sys.exc_info()[1]).__name__})")


def start(port: int = PORT) -> Server | None:
    """Listen, if there is a token. Whatever goes wrong here, he works without it."""
    secret = token()
    if not secret:
        return None
    if len(secret) < TOKEN_MIN:
        print("(arrival: ARRIVAL_TOKEN is too short, so it stays off: python -m brain.arrival token --new)")
        return None
    if not music.controller.wanted():
        print("(arrival: no Sonos is set up, so it stays off)")
        return None
    try:
        srv = Server(("0.0.0.0", port), secret, music.controller.play_if_quiet)
    except OSError as e:
        print(f"(arrival: can't listen on port {port}: {e})")
        return None
    threading.Thread(target=srv.serve_forever, daemon=True, name="arrival").start()
    print(f"arrival: a phone on the home WiFi can start a favorite (port {srv.server_port})")
    return srv


# ── Setting it up (python -m brain.arrival) ──────────────────────────────────

def save_token(new: bool = False, file: Path = ENV_FILE) -> tuple[str, bool]:
    """The token in server/.env, made if there is none (or `new`). Returns (token, whether it was made now)."""
    file = file.resolve()
    text = file.read_text() if file.is_file() else ""
    line = re.compile(r"^[ \t]*ARRIVAL_TOKEN[ \t]*=(.*)$", re.MULTILINE)
    found = line.search(text)
    old = found.group(1).strip().strip("'\"") if found else ""
    if len(old) >= TOKEN_MIN and not new:
        return old, False
    secret = secrets.token_urlsafe(32)
    if found:
        text = text[:found.start()] + f"ARRIVAL_TOKEN={secret}" + text[found.end():]
    else:
        text += ("" if not text or text.endswith("\n") else "\n") + f"ARRIVAL_TOKEN={secret}\n"
    # Beside it, then swapped in: a crash halfway can't cost the other keys. Readable by this user only.
    part = file.with_name(".env.arrival")     # (git ignores .env.*)
    part.unlink(missing_ok=True)
    with os.fdopen(os.open(part, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as f:
        f.write(text)
    os.replace(part, file)
    return secret, True


def address() -> str:
    name = ""
    if sys.platform == "darwin":
        name = subprocess.run(["scutil", "--get", "LocalHostName"], capture_output=True, text=True).stdout.strip()
    return f"http://{name or '<this computer>'}.local:{PORT}/play"


def _main(args: list[str]) -> None:
    if args[:1] == ["token"]:
        secret, made = save_token(new="--new" in args)
        print("Made a new token in server/.env. Restart the brain to use it." if made else "There is a token already.")
        try:
            subprocess.run(["pbcopy"], input=secret, text=True, check=True)
            print("It's copied: paste it in the shortcut after \"Bearer \" (it isn't shown here).")
        except (OSError, subprocess.CalledProcessError):
            print("Couldn't copy it: it's the ARRIVAL_TOKEN line in server/.env.")
    print(f"Address for the shortcut: {address()}")


if __name__ == "__main__":
    _main(sys.argv[1:])
