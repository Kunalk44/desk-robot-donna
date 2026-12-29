"""Rocky on your iPhone: a page that stands in for the robot's body.

The phone's browser speaks the robot's own protocol (docs/protocol.md): its microphone, camera and speaker take the
place of the robot's, and his face is drawn on its screen. So everything he does on the desk works there too, except
moving his neck. main.py runs the conversation; this module serves the page and decides who may open it.

    http://127.0.0.1:8768/            this computer only
    https://<this-mac>.ts.net:8768/   your phone, through Tailscale Serve (server/phone_setup.command sets it up)

iPhones give a web page the microphone and camera only over HTTPS. Tailscale supplies that, and a private network of
your own devices, so nothing here is open to the internet or to the WiFi. On top of that, only the Tailscale account
named in PHONE_LOGIN (server/.env, written by the setup) is let in: Tailscale Serve says who is asking in a header it
strips from what callers send. Without PHONE_LOGIN, only this computer can open the page.
"""

from __future__ import annotations

import http
import json
from pathlib import Path

import websockets

from . import config

HERE = Path(__file__).resolve().parent
LOCAL_HOSTS = ("localhost", "127.0.0.1", "[::1]")
REPLACED_BY_PHONE = 4001    # close codes the page knows: opened on another phone or tab
REPLACED_BY_ROBOT = 4002    # the real robot connected (or is connected already)
CSP = ("default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; img-src 'self' data: "
       "blob:; media-src 'self' blob:; connect-src 'self'; frame-ancestors 'none'")

NOTE = ("(You're on your human's phone right now, not in your robot body: your face is on its screen, and you see, "
        "hear and talk through the phone. You have no neck here, so you can't turn your head or follow anyone; to see "
        "something else, ask your human to point the phone at it. Don't bring this up unless it matters.)")


def _header(headers, name: str) -> str:
    """One header's value; "" when it's missing or sent more than once."""
    values = headers.get_all(name)
    return values[0].strip() if len(values) == 1 else ""


def allowed(headers) -> bool:
    """May this request see the page? From this computer (by a local name, so another site can't point its own name
    at us), or through Tailscale as the account in PHONE_LOGIN."""
    host = _header(headers, "Host").lower().rsplit(":", 1)[0]
    login = _header(headers, "Tailscale-User-Login").lower()
    if host in LOCAL_HOSTS:
        return True
    return bool(host.endswith(".ts.net") and config.PHONE_LOGIN and login == config.PHONE_LOGIN.lower())


def own_page(headers) -> bool:
    """Is the connection from our own page? A browser always says which page opened a WebSocket."""
    scheme, _, origin = _header(headers, "Origin").lower().partition("://")
    return scheme in ("http", "https") and origin == _header(headers, "Host").lower()


def page() -> bytes:
    """phone.html, with the face-drawing code taken from the dashboard: one copy to keep in step with the firmware."""
    dash = (HERE / "dashboard.html").read_text(encoding="utf-8")
    start = dash.index("const FaceKit = (() => {")
    kit = dash[start:dash.index("</script>", start)]
    return ((HERE / "phone.html").read_text(encoding="utf-8").replace("/*FACEKIT*/", kit)
            .replace("{emotions}", json.dumps(config.EMOTIONS)).replace("{name}", config.ROBOT_NAME).encode())


def _respond(connection, status: int, body: bytes, ctype: str):
    r = connection.respond(http.HTTPStatus(status), "")
    r.body = body
    for k, v in {"Content-Type": ctype, "Content-Length": str(len(body)), "Cache-Control": "no-store",
                 "X-Content-Type-Options": "nosniff", "Content-Security-Policy": CSP}.items():
        if k in r.headers:
            del r.headers[k]
        r.headers[k] = v
    return r


def on_request(connection, request):
    """The page and its two files over plain HTTP; None lets /ws go on to become a WebSocket."""
    if not allowed(request.headers):
        return _respond(connection, 403, b"This page only opens for Rocky's owner.", "text/plain; charset=utf-8")
    path = request.path.partition("?")[0]
    if path == "/ws":
        return None if own_page(request.headers) else _respond(connection, 403, b"forbidden", "text/plain")
    if path == "/":
        return _respond(connection, 200, page(), "text/html; charset=utf-8")
    if path == "/audio.js":
        return _respond(connection, 200, (HERE / "phone_audio.js").read_bytes(), "text/javascript; charset=utf-8")
    if path == "/icon.png":
        return _respond(connection, 200, (HERE / "phone_icon.png").read_bytes(), "image/png")
    return _respond(connection, 404, b"not found", "text/plain")


def serve(handler):
    """The phone's server (an async context manager): this computer only; Tailscale Serve passes the phone through."""
    return websockets.serve(handler, "127.0.0.1", config.PHONE_PORT, process_request=on_request,
                            max_size=1024 * 1024, compression=None)
