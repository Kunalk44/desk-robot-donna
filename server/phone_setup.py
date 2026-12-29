"""What phone_setup.command runs: the private link from your iPhone to Rocky (see brain/phone.py). Standard library
only. It needs Tailscale installed and signed in on this Mac; it says so, and opens the page, if it isn't."""

from __future__ import annotations

import http.client
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ENV = HERE / ".env"
PORT = 8768                 # config.PHONE_PORT
DASHBOARD = 8766            # launcher.PORT
APP = "/Applications/Tailscale.app/Contents/MacOS/Tailscale"


class Stop(Exception):
    """Something you have to do first."""


def tailscale(*args: str, timeout: float = 30) -> subprocess.CompletedProcess:
    exe = APP if Path(APP).exists() else shutil.which("tailscale")
    if exe is None:
        subprocess.run(["open", "https://tailscale.com/download/mac"], check=False)
        raise Stop("Tailscale isn't on this Mac yet. I opened its download page. Install it, open it, sign in with your "
                   "PERSONAL account (not a work one), then double-click this file again.")
    # TAILSCALE_BE_CLI: the Mac app's program acts as the command line tool, not as the app
    return subprocess.run([exe, *args], capture_output=True, text=True, timeout=timeout,
                          env={**os.environ, "TAILSCALE_BE_CLI": "1"})


def who_and_where(status: dict) -> tuple[str, str]:
    """(your Tailscale login, this Mac's private name) from `tailscale status --json`."""
    me = status.get("Self") or {}
    login = ((status.get("User") or {}).get(str(me.get("UserID"))) or {}).get("LoginName", "")
    name = str(me.get("DNSName", "")).rstrip(".")
    if status.get("BackendState") != "Running" or not login or not name:
        raise Stop("Tailscale is installed but not signed in. Open Tailscale on this Mac, sign in with your PERSONAL "
                   "account (not a work one), then double-click this file again.")
    return login, name


def set_env(text: str, key: str, value: str) -> str:
    """server/.env with key=value: its line replaced, or one added at the end. Everything else stays as it is."""
    line = f"{key}={value}"
    new, n = re.subn(rf"(?m)^{re.escape(key)}=.*$", lambda _: line, text, count=1)
    return new if n else text + ("" if not text or text.endswith("\n") else "\n") + line + "\n"


def save_login(login: str) -> None:
    text = ENV.read_text()
    new = set_env(text, "PHONE_LOGIN", login)
    if new != text:
        tmp = ENV.with_name(".env.new")
        tmp.touch(mode=0o600)
        tmp.write_text(new)
        tmp.replace(ENV)


def dashboard(method: str, path: str) -> dict | None:
    """Ask Rocky's dashboard on this Mac; None when it isn't running."""
    try:
        c = http.client.HTTPConnection("127.0.0.1", DASHBOARD, timeout=30)
        c.request(method, path, body=b"{}" if method == "POST" else None,
                  headers={"Host": f"localhost:{DASHBOARD}", "X-Rocky-Console": "1"})
        r = c.getresponse()
        return json.loads(r.read()) if r.status == 200 else None
    except (OSError, ValueError):
        return None


def link_on() -> None:
    try:
        r = tailscale("serve", "--bg", f"--https={PORT}", f"http://127.0.0.1:{PORT}", timeout=20)
        out, ok = r.stdout + r.stderr, r.returncode == 0
    except subprocess.TimeoutExpired as e:      # it waits while you say yes on Tailscale's page
        out, ok = "".join(x.decode() if isinstance(x, bytes) else x or "" for x in (e.stdout, e.stderr)), False
    if ok:
        return
    ask = re.search(r"https://login\.tailscale\.com/\S+", out)
    if ask:
        subprocess.run(["open", ask[0]], check=False)
        raise Stop("Tailscale asks you to switch on secure links (HTTPS) once. I opened the page: turn it on there, "
                   "then double-click this file again.")
    raise Stop(f"Tailscale couldn't make the link. It said:\n{out.strip()}")


def main() -> None:
    if "--off" in sys.argv[1:]:
        r = tailscale("serve", f"--https={PORT}", "off")
        print("The iPhone link is off." if r.returncode == 0 else (r.stdout + r.stderr).strip())
        return
    r = tailscale("status", "--json")
    try:
        status = json.loads(r.stdout)
    except ValueError:
        status = {}
    login, name = who_and_where(status)
    link_on()
    save_login(login)
    url = f"https://{name}:{PORT}/"
    subprocess.run(["pbcopy"], input=url, text=True, check=False)
    print(f"\nReady. Only {login} can open this link, on devices signed in to Tailscale:\n\n    {url}\n\n"
          "It's copied. Send it to yourself (Notes or Messages) and open it on your iPhone in Safari.\n")
    state = dashboard("GET", "/launcher/state")
    if state is None:
        print("Starting Rocky now. Leave this window open: closing it stops him.\n", flush=True)
        os.environ["ROCKY_START_BRAIN"] = "1"
        os.execv(sys.executable, [sys.executable, "-u", str(HERE / "launcher.py")])
    if state.get("external"):
        print("Rocky is running in another Terminal window: stop him there and start him again, so he knows your phone.")
    elif dashboard("POST", "/launcher/restart" if state.get("running") else "/launcher/start"):
        print("Rocky is starting with your phone allowed. Give him about half a minute.")
    else:
        print(f"Now press Restart (or Start server) on http://localhost:{DASHBOARD}/.")


if __name__ == "__main__":
    try:
        main()
    except Stop as e:
        print(f"\n{e}\n")
        sys.exit(1)
