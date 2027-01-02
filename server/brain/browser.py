"""His own web browser: for what a quick search (online.py) can't do, like using a site's search form or comparing
pages. Claude works it with Anthropic's browser tool; this module is the hands, a Chrome driven by Playwright.

It is a clean browser every time: nobody's accounts, cookies or history (not the Chrome you use), and it's thrown away
after. What it can't do, whatever a page or the model says, is checked here and not left to the model:
  - It opens web pages only, never your home network or this computer (the router, the lights, his own dashboard).
  - It types nothing into fields for a password, a card, an email, a phone number, a name or an address. Without those
    there is no account, order, booking or message.
  - It presses no button that buys, orders, pays, books, signs up, sends or posts.
  - No uploads, no downloads, no scripts of the model's own.
  - It stops after ONLINE_BROWSER_S, ONLINE_BROWSER_STEPS or ONLINE_BROWSER_USD (config.py), and gives what it has.

While someone has the dashboard's Browser page open, it shows this browser live: Chrome's own small pictures of the tab
he's on (online.Live). Nobody watching: one picture a step, so it costs the computer next to nothing.

Runs headless (no window); ONLINE_BROWSER_SHOW=on in server/.env shows it at work. It uses the Google Chrome on this
computer, or else Playwright's own (`playwright install chromium`).
"""

from __future__ import annotations

import base64
import contextlib
import ipaddress
import re
import socket
import threading
import time
from urllib.parse import urlsplit

from anthropic.tools import ToolError
from anthropic.tools.browser import (
    BetaAbstractBrowserToolset20260801, BetaBrowserNavigateResult, BetaBrowserState, BetaDialogDismissed,
    BetaScreenshotResult,
)
from playwright.sync_api import Error as PageError
from playwright.sync_api import sync_playwright

from . import config, online

VIEW = {"width": 1280, "height": 800}
PICTURE = {"format": "jpeg", "quality": 50, "maxWidth": 960, "maxHeight": 600}
PICTURE_S = 0.2          # at least this long between two
READ_MAX = 30_000        # characters of a page in one look (the tool allows 50,000)
_SCHEME = re.compile(r"[a-z][a-z0-9+.-]*:", re.I)

# What a button may not say (its visible words or label). A plain link may: it only opens another page, and there the
# same rules hold.
_FINAL = re.compile(
    r"\b(?:buy|purchase|pay|order|check ?out|complete (?:your |my |the )?(?:purchase|booking|reservation)|confirm|book|"
    r"reserve|subscribe|sign ?up|register|create (?:an |my |your )?account|join|donate|place bid|send|post|publish|apply now|"
    r"log ?in|sign ?in|continue with (?:google|apple|facebook))\b", re.I)
_FINAL_MAX = 60          # characters: a longer text is a headline or a whole card, not a button
# Fields that are about a person: by type, or by what they're called.
_PRIVATE_TYPE = {"password", "email", "tel", "file"}
_PRIVATE = re.compile(r"passw|passcode|e-?mail|phone.?num|telephone|mobile.?num|card.?num|cc-|cvv|cvc|security.?code|iban|account.?num|"
                      r"first.?name|last.?name|full.?name|given-name|family-name|street-address|address.?line|ssn|social.?sec|"
                      r"birth|one-time-code", re.I)

# About the element itself (or the button or link it sits in): enough to judge a press or some typing.
_ABOUT = """e => {
  const b = e.closest('button,a,[role=button],[role=link],[role=menuitem],input,select,textarea,label') || e;
  const words = [b.innerText, b.getAttribute('aria-label'), b.title,
                 ['submit','button','image'].includes(b.type) ? (b.value || b.alt) : ''];
  const labels = b.labels ? [...b.labels].map(l => l.innerText) : [];
  const href = b.tagName === 'A' ? (b.getAttribute('href') || '') : '';
  return {frame: b.tagName === 'IFRAME', link: !!href && !href.startsWith('#') && /^https?:/.test(b.href), words: words.filter(Boolean).map(w => w.trim()),
          type: (b.type || '').toLowerCase(), editable: b.matches('input,textarea,select') || b.isContentEditable,
          called: [b.name, b.id, b.autocomplete, b.placeholder, b.getAttribute('aria-label'), ...labels]
                  .filter(Boolean).join(' | ')};
}"""

TASK = """You work a web browser to find something out for a small talking robot. It is a clean browser with no accounts.

Be quick: read pages with read_page, find or get_page_text, and take a screenshot only when that isn't enough. Use \
web_search to find the right page to start from. Decline cookies, or close what's in the way. Some stores don't open \
for you: don't try the same one twice, read its page with web_fetch or see what web_search says about it, or go to \
another store. When they wanted several stores or brands compared, don't settle for one; if that's all you could reach, \
say so. Some presses and fields are refused on purpose (buying, booking, logging in, sending, \
personal details): don't look for a way around it; say what you found and what is left for the person to do. Stop as \
soon as you can answer well.

"""


def allowed(url: str, resolve=socket.getaddrinfo) -> bool:
    """A page on the open web: http or https, and every address of its host is a public one."""
    if url.startswith(("about:blank", "about:srcdoc")):
        return True
    try:
        p = urlsplit(url.replace("\\", "/"))
        host, port = p.hostname or "", p.port
    except ValueError:
        return False
    if p.scheme not in ("http", "https") or not host or port not in (None, 80, 443) or p.username:
        return False
    try:
        found = {a[4][0] for a in resolve(host, 443, type=socket.SOCK_STREAM)}
        return bool(found) and all(ipaddress.ip_address(a.split("%")[0]).is_global for a in found)
    except (OSError, ValueError, UnicodeError):
        return False


class Hosts:
    """allowed(), remembered by host for this one task: a page asks for a hundred things from ten hosts."""
    def __init__(self, check=allowed) -> None:
        self.check, self.known = check, {}

    def __call__(self, url: str) -> bool:
        if url.startswith(("data:", "blob:")):
            return True              # a picture within a page; go() lets none be opened as a page
        try:
            p = urlsplit(url)
            key = (p.scheme, p.netloc)
        except ValueError:
            return False
        if key not in self.known:
            self.known[key] = self.check(url)
        return self.known[key]


def final(about: dict) -> bool:
    return not about["link"] and any(len(w) <= _FINAL_MAX and _FINAL.search(w) for w in about["words"])


def private(about: dict) -> bool:
    return about["editable"] and (about["type"] in _PRIVATE_TYPE or bool(_PRIVATE.search(about["called"])))


class Browser(BetaAbstractBrowserToolset20260801):
    """The browser tool's members (anthropic.tools.browser), over one Playwright context. All in one thread."""

    def __init__(self, context, hosts: Hosts) -> None:
        super().__init__(url_policy=self._policy)
        self.hosts = hosts
        self.tabs: dict[str, object] = {}
        self.active = ""
        self.changes: list = []
        self.count = 0
        self.context = context
        self.live = online.Live()    # what the dashboard shows of it
        self.films: dict[str, object] = {}       # tab -> the connection its pictures come over
        self.asked_at = 0.0          # when Chrome was last told to send the next one
        self.filmed = ""             # the tab whose pictures are on
        self.owed: list = []         # pictures not answered yet: Chrome sends the next one only after that
        context.set_default_timeout(8000)
        context.route("**/*", self._guard)
        context.route_web_socket("**/*", self._guard_socket)
        context.on("page", self._opened)
        context.new_page()

    # ── what it may reach ──

    def _policy(self, context, url: str) -> None:
        if not self.hosts(self._full(url)) or url.startswith(("data:", "blob:")):
            raise ToolError("Refused: only pages on the open web.")

    @staticmethod
    def _full(url: str) -> str:
        return url if _SCHEME.match(url) and not re.match(r"[^/]+:\d+(/|$)", url) else f"https://{url}"

    def _guard(self, route) -> None:
        r = route.request
        # (a redirect isn't asked about here: _landed)
        if self.hosts(r.url) and not (r.is_navigation_request() and r.url.startswith(("data:", "blob:"))):
            route.continue_()
        else:
            route.abort("blockedbyclient")

    def _guard_socket(self, ws) -> None:
        if self.hosts(re.sub(r"^ws", "http", ws.url)):
            ws.connect_to_server()
        else:
            ws.close()

    def _landed(self, page) -> None:
        """A page can send the browser on to an address of its choice: nothing of such a page is read."""
        if not self.hosts(page.url) or page.url.startswith(("data:", "blob:")):
            with contextlib.suppress(PageError):
                page.goto("about:blank")
            raise ToolError("Refused: that page led somewhere that isn't the open web.")

    # ── tabs ──

    def _opened(self, page) -> None:
        self.count += 1
        tab = f"tab_{self.count}"
        self.tabs[tab], self.active = page, tab
        page.on("dialog", self._dialog)
        with contextlib.suppress(PageError):
            film = self.context.new_cdp_session(page)
            film.on("Page.screencastFrame", lambda shot: self._shot(tab, page, film, shot))
            self.films[tab] = film
        page.on("close", lambda _: self._closed(tab))

    def _closed(self, tab: str) -> None:
        self.tabs.pop(tab, None)
        self.films.pop(tab, None)
        if self.active == tab:
            self.active = next(reversed(self.tabs), "")

    def _dialog(self, dialog) -> None:
        self.changes.append(BetaDialogDismissed(kind=dialog.type, message=dialog.message[:200]))
        dialog.dismiss()

    def _entry(self, tab: str) -> dict:
        page = self.tabs[tab]
        try:
            title = page.title()
        except PageError:
            title = ""
        return {"tab_id": tab, "title": title[:200], "url": page.url, "active": tab == self.active}

    def _browser_state(self, context) -> BetaBrowserState:
        changes, self.changes = self.changes, []
        return BetaBrowserState(tabs=[self._entry(t) for t in list(self.tabs)], state_changes=changes)

    def _page(self, tab: str | None, check: bool = True):
        page = self.tabs.get(tab or self.active)
        if page is None:
            raise ToolError("No such tab.")
        if check:
            self._landed(page)
        return page

    def new_tab(self, context, input):
        self.context.new_page()
        return self._entry(self.active)

    def list_tabs(self, context, input):
        return [self._entry(t) for t in self.tabs]

    def switch_tab(self, context, input):
        self._page(input.tab_id)
        self.active = input.tab_id
        return self._entry(self.active)

    def close_tab(self, context, input) -> None:
        if len(self.tabs) < 2:
            raise ToolError("It's the only tab: navigate it instead.")
        self._page(input.tab_id, check=False).close()

    # ── for the dashboard ──

    def _shot(self, tab: str, page, film, shot: dict) -> None:
        if tab == self.active and page.url != "about:blank" and self.hosts(page.url):
            self.live.picture = (self.live.picture[0] + 1, shot["data"])
        self.owed.append((film, shot["sessionId"]))
        if self.live.watched() and time.monotonic() - self.asked_at > PICTURE_S:
            self._next_shot()

    def _next_shot(self) -> None:
        owed, self.owed, self.asked_at = self.owed, [], time.monotonic()
        for film, number in owed:
            with contextlib.suppress(PageError):
                film.send("Page.screencastFrameAck", {"sessionId": number})

    def _show(self) -> None:
        """After a step: the page's name for the trail, and a picture of how it looks now."""
        page = self.tabs.get(self.active)
        if page is None:
            return
        with contextlib.suppress(PageError):
            self.live.opened(page.url, page.title())
            if self.filmed != self.active:
                if self.filmed in self.films:
                    self.films[self.filmed].send("Page.stopScreencast")
                self.filmed = self.active
                page.bring_to_front()
                self.films[self.active].send("Page.startScreencast", PICTURE)
                page.wait_for_timeout(60)        # (pictures only arrive while Playwright is at work)
            self._next_shot()
            if self.live.watched():
                page.wait_for_timeout(120)

    def _point(self, page, place=None, x: float = 0, y: float = 0) -> None:
        """Where he's about to press, for the picture."""
        with contextlib.suppress(PageError):
            if place is not None:
                place.scroll_into_view_if_needed(timeout=1000)
                box = place.bounding_box(timeout=1000)
                if box is None:
                    return
                x, y = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2
            self.live.at = (round(x / VIEW["width"], 4), round(y / VIEW["height"], 4))

    def _say(self, name: str, input) -> None:
        """What he's doing, in plain words."""
        get = lambda key: str(getattr(input, key, None) or "")
        url = get("url")
        self.live.do({
            "navigate": {"back": "Going back", "forward": "Going forward", "reload": "Loading the page again"}.get(
                url, f"Opening {online.site_key(self._full(url))[0]}"),
            "find": f"Looking on the page for “{get('query')}”",
            "scroll": f"Scrolling {get('scroll_direction')}", "scroll_to": "Scrolling", "wait": "Waiting for the page",
            "new_tab": "Opening a new tab", "switch_tab": "Going to another tab", "close_tab": "Closing a tab",
            "screenshot": "Looking at the page", "read_page": "Reading the page", "get_page_text": "Reading the page",
        }.get(name, ""))
        if name not in ("scroll", "screenshot", "read_page", "get_page_text", "find", "type", "key", "wait"):
            self.live.at = None

    # ── going and looking ──

    def execute(self, context, name, input):
        print(f"  browser: {name} {str({k: v for k, v in input.to_dict().items() if k != 'tab_id'})[:160]}")
        self._say(name, input)
        self._next_shot()
        try:
            result = super().execute(context, name, input)
            self._show()
            return result
        except PageError as e:
            why = str(e).splitlines()[0][:200]
            print(f"  browser: {name} failed: {why}")
            raise ToolError(f"That didn't work: {why}")

    def navigate(self, context, input):
        page = self._page(input.tab_id, check=False)
        if input.url in ("back", "forward", "reload"):
            answer = {"back": page.go_back, "forward": page.go_forward, "reload": page.reload}[input.url](
                wait_until="domcontentloaded", timeout=20_000)
        else:
            answer = page.goto(self._full(input.url), wait_until="domcontentloaded", timeout=20_000)
        self._settle(page)
        self._landed(page)
        return BetaBrowserNavigateResult(url=page.url, title=page.title(), status=answer.status if answer else None)

    def _settle(self, page) -> None:
        """A moment for what a page loads after it opens; not for the last advertisement."""
        with contextlib.suppress(PageError):
            page.wait_for_timeout(300)      # (a press takes a moment to set off)
            page.wait_for_load_state("domcontentloaded", timeout=8000)
            if self.live.watched():
                self._next_shot()
            page.wait_for_load_state("networkidle", timeout=1500)

    def screenshot(self, context, input):
        jpeg = self._page(input.tab_id).screenshot(type="jpeg", quality=60)
        return BetaScreenshotResult(data=base64.b64encode(jpeg).decode(), media_type="image/jpeg")

    def _tree(self, page, ref: str | None = None, depth: int | None = None) -> list[str]:
        place = self._ref(page, ref) if ref else page.locator("body")
        text = place.aria_snapshot(mode="ai", **({"depth": depth} if depth else {}))
        return re.sub(r"\[ref=(\w+)\]", r"[\1]", text).splitlines()

    def read_page(self, context, input) -> str:
        lines = self._tree(self._page(input.tab_id), input.ref, input.depth)
        if input.filter == "interactive":
            lines = [l.strip() for l in lines if re.match(
                r"\s*- '?(?:link|button|textbox|searchbox|combobox|checkbox|radio|option|tab|menuitem|slider|spinbutton|switch)\b", l)]
        text = "\n".join(lines)
        return text if len(text) <= READ_MAX else (
            text[:READ_MAX] + "\n(Cut here: the page is longer. Use find, get_page_text, or read_page with a ref.)")

    def find(self, context, input) -> str:
        """The lines of the page that share the most words with what's looked for."""
        want = set(re.findall(r"\w{2,}", input.query.lower()))
        scored = []
        for i, line in enumerate(self._tree(self._page(input.tab_id))):
            n = len(want & set(re.findall(r"\w{2,}", line.lower())))
            if n and re.search(r"\[\w*e\d+\]", line):
                scored.append((-n, i, line.strip()[:300]))
        return "\n".join(line for _, _, line in sorted(scored)[:20]) or "Nothing like that here. Try read_page."

    def get_page_text(self, context, input) -> str:
        page = self._page(input.tab_id)
        main = page.locator("main, article, [role=main]")
        text = main.first.inner_text() if main.count() else ""
        if len(text) < 400:
            text = page.locator("body").inner_text()
        text = re.sub(r"\n\s*\n+", "\n", text)
        return text if len(text) <= READ_MAX else text[:READ_MAX] + "\n(Cut here: the page is longer.)"

    # ── hands ──

    @staticmethod
    def _ref(page, ref: str):
        if not re.fullmatch(r"\w+", ref):
            raise ToolError("No such ref.")
        place = page.locator(f"aria-ref={ref}")
        if place.count() != 1:
            raise ToolError(f"{ref} is stale or not on this page. Read the page again.")
        return place

    @staticmethod
    def _may_press(about: dict) -> None:
        if final(about):
            raise ToolError("Refused: this browser doesn't buy, book, log in, sign up or send. Leave that to the person.")

    def _at(self, frame, x: float, y: float) -> dict | None:
        """What is at a point, looking into frames too."""
        e = frame.evaluate_handle("([x, y]) => document.elementFromPoint(x, y)", [x, y]).as_element()
        if e is None:
            return None
        about = e.evaluate(_ABOUT)
        inner = e.content_frame() if about["frame"] else None
        if inner is not None:
            box = e.evaluate("e => { const r = e.getBoundingClientRect(); return [r.x + e.clientLeft, r.y + e.clientTop] }")
            return self._at(inner, x - box[0], y - box[1])
        return about

    @staticmethod
    def _focused(page) -> dict | None:
        """What the keys go to, in whichever frame."""
        frame = page.main_frame
        for _ in range(6):
            e = frame.evaluate_handle("() => document.activeElement").as_element()
            if e is None:
                return None
            about = e.evaluate(_ABOUT)
            inner = e.content_frame() if about["frame"] else None
            if inner is None:
                return about
            frame = inner
        raise ToolError("Refused: can't tell where that would be typed.")

    def _pressing(self, about: dict) -> None:
        words = " ".join((about["words"] or [about["called"].split(" | ")[0]])[0].split())
        self.live.do(f"Pressing “{words[:60]}”" if 0 < len(words) <= 90 else "Pressing something on the page")

    def _click(self, input, **how) -> None:
        page = self._page(input.tab_id)
        keys = [{"ctrl": "Control", "cmd": "Meta", "meta": "Meta", "shift": "Shift", "alt": "Alt"}.get(k, k)
                for k in (getattr(input, "modifiers", None) or "").lower().split("+") if k]
        if input.target.type == "ref":
            place = self._ref(page, input.target.ref)
            about = place.evaluate(_ABOUT)
            self._may_press(about)
            self._pressing(about)
            self._point(page, place)
            place.click(modifiers=keys or None, **how)
        else:
            x, y = input.target.x, input.target.y
            about = self._at(page.main_frame, x, y)
            if about is not None:
                self._may_press(about)
                self._pressing(about)
            self._point(page, x=x, y=y)
            page.mouse.click(x, y, **how)
        self._settle(page)

    def left_click(self, context, input) -> None:
        self._click(input)

    def double_click(self, context, input) -> None:
        self._click(input, click_count=2)

    def triple_click(self, context, input) -> None:
        self._click(input, click_count=3)

    def hover(self, context, input) -> None:
        page = self._page(input.tab_id)
        if input.target.type == "ref":
            self._ref(page, input.target.ref).hover()
        else:
            page.mouse.move(input.target.x, input.target.y)

    def scroll(self, context, input) -> None:
        page = self._page(input.tab_id)
        by = max(1, min(10, input.scroll_amount or 3)) * 100
        dx, dy = {"up": (0, -by), "down": (0, by), "left": (-by, 0), "right": (by, 0)}[input.scroll_direction]
        page.mouse.move(input.target.x, input.target.y)
        page.mouse.wheel(dx, dy)
        page.wait_for_timeout(300)

    def scroll_to(self, context, input) -> None:
        self._ref(self._page(input.tab_id), input.target.ref).scroll_into_view_if_needed()

    @staticmethod
    def _may_type(about: dict | None) -> None:
        if about is not None and private(about):
            raise ToolError("Refused: that field is for personal details or a login, and this browser has none.")

    def type(self, context, input) -> None:
        page = self._page(input.tab_id)
        for i, line in enumerate(input.text.split("\n")):
            if i:
                self._press(page, "Enter")       # (a line break presses Enter: same rules)
                self._settle(page)
            if line:
                self._may_type(self._focused(page))
                self.live.do(f"Typing “{line[:60]}”")
                page.keyboard.type(line[:500])

    def _press(self, page, key: str) -> None:
        about = self._focused(page)
        if about is not None:
            if key.split("+")[-1] in ("Enter", "Space", " ") and not (about["editable"] and about["type"] not in (
                    "submit", "button", "image", "checkbox", "radio")):
                self._may_press(about)
            if len(key) == 1 or key.lower().endswith("+v"):
                self._may_type(about)
        page.keyboard.press(key)

    def key(self, context, input) -> None:
        page = self._page(input.tab_id)
        named = {"ctrl": "Control", "cmd": "Meta", "meta": "Meta", "shift": "Shift", "alt": "Alt", "return": "Enter",
                 "esc": "Escape", "up": "ArrowUp", "down": "ArrowDown", "left": "ArrowLeft", "right": "ArrowRight",
                 "page_down": "PageDown", "page_up": "PageUp"}
        for _ in range(max(1, min(20, input.repeat or 1))):
            for chord in input.text.split():
                self._press(page, "+".join(named.get(k.lower(), k) for k in chord.split("+")))
        self._settle(page)

    def form_input(self, context, input) -> None:
        page = self._page(input.tab_id)
        place = self._ref(page, input.target.ref)
        about = place.evaluate(_ABOUT)
        self._may_type(about)
        self.live.do("Setting a choice on the page" if isinstance(input.value, bool) else f"Filling in “{str(input.value)[:60]}”")
        self._point(page, place)
        if isinstance(input.value, bool):
            place.set_checked(input.value)
        elif about["type"].startswith("select"):
            place.select_option(str(input.value))
        else:
            place.fill(str(input.value)[:500])

    def wait(self, context, input) -> None:
        self._page(input.tab_id).wait_for_timeout(max(0.0, min(10.0, input.duration)) * 1000)


@contextlib.contextmanager
def opened(hosts: Hosts | None = None, **launch):
    """A clean browser, closed and forgotten after."""
    with sync_playwright() as p:
        how = {"headless": not config.ONLINE_BROWSER_SHOW, **launch}
        try:
            chrome = p.chromium.launch(**{"channel": "chrome", **how})
        except PageError:
            try:
                chrome = p.chromium.launch(**{k: v for k, v in how.items() if k != "channel"})
            except PageError as e:
                print(f"browser: {str(e).splitlines()[0][:200]}")
                raise online.NotFound("there is no Chrome for you to use on the computer")
        try:
            context = chrome.new_context(viewport=VIEW, accept_downloads=False, service_workers="block")
            with Browser(context, hosts or Hosts()) as browser:
                yield browser
        finally:
            chrome.close()


def run(task: str, stop: threading.Event, live: online.Live | None = None, api=None, open_browser=opened) -> online.Found:
    """One task, until there's an answer or the limits are reached. Blocking, minutes."""
    import anthropic
    api = api or online.client(90.0)
    place = online.where()
    usd, end, answer = 0.0, time.monotonic() + config.ONLINE_BROWSER_S, None
    live = live or online.Live()
    with open_browser() as browser:
        browser.live = live
        runner = api.beta.messages.tool_runner(
            stream=True,
            model=config.ONLINE_MODEL, max_tokens=8000, max_iterations=config.ONLINE_BROWSER_STEPS,
            system=TASK + online.SYSTEM, output_config={"effort": "low"}, cache_control={"type": "ephemeral"},
            tools=[browser, {"type": "web_search_20260318", "name": "web_search", "max_uses": 5,
                             "allowed_callers": ["direct"], **({"user_location": place} if place else {})},
                   {"type": "web_fetch_20260318", "name": "web_fetch", "max_uses": 5, "allowed_callers": ["direct"],
                    "max_content_tokens": 8000}],
            messages=[{"role": "user", "content": f"Now: {time.strftime('%A %Y-%m-%d %H:%M')}.\n\n{task}"}])
        try:
            for stream in runner:
                message = live.follow(stream, stop)
                usd += online.cost(message.usage)
                answer = message
                if stop.is_set():
                    raise online.NotFound("they stopped it")
                if message.stop_reason == "end_turn":
                    break
                if time.monotonic() > end or usd > config.ONLINE_BROWSER_USD:
                    print(f"browser: stopping at a limit (${usd:.2f})")
                    raise online.NotFound("it took too long")
        except anthropic.APIConnectionError:
            raise online.NotFound("the internet stopped answering")
        except anthropic.APIStatusError as e:
            print(f"browser: {e.status_code} {e.message[:200]}")
            raise online.NotFound("the service you think with refused")
    if answer is None or answer.stop_reason != "end_turn":
        raise online.NotFound("it took too many steps")
    found = online.split(*online.last_text(answer.content))
    found.usd = usd
    if not found.say:
        raise online.NotFound("the pages gave no clear answer")
    return found
