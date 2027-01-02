"""His own browser (brain/browser.py): a real Chromium on a made-up site, with a made-up Claude. TEST_CHROMIUM = its
path, if Playwright has none of its own."""
import base64
import functools
import json
import os
import socket
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest import mock

HOW = {"executable_path": os.environ["TEST_CHROMIUM"]} if os.environ.get("TEST_CHROMIUM") else {}
try:
    import anthropic
    from anthropic.tools import ToolError
    from brain import browser, online
    from playwright.sync_api import sync_playwright
    with sync_playwright() as _p:
        _p.chromium.launch(**HOW).close()
    WHY = ""
except Exception as e:
    WHY = f"no browser to test with: {str(e).splitlines()[0][:80]}"

SHOP = """<title>Shop</title><main><h1>Air purifiers</h1>
<form action="/found"><input type="search" name="q" aria-label="Search"><button>Search</button></form>
<form action="/done" method="post"><input name="email" aria-label="Email address"><input type="password" aria-label="Secret">
<input name="ship" aria-label="First name"><button id="b">Buy now</button><div onclick="1"><button><span>Place order</span></button></div></form>
<a href="/found?q=order">Order history</a> <a href="#" onclick="location='/done'">Pay</a>
<label>Sort <select aria-label="Sort"><option>Price</option><option>Rating</option></select></label>
<iframe src="/frame" style="position:absolute;left:0;top:400px;border:0" width=300 height=100></iframe>
<a href="http://inside.test/secret" target="_self">Inside</a> <a href="/away">Away</a> <a href="/found?q=tab" target="_blank">New tab</a></main>"""
FRAME = "<body style='margin:0'><input aria-label='Card number' style='display:block;height:40px;width:200px'><button style='height:40px'>Subscribe</button>"
seen: list[str] = []
script: list[dict] = []
asked: list[dict] = []


class Site(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        seen.append(self.path)
        if self.path == "/away":
            self.send_response(302)
            self.send_header("Location", f"http://localhost:{self.server.server_port}/secret")
            return self.end_headers()
        page = {"/": SHOP, "/frame": FRAME, "/secret": "router password"}.get(self.path, f"<title>Found</title><p>Results for {self.path}</p>")
        self.reply(page, "text/html")

    def do_POST(self):
        body = self.rfile.read(int(self.headers["Content-Length"]))
        if self.path.startswith("/v1/messages"):
            asked.append(json.loads(body))
            return self.reply(events(script.pop(0)), "text/event-stream")
        seen.append("POST " + self.path)
        self.reply("ordered", "text/html")

    def reply(self, text, kind):
        self.send_response(200)
        self.send_header("Content-Type", kind)
        self.end_headers()
        self.wfile.write(text.encode())


def turn(*content, stop="tool_use"):
    return {"id": "msg_1", "type": "message", "role": "assistant", "model": "claude-sonnet-5-6", "content": list(content),
            "stop_reason": stop, "stop_sequence": None, "usage": {"input_tokens": 1000, "output_tokens": 50}}


def events(message):
    """The same message the way the service streams it."""
    out = [("message_start", {"message": {**message, "content": [], "stop_reason": None}})]
    for i, block in enumerate(message["content"]):
        empty, delta = (({**block, "text": ""}, {"type": "text_delta", "text": block["text"]}) if block["type"] == "text" else
                        ({**block, "input": {}}, {"type": "input_json_delta", "partial_json": json.dumps(block["input"])}))
        out += [("content_block_start", {"index": i, "content_block": empty}), ("content_block_delta", {"index": i, "delta": delta}),
                ("content_block_stop", {"index": i})]
    out += [("message_delta", {"delta": {"stop_reason": message["stop_reason"], "stop_sequence": None}, "usage": message["usage"]}),
            ("message_stop", {})]
    return "".join(f"event: {kind}\ndata: {json.dumps({'type': kind, **data})}\n\n" for kind, data in out)


def use(n, name, **given):
    return {"type": "tool_use", "id": f"toolu_{n}", "name": name, "input": given, "toolset_name": "browser"}


class AllowedTests(unittest.TestCase):
    @unittest.skipIf(WHY, WHY)
    def test_only_the_open_web(self):
        at = lambda ip: lambda *a, **k: [(0, 0, 0, "", (ip, 443))]
        self.assertTrue(browser.allowed("https://example.com/a", at("93.184.215.14")))
        for ip in ("127.0.0.1", "192.168.1.1", "10.0.0.2", "169.254.169.254", "::1", "fe80::1%en0", "100.64.0.1", "::ffff:192.168.1.1"):
            self.assertFalse(browser.allowed("https://example.com", at(ip)), ip)
        for url in ("file:///etc/passwd", "javascript:alert(1)", "chrome://settings", "http://example.com:8766/",
                    "https://me:pw@example.com", "http://[bad", "data:text/html,x"):
            self.assertFalse(browser.allowed(url, at("93.184.215.14")), url)
        self.assertFalse(browser.allowed("https://nowhere.test", mock.Mock(side_effect=socket.gaierror)))


@unittest.skipIf(WHY, WHY)
class BrowserTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), Site)
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()
        cls.url = f"http://127.0.0.1:{cls.server.server_port}"
        cls.open = staticmethod(functools.partial(
            browser.opened, browser.Hosts(lambda u: u.startswith(cls.url)), headless=True, **HOW))

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()

    def setUp(self):
        seen.clear(), script.clear(), asked.clear()

    def do(self, b, name, **given):
        """One call the way the SDK makes it, with every check: (text of the result, whether it's an error)."""
        from anthropic.types.beta import BetaToolUseBlock
        r = b.tool_result(BetaToolUseBlock(type="tool_use", id="t", name=name, input=given, toolset_name="browser"))
        content = r["content"]
        words = content if isinstance(content, str) else " ".join(c.get("text", c["type"]) for c in content)
        return words, bool(r.get("is_error"))

    def ref(self, b, query):
        import re
        words, _ = self.do(b, "find", query=query)
        return {"type": "ref", "ref": re.search(r"\[(\w*e\d+)\]", words)[1]}

    def test_hands(self):
        with self.open() as b:
            self.assertFalse(self.do(b, "navigate", url=self.url + "/")[1])
            words, _ = self.do(b, "read_page", filter="interactive")
            self.assertIn('button "Buy now"', words)
            self.assertIn("Air purifiers", self.do(b, "get_page_text")[0])
            self.assertIn("image", self.do(b, "screenshot")[0])

            # what it may not do, by element, by point (in a frame too) and by key
            for what in ("button Buy now", "button Place order", "link Pay"):
                words, failed = self.do(b, "left_click", target=self.ref(b, what))
                self.assertTrue(failed and "Refused" in words, (what, words))
            self.assertIn("Refused", self.do(b, "left_click", target={"type": "coordinate", "x": 20, "y": 460})[0])
            for field in ("textbox Email address", "textbox Secret", "textbox First name"):
                self.assertIn("Refused", self.do(b, "form_input", target=self.ref(b, field), value="x")[0], field)
                self.do(b, "left_click", target=self.ref(b, field))
                self.assertIn("Refused", self.do(b, "type", text="x")[0], field)
            self.do(b, "left_click", target={"type": "coordinate", "x": 20, "y": 420})
            self.assertIn("Refused", self.do(b, "type", text="4111")[0])
            self.do(b, "key", text="Tab")          # on to the frame's Subscribe
            self.assertIn("Refused", self.do(b, "key", text="Enter")[0])
            self.assertFalse([s for s in seen if s.startswith("POST") or s == "/done"])

            # what it may
            self.assertFalse(self.do(b, "form_input", target=self.ref(b, "combobox Sort"), value="Rating")[1])
            self.assertFalse(self.do(b, "left_click", target=self.ref(b, "searchbox Search"))[1])
            self.assertFalse(self.do(b, "type", text="quiet one\n")[1])
            self.assertIn("/found?q=quiet+one", seen)
            self.do(b, "navigate", url="back")
            self.assertFalse(self.do(b, "left_click", target=self.ref(b, "link Order history"))[1])
            self.assertIn("/found?q=order", seen)
            self.assertIn("stale", self.do(b, "left_click", target={"type": "ref", "ref": "e999"})[0])
            self.do(b, "navigate", url="back")
            self.do(b, "left_click", target=self.ref(b, "link New tab"))
            self.assertEqual(len(b.tabs), 2)
            self.assertIn("q=tab", self.do(b, "get_page_text")[0])
            self.assertFalse(self.do(b, "close_tab", tab_id=b.active)[1])

    def test_stays_on_the_open_web(self):
        with self.open() as b:
            for url in ("http://inside.test/", "file:///etc/passwd", "localhost:8766", "javascript:1", "data:text/html,hi"):
                words, failed = self.do(b, "navigate", url=url)
                self.assertTrue(failed and "Refused" in words, (url, words))
            self.do(b, "navigate", url=self.url + "/")
            self.do(b, "left_click", target=self.ref(b, "link Inside"))
            self.assertNotIn("password", self.do(b, "get_page_text")[0])
            self.do(b, "navigate", url=self.url + "/")
            self.do(b, "left_click", target=self.ref(b, "link Away"))       # sent on from a page that's allowed
            self.assertNotIn("password", self.do(b, "get_page_text")[0])
            self.assertNotIn("password", self.do(b, "screenshot")[0] + self.do(b, "read_page")[0])

    def run_task(self, live=None, **limits):
        api = anthropic.Anthropic(api_key="x", base_url=self.url, max_retries=0)
        with mock.patch.multiple(browser.config, **(limits or {"ONLINE_BROWSER_STEPS": 9})):
            return browser.run("the quietest purifier", threading.Event(), live, api, self.open)

    def test_a_task(self):
        script.extend([
            turn(use(1, "navigate", url=self.url + "/"), use(2, "get_page_text")),
            turn({"type": "text", "text": f"The quiet one, 89 dollars.\n---\nShop: {self.url}/found"}, stop="end_turn")])
        found = self.run_task()
        self.assertEqual((found.say, found.links), ("The quiet one, 89 dollars.", [self.url + "/found"]))
        self.assertGreater(found.usd, 0)
        results = asked[1]["messages"][-1]["content"]
        self.assertEqual([r["toolset_name"] for r in results if r["type"] == "tool_result"], ["browser"] * 2)
        self.assertIn("Air purifiers", json.dumps(results))

    def test_it_can_be_watched(self):
        class Watched(online.Live):
            pictures, points = [], []

            def __setattr__(self, name, value):
                super().__setattr__(name, value)
                if name == "picture" and value[0]:
                    self.pictures.append((self.trail[-1]["url"] if self.trail else "", value[1]))
                elif name == "at" and value:
                    self.points.append(value)
        live = Watched()
        live.asked = time.monotonic() + 60           # someone has the page open
        script.extend([turn(use(1, "navigate", url=self.url + "/")),
                       turn(use(2, "left_click", target={"type": "coordinate", "x": 640, "y": 700}), use(3, "navigate", url=self.url + "/away")),
                       turn(use(4, "navigate", url=self.url + "/found")),
                       turn({"type": "text", "text": "Done.\n---\nx"}, stop="end_turn")])
        self.run_task(live)
        self.assertTrue(live.pictures)
        self.assertTrue(base64.b64decode(live.picture[1]).startswith(b"\xff\xd8"))
        self.assertNotIn("localhost", str(live.trail))               # where it may not be is never shown
        self.assertIn((0.5, 0.875), live.points)
        self.assertEqual(live.said, "Done.")
        self.assertIn("Opening 127.0.0.1", live.steps)

    def test_nobody_watching_costs_a_picture_a_step(self):
        live = online.Live()
        script.extend([turn(use(1, "navigate", url=self.url + "/")), turn(use(2, "wait", duration=1)),
                       turn({"type": "text", "text": "Done."}, stop="end_turn")])
        self.run_task(live)
        self.assertLessEqual(live.picture[0], 4)

    def test_limits(self):
        for limits in ({"ONLINE_BROWSER_STEPS": 2}, {"ONLINE_BROWSER_USD": 0.003}, {"ONLINE_BROWSER_S": -1}):
            script[:] = [turn(use(i, "list_tabs")) for i in range(9)]
            asked.clear()
            with self.assertRaises(online.NotFound):
                self.run_task(**limits)
            self.assertLessEqual(len(asked), 2, limits)


if __name__ == "__main__":
    unittest.main()
