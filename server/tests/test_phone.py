"""Rocky on the phone: who may open the page, whose pictures get turned, and who has the body. No phone, no network."""

import asyncio
import json
import unittest
from unittest import mock

import websockets
from websockets.datastructures import Headers

import phone_setup
from brain import config, main, phone

ME = "me@example.com"


class DoorTests(unittest.TestCase):
    def ok(self, **h):
        with mock.patch.object(config, "PHONE_LOGIN", ME):
            return phone.allowed(Headers({k.replace("_", "-"): v for k, v in h.items()}))

    def test_this_computer(self):
        self.assertTrue(self.ok(Host="localhost:8768"))
        self.assertTrue(self.ok(Host="127.0.0.1:8768"))

    def test_only_the_owner_through_tailscale(self):
        host = "mac.tail1.ts.net:8768"
        self.assertTrue(self.ok(Host=host, Tailscale_User_Login="Me@Example.com"))
        self.assertFalse(self.ok(Host=host, Tailscale_User_Login="someone@example.com"))
        self.assertFalse(self.ok(Host=host))
        with mock.patch.object(config, "PHONE_LOGIN", ""):
            self.assertFalse(phone.allowed(Headers({"Host": host, "Tailscale-User-Login": ""})))

    def test_another_name_pointed_at_us(self):
        self.assertFalse(self.ok(Host="evil.example:8768", Tailscale_User_Login=ME))
        self.assertFalse(self.ok())

    def test_only_our_own_page_connects(self):
        h = {"Host": "mac.tail1.ts.net:8768"}
        self.assertTrue(phone.own_page(Headers({**h, "Origin": "https://mac.tail1.ts.net:8768"})))
        for origin in ("https://evil.example", "https://mac.tail1.ts.net", "null", "file://"):
            self.assertFalse(phone.own_page(Headers({**h, "Origin": origin})), origin)
        self.assertFalse(phone.own_page(Headers(h)))

    def test_the_page_carries_the_dashboards_face(self):
        html = phone.page().decode()
        self.assertIn("class Sim", html)
        self.assertNotIn("/*FACEKIT*/", html)
        self.assertNotIn("{name}", html)
        self.assertNotIn("{emotions}", html)


class BodyTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        p = [mock.patch.object(config, "PHONE_PORT", 0), mock.patch.object(main, "robot_socket", None),
             mock.patch.object(main, "phone_body", False), mock.patch.object(main, "awake_until", 0.0),
             mock.patch.object(main, "tracker", None), mock.patch.object(main, "ears", None),
             mock.patch.object(main.eyes, "upright", False), mock.patch("builtins.print")]
        for x in p:
            x.start()
            self.addCleanup(x.stop)
        self.server = await phone.serve(main.handle_phone)
        self.port = self.server.sockets[0].getsockname()[1]

    async def asyncTearDown(self):
        self.server.close()
        await self.server.wait_closed()

    def connect(self):
        return websockets.connect(f"ws://localhost:{self.port}/ws", origin=f"http://localhost:{self.port}", proxy=None)

    async def test_pictures_arrive_as_they_are_and_it_wakes(self):
        with mock.patch("brain.eyes.rotate_jpeg", return_value=b"turned"):
            async with self.connect() as ws:
                await ws.send(b"\x02picture")
                await ws.send(json.dumps({"type": "wake"}))
                asleep = []
                async with asyncio.timeout(3):
                    async for m in ws:
                        m = json.loads(m)
                        if m["type"] == "asleep":
                            asleep.append(m["on"])
                            if not m["on"]:
                                break
                self.assertEqual(asleep, [True, False])
                self.assertTrue(main.phone_body)
                self.assertEqual(main.eyes.jpeg, b"picture")
                main.eyes.upright = False       # the robot's camera is mounted on its side
                self.assertEqual(main.eyes.turn(b"picture"), b"turned")
        await asyncio.sleep(0.1)
        self.assertFalse(main.phone_body)

    async def test_the_newest_screen_wins_and_the_robot_beats_both(self):
        async with self.connect() as a:
            await a.recv()
            async with self.connect() as b:
                await b.recv()
                await a.wait_closed()
                self.assertEqual(a.close_code, phone.REPLACED_BY_PHONE)
                robot = mock.AsyncMock(remote_address=("192.168.1.9", 1))
                robot.recv.return_value = json.dumps({"type": "hello", "token": "t" * 32, "fw": "0.4.4"})
                robot.__aiter__.side_effect = lambda: self.quiet()
                with mock.patch.dict("os.environ", ROBOT_TOKEN="t" * 32):
                    task = asyncio.create_task(main.handle_robot(robot))
                    await b.wait_closed()
                    self.assertEqual(b.close_code, phone.REPLACED_BY_ROBOT)
                    self.assertFalse(main.phone_body)
                    async with self.connect() as c:       # and while he's there, the phone waits its turn
                        await c.wait_closed()
                        self.assertEqual(c.close_code, phone.REPLACED_BY_ROBOT)
                    task.cancel()

    async def quiet(self):
        await asyncio.sleep(10)
        yield ""

    async def test_no_neck(self):
        with mock.patch.object(main, "phone_body", True), \
                mock.patch.object(main, "best_picture", mock.AsyncMock(return_value=b"now")):
            text, jpeg = await main.look({"direction": "left"})
        self.assertIn("no neck", text)
        self.assertEqual(jpeg, b"now")


class SetupTests(unittest.TestCase):
    def test_env_line(self):
        self.assertEqual(phone_setup.set_env("A=1\nPHONE_LOGIN=\nB=2\n", "PHONE_LOGIN", ME), f"A=1\nPHONE_LOGIN={ME}\nB=2\n")
        self.assertEqual(phone_setup.set_env("A=1", "PHONE_LOGIN", ME), f"A=1\nPHONE_LOGIN={ME}\n")

    def test_who_and_where(self):
        status = {"BackendState": "Running", "Self": {"UserID": 7, "DNSName": "mac.tail1.ts.net."},
                  "User": {"7": {"LoginName": ME}}}
        self.assertEqual(phone_setup.who_and_where(status), (ME, "mac.tail1.ts.net"))
        with self.assertRaises(phone_setup.Stop):
            phone_setup.who_and_where({"BackendState": "NeedsLogin"})


if __name__ == "__main__":
    unittest.main()
