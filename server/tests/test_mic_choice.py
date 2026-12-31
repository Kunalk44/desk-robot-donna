"""Which mic he listens through: the dashboard's choice, the robot coming and going, an unplugged computer mic,
and whether the robot is told to stream its mic. No audio devices: a stand-in for Ears."""

import asyncio
import sys
import types
import unittest
from unittest.mock import MagicMock, patch

from brain import config, ears, main, settings


class FakeEars:
    def __init__(self, missing=None):
        self.source = "mac"
        self.device = None
        self.device_missing = missing
        self.device_name = "MacBook Pro Microphone"
        self.has_mac_mic = True

    def set_source(self, source):
        self.source = source

    def apply_config(self):
        pass


class MicChoiceTests(unittest.TestCase):
    def setUp(self):
        self.saved = (config.MIC_SOURCE, config.MIC_DEVICE, main.ears, main.robot_socket)
        self.sent = []

        async def send(msg):
            self.sent.append(msg)
        self.patch = patch.object(main, "send_to_robot", send)
        self.patch.start()

    def tearDown(self):
        self.patch.stop()
        config.MIC_SOURCE, config.MIC_DEVICE, main.ears, main.robot_socket = self.saved

    def choose(self, mic, device=""):
        s = settings.defaults(); s["rocky"].update(mic=mic, mic_device=device)
        main.apply_settings(s)

    def test_settings_map_to_config(self):
        self.choose("computer", "Scarlett Solo USB")
        self.assertEqual((config.MIC_SOURCE, config.MIC_DEVICE), ("mac", "Scarlett Solo USB"))
        with patch.dict("os.environ", {"MIC_DEVICE": "From env"}):
            self.choose("auto")
            self.assertEqual((config.MIC_SOURCE, config.MIC_DEVICE), ("auto", "From env"))
        with self.assertRaises(ValueError):
            settings.clean_value("rocky", "mic", "phone")

    def test_pick_source(self):
        main.ears = FakeEars()
        for mic, robot, want in (("auto", True, "robot"), ("auto", False, "mac"), ("robot", False, "robot"),
                                 ("computer", True, "mac")):
            self.choose(mic)
            main.robot_socket = object() if robot else None
            main.pick_mic_source()
            self.assertEqual(main.ears.source, want, (mic, robot))

    def test_unplugged_computer_mic_counts_as_auto(self):
        main.ears = FakeEars(missing="Scarlett Solo USB")
        self.choose("computer", "Scarlett Solo USB")
        main.robot_socket = object()
        main.pick_mic_source()
        self.assertEqual(main.ears.source, "robot")

    def test_robot_streams_only_when_listened_to(self):
        main.ears = FakeEars(); main.robot_socket = object()
        self.choose("computer"); main.pick_mic_source(); asyncio.run(main.update_robot_mic())
        self.choose("auto"); main.pick_mic_source(); asyncio.run(main.update_robot_mic())
        self.assertEqual(self.sent, [{"type": "mic", "on": False}, {"type": "mic", "on": True}])

    def test_only_the_robot_never_opens_this_computers_mic(self):
        opened, closed = [], []

        class Stream:
            device = 0

            def __init__(self, device=None, **_):
                if device == "Gone":
                    raise ValueError("no such device")
                opened.append(device)

            def start(self): pass
            def stop(self): pass
            def close(self): closed.append(1)
        sd = types.SimpleNamespace(InputStream=Stream, _terminate=lambda: None, _initialize=lambda: None,
                                   query_devices=lambda *a: {"max_input_channels": 1, "name": "Desk mic"})
        off = lambda *a, **k: MagicMock()
        with patch.dict(sys.modules, sounddevice=sd), patch.multiple(ears, SileroVAD=off, SmartTurn=off, Segmenter=off,
                                                                    Transcriber=off), \
                patch.object(ears.Ears, "_start_worker", lambda self: None), patch.object(main, "Ears", ears.Ears), \
                patch.object(main, "robot_socket", None):
            self.choose("robot")
            asyncio.run(main.start_listening())
            e = main.ears
            main.pick_mic_source()                      # (the robot is away: still not this computer's)
            self.choose("robot", "Gone")
            asyncio.run(main.switch_mic())
            e.set_device("Gone")
            self.assertEqual((opened, e.source, e.has_mac_mic, e.device_missing), ([], "robot", False, None))
            self.choose("auto")                         # changed on the dashboard: opened, without a restart
            asyncio.run(main.switch_mic())
            self.assertEqual((opened, e.source, e.has_mac_mic), ([None], "mac", True))
            self.choose("robot")                        # ... and back: closed
            asyncio.run(main.switch_mic())
            self.assertEqual((len(opened), len(closed), e.source, e.has_mac_mic), (1, 1, "robot", False))


if __name__ == "__main__":
    unittest.main()
