"""desk-robot brain server.

Run with:  python -m brain.main   (from the server/ directory, venv active)

Three jobs:
  1. WebSocket server the robot connects to over WiFi.
  2. An interactive console so you can talk to the brain and puppet the
     robot from your keyboard right now.
  3. Listening: hears "hey Rocky" on the mic, sends what you say to
     the language model, and speaks the reply through the robot (or the Mac).

A reply is a pipeline, not a wait: the model's words stream in, each
finished sentence goes to the voice as soon as it exists, and the voice's
audio streams to the speaker as it's made. If you start talking again
before Rocky has begun speaking, the reply is dropped and he listens to
the rest of what you're saying, then answers once.

Console commands:
  ask <question>   send a question to the brain, print and speak the reply
  say <text>       speak text (robot speaker if connected, else the Mac)
  volume <0-1>     set the robot's speaker volume
  track on|off     face tracking (head follows you)
  listen           toggle listening on the microphone
  mic              3-second level meter to check the microphone
  emo <name>       push a face to the connected robot
  pan <deg>        push a head turn to the connected robot
  tilt <deg>       push a head nod to the connected robot
  gesture <name>   try an emotion's body language (face + head moves)
  status           show whether a robot is connected
  quit
"""

from __future__ import annotations

import asyncio
import bisect
import contextlib
import difflib
import json
import math
import os
import queue
import re
import secrets
import sys
import threading
import time

import numpy as np
import websockets

from . import appletv, arrival, bodies, catchphrases, computer, config, days, decisions, devices, drawing, faces, home, \
    interrupt, mouth, music, neck, online, people, personality, pictionary, settings, updates, weather
from . import focus as focus_mode
from . import clips, context, habits, knowing, learning, memory, study
from . import phrases, voices, who
from . import directions
from . import watch as watch_mode
from .body import Body
from .dance import Dancer, length as dance_length
from .thinking import Interrupted, RobotBrain, from_us
from .ears import BrightVAD, GOES_ON_LEVEL, GOES_ON_S, WEAK_NAME, Ears, addressed, almost_his_name, asks_quiet, asks_sleep, clear_request, clock, crowd_gate
from .ears import like_his_name, normalize, strip_wake_word, told_to_others
from .eyes import Eyes, rotate_jpeg, smaller, upright
from . import closer, neck_trials, places
from .finder import Finder
from .places import Places
from .first_hello import FirstHello
from .loudness import loudness
from .opener import LISTEN_S, OPEN_HOT_C, PEEK_FPS, Opener, at_night, name_at
from .cooling import Cooling, fahrenheit
from .pace import CameraPace
from .perception import Perception
from .tracker import Tracker

robot_socket: websockets.ServerConnection | None = None
robot_peer: str | None = None      # the connected robot's address, and when it last sent anything (it sends a
robot_heard_at = 0.0               # heartbeat every 5 s, and mic audio and camera frames far more often)
robot_mic_at = 0.0                 # when sound (not pure silence) last came from its microphone (updater.py's test)
robot_fw = ""                      # its firmware version, from its hello
_greeting = 0                      # connections still saying hello (each may hold a message for up to 2 s)
MAX_GREETING = 8
MIN_TOKEN_LEN = 16
_bad_token = asyncio.Lock()        # wrong tokens wait out their second one at a time, however many come at once
brain: RobotBrain | None = None  # created in main() once the event loop exists
ears: Ears | None = None
# (text, when speech began, when it ended, when the transcript was ready, how loud it was)
heard: asyncio.Queue[tuple[str, float, float, float, float]] = asyncio.Queue()
speech_started = asyncio.Event()  # the human began a new turn (set by the ears)
awake_until = 0.0  # while time.time() < this, he's awake: no wake word needed
robot_speak_done = asyncio.Event()  # robot finished playing the last reply
eyes = Eyes()
head_moves: asyncio.Queue[tuple[float | None, float | None, bool]] = asyncio.Queue()
tracker: Tracker | None = None
finder: Finder | None = None   # turns him to whoever is talking to him (finder.py)
perception: Perception | None = None
body: Body | None = None   # small head moves while he talks (body.py)
focus = focus_mode.Focus()   # focus sessions: he keeps you off your phone (focus.py)
watcher = watch_mode.Watcher()   # "tell me when the water boils" (watch.py)
first_hello = FirstHello()   # one special greeting for one person, once (first_hello.py)
opener = Opener()   # someone looks at him for a bit: he starts talking (opener.py)
watch_pose: tuple[float, float] | None = None   # where his head pointed when he started watching
# The newest sharp still from the robot (rotated like the stream) and when it arrived; asked for as soon as you
# start talking, so it's ready by the time the question is.
snapshot: tuple[bytes, float] = (b"", 0.0)
snapshot_asked_at = 0.0
snapshot_arrived = asyncio.Event()

FRAME_BYTES = 3200  # 100 ms of 16 kHz s16le per audio frame to the robot
# How far ahead of the robot's playback its audio may run. The voice is made faster than it plays; sent all at once,
# seconds of it queue on the WiFi link in front of everything else for the robot, its heartbeat replies among them,
# and it drops the connection mid-reply (the face freezes, the camera goes away). Two seconds rides out WiFi hiccups.
ROBOT_AUDIO_AHEAD_S = 2.0

# What the live-view console shows and can change (see console_state / console_command).
current_emotion = "neutral"
speaker_volume = 0.7        # mirrors firmware SPEAKER_VOLUME until changed here
speaker_out = config.SPEAKER_OUT   # "robot" or "computer"; the live view can switch it
thinking = False            # a reply is being composed (before it's spoken)
roam_moving_until = 0.0     # the robot's own head moves (the "roam" idle screen): until then the camera is turning
TUNABLE = {                 # config knobs the console may change live: (min, max)
    "VAD_THRESHOLD": (0.1, 0.95),
    "TURN_THRESHOLD": (0.1, 0.95),
    "TURN_MAX_SILENCE": (0.5, 6.0),
    "AWAKE_SECONDS": (10.0, 600.0),
    "NEARBY_LEVEL": (0.0, 0.2),
}
VOICE_TUNABLE = {           # speaker tuning the console may change live (mouth.Leveler reads these per reply)
    "TTS_LEVEL": (0.08, 0.40),
    "TTS_HIGHPASS_HZ": (0.0, 600.0),
    "TTS_PRESENCE_DB": (0.0, 12.0),
}


TILT_CHECK_REACH = 30.0    # deg each way: a tilt check has to go at least this far to end the lock (tilt_lock)


def head_off() -> str | None:
    """Why his head isn't to be moved now, or None."""
    if tracker is None or not (tracker.tilt_locked or tracker.checking):
        return None
    return "his neck is being checked" if tracker.checking else \
        "his head didn't tilt when told to, so it stays still until a tilt check passes"


def _safe_move(payload: dict) -> dict | None:
    """The last word on every pan and tilt, whoever sends it: never past the limits, and nothing (None) while the neck
    is to be left alone."""
    axis, deg = payload["type"], float(payload["deg"])
    if tracker is not None and not tracker.checking and (
            tracker.tilt_locked or (axis == "tilt" and not tracker.may_tilt(deg))):
        return None
    lo, hi = (config.TRACK_TILT_MIN, config.TRACK_TILT_MAX) if axis == "tilt" else (
        config.TRACK_PAN_MIN, config.TRACK_PAN_MAX)
    return {**payload, "deg": max(lo, min(hi, deg))}


async def send_to_robot(payload: dict, sure: bool = False) -> bool:
    """sure: this one goes even if his neck is being left alone (level once, when that begins)."""
    global current_emotion
    kind = payload.get("type")
    if kind in ("pan", "tilt") and not sure and isinstance(payload.get("deg"), (int, float)):
        payload = _safe_move(payload)
        if payload is None:
            return False
    if kind == "emotion":
        current_emotion = payload.get("name", current_emotion)
        if current_emotion in faces.OLDER and not fw_at_least(robot_fw, MARK_FW):
            payload = {**payload, "name": faces.OLDER[current_emotion]}
        if body is not None:
            body.feel(current_emotion)
    if kind == "asleep" and tracker is not None:
        tracker.asleep = bool(payload.get("on"))
    if robot_socket is None:
        print("(no robot connected — command not sent)")
        return False
    await robot_socket.send(json.dumps(payload))
    # Where the head was last really sent, whoever sent it (the dashboard's sliders, `look`, tracking, a dance, body
    # language), for the dashboard: its sliders show this. Asleep, the robot centers the head itself.
    if kind in ("pan", "tilt") and isinstance(payload.get("deg"), (int, float)):
        eyes.tracking_info[kind] = payload["deg"]
        if tracker is not None:
            tracker.orders.sent(kind, payload["deg"], time.time())
    elif kind == "asleep" and payload.get("on"):
        eyes.tracking_info.update(pan=0.0, tilt=0.0)
    return True


def pick_mic_source() -> None:
    """auto: the robot's mic while it's connected, the Mac's otherwise. A computer input that isn't plugged in
    counts as auto until it is (Ears has the system default open meanwhile)."""
    if ears is None:
        return
    mode = config.MIC_SOURCE
    if mode == "mac" and ears.device_missing:
        mode = "auto"
    if mode == "auto":
        source = "robot" if robot_socket is not None else "mac"
    else:
        source = mode
    if source != ears.source:
        ears.set_source(source)
        if source == "mac" and not ears.has_mac_mic:
            print(f"(no Mac mic: {ears.mac_error} — nothing is listening until the robot connects)")
        else:
            print("listening through the robot mic" if source == "robot" else f"listening through \"{ears.device_name}\"")


# Why the robot's WiFi last dropped (the reason code its WiFi stack reported: 802.11's, or ESP-IDF's 200+).
WIFI_DROP_REASONS = {
    2: "the router's login timed out", 3: "the router dropped it", 4: "the router dropped it for going quiet",
    8: "it left the network", 15: "WiFi password handshake timed out", 200: "lost the router's signal",
    201: "router not found", 202: "WiFi login failed", 203: "router refused it", 204: "WiFi handshake timed out",
    205: "connection failed",
}


def robot_health(hello: dict) -> str:
    """Firmware 0.4.3+ says in its hello how it's been: why it last restarted, its signal, and how often WiFi and
    the link have dropped since. Shown on the "robot connected!" line, so a drop explains itself."""
    num = lambda k: hello.get(k) if isinstance(hello.get(k), (int, float)) and not isinstance(hello.get(k), bool) else None
    if num("up_s") is None:
        return ""
    up = int(num("up_s"))
    parts = [f"up {up // 3600}h{up % 3600 // 60:02d}m" if up >= 3600 else f"up {up // 60}m{up % 60:02d}s"]
    if isinstance(hello.get("boot"), str):
        parts.append(f"last restart: {hello['boot'][:80]}")
    if num("rssi") is not None:
        parts.append(f"WiFi {int(num('rssi'))} dBm" + (", low transmit power" if hello.get("tx_low") is True else ""))
    drops, links = num("wifi_drops") or 0, num("link_drops") or 0
    if drops:
        code = int(num("drop_reason") or 0)
        why = WIFI_DROP_REASONS.get(code, "reason")
        down = f", down {num('down_s'):.0f} s" if num("down_s") else ""
        ago = f", {int(num('drop_ago_s'))} s ago" if num("drop_ago_s") is not None else ""
        parts.append(f"WiFi dropped {int(drops)}x since then (last: {why} {code}{down}{ago})")
    if links:
        parts.append(f"link dropped {int(links)}x")
    if (num("stall_ms") or 0) > 1000:   # 0.4.3+: its main loop froze (the brain heard nothing meanwhile)
        part = str(hello.get("stall_part", "?"))[:20]
        parts.append(f"its loop FROZE for {num('stall_ms') / 1000:.1f} s, in {part}")
    if (num("face_gap_ms") or 0) > 1000:
        parts.append(f"face froze for {num('face_gap_ms') / 1000:.1f} s")
    return "; " + "; ".join(parts)


async def handle_robot(websocket: websockets.ServerConnection) -> None:
    global robot_socket, roam_moving_until, robot_peer, robot_heard_at, robot_mic_at, robot_fw, _greeting
    peer = websocket.remote_address[0] if websocket.remote_address else "?"
    # Anyone on the WiFi can reach this port, so the first message must be a
    # hello carrying the shared token from server/.env. Anything else is
    # dropped without a reply.
    if _greeting >= MAX_GREETING:      # a flood of connections that never say hello
        await websocket.close(1013)
        return
    _greeting += 1
    try:
        first = await asyncio.wait_for(websocket.recv(), timeout=2)
        # the robot's hello is ~100 bytes: anything big isn't one
        hello = json.loads(first) if isinstance(first, str) and len(first) <= 4096 else {}
    except (asyncio.TimeoutError, json.JSONDecodeError, websockets.ConnectionClosed):
        hello = {}
    finally:
        _greeting -= 1
        first = None
    if not isinstance(hello, dict):
        hello = {}  # "[1]", "42", "null" are valid JSON but not a hello
    expected = os.environ.get("ROBOT_TOKEN", "")
    if len(expected) < MIN_TOKEN_LEN or expected == "change-me":   # the example's placeholder: everyone knows it
        print(f"(refusing robot: set ROBOT_TOKEN in server/.env and firmware/include/secrets.h to the same random "
              f"string of at least {MIN_TOKEN_LEN} characters, e.g. from "
              f"`python3 -c \"import secrets; print(secrets.token_hex(16))\"`)")
        await websocket.close(1008)
        return
    offered = str(hello.get("token", "")).encode()  # bytes: compare_digest rejects non-ASCII str
    if hello.get("type") != "hello" or not secrets.compare_digest(offered, expected.encode()):
        print(f"(refused a connection from {peer}: bad or missing token)")
        async with _bad_token:   # a wrong token costs a second, one at a time: no rapid guessing in parallel
            await asyncio.sleep(1)
        await websocket.close(1008)
        return
    if robot_socket is not None:
        # The robot back after a reboot or a replug, before its old connection is noticed as dead (that takes up to
        # ~40 s of missed pings). Refusing it left the robot retrying until then, so it takes over: if it comes from
        # the same address, or the old link has gone quiet (a live robot sends something every few seconds).
        # Anything else is a second robot (or someone else with the token) and is refused, as before.
        if peer != robot_peer and time.time() - robot_heard_at < 8:
            print(f"(refused a second robot from {peer}: one is already connected)")
            await websocket.close(1013)
            return
        old = robot_socket
        print(f"(robot reconnected from {peer}: dropping its old connection)")
        robot_socket = None
        asyncio.create_task(old.close(1012))
    robot_socket = websocket
    robot_peer, robot_heard_at = peer, time.time()
    robot_fw = str(hello.get("fw", ""))
    print(f"robot connected! (fw {hello.get('fw', '?')}, {peer}{robot_health(hello)})")
    if not speaking_now():
        # A link lost mid-reply loses the end of it too: the robot would wait for more of its voice for good, and it
        # sends no mic sound while it talks, so he'd be deaf. Harmless when it isn't talking.
        await send_to_robot({"type": "speak_end"})
    if finder is not None:
        finder.memory.recheck()      # (unplugged and carried somewhere else?)
    pick_mic_source()
    await update_robot_mic()
    await send_camera_rate()
    # No idle head glances: they fight deliberate looks. The eyes still move.
    await send_to_robot({"type": "glance", "on": False})
    # Its clock / weather / screen settings (it keeps a copy in flash), its volume, and whether he's awake: it
    # starts on the clock screen and stays there unless he is.
    await send_to_robot(robot_settings())
    await send_face_pack()
    await send_to_robot({"type": "volume", "level": volume_now()})
    await send_to_robot({"type": "asleep", "on": time.time() >= awake_until})
    try:
        async for message in websocket:
            if robot_socket is websocket:
                robot_heard_at = time.time()
            if isinstance(message, bytes):
                kind = message[:1]
                if kind == b"\x01" and any(message[1:]):
                    robot_mic_at = time.time()
                if kind == b"\x01" and ears is not None and len(message) % 2 == 1:
                    ears.push_audio(message[1:])  # 1 type byte + whole 16-bit samples
                elif kind == b"\x04" and len(message) > 5 and len(message) % 2 == 1:
                    heard_while_talking(int.from_bytes(message[1:5], "little"), message[5:])
                elif kind == b"\x02":
                    eyes.push_frame(message[1:])
                elif kind == b"\x05" and len(message) > 3:
                    eyes.push_frame(message[3:], int.from_bytes(message[1:3], "little") / 1000)
                elif kind == b"\x03":
                    on_snapshot(message[1:])
                continue
            try:
                event = json.loads(message)
            except json.JSONDecodeError:
                continue
            if not isinstance(event, dict):
                continue
            if event.get("type") == "state":
                if tracker is not None:          # every 5 s: where the robot has worked out that its head is
                    tracker.orders.reported(event.get("pan"), time.time())
                continue
            if event.get("type") == "speak_done":
                robot_speak_done.set()
                dry, rssi, nxt = (event.get(k) for k in ("dry_ms", "rssi", "next_ms"))
                if isinstance(dry, int) and dry > 0:   # firmware 0.4.1+ says how it went
                    num = lambda v: v if isinstance(v, int) else "?"   # numbers only into the log
                    print(f"  (robot: the voice ran dry for {dry} ms; WiFi {num(rssi)} dBm; next reply "
                          f"buffers {num(nxt)} ms first)")
                if can_be_interrupted() and all(isinstance(event.get(k), int) for k in ("mic_ms", "mic_skipped")):
                    sent = {"dry_ms": dry if isinstance(dry, int) else None, "mic_ms": event["mic_ms"],
                            "mic_skipped": event["mic_skipped"]}
                    print(f"  (robot: listening while talking: {sent})")
                    interrupt_log[:] = interrupt_log[-19:] + [{"robot": sent}]
                continue
            if event.get("type") == "head_moving":
                # roaming: the robot moves its head itself. Hold the wave watch off while it turns, and a moment
                # after (a stop message lost with the link can't leave it off for longer than 10 s)
                roam_moving_until = time.time() + (10.0 if event.get("on") else 0.5)
                continue
            if event.get("type") == "temp":
                try:
                    c = float(event.get("c"))
                    if math.isfinite(c):     # NaN would make /status invalid JSON
                        eyes.temperature = c
                        chip_reading(c)
                except (TypeError, ValueError):
                    pass  # not a number; leave the last reading
                continue
            print(f"robot: {event}")
    except websockets.ConnectionClosed:
        pass
    finally:
        # Only clear the slot if it's still ours: when the robot reboots, the
        # new connection can arrive before the old one is noticed as dead.
        if robot_socket is websocket:
            robot_socket = None
            quiet = time.time() - robot_heard_at
            print("robot disconnected" + (f" (nothing from it for {quiet:.0f} s first)" if quiet >= 3 else ""))
            pick_mic_source()


async def handle_console_line(line: str) -> bool:
    """Returns False when the server should shut down."""
    line = line.strip()
    if not line:
        return True
    cmd, _, arg = line.partition(" ")
    cmd = cmd.lower()
    arg = arg.strip()

    if cmd == "quit":
        return False
    if cmd == "status":
        print("robot connected" if robot_socket else "no robot connected")
    elif cmd == "emo":
        if arg in config.EMOTIONS:
            await send_to_robot({"type": "emotion", "name": arg})
        else:
            print(f"emotions: {', '.join(config.EMOTIONS)}")
    elif cmd in ("pan", "tilt"):
        try:
            deg = float(arg)
            if not math.isfinite(deg):
                raise ValueError("not a number")
            deg = max(-180.0, min(180.0, deg))   # the robot clamps to its own limits; this keeps the JSON valid
            if body is not None:
                body.stop()
            await send_to_robot({"type": cmd, "deg": deg})
            if tracker is not None:
                tracker.note_pose(**{cmd: deg})
        except ValueError:
            print(f"usage: {cmd} <degrees>")
    elif cmd == "gesture":
        try:
            await _console_command("gesture", {"name": arg})
        except ValueError as e:
            print(e)
    elif cmd == "track":
        await _console_command("track", {"on": arg != "off"})   # same as the dashboard: wakes him if asleep
    elif cmd == "ask":
        if not arg:
            print("usage: ask <question>")
            return True
        await converse(arg)
    elif cmd == "listen":
        if ears is None:
            await start_listening()
        else:
            stop_listening()
    elif cmd == "mic":
        await mic_meter()
    elif cmd == "say":
        if arg:
            await say(arg)
        else:
            print("usage: say <text>")
    elif cmd == "volume":
        try:
            await set_volume(float(arg))
        except ValueError:
            print("usage: volume <0.0-1.0>")
    else:
        print("commands: ask <q> | say <text> | volume <0-1> | listen | mic | track on|off | emo <name> | gesture <name> | pan <deg> | tilt <deg> | status | quit")
    return True


# ── Rocky's abilities (called by the brain, from its worker thread) ──────────

async def look(args: dict) -> tuple:
    """Move the head, wait for it to get there, and grab a fresh frame.
    Only the axis that was asked for moves: "left"/"right" pan, "up"/
    "down"/"level" tilt, "center" both. see = false ("turn your head left", nothing asked about what's there): just
    the move, no picture, and the reply ends with his line (he described the room after every head turn)."""
    see = args.get("see", True)
    see = see.strip().lower() != "false" if isinstance(see, str) else bool(see)
    pan = tracker.pan if tracker else 0.0
    tilt = tracker.tilt if tracker else 0.0
    move_pan = move_tilt = False
    d = args.get("direction")
    if d in ("person", "other_side"):
        return search_after(False, str(args.get("name") or "").strip()[:40], other=d == "other_side")
    try:
        amount = abs(float(args["degrees"])) if args.get("degrees") is not None else None
    except (TypeError, ValueError):
        amount = None
    # degrees: that much further from where the head is ("a little more down": 10 from -20 is -30, not -10). None: a
    # normal look that way (side_target(), 20 up or down), or further if it's already there ("head
    # down" said twice goes further down, not to the same -20).
    if d in ("left", "right"):
        sign = -1 if d == "left" else 1
        pan = pan + sign * amount if amount is not None else side_target(sign, pan)
        move_pan = True
    elif d == "behind":
        pan, move_pan = side_target(-1 if pan > 0 or abs(pan) < 45 and _told_side < 0 else 1, pan, "all"), True
    elif d in ("up", "down"):
        sign = 1 if d == "up" else -1
        tilt = tilt + sign * amount if amount is not None else \
            (tilt + sign * LOOK_AGAIN_DEG if sign * tilt >= 20.0 - 1 else sign * 20.0)
        move_tilt = True
    elif d == "level":
        tilt, move_tilt = 0.0, True
    elif d == "center":
        pan, tilt, move_pan, move_tilt = 0.0, 0.0, True, True
    if not (move_pan or move_tilt):
        return ("Say where to look: left, right, up, down, level, or center.", None)
    if head_off() or (move_tilt and tracker is not None and not tracker.may_tilt(tilt)):
        return (f"The head did not move: {head_off() or 'it is resting for a few seconds'}. Say so.", None)
    pan = config.pan_in(pan)
    tilt = max(config.TRACK_TILT_MIN, min(config.TRACK_TILT_MAX, tilt))

    let_go()
    if tracker is not None and tracker.enabled:
        await set_tracking(False, announce=False)  # tracking would drag the head back
    await set_head_held(d != "center")
    async with (body.hold() if body is not None else _no_hold()):   # no body language until the picture is taken
        if move_pan:
            await send_to_robot({"type": "pan", "deg": pan})
        if move_tilt:
            await send_to_robot({"type": "tilt", "deg": tilt})
        if tracker is not None:
            tracker.note_pose(pan=pan if move_pan else None, tilt=tilt if move_tilt else None)
        if watcher.active:
            watch_here(pan, tilt)   # "move your head down so you can see the pot": watch there now
        if not see:
            if (failed := await _turn_failed(move_pan)) and tracker.stuck_until - time.time() < 7:
                tracker.leave_it()
                await asyncio.sleep(max(0.0, tracker.stuck_until - time.time()) + 0.1)       # once more
                if tracker.called() and head_held == (d != "center"):
                    await send_to_robot({"type": "pan", "deg": pan})
                    tracker.note_pose(pan=pan)
                    failed = await _turn_failed(True)
            if failed:
                return failed, None, True
            return (_head_now(pan, tilt) + " Moved only, as asked: no picture. Say where your head went, "
                    "nothing about the room.", None, True)
        # Wait as long as the move really takes (the tracker runs a copy of the firmware's motion, body language
        # included), plus a moment for the command to arrive and the head to stop shaking, then take a sharp still
        # from the new angle.
        travel = tracker.arrival_in() if tracker is not None else 1.0
        await asyncio.sleep(travel + LOOK_SETTLE_S)
        jpeg = await best_picture(since=time.time() - 0.05, wait=1.5)
        if failed := await _turn_failed(move_pan):
            return failed + (" The image shows what is in front of you now." if jpeg else ""), jpeg
    return (_head_now(pan, tilt) + (" Fresh camera image attached." if jpeg else " No camera image available."), jpeg)


async def _turn_failed(turned: bool) -> str:
    """He was told to turn: wait until the pictures show whether he did. What to tell the model if he didn't."""
    if tracker is None or not turned or eyes.jpeg is None:
        return ""
    until = time.time() + tracker.arrival_in() + TURN_SEEN_S
    while tracker.turn_failed() is None and time.time() < until:
        await asyncio.sleep(0.05)
    return (f"The head did not turn: the neck isn't moving right now. It is still at about pan {tracker.pan:.0f} deg. "
            "Say so in a few words.") if tracker.turn_failed() else ""


def _head_now(pan: float, tilt: float) -> str:
    pan_word = "left" if pan < -5 else "right" if pan > 5 else "center"
    if pan in (config.pan_in(-180.0), config.pan_in(180.0)):
        pan_word += ", as far as it goes"
    if tilt <= config.TRACK_TILT_MIN + 0.5:
        tilt_word = "down, as far as it goes"
    elif tilt >= config.TRACK_TILT_MAX - 0.5:
        tilt_word = "up, as far as it goes"
    else:
        tilt_word = "down" if tilt < -5 else "up" if tilt > 5 else "level"
    return f"Head is now at pan {pan:.0f} deg ({pan_word}), tilt {tilt:.0f} deg ({tilt_word})."


LOOK_AGAIN_DEG = 15.0  # "head down" when it's already down: this much further
TURN_SEEN_S = 3.0    # after the head should have arrived: a turn that failed shows within this
LOOK_SETTLE_S = 0.3  # after the head arrives: WiFi, servo lag, and the head settling before the picture


@contextlib.asynccontextmanager
async def _no_hold():
    yield
_held_until = math.inf    # a spoken direction holds his head until then (config.DIRECTION_HOLD_S); any other look till he sleeps
head_held = False  # he was told to look somewhere and is holding that pose


async def set_head_held(held: bool) -> None:
    """Remember that a deliberate look is in effect (shown on the console).
    Idle glances are always off, so nothing else needs to move."""
    global head_held, _held_until
    head_held, _held_until = held, math.inf


def held() -> bool:
    """Is he to keep looking where he was told to?"""
    global head_held
    if head_held and time.time() > _held_until:
        head_held = False
    return head_held


_told = 0                # counts spoken directions, so that an older one doesn't turn him any more ...
_told_at = -1e9          # ... and when the last one was ("a bit more", "left")
_told_side = -1
_telling: asyncio.Task | None = None
TOLD_S = 20.0            # this long after a direction a word is enough for the next
SIDE_DEG = 75.0          # "turn left", when he knows nobody there


def side_target(sign: int, pan: float, how: str | float = "") -> float:
    """How far to turn for "left" (-1) or "right" (1), from pan."""
    end = config.pan_in(sign * 180.0)
    if how == "all":
        return end
    if how in ("bit", "more") or isinstance(how, float):
        return config.pan_in(pan + sign * (20.0 if how == "bit" else 35.0 if how == "more" else how))
    there = finder.toward(sign)[0] if finder is not None else sign * SIDE_DEG
    return end if sign * pan >= sign * there - 5 else config.pan_in(there)       # (there already: he means further)


async def follow_direction(d: directions.Direction) -> None:
    """"Turn left", "look behind you": he turns there and stays a while. If the camera shows that he didn't turn, he tries
    once more, and if that fails too he says so. He says nothing else, except that he can't look right behind himself."""
    global _told, _told_at, _told_side, _telling, _held_until
    if tracker is None or robot_socket is None:
        return
    pan, tilt, sign = tracker.pan, None, d.sign
    if d.way == "behind":                    # the side he isn't on, or else the one where people are
        people_at = finder.memory.likely(None, finder.clock()) if finder is not None else []
        sign = (-1 if pan > 0 else 1) if abs(pan) >= 45 else next((1 if p > 0 else -1 for p, _ in people_at if abs(p) >= 15), -1)
        pan = side_target(sign, pan, "all")
    elif d.way == "side":
        sign = sign or (_told_side if time.time() - _told_at < 60 else 1 if pan > 15 else -1 if pan < -15 else _told_side)
        pan = side_target(sign, pan, d.how)
    elif d.way == "ahead":
        pan, tilt = 0.0, 0.0
    else:
        now_at = sign * tracker.tilt
        step = d.how if isinstance(d.how, float) else {"all": 180.0, "bit": 10.0, "more": LOOK_AGAIN_DEG}.get(
            d.how, LOOK_AGAIN_DEG if now_at >= 24.0 else 25.0 - now_at)
        tilt = max(config.TRACK_TILT_MIN, min(config.TRACK_TILT_MAX, sign * (now_at + step)))
    _told, _told_at = _told + 1, time.time()
    if d.way in ("side", "behind"):
        _told_side = sign
    mine = _told
    let_go()
    if dancer is not None:
        dancer.stop()
    if tracker.enabled:
        await set_tracking(False, announce=False)        # (it would pull his head back)
    await set_head_held(True)
    _held_until = time.time() + config.DIRECTION_HOLD_S
    print(f"(told to turn: {d.way} {'left' if sign < 0 and d.way != 'tilt' else 'right' if sign > 0 and d.way != 'tilt' else ''}"
          f" {d.how}: pan {tracker.pan:.0f} to {pan:.0f}" + ("" if tilt is None else f", tilt {tracker.tilt:.0f} to {tilt:.0f}") + ")")
    _telling = asyncio.create_task(_turn_as_told(mine, pan, tilt, d.way == "behind"))


async def asked_to_turn(question: str, woke: bool) -> bool:
    """Was that where to turn, or on which side of him they are (directions.py)? Then he does it."""
    told_where = directions.parse(question)
    lost = finder is not None and time.time() - finder.failed_at < OTHER_S       # (he looked for them in vain just now)
    if told_where is not None and told_where.way == "behind" and (
            lost or re.match(r"(?:hey |rocky |please )*(?:no|wrong|not (?:me|there))\b", normalize(question))):
        told_where = None                    # "no, turn around": that's the other side, below
    elif told_where is not None and told_where.bare and not (
            time.time() - _told_at < TOLD_S or (told_where.sign and (lost or re.search(r"\b(?:to|on) your ", normalize(question))))):
        told_where = None                    # "right", "a bit more": only right after another one
    if told_where is not None:
        if woke:
            await wake_up()
        await send_to_robot({"type": "emotion", "name": "curious"})
        if told_where.way == "search" or (lost and told_where.bare and told_where.sign and told_where.way == "side"):
            start_search(side=told_where.sign)
        else:
            await follow_direction(told_where)
        return True
    return False


async def _turn_as_told(mine: int, pan: float, tilt: float | None, behind: bool) -> None:
    def still_his() -> bool:
        return mine == _told and head_held and not tracker.asleep
    failed = True
    try:
        async with (body.hold(looked=False) if body is not None else _no_hold()):
            for _ in range(2):
                if head_off() or not tracker.called():
                    break
                move_pan = abs(pan - tracker.pan) >= 1
                move_tilt = tilt is not None and abs(tilt - tracker.tilt) >= 1 and tracker.may_tilt(tilt)
                if move_pan:
                    await send_to_robot({"type": "pan", "deg": pan})
                if move_tilt:
                    await send_to_robot({"type": "tilt", "deg": tilt})
                tracker.note_pose(pan=pan if move_pan else None, tilt=tilt if move_tilt else None)
                if watcher.active:
                    watch_here(pan, tracker.tilt)
                failed = bool(await _turn_failed(move_pan))
                if not still_his() or not failed:
                    break
                tracker.leave_it()               # (that's done here)
                print("(the camera shows that he didn't turn: once more)")
                await asyncio.sleep(max(0.0, tracker.stuck_until - time.time()) + 0.1)
                if not still_his():
                    break
        if still_his() and (failed or behind):
            line = personality.NECK_LINES["rests" if failed else "end"]
            print(f"{config.ROBOT_NAME} [{'sad' if failed else 'neutral'}]: {line}")
            await say(line)
    except websockets.ConnectionClosed:
        pass


def let_go() -> None:
    """Something else needs the head: he stops looking round for whoever is talking, or staying on them."""
    if finder is not None:
        finder.stop()


async def tilt_lock(on: bool) -> None:
    """His head failed to tilt twice in a row (tracker.lock_tilt), or a check says it works again. Kept over restarts."""
    persist("rocky", "tilt_locked", on)
    if not on:
        tracker.unlock_tilt()
        await send_to_robot(robot_settings())     # (its idle screen may roam again)
        return
    tracker.tilt_locked = True
    let_go()
    dancer.stop()
    if body is not None:
        body.stop()
    if tracker.enabled:
        await set_tracking(False)
    # Level: that's where the servo goes quiet (firmware, TILT_RELAX), stuck or not.
    await send_to_robot({"type": "tilt", "deg": 0.0}, sure=True)
    await send_to_robot(robot_settings())


async def tilt_free() -> None:
    """Only when asked: small slow tilts, to see if a stuck head comes loose (neck.free_tilt). It stays locked after."""
    global awake_until
    awake_until = max(awake_until, time.time() + 90 + config.AWAKE_SECONDS)
    await wake_up()
    m = tracker.motion["tilt"]

    async def pace(speed: float, accel: float) -> None:
        await send_to_robot({"type": "motion", "axis": "tilt", "speed": speed, "accel": accel})
        m.speed, m.accel = speed, accel

    try:
        await pace(neck.FREE_SPEED, neck.FREE_ACCEL)
        async with (body.hold() if body is not None else _no_hold()):
            result = await neck.free_tilt(_neck_go("tilt"), asyncio.sleep)
        eyes.tracking_info["tilt_free"] = result
        for s in result["steps"]:
            print(f"tilt recovery: {s['from']:+.0f} to {s['to']:+.0f}: turned {s['turned']}")
        print("tilt recovery: it moves again. Next: a tilt check" if result["ok"] else f"tilt recovery: {result['why']}")
    finally:
        await pace(config.TRACK_TILT_SPEED, config.TRACK_TILT_ACCEL)
        await _neck_done()


async def _neck_task(job) -> None:
    try:
        await job
    finally:             # (the robot dropped out half-way, say)
        tracker.checking, tracker.judging = False, True


def _neck_go(axis: str):
    async def go(deg: float):
        await send_to_robot({"type": axis, "deg": deg})
        tracker.note_pose(**{axis: deg})
        sent = time.time()
        while time.time() - sent < 7.0:
            await asyncio.sleep(0.05)
            if tracker.view.still and tracker.view.at > sent + 0.2:
                return tracker.view.gray
        return None
    return go


async def _neck_done() -> None:
    """A tilt check or recovery is over, however it ended: level, and everyone may move the head again (or not)."""
    if tracker.motion["tilt"].target != 0.0:
        await send_to_robot({"type": "tilt", "deg": 0.0})
        tracker.note_pose(tilt=0.0)
    tracker.checking, tracker.judging = False, True


async def neck_check(reach: float, axis: str = "pan") -> None:
    """Turn a little each way and say how far the head really went (neck.py). Someone should be watching him."""
    global awake_until
    awake_until = max(awake_until, time.time() + (240 if axis == "tilt" else 60) + config.AWAKE_SECONDS)
    await wake_up()
    let_go()
    if tracker.enabled:
        await set_tracking(False)
    if body is not None:
        body.stop()

    async with (body.hold() if body is not None else _no_hold()):
        tracker.judging = False      # this check does its own
        try:
            result = await (neck.measure_tilt(_neck_go(axis), min(reach, -config.TRACK_TILT_MIN),
                                              min(reach, config.TRACK_TILT_MAX))
                            if axis == "tilt" else neck.measure(_neck_go(axis), reach))
        finally:
            tracker.judging = True
            if axis == "tilt":
                await _neck_done()
    if axis == "tilt":
        eyes.tracking_info.pop("tilt_free", None)
        if result["ok"] and reach >= TILT_CHECK_REACH:
            await tilt_lock(False)
        elif result.get("moved") is False and not tracker.tilt_locked:
            await tilt_lock(True)
    for s in result["steps"]:
        print(f"neck check: {axis} {s['from']:+.0f} to {s['to']:+.0f}: turned {s['turned']}")
    if axis == "tilt":
        print(("neck check: tilting works" if result["ok"] else f"neck check: {result['why']}") +
              f". He went and came back from {result['down']:.0f} deg down and {result['up']:.0f} up"
              + (f". Stayed up {result['again']}x until level was sent again" if result["again"] else ""))
    else:
        print(f"neck check: play {result['play']} deg, picture {result['fov']:.0f} deg wide (config says "
              f"{result['fov_now']:.0f})" if result["ok"] else f"neck check stopped: {result['why']}")
    eyes.tracking_info["neck_check"] = result


async def try_neck(rounds: int) -> None:
    """Turns him from side to side in different ways and counts the turns that fail (neck_trials.py). Someone should be
    watching him; "Hey Rocky" or "go to sleep" ends it."""
    global awake_until
    awake_until = max(awake_until, time.time() + 200 * rounds + 60)
    await wake_up()
    sleeps = times_put_to_sleep          # ("Rocky, go to sleep" ends it, too)
    let_go()
    if tracker.enabled:
        await set_tracking(False)
    if body is not None:
        body.stop()
    hot = lambda: (eyes.temperature or 0.0) >= config.CAMERA_COOL_C + 3
    async def nod(seconds: float) -> None:       # (small tilts keep the pan motor on: firmware neckTask)
        until, down = time.time() + seconds, True
        while time.time() < until and not finder.active and times_put_to_sleep == sleeps:
            if tracker.may_tilt():
                await send_to_robot({"type": "tilt", "deg": -4.0 if down else 0.0})
                tracker.note_pose(tilt=-4.0 if down else 0.0)
            down = not down
            await asyncio.sleep(1.0)
        await send_to_robot({"type": "tilt", "deg": 0.0})
        tracker.note_pose(tilt=0.0)
        await asyncio.sleep(0.4)
    async with (body.hold() if body is not None else _no_hold()):
        tracker.judging = False
        try:
            made = await neck_trials.trials(
                _neck_go("pan"), tracker.orders, rounds, nod=nod, warm=hot,
                stop=lambda: robot_socket is None or finder.active or times_put_to_sleep != sleeps,
                level=lambda: ears.recent()[0] if ears is not None else 0.0)
            await _neck_go("pan")(0.0)
        finally:
            tracker.judging = True
            awake_until = min(awake_until, time.time() + config.AWAKE_SECONDS)
    for line in neck_trials.report(made):
        print(f"neck trials: {line}")
    eyes.tracking_info["neck_trials"] = neck_trials.report(made)


async def set_face_talker(on: bool) -> None:
    config.FACE_TALKER = on
    persist("vision", "face_talker", on)
    if on:
        bodies.bodies.start()
    else:
        let_go()


async def set_tracking(on: bool, announce: bool = True) -> tuple[str, bytes | None]:
    if tracker is None:
        return ("no tracker running", None)
    tracker.enabled = on
    if on and body is not None:
        body.stop()   # the tracker owns the head now
    if not on and tracker.tracking:
        tracker.tracking = False
        eyes.tracking_info["tracking"] = False
    if announce:
        print(f"tracking {'on' if on else 'off'}")
    return ("now following the human's face" if on else "stopped following", None)


def known_people() -> dict[str, str]:
    """Everyone he knows by name or by face: how it's said -> the name their face is under."""
    gallery = people.recognizer.gallery
    names = [p["name"] for p in people.roster().values()] + (list(gallery.names) if gallery is not None else [])
    return {normalize(n): n for n in names if normalize(n) and n != "friend"}


def wanted_person(name: str) -> str | None:
    """Which of them is meant, also when it was heard a little differently ("Sandre")?"""
    known, said = known_people(), normalize(name)
    if said in known:
        return known[said]
    near = difflib.get_close_matches(said, list(known), n=1, cutoff=0.8) if len(said) > 3 else []
    return known[near[0]] if near else None


def sought_person(text: str) -> str | None:
    """The person he knows that someone in this text looks for ("tell me, do you see where Sam is?")."""
    known = known_people()
    names = "|".join(re.escape(n) for n in sorted(known, key=len, reverse=True))
    found = re.search(config.SEEK_WHO % names, normalize(text)) if names else None
    return known[found["who"]] if found else None


def promised_search(question: str, reply: str) -> str | None:
    """He said he's searching for someone, but never called the ability: whom. (2026-12-30: "Searching for ...!", and
    then nothing happened.) "": for whoever is talking."""
    for sentence in re.findall(r"[^.!?,;:]+[.!?,;:]*", reply):
        said = normalize(sentence)
        if re.search(config.SEARCH_PROMISE, said) and not re.search(config.SEARCH_DENIED, said) \
                and not sentence.rstrip().endswith("?"):
            if name := sought_person(sentence) or sought_person(question):
                return name
            if re.search(config.SEARCH_YOU, said):
                return ""
    return None


def promised_sleep(question: str, reply: str) -> bool:
    """Asked to sleep or be quiet in words asks_sleep doesn't know, he said he does, but nothing would happen."""
    if re.match(r"(?:rocky )?(?:do|did|does|how|what|why|when|where|who|are|is|tell|which)\b", normalize(question)):
        return False             # ("do you sleep?" "I sleep.")
    return bool(re.search(r"\b(?:sleep|nap|quiet|silent|silence|shush|hush|shut|stop talking|bed)\b", normalize(question))
                and any(re.search(r"^(?:\w+ ){0,2}?(?:(?:i|i ?'?ll|i will|i ?'?m|i am) (?:now )?(?:go |going )?(?:to )?(?:be )?"
                                  r"(?:sleep|sleeping|quiet|silent)|quiet now|sleep now|going to sleep|good ?night)\b", normalize(s))
                        and not s.rstrip().endswith("?") and not re.search(r"\b(?:not|never|when|if|before)\b|n't", s.lower())
                        for s in re.findall(r"[^.!?]+[.!?]*", reply)))


def cannot_find(name: str) -> str:
    """Why he can't recognize them, if he can't: "unknown" (he has never been shown their face) or "off"."""
    gallery = people.recognizer.gallery
    if not people.recognizer.enabled or not people.recognizer.ready or gallery is None:
        return "off"
    return "" if name in gallery.names else "unknown"


async def find_them(follow: bool = False, who: str | None = None, other: bool = False, side: int = 0) -> tuple[str, str]:
    """"Look at me", "find me": search for whoever says it and face them, also with FACE_TALKER off and wherever he was
    told to look before. follow: then keep following ("follow me"). How it ended: Finder.look_for_them().
    who: "find Sam": that person. other: not where he's looking now ("no, turn around"). side: on his left (-1) or right (1)."""
    global awake_until
    if who and (why := cannot_find(who)):
        print(f"(asked to find {who}: {why})")
        return why, who
    if finder is None or tracker is None or robot_socket is None:
        return "busy", ""
    if head_off():
        return "neck", ""
    awake_until = max(awake_until, time.time() + config.AWAKE_SECONDS)
    if dancer is not None:
        dancer.stop()
    await set_head_held(False)
    if tracker.enabled:
        await set_tracking(False, announce=False)
    how, name = await finder.look_for_them(who, other, side)
    if follow and how in ("found", "someone", "far"):
        await set_tracking(True)
    print(f"(asked to {'find ' + who if who else 'look at them'}: {how}{' ' + name if name else ''})")
    return how, name


def find_line(how: str, name: str, who: str | None = None) -> tuple[str, str]:
    """What he says about it, and with which face."""
    if who:
        return personality.FIND_NAMED_LINES[how].replace("{name}", who), "happy" if how == "found" else "sad"
    if how == "found":
        return personality.LINES["track_on"].replace(config.HUMAN_NAME, name), "happy"
    if how in ("someone", "far") and tracker is not None and tracker.guess:
        how = "you"          # a face he can't place, but he knows the voice
    return personality.FIND_LINES[how], "happy" if how in ("someone", "far", "you") else "sad"


_search: asyncio.Task | None = None      # he was asked to look for them, and is at it
_search_next: bool | None = None         # ... or will be, once he has said this answer (True: and keep following)
_search_who: str | None = None           # ... for this person, not for whoever is talking
_search_other = False                    # ... on the other side first
_search_refused = False                  # ... or not: he doesn't know that face, and the model has been told


def start_search(follow: bool = False, later: bool = False, who: str | None = None,
                 other: bool = False, side: int = 0) -> None:
    """Look for whoever asked, beside everything else, so he hears them meanwhile, and say how it went. What they say to
    him in that time ends it (stop_search)."""
    global _search, _reply_until
    stop_search()
    _reply_until = max(_reply_until, time.time() + config.FIND_MAX_S + config.REPLY_S)     # (they need no name for that)

    async def go() -> None:
        global _search
        try:
            try:
                how, name = await find_them(follow, who, other, side)
            except websockets.ConnectionClosed:
                raise
            except Exception as e:               # (he was asked, so he says something)
                print(f"(looking for them: {e})")
                how, name = "busy", ""
            for _ in range(50):                  # they're saying something: that comes first, if it's for him
                if ears is None or not (ears.talking or ears.transcribing):
                    break
                await asyncio.sleep(0.1)
            _search = None                       # (from here on he's telling them)
            if how != "stopped":
                await say_found(how, name, later, who)
        except websockets.ConnectionClosed:
            pass
        except Exception as e:
            print(f"(looking for them: {e})")
        finally:
            if _search is asyncio.current_task():
                _search = None
    _search = asyncio.ensure_future(go())


def stop_search() -> bool:
    """Someone said something to him. True if that ended a search."""
    global _search
    if _search is None:
        return False
    task, _search = _search, None
    task.cancel()
    if finder is not None and finder.active:     # (else he's facing them already: he stays on them)
        finder.stop()
    print("(stopped looking for them: someone spoke to him)")
    return True


def search_after(follow: bool, name: str = "", other: bool = False) -> tuple:
    """The model wants to look for them: once he has said his line. He's deaf while a reply is going on."""
    global _search_next, _search_who, _search_other, _search_refused
    _search_who, _search_other = None, other
    if name and normalize(name) not in ("me", "us", "you", "human", "person"):
        who = wanted_person(name)
        why = cannot_find(who) if who else "unknown"
        if why:
            _search_refused = True
            return ((f"You have never been shown {name}'s face, so you can't find them. You are not searching. Say so."
                     if why == "unknown" else "You can't tell faces apart right now, so you are not searching. Say so."),
                    None)
        _search_who = who
    _search_next = follow
    return ("You will search the room for them right after this line, and say yourself whether you found them. Say "
            "nothing more.", None, True)


async def track_ability(args: dict) -> tuple:
    return search_after(follow=True) if args.get("on", True) else await set_tracking(False)


times_put_to_sleep = 0   # so an answer that was under way doesn't wake him up again as it ends


async def fall_asleep() -> None:
    """Everything that goes with sleep: face tracking off and the head back to center (the robot centers it on
    `asleep` and its servos go quiet once they settle there), then eyes shut and the clock screen."""
    global times_put_to_sleep
    times_put_to_sleep += 1
    study.day.slept()            # (nothing asked since he woke: a wake by mistake, for tonight's study)
    learning.mind.then(None)
    study.day.then(learning.length.then(None) or "silence")
    if dancer is not None:
        dancer.stop()
    await stop_pictionary()
    if watcher.active or watcher.reminding:
        watcher.stop()   # "Rocky, sleep" (he doesn't doze off while watching)
    await clear_drawing()
    let_go()
    if body is not None:
        body.stop()
    if tracker is not None and tracker.enabled:
        await set_tracking(False)
    await set_head_held(False)
    high = tracker.high_picture() if tracker is not None else None
    global _dozing, _camera_on_until
    if tracker is not None and robot_socket is not None and not tracker.asleep and \
            abs(tracker.motion["pan"].head) >= HOME_FROM:
        _camera_on_until = time.time() + HOME_CHECK_S    # until it's clear that he came back
        wakes = _wakes
        await _fresh_picture()
        if _wakes != wakes:
            _camera_on_until = 0.0
            return                                       # (called again meanwhile)
    turned = _turned_away()
    away = turned is not None
    sent = await send_to_robot({"type": "pan", "deg": 0})
    await send_to_robot({"type": "tilt", "deg": 0})
    if tracker is not None:
        # (the robot centers it by itself. Turned away, the check below says whether he came back, not the tracker)
        tracker.note_pose(pan=0, tilt=0, sure=True, judge=not away)
        tracker.home_from = None
    if away:
        tracker.unsure = turned[1]
        print(f"asleep: first his head back to the middle from about {turned[1]:.0f}" + ("" if sent else
              " (not sent: his neck is being left alone, or he isn't connected)"))
        _dozing = asyncio.create_task(_settle_asleep(high, turned, _wakes))
        return
    await send_to_robot({"type": "asleep", "on": True})
    if high is not None:
        _dozing = asyncio.create_task(_level_asleep(*high))


_dozing: asyncio.Task | None = None      # (kept, so it isn't thrown away half-way)
_wakes = 0                               # how often he was woken: going to sleep ends there
_camera_on_until = 0.0                   # dozing off, but his camera is needed until then
HOME_CHECK_S = 14.0      # at most this long, to see whether his head came back to the middle
HOME_BREAK_S = 4.5       # not back yet: once more after this (the robot drives the motor for 1.5 s more, then it's off)
HOME_RESTS = (6.0, 15.0, 40.0)   # still turned away, asleep by now: again after each of these (s)
HOME_FROM = 20.0         # ... if it was turned at least this far (deg)
FRESH_PICTURE_S = 1.0    # he waits this long for one
HOME_PICTURE_S = 10.0    # ... and the picture to compare with is at most this old, if he hasn't moved since


async def _fresh_picture() -> None:
    """A picture to compare with, if the last one is old (a sharp still stops the stream for a while)."""
    until = time.time() + FRESH_PICTURE_S
    if time.time() - tracker.view.at > 1.0:
        await send_camera_rate()
        while time.time() < until and time.time() - tracker.view.at > 1.0:
            await asyncio.sleep(0.05)


def _turned_away() -> tuple | None:
    """If his head is turned well away from the middle: a picture from there (None: there's none to compare with later),
    and how far. None if it isn't turned."""
    if tracker is None or robot_socket is None or tracker.asleep:
        return None
    pan, view = tracker.motion["pan"].head, tracker.view
    if abs(pan) < HOME_FROM:
        print(f"asleep: not checking that his head comes back: it should be near the middle already ({pan:.0f})")
        return None
    why = "no picture from before" if view.gray is None else "his last picture is too old" \
        if time.time() - view.at > HOME_PICTURE_S else "his head was still moving" if not view.still or \
        tracker.turn_failed() is None else ""
    if why:
        print(f"asleep: can't check that his head comes back from about {pan:.0f}: {why}")
    return None if why else view.gray, pan


async def _settle_asleep(high: tuple | None, turned: tuple, wakes: int) -> None:
    """He's going to sleep with his head turned away: first back to the middle, with his eyes still open, and only then
    asleep (that slows down his chip and his WiFi: 2027-01-01 he stayed turned away, whatever the reason)."""
    global _camera_on_until
    home = None
    try:
        async with (body.hold(looked=False) if body is not None else _no_hold()):
            home = await _home_first(*turned, wakes)
    except Exception as e:                       # (whatever goes wrong there, he does go to sleep)
        print(f"asleep: checking his head: {e}")
    finally:
        _camera_on_until = 0.0
    if _wakes != wakes:
        return
    await send_to_robot({"type": "asleep", "on": True})
    if not home and turned[0] is not None:
        tracker.home_from = turned               # (the first picture after he wakes may tell)
    # Not known to be back: once more when the servo has let go, and if no picture can tell, again after a longer rest.
    for rest in () if home else (HOME_BREAK_S,) if home is False else (HOME_BREAK_S, 15.0):
        await asyncio.sleep(rest)
        if tracker.asleep and _wakes == wakes and abs(tracker.pan) <= 1:
            print("asleep: his head sent to the middle again, to be sure")
            await send_to_robot({"type": "pan", "deg": 0})
    if home is False:
        # 2027-01-01, 19:00: two orders in 4 s didn't bring him back, while one had after two quiet minutes (18:36). So
        # each time with his neck at rest for longer, and the log says which pause did it.
        try:
            _camera_on_until = time.time() + sum(HOME_RESTS) + 5 * len(HOME_RESTS)
            await _home_first(*turned, wakes, HOME_RESTS)
        finally:
            _camera_on_until = 0.0
    if high is not None and tracker.asleep and _wakes == wakes:
        await _level_asleep(*high)


async def _home_first(before, start: float, wakes: int, rests: tuple = (0.0, HOME_BREAK_S)) -> bool | None:
    """Is his head back in the middle? The neck sometimes misses a turn. If the pictures show him where he was, he's sent
    there again, each time after that long a rest (0: it's on its way already). None: they can't tell."""
    for rest in rests:
        if rest:
            await asyncio.sleep(rest)
            if _wakes != wakes or abs(tracker.pan) > 1:
                print("asleep: awake again before his head was sent to the middle once more")
                return None
            await send_to_robot({"type": "pan", "deg": 0})
        # (when sent again, he's told where he's thought to be already, so the turn back has to be reckoned here)
        last = rest == rests[-1]
        there = time.time() + (abs(start) / 100 if rest else tracker.arrival_in())
        seen, seq, no, old = 0, tracker.view.seq, 0, 0
        while time.time() < there + (0.5 if before is None else 3.0) and seen < 2 and no < 4:
            await asyncio.sleep(0.05)
            if _wakes != wakes:
                print("asleep: awake again before it was clear whether his head came back to the middle")
                return None
            if abs(tracker.pan) > 1:
                print("asleep: his head was sent somewhere else before it was clear whether it came back to the middle")
                return None
            view = tracker.view
            if before is None or view.seq == seq:
                continue
            seq = view.seq
            if view.taken < there + 0.3:         # (by when it was taken: a late one still shows the old view)
                old += view.at >= there + 0.7
                continue
            home = tracker.came_home(before, start, view.gray)
            seen, no = (seen + 1, 0) if home else (0, no + (home is False))
        if before is None:
            return None                          # (said already)
        if seen >= 2:
            tracker.unsure = None
            print(f"asleep: his head came back to the middle from about {start:.0f}" +
                  (f", sent again after {rest:.1f} s of rest" if rest else ""))
            return True
        if no < 4:
            print("asleep: no picture shows whether his head came back to the middle" +
                  (f" ({old} came too late)" if old else ""))
            return None
        print(f"asleep: his head is still at about {start:.0f}, not in the middle" + (": giving up" if last else
                                                                                   ": once more"))
        if last:
            return False
    return None


async def _level_asleep(before, start: float) -> None:
    """He went to sleep from high up, and there his head sometimes stays: level once more when the servo has let go
    (config.TILT_AGAIN_S). If a picture then still shows him up there, one more time."""
    await asyncio.sleep(tracker.arrival_in() + config.TILT_AGAIN_S)
    for last in (False, True):
        if not tracker.asleep or tracker.checking:
            return
        await send_to_robot({"type": "tilt", "deg": 0.0}, sure=True)
        sent = time.time()
        await asyncio.sleep(config.TILT_AGAIN_S + 0.5)
        view = tracker.view
        came = tracker.drop_seen(before, start, view.gray) if view.at > sent + 1.0 else None
        if came is None or came >= 0.5 * start:
            print(f"asleep: level sent again; {'no picture to tell' if came is None else 'his head is down'}")
            return
        print(f"asleep: his head still looks up at about {start - came:.0f}" + (": giving up" if last else ": once more"))


async def wake_up() -> None:
    """Eyes open (the face replaces the clock screen)."""
    global _wakes
    _wakes += 1
    study.day.woke()
    if finder is not None:
        finder.memory.recheck()      # (someone may have picked him up meanwhile)
    await send_to_robot({"type": "asleep", "on": False})


def _sync(coro_fn):
    """Wrap an async ability so the brain's worker thread can call it."""
    def run(args: dict):
        return asyncio.run_coroutine_threadsafe(coro_fn(args), main_loop).result(timeout=15)
    return run


dancer: Dancer | None = None  # created in main()


def start_dance(name: str | None = None) -> str | None:
    """One of his four routines, at random (or by name); it starts once his line is said. The routine's name, or
    None with no robot to dance."""
    global awake_until
    if dancer is None or robot_socket is None or head_off() or cooling.active:
        return None
    picked = dancer.start(name)
    awake_until = max(awake_until, time.time() + dance_length(picked) + config.AWAKE_SECONDS)   # no dozing mid-dance
    return picked


async def dance() -> tuple:
    """The `dance` ability. Done: nothing more for the model to say about it."""
    picked = start_dance()
    if picked is None:
        why = head_off() or ("too hot, cooling down for a few minutes" if cooling.active else "no body connected")
        return (f"Can't dance right now: {why}.", None)
    return (f"Dancing now ({picked}, about {dance_length(picked):.0f} s). Your line before it was enough: say nothing "
            "more, and don't describe the dance.", None, True)


_drawing_task: asyncio.Task | None = None   # a drawing appearing on his face, stroke by stroke
drawing_until = 0.0                         # when the drawing on his face goes (0 = none up)


def fw_at_least(version: str, wanted: tuple[int, ...]) -> bool:
    """Whether firmware `version` ("0.4.4") is `wanted` or later. Unknown counts as older."""
    try:
        return tuple(int(p) for p in version.split(".")) >= wanted
    except ValueError:
        return False


async def _show_drawing(pictures: list, hold: float) -> None:
    """Send the drawing as it appears, then hold it; the robot puts his face back on its own after `hold` s."""
    global drawing_until
    step = config.DRAW_ANIMATE_S / max(len(pictures), 1)
    for i, img in enumerate(pictures):
        if i:
            await asyncio.sleep(step)
        await send_to_robot({"type": "drawing", "xbm": drawing.xbm(img), "ms": int(hold * 1000)})
        drawing_until = time.time() + hold


async def clear_drawing() -> None:
    """His face back now, if a drawing is up (a new question, or bed)."""
    global _drawing_task, drawing_until
    if _drawing_task is not None:
        _drawing_task.cancel()
        _drawing_task = None
    if time.time() < drawing_until:
        await send_to_robot({"type": "drawing", "ms": 0})
    drawing_until = 0.0


def cant_draw() -> str | None:
    """Why there's no face screen to draw on right now, for the model; None when there is."""
    if robot_socket is None:
        return "No body connected: you have no face screen to draw on right now."
    if not fw_at_least(robot_fw, (0, 4, 4)):
        return (f"Your face screen can't show drawings yet: its firmware is {robot_fw or 'old'} and drawing needs "
                "0.4.4. Tell your human to update it.")
    return None


async def put_drawing(subject: str, hold: float, rules: str = "") -> int:
    """Draw `subject` on his face (drawing.py) and keep it up `hold` s. Returns how many strokes it took."""
    global awake_until, _drawing_task
    strokes = await asyncio.get_running_loop().run_in_executor(None, drawing.strokes_for, subject, rules)
    if _drawing_task is not None:
        _drawing_task.cancel()   # straight from the last drawing to this one: no "face back" between (it flashed up)
    awake_until = max(awake_until, time.time() + config.DRAW_ANIMATE_S + hold + config.AWAKE_SECONDS)
    _drawing_task = asyncio.create_task(_show_drawing(drawing.frames(strokes), hold))
    return len(strokes)


async def draw_ability(args: dict) -> tuple:
    """The `draw` ability: the model draws `subject` as strokes and it appears on his face. Done: his line before
    it was the reply."""
    subject = " ".join(str(args.get("subject") or "").split())[:80]
    if not subject:
        return ("Nothing to draw: say what.", None)
    if why := cant_draw():
        return (why, None)
    count = await put_drawing(subject, config.DRAW_HOLD_S)
    return (f"Drawing {subject} on your face now ({count} strokes). Your line before it was enough: say "
            "nothing more, and don't describe the drawing.", None, True)


game = pictionary.Game()
_next_drawing: asyncio.Task | None = None   # the next Pictionary drawing, being drawn while he talks


def _start_next_drawing() -> int:
    """Pick the next secret thing and start drawing it, in the background (he talks meanwhile; the last drawing
    stays up until it's ready). Returns its number in the game."""
    global _next_drawing
    word = game.pick()
    game.drawn(word)

    async def draw() -> None:
        try:
            await put_drawing(word, config.PICTIONARY_HOLD_S, drawing.GAME_RULES)
        except asyncio.CancelledError:
            raise
        except Exception as e:
            print(f"  (pictionary: couldn't draw {word}: {e})")
            if game.secret == word:
                game.secret = None

    _next_drawing = asyncio.create_task(draw())
    return game.rounds + 1


async def stop_pictionary() -> None:
    """No game: the next drawing isn't coming, and the score's gone."""
    global _next_drawing
    if _next_drawing is not None:
        _next_drawing.cancel()
        _next_drawing = None
    game.reset()


async def pictionary_ability(args: dict) -> tuple:
    """The `pictionary` ability. He never knows the drawing up now: a guess is checked here (pictionary.judge) and
    only then is he told what it was, with the next drawing already on its way. Anything he knew he'd let slip."""
    action = str(args.get("action") or "start")
    loop = asyncio.get_running_loop()
    if action == "start":
        if why := cant_draw():
            return (why, None)
        await stop_pictionary()
        _start_next_drawing()
        return ("The first drawing is going up on your face. You don't know what it is either: their guesses are "
                "checked for you. Say nothing more now.", None, True)
    secret = game.secret
    if not game.playing or secret is None:
        return ("No drawing is up to guess right now: the game is over. Start a new one if they want to play.", None)
    if action == "hint":
        text = await loop.run_in_executor(None, pictionary.hint, secret, game.hints)
        if not text:
            return ("No hint comes to mind: tell them to look closer at the drawing.", None)
        game.hints.append(text)
        return (f"A hint you can give, in your own words (it won't give the answer away; you still don't know the "
                f"answer): {text}", None)
    if action == "stop":
        line = game.score_line()
        await stop_pictionary()
        await clear_drawing()
        return (f"The game is over. The drawing up was {secret}. Final score: {line}. Tell them in one or two short "
                "lines.", None)
    guess = " ".join(str(args.get("guess") or "").split())[:100]
    right = action == "guess" and bool(guess) and await loop.run_in_executor(None, pictionary.judge, secret, guess)
    game.score(pictionary.RIGHT if right else pictionary.WRONG)
    verdict = (f"Their guess \"{guess}\" is RIGHT: it was {secret}." if right else
               f"Their guess \"{guess}\" is WRONG: it was {secret}." if action == "guess" else
               f"They gave up: it was {secret}.")
    if why := cant_draw():
        line = game.score_line()
        await stop_pictionary()
        return (f"{verdict} Final score: {line}. The game has to end: {why}", None)
    number = _start_next_drawing()
    tell = "right, in your own words" if right else "wrong, and what it was" if action == "guess" else "what it was"
    return (f"{verdict} Score: {game.score_line()}. Drawing {number} is going up on your face now (you don't know "
            f"what it is). In one or two short lines, tell them {tell}, and that the next one is coming.", None)


async def _before_dancing() -> None:
    """The dance has the head: body language stops, face tracking goes off, no held pose."""
    let_go()
    if body is not None:
        body.stop()
    if tracker is not None and tracker.enabled:
        await set_tracking(False, announce=False)
    await set_head_held(False)


async def start_focus(minutes: float | None, announce: bool) -> str:
    """Start a focus session (focus.py), awake. announce: he says so himself (started from the dashboard; by voice,
    the model already has)."""
    global awake_until
    if time.time() >= awake_until:
        awake_until = time.time() + config.AWAKE_SECONDS
        await wake_up()
    if watcher.active or watcher.reminding:
        watcher.stop()   # focus mode has the camera (and his attention) now
    let_go()
    text = focus.start(minutes)
    if announce:
        asyncio.create_task(converse(focus.note("start"), interruptible=False))
    return text


async def focus_ability(args: dict) -> tuple:
    """The `focus_mode` ability: start a focus session. (Nothing he hears reaches the model during one, so stopping
    is "hey Rocky, stop focus" in _handle_heard, or the dashboard.)"""
    try:
        minutes = float(args["minutes"]) if args.get("minutes") is not None else None
    except (TypeError, ValueError):
        minutes = None
    return (await start_focus(minutes, announce=False), None, True)


async def focus_react(event: str) -> None:
    """Focus mode caught you on your phone ("nag"), saw it go down ("praise"), or the time is up ("done"): he says so
    in his own words, and talk nearby doesn't cut him off. Awake for it, so his body language plays (during the
    session he still doesn't answer what's said: _handle_heard)."""
    global awake_until
    awake_until = max(awake_until, time.time() + config.AWAKE_SECONDS)
    await wake_up()
    if event == "nag" and tracker is not None and not tracker.enabled:
        # Turn to you first: a moment of face tracking, then off again so his body language can play.
        await set_tracking(True, announce=False)
        await asyncio.sleep(config.FOCUS_TURN_S)
        await set_tracking(False, announce=False)
    await converse(focus.note(event), interruptible=False)


def focus_busy() -> bool:
    """He's talking, thinking or dancing: no looks for focus mode now. Talk nearby doesn't count: he isn't answering
    it during a session, and a long chat mustn't hide the phone from him."""
    return thinking or speaking_now() or (dancer is not None and dancer.dancing)


async def watch_ability(args: dict) -> tuple:
    """The `watch_for` ability: watch (watch.py) where the head points now, or stop. Done: his line before it was
    the reply."""
    global watch_pose
    if args.get("stop"):
        return (watcher.stop(), None, True)
    event = " ".join(str(args.get("event") or "").split())[:100]
    question = " ".join(str(args.get("question") or "").split())[:400]
    if not event or not question:
        return ("Say what to watch for: event and question.", None)
    if eyes.latest() is None:
        return ("Your camera has no picture right now, so you can't watch anything.", None)
    let_go()
    if tracker is not None:
        if tracker.enabled:
            await set_tracking(False, announce=False)   # following a face would turn him away from it
        watch_pose = (tracker.pan, tracker.tilt)
    return (watcher.start(event, question, args.get("minutes"), bool(args.get("urgent"))), None, True)


async def remember_face_ability(args: dict) -> tuple:
    """The `remember_face` ability: a few camera frames of whoever's in view go into server/people/<name>/ (this
    computer only), and he knows them from then on."""
    name = " ".join(str(args.get("name") or "").split())[:40]
    relation = " ".join(str(args.get("relation") or "").split())[:60]
    if not name:
        return ("Say whose face it is: name.", None)
    if not people.recognizer.enabled:
        return ("Face recognition is switched off (FACE_RECOGNITION in server/.env), so you can't learn faces.", None)
    if not memory.store.may_keep(name):
        return (f"Nothing saved: {name} is new, and hasn't said you may remember them. Ask them once, short. Only if they "
                "clearly say yes: `memory` with action meet, then this again.", None)
    if not people.recognizer.ready:
        return ("Face recognition isn't running yet, so you can't learn faces right now. Say so.", None)
    kept, why = await learn_face(name, relation)
    if kept:
        return (f"Done: {kept} picture{'s' if kept > 1 else ''} of {name}'s face kept. Tell them, short.", None)
    return ({"camera": "Nothing saved: your camera has no picture right now. Say so.",
             "none": f"Nothing saved: no face was turned to you. Ask {name} to look right at you and try again.",
             "several": f"Nothing saved: more than one face was looking at you. Ask that only {name} looks at you, and "
                        "try again."}.get(why, f"Nothing saved: the face you saw could be {why}'s. Ask that only {name} "
                                               "looks at you, and try again."), None)


def watch_here(pan: float, tilt: float) -> None:
    """Where the watch looks from now on: the head was moved there on purpose (a look, the dashboard)."""
    global watch_pose
    if watch_pose != (pan, tilt):
        watch_pose = (pan, tilt)
        print(f"watch: now watching at pan {pan:.0f}, tilt {tilt:.0f}")


async def watch_aim() -> None:
    """The head back where it pointed when he started watching, if something turned it since (a look, a dance)."""
    if tracker is None or watch_pose is None or tracker.enabled or head_off():
        return
    pan, tilt = watch_pose
    if abs(tracker.pan - pan) < 1 and abs(tracker.tilt - tilt) < 1:
        return
    await send_to_robot({"type": "pan", "deg": pan})
    await send_to_robot({"type": "tilt", "deg": tilt})
    tracker.note_pose(pan=pan, tilt=tilt)
    await asyncio.sleep(config.WATCH_SETTLE_S)


async def watch_react(event: str) -> None:
    """It happened ("found"), you haven't answered ("remind"), or he's giving up ("timeout", "failed"): he says so
    in his own words, awake, and talk nearby doesn't cut him off."""
    global awake_until
    awake_until = max(awake_until, time.time() + config.AWAKE_SECONDS)   # so "thanks!" reaches him without his name
    await wake_up()
    await converse(watcher.note(event), interruptible=False)


async def online_found(note: str) -> None:
    """What he looked up is here (online.py): he tells you, once nobody is talking."""
    global awake_until
    sleeps = times_put_to_sleep
    for _ in range(120):          # (up to a minute)
        if not (focus_busy() or (ears is not None and ears.hearing)):
            break
        await asyncio.sleep(0.5)
    if focus.active or (times_put_to_sleep != sleeps and not cooling.active):
        return                    # not in a focus session, and not once he was sent to sleep: it waits to be asked for
    if time.time() >= awake_until:
        awake_until = time.time() + config.AWAKE_SECONDS
        await wake_up()
    await converse(note, interruptible=False)


main_loop: asyncio.AbstractEventLoop | None = None
ABILITIES = {
    "look": _sync(look),
    "track_face": _sync(track_ability),
    "dance": _sync(lambda args: dance()),
    "draw": _sync(draw_ability),
    "pictionary": _sync(pictionary_ability),
    "focus_mode": _sync(focus_ability),
    "watch_for": _sync(watch_ability),
    "remember_face": _sync(remember_face_ability),
    "weather": lambda args: (weather.look_up(args), None),
    "go_online": online.controller.ability,   # he looks things up (online.py)
    "count_days": lambda args: (days.count(args), None),
    "memory": memory.ability,   # remember / forget / what do you know about me (memory.py)
    "get_to_know": knowing.ability,   # "get to know me / us": what to ask next (knowing.py)
    # the computer abilities (computer.py) are plain functions: no event loop, nothing sent to the robot
    **{name: (lambda fn: lambda args: (fn(args), None))(fn) for name, fn in computer.ACTIONS.items()},
    **{name: (lambda fn: lambda args: (fn(args), None))(fn) for name, fn in music.ABILITIES.items()},
    # (his line comes last, whether he said something before or not: only for a volume number)
    "apple_tv": lambda args: (lambda told, line: (told, None, False, line) if line else (told, None))(
        *appletv.controller.ability(args)),
    "home": lambda args: (lambda told, line: (told, None, False, line))(*home.controller.ability(args)),
    "home_device": lambda args: (lambda told, line: (told, None, False, line) if line else (told, None))(
        *devices.controller.ability(args)),
}


# ── Settings (server/settings.json, edited in the dashboard) ─────────────────

current_settings: dict = settings.defaults()
_TUNE_SECTION = {"VAD_THRESHOLD": "listening", "TURN_THRESHOLD": "listening", "TURN_MAX_SILENCE": "listening",
                 "NEARBY_LEVEL": "listening",
                 "TTS_LEVEL": "voice", "TTS_HIGHPASS_HZ": "voice", "TTS_PRESENCE_DB": "voice"}


def apply_settings(s: dict) -> None:
    """Make the brain match the settings file (everything except your name, which needs a restart). The mic
    choice is taken here; reload_settings() switches the mic itself."""
    global current_settings, speaker_volume, speaker_out
    current_settings = s
    r = s["rocky"]
    config.AWAKE_SECONDS = r["awake_seconds"]
    speaker_volume = r["volume"]
    speaker_out = r["speaker_out"]
    config.MIC_SOURCE = {"computer": "mac"}.get(r["mic"], r["mic"])
    config.MIC_DEVICE = r["mic_device"] or os.environ.get("MIC_DEVICE") or None
    config.CAMERA_ROTATE = r["camera_rotate"]
    config.BODY_LANGUAGE = r["body_language"]
    config.OPENERS, config.OPENERS_ASLEEP = r["openers"], r["openers_asleep"]
    v = s["vision"]
    config.TRACK_TILT_MAX, config.TRACK_TILT_MIN = v["tilt_up"], -v["tilt_down"]
    config.TRACK_PAN_MIN, config.TRACK_PAN_MAX = -v["pan_left"], v["pan_right"]
    config.VISION_EVERY_QUESTION = v["every_question"]
    config.SNAPSHOT_SIZE = "" if v["snapshot"] == "off" else v["snapshot"]
    config.PERCEPTION = v["perception"]
    config.GESTURE_REACTIONS = v["gestures"]
    computer.controller.configure(s["computer"])
    weather.configure(s["weather"])
    config.CAMERA_STREAM_SIZE = v["stream"]
    config.FACE_TALKER = v["face_talker"]
    if config.FACE_TALKER:
        bodies.bodies.start()
    else:
        let_go()
    if perception is not None:
        perception.enabled = config.PERCEPTION
    for sec in ("listening", "voice"):
        for key, value in s[sec].items():
            if value is not None:
                setattr(config, key, value)
    if ears is not None:
        ears.apply_config()


def persist(section: str, key: str, value) -> None:
    """A change made on the dashboard's live controls: keep it for next time too."""
    global current_settings
    try:
        current_settings = settings.update({section: {key: value}})
    except (OSError, ValueError) as e:
        print(f"(couldn't save {section}.{key}: {e})")


def robot_settings() -> dict:
    """The robot's part of the settings. In the "roam" idle screen the robot moves its head by itself, up to 42 degrees
    up and down (firmware): not while his head is to be left alone, or if he isn't to look that far."""
    payload = settings.robot_payload(current_settings)
    if payload["idle"] == "roam" and (min(config.TRACK_TILT_MAX, -config.TRACK_TILT_MIN) < 42.5 or head_off()):
        payload["idle"] = "clock"
    return payload


async def reload_settings() -> None:
    """The launcher saved the settings file: apply it and send the robot its part."""
    apply_settings(settings.load())
    await switch_mic()
    await send_to_robot(robot_settings())
    await send_face_pack()
    await send_to_robot({"type": "volume", "level": volume_now()})
    await send_camera_rate()
    print("settings: reloaded from settings.json")


async def switch_mic() -> None:
    """Open the computer input the settings name (if it changed), pick robot or computer, and tell the robot
    whether to stream its mic."""
    mac_mic = config.MIC_SOURCE != "robot"
    if ears is not None and ears.mac_allowed != mac_mic:
        ears.device = config.MIC_DEVICE
        if not mac_mic:
            pick_mic_source()       # (the robot's first, so nothing is missed)
        await asyncio.get_running_loop().run_in_executor(None, ears.allow_mac, mac_mic)
        print(f"computer mic: \"{ears.device_name}\"" if mac_mic else "computer mic: closed (he listens only through his own)")
    elif ears is not None and ears.device != config.MIC_DEVICE:
        name = await asyncio.get_running_loop().run_in_executor(None, ears.set_device, config.MIC_DEVICE)
        print(f"computer mic: \"{name}\"" + (f" (\"{ears.device_missing}\" isn't plugged in: using the default "
                                              f"until it is)" if ears.device_missing else ""))
    pick_mic_source()
    await update_robot_mic()


async def update_robot_mic() -> None:
    """The robot streams its mic only while it's the one being listened to (it's WiFi and heat for nothing
    otherwise). Listening off: whatever the setting allows, so `listen` finds it running."""
    if robot_socket is None:
        return
    on = ears.source == "robot" if ears is not None else config.MIC_SOURCE in ("auto", "robot")
    await send_to_robot({"type": "mic", "on": on, **({"talking": True} if on and can_be_interrupted() else {})})


def can_be_interrupted() -> bool:
    return config.INTERRUPT in ("measure", "on") and fw_at_least(robot_fw, (0, 4, 7))


_echo = interrupt.Echo()                        # how his voice sounds at his microphone; learned over his answers
_talk_vad: BrightVAD | None = None
_pause_vad: BrightVAD | None = None
LISTEN_ON_S = 4.0
_listened_on = 0.0                              # what _listen_on() last set awake_until to
over_him: interrupt.Listener | None = None      # listening for someone while he says what he's saying now
interrupt_log: list[dict] = []                  # how the last answers went, in numbers (python -m brain.interrupt)
_caller_level = 0.0                             # how loud whoever last said his name was, over how loud a room
_caller_room = 0.0


def heard_while_talking(played: int, pcm: bytes) -> None:
    """Sound from his microphone while his own voice plays."""
    reply, listener = talking_reply, over_him
    if listener is None or reply is None or reply.stopped:
        return
    try:
        fired = listener.hear(played, pcm)
    except Exception as e:      # whatever it is, he just can't be interrupted this time
        print(f"(listening while he talks failed: {e})")
        _end_over_him()
        return
    if fired:
        if _over_show:
            print("  (someone seems to be talking over him: likely the TV, so he goes on)")
        elif config.INTERRUPT == "on" and reply.interruptible:
            print(f"  (someone is talking over him: {config.ROBOT_NAME} stops)")
            asyncio.ensure_future(reply.stop_talking(listener.words()))
        else:
            print("  (someone seems to be talking over him)")


def _listen_on(began: float, awake: float) -> None:
    """His time to listen without his name ran out while he talked (a long answer): whoever is still talking as he
    finishes, or answers right away, is heard. Once: a TV mustn't keep him up this way."""
    global awake_until, _listened_on
    if can_be_interrupted() and awake_until == awake != _listened_on and began < awake < time.time() + LISTEN_ON_S:
        awake_until = _listened_on = time.time() + LISTEN_ON_S


def _end_over_him() -> None:
    global over_him
    if over_him is not None and (report := over_him.report()):
        interrupt_log[:] = interrupt_log[-19:] + [report]
        print(f"  (his own voice at his microphone: {report})")
    over_him = None


async def mic_watch() -> None:
    """A chosen computer input that wasn't plugged in: look for it again every 10 s (between turns: reopening
    drops a moment of sound), and switch to it once it's there. And if the listening thread ended, start it again."""
    while True:
        await asyncio.sleep(10)
        if ears is not None and ears.revive():
            print("(the listening thread had ended, so he was deaf: started it again. The reason is above this in the log)")
        if ears is None or not ears.device_missing or ears.hearing or ears.transcribing:
            continue
        await asyncio.get_running_loop().run_in_executor(None, ears.set_device, ears.device)
        if not ears.device_missing:
            print(f"computer mic: \"{ears.device_name}\" is plugged in now")
            pick_mic_source()
            await update_robot_mic()


async def send_face_pack() -> None:
    """The face pack picked in the dashboard (Rocky's own if it's missing); the robot keeps it in flash."""
    _, pack = faces.load_or_default(current_settings["face"]["pack"])
    await send_to_robot(faces.robot_message(pack))


def wants_camera(question: str) -> bool:
    """Does the question sound like it's about what Rocky can see? (config.CAMERA_WORDS, as whole words)"""
    q = " " + normalize(question) + " "
    words = config.CAMERA_WORDS
    if online.looks_online(question):      # "look at three air purifiers under $200": the rest of it may still be about seeing
        words = [w for w in words if w not in ("look at", "take a look", "have a look")]
    return any(f" {w} " in q for w in words)


# ── Speaking ─────────────────────────────────────────────────────────────────

class Timeline:
    """Stage times of one reply, measured from the end of the human's speech."""

    ORDER = ("heard", "picture", "face", "first sentence", "first audio", "speaking", "done")

    def __init__(self, t0: float) -> None:
        self.t0 = t0
        self.marks: dict[str, float] = {}

    def mark(self, name: str) -> None:
        self.marks.setdefault(name, time.time())

    def report(self) -> None:
        parts = [f"{n} {self.marks[n] - self.t0:.2f}s" for n in self.ORDER if n in self.marks]
        if parts:
            print("  timing (after your last word): " + " · ".join(parts))


class SpeechTrack:
    """Where his voice is in the reply right now, so the dashboard can show his words as he says them.

    Positions count bytes of the reply's audio (16 kHz 16-bit: 32000 a second). The voice thread records where
    each sentence starts and ends; the playback side pins the audible position to the clock and says how much the
    speaker has been given, so a speaker that ran dry (the voice falling behind) doesn't count as still talking."""

    RATE = 32000
    STEP = 1280                                # bytes per loudness reading (40 ms)

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.lines: list[list] = []            # [text, start byte, end byte or None while it's being voiced]
        self.made = 0                          # bytes of audio voiced so far
        self.given = 0                         # bytes handed to the speaker so far
        self.anchor = (0, float("inf"))        # (byte, time.time()) the audible position was last pinned at
        self.levels: list[float] = []          # loudness (RMS) of each STEP voiced, for the dashboard's hearing strip
        self._part = b""                       # voiced audio short of a whole STEP
        self.phrases: list[tuple[int, float, str, int]] = []   # his catchphrases: line, how far into it, which, times
        self.joins: list[int] = []             # where one catchphrase follows another ("Amaze! Amaze!"): the byte

    # the voice thread
    def begin(self, text: str) -> None:
        phrases, joined = catchphrases.find(text), self.follows_on(text)
        with self.lock:
            if joined:
                self.joins.append(self.made)
            self.phrases += [(len(self.lines), *p) for p in phrases]
            self.lines.append([text, self.made, None])

    def voiced(self, chunk: bytes) -> None:
        import numpy as np
        with self.lock:
            self.made += len(chunk)
            data = self._part + chunk
            whole = len(data) - len(data) % self.STEP
            self._part = data[whole:]
        if whole:
            a = np.frombuffer(data[:whole], dtype=np.int16).astype(np.float32) / 32768.0
            rms = np.sqrt(np.mean(a.reshape(-1, self.STEP // 2) ** 2, axis=1))
            with self.lock:
                self.levels.extend(rms.tolist())

    def quiet_end(self) -> float:
        """Seconds of quiet at the end of what has been voiced."""
        with self.lock:
            loud = next((i for i, x in enumerate(reversed(self.levels)) if x > 0.005), len(self.levels))
        return loud * self.STEP / self.RATE

    def wait_here(self, byte: int, more: int) -> None:
        """`more` bytes of quiet were put in at `byte` (between two sentences): all that comes later is later."""
        with self.lock:
            for line in self.lines:
                line[1] += more if line[1] >= byte else 0
                if line[2] is not None and line[2] > byte:
                    line[2] += more
            self.joins = [j + more if j >= byte else j for j in self.joins]
            self.made += more
            self.levels[byte // self.STEP:byte // self.STEP] = [0.0] * round(more / self.STEP)

    def end(self) -> None:
        with self.lock:
            if self.lines and self.lines[-1][2] is None:
                self.lines[-1][2] = self.made

    # the playback side
    def _pos(self, now: float) -> float:
        b, t = self.anchor
        return min(self.given, b + max(0.0, now - t) * self.RATE)

    def play_from(self, byte: int, at: float, given: int) -> None:
        """Audio from `byte` becomes audible at time `at`; the speaker has `given` bytes in all."""
        with self.lock:
            self.anchor = (byte, at)
            self.given = given

    def gave(self, given: int) -> None:
        """The speaker now has `given` bytes. If it had run dry it picks up again from here, now."""
        with self.lock:
            now = time.time()
            if self.given and self._pos(now) >= self.given:
                self.anchor = (self.given, now)
            self.given = given

    def level(self, window: float = 0.25) -> float:
        """How loud his voice is right now, 0..1: the last `window` s of what's audible, against the loudness the
        voice is held to (TTS_LEVEL), so a normal word sits mid-strip and pauses drop to nothing."""
        with self.lock:
            end = int(self._pos(time.time()) // self.STEP)
            got = self.levels[max(0, end - round(window * self.RATE / self.STEP)):end]
        if not got:
            return 0.0
        return min(1.0, math.sqrt(sum(x * x for x in got) / len(got)) / (2 * config.TTS_LEVEL))

    # for the head's moves while he talks (body.py)
    QUIET = 0.005          # a STEP below this loudness is quiet ...
    GAP_STEPS = 8          # ... and this many in a row (0.3 s) is a pause: he may be listening (INTERRUPT_PAUSE_S)
    LETTERS_PER_S = 12.0   # about how fast he talks, for a line that isn't voiced to its end yet

    def follows_on(self, text: str) -> bool:
        """The same catchphrase again, as a sentence of its own: said in one go, so no pause to listen in."""
        with self.lock:
            last = self.lines[-1][0] if self.lines else ""
        return (kind := catchphrases.alone(text)) is not None and kind == catchphrases.alone(last)

    def _quiet(self) -> list[bool]:
        """For each STEP voiced: is it quiet? (Not counting the gap between two catchphrases.) Needs the lock."""
        quiet = [x < self.QUIET for x in self.levels]
        for byte in self.joins:
            at = byte // self.STEP
            for way in (range(at, len(quiet)), range(min(at, len(quiet)) - 1, -1, -1)):
                for i in way:
                    if not quiet[i]:
                        break
                    quiet[i] = False
        return quiet

    def hush(self) -> None:
        """He was stopped: nothing more of this is heard."""
        with self.lock:
            self.anchor = (0, float("inf"))

    def sounding_for(self, seconds: float) -> bool:
        """Will he be talking for this long from now on, without a pause? (No, if that much isn't voiced yet.)"""
        with self.lock:
            now = time.time()
            if now < self.anchor[1]:
                return False
            a = int(self._pos(now) // self.STEP)
            b = a + math.ceil(seconds * self.RATE / self.STEP)
            if b >= len(self.levels):
                return False
            silent = self._quiet()
            while a > 0 and silent[a]:     # in a gap already: from where did it begin?
                a -= 1
            quiet = 0
            for i in range(a, min(len(self.levels), b + self.GAP_STEPS)):
                quiet = quiet + 1 if silent[i] else 0
                if quiet >= self.GAP_STEPS:
                    return False
                if i >= b and not quiet:
                    return True
            return not quiet        # (quiet up to the end of what's voiced: it may well be a pause)

    def next_phrase(self, done: int) -> tuple[float, str, int] | None:
        """The catchphrase after the first `done`: (seconds until he says it, which, how many times in a row).
        None: no more so far, or it isn't known yet when."""
        with self.lock:
            if done >= len(self.phrases):
                return None
            line, share, kind, times = self.phrases[done]
            text, start, end = self.lines[line]
            first = start // self.STEP
            loud = [i for i, x in enumerate(self.levels[first:None if end is None else end // self.STEP], first)
                    if x >= self.QUIET]
            k = share * len(loud) if end is not None else share * len(text) / self.LETTERS_PER_S * self.RATE / self.STEP
            now = time.time()
            if int(k) >= len(loud) or self.anchor[1] == float("inf"):
                return None
            at = loud[int(k)] * self.STEP
            return (at - self._pos(now)) / self.RATE + max(0.0, self.anchor[1] - now), kind, times

    def snapshot(self) -> dict:
        level = self.level()
        with self.lock:
            r = self.RATE
            return {"lines": [[t, s / r, None if e is None else e / r] for t, s, e in self.lines],
                    "pos": round(self._pos(time.time()) / r, 3), "given": round(self.given / r, 3),
                    "level": round(level, 3)}


talking_reply: "SpokenReply | None" = None   # the reply the robot is saying
speech_now: SpeechTrack | None = None   # the reply being spoken (for the dashboard), None when he's quiet


class SpokenReply:
    """One reply in flight, as a three-stage pipeline:
    brain thread (model → sentences) → voice thread (Fish → PCM) → the speaker.

    Each stage hands off through a queue, so the first sentence is being
    voiced while the model writes the second, and audio plays while the
    voice is still generating."""

    BREAK = b""  # marks a sentence boundary in the audio queue

    def __init__(self, loop: asyncio.AbstractEventLoop, timeline: Timeline) -> None:
        self.loop = loop
        self.tl = timeline
        self.leveler = mouth.Leveler()  # one per reply: steady loudness across its sentences
        self.sentences: queue.Queue[str | None] = queue.Queue()
        self.audio: queue.Queue[bytes | None] = queue.Queue()
        self.cancel = threading.Event()
        self.spoken: list[str] = []
        self.pcm: list[bytes] = []
        self.track = SpeechTrack()
        self.interruptible = False
        self.by_distance = False   # an answer: as loud as suits how far away they are (fixed lines: as he was)
        self.asked_at: float | None = None      # when the turn that asked began
        self.speaking = False      # it's his turn to be heard: from here on he finishes it
        self.stopped = False       # someone talked over him and he stopped
        self.passed = False        # it wasn't for him, he found: he says nothing

    @property
    def text(self) -> str:
        return " ".join(self.spoken)

    def think_and_speak(self, question: str, jpeg: bytes | None, camera_wanted: bool = False, notes: str = "",
                        passive: bool = False, may_pass: bool = False) -> None:
        threading.Thread(target=self._think, args=(question, jpeg, camera_wanted, notes, passive, may_pass),
                         daemon=True).start()
        threading.Thread(target=self._voice, daemon=True).start()

    def speak_fixed(self, text: str) -> None:
        """A canned line: no brain involved."""
        self.spoken.append(text)
        self.sentences.put(text)
        self.sentences.put(None)
        threading.Thread(target=self._voice, daemon=True).start()

    def _on_emotion(self, name: str) -> None:
        # Called from the brain thread as soon as the reply's emotion is known.
        if self.cancel.is_set():
            return
        self.tl.mark("face")
        asyncio.run_coroutine_threadsafe(send_to_robot({"type": "emotion", "name": name}), self.loop)

    def _think(self, question: str, jpeg: bytes | None, camera_wanted: bool, notes: str, passive: bool,
               may_pass: bool = False) -> None:
        gen = brain.reply(question, jpeg, on_emotion=self._on_emotion, cancelled=self.cancel,
                          camera_wanted=camera_wanted, notes=notes, passive=passive, may_pass=may_pass)
        try:
            for sentence in gen:
                if self.cancel.is_set():
                    break
                if not self.spoken:
                    self.tl.mark("first sentence")
                self.spoken.append(mouth.without_cues(sentence))   # the page shows his words, not voice directions
                print(f"{config.ROBOT_NAME} [{brain.emotion}]: {sentence}")
                self.sentences.put(sentence)
            self.passed = brain.passed
        except Interrupted:
            pass
        except Exception as e:  # never let a brain hiccup kill the server
            print(f"(brain error: {e})")
        finally:
            gen.close()  # drops the question from his memory if we bailed early
            self.sentences.put(None)

    def _voice(self) -> None:
        try:
            while (sentence := self.sentences.get()) is not None:
                if self.cancel.is_set():
                    continue
                if not self.track.follows_on(mouth.without_cues(sentence)):
                    self._pause()
                self.track.begin(mouth.without_cues(sentence))
                for chunk in mouth.stream(sentence, self.leveler):
                    if self.cancel.is_set():
                        break
                    if not self.pcm:
                        self.tl.mark("first audio")
                    self.pcm.append(chunk)
                    self.track.voiced(chunk)
                    self.audio.put(chunk)
                self.track.end()
                self.audio.put(self.BREAK)
        except Exception as e:
            print(f"(voice error: {e})")
        finally:
            self.audio.put(None)

    def _pause(self) -> None:
        """Between two sentences: enough quiet to hear whether someone wants to come in (interrupt.py), counting the
        quiet his last one ended with."""
        if not self.pcm or not self.interruptible or not can_be_interrupted() or speaker_out != "robot":
            return
        quiet = self.track.quiet_end()
        if n := int(max(0.0, config.INTERRUPT_PAUSE_S - quiet) * 16000) * 2:
            self.pcm.append(bytes(n))
            self.track.voiced(bytes(n))
            self.audio.put(bytes(n))

    async def _next(self) -> bytes | None:
        return await self.loop.run_in_executor(None, self.audio.get)

    async def play(self, interruptible: bool = True, hold_off: bool = True) -> bool:
        """Send the audio to the speaker as it arrives. Until the first audio
        is ready the human can cancel the whole reply by talking again;
        returns False in that case. Once Rocky is speaking the mic is muted
        (his voice would trigger it) and he finishes what he's saying, unless
        interrupt.py hears someone over him (stop_talking). Without hold_off talk can't cancel it before he speaks."""
        self.interruptible = interruptible
        interruptible = interruptible and hold_off
        get = asyncio.ensure_future(self._next())
        while not get.done():
            if interruptible and (_goes_on() or not (_over_show or _last_said) and (speech_started.is_set() or (ears is not None and ears.talking))):
                self._abort()
                await get
                return False
            await asyncio.wait({get}, timeout=0.05)
        first = get.result()
        if self.cancel.is_set():
            return False         # dropped meanwhile: a hello, and you had a question
        if first is None:
            return True  # nothing to say
        # About to speak, and his ears will be closed: did they just begin to go on? A moment shows if it's words.
        until = time.time() + 0.4
        while interruptible and _goes_on(begun=True) and not _goes_on() and time.time() < until:
            await asyncio.sleep(0.05)
        if interruptible and _goes_on():
            self._abort()
            return False
        async with _one_voice():
            if self.by_distance and robot_socket is not None and speaker_out == "robot":
                await loudness_for_reply(self.asked_at)
            await self._speak(first)
        return True

    async def _speak(self, first: bytes) -> None:
        global speech_now, _reply_until, _spoke_from
        self.speaking = True
        began, awake = time.time(), awake_until
        _spoke_from = began
        if ears is not None:
            ears.muted.set()
        speech_now = self.track
        if body is not None:
            body.speaking(current_emotion, self.track)   # the reply's emotion is on his face by now
        try:
            if robot_socket is not None and speaker_out == "robot":
                await self._play_robot(first)
            else:
                await self._play_mac(first)
        finally:
            if self.text:
                eyes.last_said = self.text   # before the live track goes, so the page never flicks back
                computer.controller.said(self.text)   # a shortcut's "Run X?" only counts if X was said
            speech_now = None
            if body is not None:
                body.quiet()
            if ears is not None:
                ears.muted.clear()
            _listen_on(began, awake)
            if not _guessing:
                _reply_until = time.time() + config.REPLY_S
        self.tl.mark("done")

    def _abort(self) -> None:
        self.cancel.set()
        brain.abandon()
        self.sentences.put(None)  # wake the voice thread so it can exit
        self.audio.put(None)

    async def stop_talking(self, words: np.ndarray) -> None:
        """Someone is talking over him, or held up a hand: quiet at once, and `words` (what they've said so far) go to the ears."""
        global awake_until, _called_at, _stopped_him_at, _reply_until
        if self.stopped:
            return
        self.stopped = True
        brain.stop_here()
        self.track.hush()        # (his head keeps still too)
        self.cancel.set()
        # A new line drops what the robot still had to say of this one; an empty one ends right away.
        await send_to_robot({"type": "speak_begin", "bytes": 0})
        await send_to_robot({"type": "speak_end"})
        self.audio.put(None)
        if ears is not None:
            ears.muted.clear()
            ears.push_words(words)
        if _over_show:
            return               # (a hand: what he hears next is likely the show)
        # Whoever stops him is talking to him: no name needed.
        _called_at = _stopped_him_at = time.time()
        _reply_until = time.time() + config.REPLY_S      # (also when what he was saying was a guess: _guessing)
        awake_until = max(awake_until, time.time() + CALLED_S)

    async def _play_robot(self, first: bytes) -> None:
        """Stream PCM to the robot (docs/protocol.md) and wait until it has played."""
        global over_him, talking_reply, _talk_vad, _pause_vad
        if can_be_interrupted() and ears is not None and ears.source == "robot":
            if _talk_vad is None:
                _talk_vad = await self.loop.run_in_executor(None, BrightVAD)
                _pause_vad = await self.loop.run_in_executor(None, BrightVAD)
            _talk_vad.reset()
            over_him = interrupt.Listener(_echo, _talk_vad, max(_caller_room, _background(self.asked_at or 0.0)),
                                          _caller_level, _pause_vad)
        talking_reply = self
        try:
            await self._stream_to_robot(first)
        finally:
            talking_reply = None
            _end_over_him()

    async def _stream_to_robot(self, first: bytes) -> None:
        robot_speak_done.clear()
        # bytes 0 = length unknown: the robot starts after 200 ms of buffer.
        await send_to_robot({"type": "speak_begin", "bytes": 0})
        self.tl.mark("speaking")
        self.track.play_from(0, time.time() + self.ROBOT_START_LAG, 0)
        buf = bytearray()
        total = 0
        started = time.monotonic()
        chunk: bytes | None = first
        while chunk is not None and not self.stopped:
            buf += chunk
            if chunk == self.BREAK and over_him is not None and over_him.pauses.someone():
                more = bytes(int(config.INTERRUPT_PAUSE_MORE_S * 16000) * 2)     # let them come through in this pause
                self.track.wait_here(total + len(buf), len(more))
                buf += more
            while len(buf) >= FRAME_BYTES:
                ahead = total / SpeechTrack.RATE - (time.monotonic() - started)
                if ahead > ROBOT_AUDIO_AHEAD_S:
                    await asyncio.sleep(ahead - ROBOT_AUDIO_AHEAD_S)
                if robot_socket is None:
                    return
                if self.stopped:
                    break
                if over_him is not None:
                    over_him.say(bytes(buf[:FRAME_BYTES]))
                await robot_socket.send(b"\x01" + bytes(buf[:FRAME_BYTES]))
                del buf[:FRAME_BYTES]
                total += FRAME_BYTES
                self.track.gave(total)
            if self.stopped:
                break
            chunk = await self._next()
        if self.stopped:
            with contextlib.suppress(asyncio.TimeoutError):
                await asyncio.wait_for(robot_speak_done.wait(), timeout=1.0)
            return
        if buf and robot_socket is not None:
            if over_him is not None:
                over_him.say(bytes(buf))
            await robot_socket.send(b"\x01" + bytes(buf))
            total += len(buf)
            self.track.gave(total)
        if self.stopped:
            return
        await send_to_robot({"type": "speak_end"})
        try:
            await asyncio.wait_for(robot_speak_done.wait(), timeout=total / 32000 + 5)
        except asyncio.TimeoutError:
            print("(robot never said it finished speaking)")
            await send_to_robot({"type": "speak_end"})   # it may have been lost with the link: see where it connects

    async def _play_mac(self, first: bytes) -> None:
        """No robot, or the voice set to the computer: play each sentence on the Mac as soon as it's complete."""
        self.tl.mark("speaking")
        buf = bytearray()
        played = 0
        chunk: bytes | None = first
        try:
            while chunk is not None:
                if chunk == self.BREAK:
                    if buf:
                        await self._play_mac_line(bytes(buf), played)
                        played += len(buf)
                        buf = bytearray()
                else:
                    buf += chunk
                chunk = await self._next()
            if buf:
                await self._play_mac_line(bytes(buf), played)
        finally:
            await self._send_mouth(-1)   # done talking: mouth shut

    async def _play_mac_line(self, pcm: bytes, at_byte: int) -> None:
        """Play one sentence on the Mac while the robot's mouth moves along. The robot only moves its mouth by
        itself for audio its own speaker plays, so here we send it the loudness, in step with the playback."""
        self.track.play_from(at_byte, time.time() + self.MAC_PLAY_LAG, at_byte + len(pcm))
        moving = asyncio.ensure_future(self._mouth_along(pcm))
        try:
            await self.loop.run_in_executor(None, mouth.play, pcm)
        finally:
            moving.cancel()

    MOUTH_STEP = 0.04      # s per loudness message (25 a second)
    MAC_PLAY_LAG = 0.08    # s before afplay is audible
    ROBOT_START_LAG = 0.2  # s: the robot starts playing once it holds 200 ms of audio

    async def _mouth_along(self, pcm: bytes) -> None:
        import numpy as np
        a = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
        n = int(mouth.SAMPLE_RATE * self.MOUTH_STEP)
        t0 = self.loop.time() + self.MAC_PLAY_LAG
        for k, i in enumerate(range(0, len(a), n)):
            level = float(np.sqrt(np.mean(a[i:i + n] ** 2)))   # same measure as the robot's speaker.level()
            wait = t0 + k * self.MOUTH_STEP - self.loop.time()
            if wait > 0:
                await asyncio.sleep(wait)
            await self._send_mouth(level)

    @staticmethod
    async def _send_mouth(level: float) -> None:
        if robot_socket is None:
            return
        try:
            await robot_socket.send(json.dumps({"type": "mouth", "level": round(level, 3)}))
        except Exception:
            pass   # the robot dropped off; speech carries on


# ── Seeing ───────────────────────────────────────────────────────────────────

async def request_snapshot(force: bool = False) -> None:
    """Ask the robot for one sharp still (SNAPSHOT_SIZE). One request in flight at a time unless forced."""
    global snapshot_asked_at
    if robot_socket is None or not config.SNAPSHOT_SIZE or not config.SEND_CAMERA_TO_BRAIN:
        return
    if not force and time.time() - snapshot_asked_at < 1.0:
        return
    snapshot_asked_at = time.time()
    snapshot_arrived.clear()
    size = config.SNAPSHOT_SIZE
    if tracker is not None:
        size = tracker.closer.size(snapshot_asked_at) or size      # (a face he can't place: let this one tell him)
        tracker.closer.spent(snapshot_asked_at, size)
    await send_to_robot({"type": "snapshot", "size": size})


def on_snapshot(jpeg: bytes) -> None:
    global snapshot
    if learning_stills is not None:
        learning_stills.put_nowait(jpeg)   # someone asked him to learn their face
    if tracker is not None:
        tracker.closer.arrived(jpeg)       # who's in it (closer.py), whatever it was taken for
    if snapshot_asked_at <= snapshot[1]:
        return                             # nobody asked for one to show the model
    if config.SNAPSHOT_SIZE != closer.SIZE:
        jpeg = smaller(jpeg)               # (the model needs no more than it got before)
    snapshot = (rotate_jpeg(jpeg, config.CAMERA_ROTATE, config.CAMERA_MIRROR), time.time())
    snapshot_arrived.set()


def ask_closer_look(size: str) -> None:
    """The tracker wants a sharp still of a face he can't place (from its own thread). It stays on this computer."""
    asyncio.run_coroutine_threadsafe(send_to_robot({"type": "snapshot", "size": size}), main_loop)


def cooling_down() -> bool:
    """He's resting because he got too hot (brain/cooling.py, if this version has it)."""
    return bool(getattr(globals().get("cooling"), "active", False))


def closer_look_allowed() -> bool:
    """Not while anyone speaks: sending a still holds up the sound for a moment, his voice and theirs."""
    return (robot_socket is not None and not speaking_now() and not thinking and not camera_pace.hot and not cooling_down()
            and not (ears is not None and (ears.hearing or ears.transcribing))
            and (time.time() < awake_until or facing_someone() or (finder is not None and finder.active))
            and not (dancer is not None and dancer.dancing) and time.time() - snapshot_asked_at > 1.5)


def closer_look_budget() -> int:
    """How many sharp stills a minute: they warm him."""
    if cooling_down():
        return 0
    warm = eyes.temperature or 0.0
    return next((n for below, n in config.CLOSER_LOOKS_A_MINUTE if warm < below), 0)


learning_stills: asyncio.Queue | None = None     # stills for learn_face(), while it runs


async def learn_face(name: str, relation: str = "") -> tuple[int, str]:
    """A few sharp stills of whoever asked, and he knows their face from them (people.learn_stills): how many he kept, and
    if none, why ("camera": no picture came)."""
    global learning_stills
    if learning_stills is not None:
        return 0, "camera"
    learning_stills, stills = asyncio.Queue(), []
    try:
        async with (body.hold(looked=False) if body is not None else contextlib.nullcontext()):
            until = time.time() + 6.0
            while speaking_now() and time.time() < until:      # (a still would make his voice stutter)
                await asyncio.sleep(0.1)
            for size in (closer.SIZE, closer.SIZE, closer.SIZE, closer.SMALLER):
                if len(stills) >= 3:
                    break
                while not learning_stills.empty():
                    learning_stills.get_nowait()
                await send_to_robot({"type": "snapshot", "size": size})
                try:
                    stills.append(upright(await asyncio.wait_for(learning_stills.get(), closer.WAIT_S)))
                except asyncio.TimeoutError:
                    pass
    finally:
        learning_stills = None
    if not stills:
        return 0, "camera"
    kept, why = await asyncio.get_running_loop().run_in_executor(None, people.recognizer.learn_stills, name, stills,
                                                                 relation)
    print(f"people: learned {name}'s face from {kept} of {len(stills)} sharp still(s)" + (f" ({why})" if why else ""))
    return kept, why


async def best_picture(since: float | None = None, wait: float = 1.0) -> bytes | None:
    """The sharpest picture taken after `since` (default: the last 4 s): a snapshot, waiting up to `wait` for one
    that's on its way (asking for one if none is), else the newest stream frame."""
    since = time.time() - 4.0 if since is None else since
    if config.SNAPSHOT_SIZE and robot_socket is not None:
        if snapshot[1] < since:
            if snapshot_asked_at < since:
                await request_snapshot(force=True)
            end = time.time() + wait + (0.5 if tracker is not None and tracker.closer.size(time.time()) else 0.0)  # (bigger)
            while snapshot[1] < since and time.time() < end:
                try:
                    await asyncio.wait_for(snapshot_arrived.wait(), max(0.01, end - time.time()))
                except asyncio.TimeoutError:
                    break
                snapshot_arrived.clear()
        if snapshot[1] >= since:
            return snapshot[0]
    return eyes.latest()


FACES_WAIT_S = 2.0       # a question about seeing waits this long at most for who's in the picture


async def faces_told() -> None:
    """A still is on its way or being looked at: wait until he knows who's in it."""
    until = time.time() + FACES_WAIT_S
    while tracker is not None and people.recognizer.ready and tracker.closer.busy() and time.time() < until:
        await asyncio.sleep(0.05)


_last_said: tuple[float, float] | None = None    # when the sentence he's answering ended, and how loud it was


JOINS, JOINS_SHOW = 3, 1     # so many pauses in one question, without and with the Apple TV on: a show never stops talking
JOIN_LAST_S = 8.0            # ... and after this long and two pauses he answers, whoever is still talking (a room full of people never stops)
JOIN_WAIT_SHOW_S = 6.0       # ... and there he waits this long at most for the rest
TV_VOICE = 0.23              # 95% of TV voices were less like someone from the home than this


def _more_level(level: float, started_at: float) -> float:
    """How loud they were, to tell by whether what follows is still them. With the Apple TV on also louder than it was."""
    return max(level, 1.2 * _background(started_at) / GOES_ON_LEVEL) if _over_show else level


VISITOR_S = 1.5              # this much speech tells that a voice is nobody's from the home ...
VISITOR_VOICE = 0.20         # ... if it's less like theirs than this (HOME_VOICE)
OTHER_VOICE = 0.25           # two turns less alike than this are two people


def _only_home_in_view(turn, but: str | None = None) -> bool:
    """While they spoke he knew who was in view: someone from the home (other than `but`), and no stranger. Then a voice
    he can't place is no sign of a visitor: from the sofa even those he knows may sound like nobody."""
    view, strangers = people.recognizer.during(turn.started_at, turn.ended_at)
    return not strangers and any(n != but and memory.store.may_keep(n) for n in view)


def _strangers_voice(a, b) -> bool:
    """`a` is likely someone from the home, and `b` is surely none of them: visitors talk as loud as they do."""
    return (a.print is not None and a.guess.score >= voices.MAYBE and b.print is not None and b.seconds >= VISITOR_S
            and b.guess.name is not None and b.guess.score < VISITOR_VOICE and float(a.print @ b.print) < OTHER_VOICE
            and not _only_home_in_view(b, a.guess.name))


def _someone_else(first: float, then: float, so_far: bool = False) -> bool:
    """Whether the turn that began at `then` is another voice than the one at `first`, as far as voices tell (a few words don't).
    so_far: the second one is still talking."""
    a = voices.recognizer.turn(first, wait=0)
    b = voices.recognizer.so_far(then) if so_far else voices.recognizer.turn(then, wait=0)
    if a is None or b is None or b.print is None:
        return False
    return (a.guess.sure and b.guess.sure and a.guess.name != b.guess.name
            or _strangers_voice(a, b) or _strangers_voice(b, a)
            or _over_show and a.guess.score >= SHOW_VOICE and b.guess.score < TV_VOICE)


def _goes_on(begun: bool = False) -> bool:
    """They only paused, and went on: he waits, and answers all of it at once."""
    return _last_said is not None and isinstance(ears, Ears) and ears.goes_on(*_last_said, begun=begun)


# What nobody ends with: "can you look", "tell me about the", "turn on the lamp and"
_UNFINISHED = re.compile(r"(?:^(?:can|could|would|will) you (?:please )?(?:look|look up|look for|find|find me|tell me|show me|check|get|make|turn|set|"
                         r"put|play some)|\b(?:the|a|an|and|or|but|because|if|my|your|our))$")


def speech_began() -> None:
    """You started talking (the ears' callback, on the event loop)."""
    speech_started.set()


def turn_ended() -> None:
    """You stopped talking (the ears' callback, on the event loop): take a sharp still now, while your words are
    turned into text, so a question about seeing has it at once, and it shows what you held up while asking. Only while
    he's awake, and within the minute's few (closer.py): it warms him, and most of what he hears isn't about seeing.
    Asleep, or without one to spare, a question about seeing asks for its own once the words are known (best_picture)."""
    now = time.time()
    if now < awake_until and not focus.active and not cooling_down() and tracker is not None and tracker.closer.spare(now):
        asyncio.ensure_future(request_snapshot(force=True))


def speaking_now() -> bool:
    """His voice is playing (the ears are muted for it)."""
    return ears is not None and ears.muted.is_set()


_greeted_at = 0.0


_voice: tuple[object, asyncio.Lock] | None = None


def _one_voice() -> asyncio.Lock:
    """Held while he says something: two lines at once would come out of the robot cut up and mixed."""
    global _voice
    loop = asyncio.get_running_loop()
    if _voice is None or _voice[0] is not loop:
        _voice = (loop, asyncio.Lock())
    return _voice[1]


_answering = False                       # something you said is being dealt with
_hello: asyncio.Task | None = None       # a hello to someone who just came into view, until it's over
_hello_reply = None                      # its SpokenReply, once there is one
_hello_off = False                       # you said something before it could be heard: no hello


async def _question_first() -> None:
    """You said something while a hello to someone was on its way. Not to be heard yet: dropped. Being said: it's
    short, so the answer comes after it."""
    global _hello_off
    if _hello is None or _hello.done():
        return
    _hello_off = True
    if _hello_reply is not None and not _hello_reply.speaking:
        _hello_reply._abort()
    await asyncio.wait({_hello}, timeout=20)


def _you_first(now: float) -> bool:
    """You're saying something, it's being answered, or you just called him: a line of his own now would talk over it."""
    return (thinking or speaking_now() or lesson.active or phrase_lesson.active or _answering or (heard is not None and not heard.empty())
            or (ears is not None and (ears.hearing or ears.transcribing))
            or now < max(_call_until, _named_at + CALLED_S))


async def _speak_first(note: str, keep_up: bool = True) -> bool:
    """He says something nobody asked for; anything you say before it's heard goes first (_question_first)."""
    global _hello, _hello_reply, _hello_off
    _hello, _hello_reply, _hello_off = asyncio.current_task(), None, False
    try:
        return await converse(note, hello=True, keep_up=keep_up)
    finally:
        _hello = _hello_reply = None


async def person_arrived(name: str) -> None:
    """Someone he knows by face shows up after a while away (people.py): a short hello by name, if he's awake and
    free. In the middle of a talk: in the next pause (hello_later). Asleep or busy otherwise: no hello, but the note
    with the next question still names them."""
    now = time.time()
    if memory.store.known(name) and not first_hello.hides(name):
        habits.store.arrived(name, now)   # the first time today he sees them (habits.py)
    if first_hello.hides(name) or first_hello.armed or first_hello.delivering:
        return   # the special one comes first, and nothing gets in its way
    if (robot_socket is None or now >= awake_until or focus.active or watcher.active or cooling.active or cooling.due
            or game.playing or (dancer is not None and dancer.dancing) or opener.opening):
        return
    if now - _greeted_at < 60 or _you_first(now):
        if name not in _hellos:
            _hellos[name] = asyncio.ensure_future(hello_later(name))
        return
    await say_hello(name)


_hellos: dict[str, asyncio.Future] = {}     # hellos that wait for a pause
HELLO_WAIT_S, HELLO_PAUSE_S = 60.0, 2.0


async def hello_later(name: str) -> None:
    """Someone he knows joined while you two were talking: say hello in the next pause, if they're still there."""
    try:
        until, quiet = time.time() + HELLO_WAIT_S, time.time()
        while (now := time.time()) < until:
            if _you_first(now) or now < _asked_until or now - _greeted_at < 15 or focus.active or watcher.active or game.playing \
                    or opener.opening or cooling.active or cooling.due or (dancer is not None and dancer.dancing):
                quiet = now
            if robot_socket is None or now >= awake_until:
                return
            if now - quiet >= HELLO_PAUSE_S:
                if name in people.recognizer.around(now) or now - people.recognizer.seen.get(name, 0.0) < 20:
                    await say_hello(name)
                return
            await asyncio.sleep(0.25)
    finally:
        _hellos.pop(name, None)


async def say_hello(name: str) -> None:
    global _greeted_at
    _greeted_at = time.time()
    print(f"(recognized {name} — {config.ROBOT_NAME} says hello)")
    await _speak_first(f"({people.describe(name)}, just came into view of your camera after a while away. Greet them "
                       "by name in one short line, warmly, in your own way. Don't ask a question unless it's natural.)")


async def say_first_hello(practice: bool = False) -> bool:
    """The special greeting (first_hello.py), start to end; talk nearby doesn't cut it off. It counts as said once
    its first line has been heard. False if his voice or the robot failed before that: he'll try again."""
    global awake_until
    if first_hello.delivering:
        return True
    if robot_socket is None:
        print("(first hello: no robot connected)")
        return False
    first_hello.began()
    print(f"(first hello for {first_hello.name}{': practice' if practice else ''})")
    lines = first_hello.lines()
    said = 0
    try:
        awake_until = max(awake_until, time.time() + 60 + config.AWAKE_SECONDS)
        await clear_drawing()
        let_go()
        if tracker is not None and tracker.enabled:
            await set_tracking(False, announce=False)   # so his body language can play
        await wake_up()
        for face, line in lines:
            await send_to_robot({"type": "emotion", "name": face})
            print(f"{config.ROBOT_NAME} [{face}]: {line}")
            robot_speak_done.clear()
            pcm = await say(line)
            if not pcm or robot_socket is None or (speaker_out == "robot" and not robot_speak_done.is_set()):
                print("(first hello: his voice or the robot failed)")
                break
            said += 1
            if said == 1 and not practice:
                first_hello.happened()
                if memory.ENABLED:
                    memory.store.seed(people.roster(), first_meetings())   # her profile: met just now
        if said and not practice and brain is not None:   # so he knows they've met when they answer him
            brain.history += [
                {"role": "user", "content": f"({people.describe(first_hello.name)}, is in front of you for the very "
                                            "first time. Greet them.)"},
                {"role": "assistant", "content": f"[{lines[0][0]}] " + " ".join(line for _, line in lines[:said])}]
    except websockets.ConnectionClosed:
        print("(first hello: the robot dropped off)")
    finally:
        if not said and not practice:
            first_hello.failed()
        first_hello.ended()
        awake_until = time.time() + config.AWAKE_SECONDS
    return said > 0


async def first_hello_loop() -> None:
    """While he watches for them: says it as soon as he's sure and free."""
    while True:
        await asyncio.sleep(0.25)
        try:
            if why := first_hello.tick(eyes.temperature):
                print(f"(first hello: stopped watching for {first_hello.name}: {why})")
            if (first_hello.sure() and robot_socket is not None and not first_hello.delivering and not thinking
                    and not speaking_now() and not (dancer is not None and dancer.dancing)):
                await say_first_hello()
        except Exception as e:   # one bad moment mustn't end the watch
            print(f"(first hello: {e})")


def first_hello_arm() -> None:
    """Start watching for them, with a clear head: nothing said to him before (the surprise!) can slip out after."""
    first_hello.arm()
    if brain is not None and not thinking:
        brain.history.clear()


async def first_hello_asked(what: str) -> None:
    """What you said about it after "hey Rocky" (first_hello.asked)."""
    global awake_until
    if what == "meet":
        await say_first_hello()
        return
    if what == "practice":
        await say_first_hello(practice=True)
        return
    await wake_up()
    if what == "arm":
        first_hello_arm()
        if why := await first_hello_blocked():
            first_hello.disarm(why)
            print(f"(first hello: NOT watching: {why})")
            what = "not_ready"
        else:
            print(f"(first hello: watching for {first_hello.name} for {config.FIRST_HELLO_MINUTES} minutes)")
    else:
        first_hello.disarm()
        print("(first hello: called off)")
    await send_to_robot({"type": "emotion",
                         "name": {"arm": "happy", "not_ready": "sad"}.get(what, "neutral")})
    await say(personality.HELLO_LINES[what])
    if what == "arm":
        awake_until = 0.0   # back to sleep (doze_loop), so he doesn't answer talk nearby before he has met them
        await fall_asleep()


def opener_allowed() -> bool:
    """May he start a conversation, if someone looks at him? (What changes by the second is in opener_loop.)"""
    return (config.OPENERS and config.PERCEPTION and robot_socket is not None
            and not first_hello.pending and not first_hello.delivering   # the special one comes first
            and (config.OPENERS_ASLEEP or time.time() < awake_until or facing_someone())
            and not (focus.active or watcher.active or watcher.reminding or game.playing or camera_pace.hot
                     or cooling.active or cooling.due
                     or (eyes.temperature is not None and eyes.temperature >= OPEN_HOT_C)
                     or (dancer is not None and dancer.dancing) or at_night(current_settings["screen"])))


def _he_asked(now: float) -> bool:
    """He asked something himself and it's still open: an update, whose voice that was, or a shortcut."""
    pending = computer.controller._pending
    return ((update_offer.commit is not None and now < update_offer.at + updates.OFFER_S)
            or (_naming is not None and now < _naming[1])
            or (pending is not None and time.monotonic() - pending[2] < computer.CONFIRM_WINDOW_S))


def _head_busy() -> bool:
    """He's looking round for someone, following them as they walk, or testing his neck."""
    return (finder is not None and finder.active) or (tracker is not None and (tracker.walking or not tracker.judging))


def on_gaze(seen: tuple | None, now: float) -> None:
    """From perception, for each picture: who is looking at him (None: nobody)."""
    if seen is None:
        opener.look(False, now)
        return
    spot, width = seen
    if tracker is not None and now - tracker.on_tv[0] < 1.5 and name_at(spot, [(b, "TV") for b in tracker.on_tv[1]]):
        opener.look(False, now)        # (a newsreader looks straight at him)
        return
    known = people.recognizer
    opener.look(True, now, name_at(spot, known.labels) if now - known._last_look < 1.5 else "", width)


async def opener_loop() -> None:
    """Someone has been looking at him for a couple of seconds: he says something first."""
    while True:
        await asyncio.sleep(0.25)
        try:
            now = time.time()
            if thinking or speaking_now():
                opener.talking(now)
            elif _you_first(now):
                opener.sound(now)
            elif (opener.ready(now) and opener_allowed() and now >= drawing_until and not _he_asked(now)
                    and not _head_busy() and _hello is None):
                if await asyncio.get_running_loop().run_in_executor(None, music.controller.is_playing):
                    opener.sound(now)      # he'd talk into it, and couldn't make out the answer
                elif not _you_first(time.time()):
                    await open_conversation()
        except Exception as e:   # one bad moment mustn't end it
            print(f"(opener: {e})")


async def open_conversation() -> None:
    global awake_until, _greeted_at
    now = time.time()
    asleep, sleeps = now >= awake_until and not facing_someone(), times_put_to_sleep
    print(f"(someone is looking at {config.ROBOT_NAME}: {perception.gaze.last if perception is not None else ''})")
    text = opener.began(now)
    _greeted_at = now          # that's a hello too
    try:
        awake_until = max(awake_until, now + config.AWAKE_SECONDS)
        if asleep:
            await wake_up()
        if await _speak_first(text, keep_up=not asleep) and asleep and times_put_to_sleep == sleeps:
            awake_until = time.time() + LISTEN_S   # no answer: soon back to sleep
    finally:
        opener.ended(time.time())


async def set_openers(on: bool) -> None:
    config.OPENERS = on
    if on:
        opener.unhush()
    persist("rocky", "openers", on)
    line = personality.OPENER_LINES["on" if on else "off"]
    print(f"{config.ROBOT_NAME} [{'happy' if on else 'neutral'}]: {line}")
    await wake_up()
    await send_to_robot({"type": "emotion", "name": "happy" if on else "neutral"})
    await say(line)


async def first_hello_blocked(wait: float = 5.0) -> str:
    """Why he couldn't recognize them right now ("" if he can): their photos loaded, and pictures coming in."""
    r = people.recognizer
    if not (r.enabled and r.ready):
        return "face recognition isn't running"
    if not any(first_hello.is_them(n) for n in r.gallery.names):
        return f"no photos of {first_hello.name} loaded"
    asked_at = time.time()
    while eyes.frame_at < asked_at:   # a picture taken since you asked
        if time.time() - asked_at > wait:
            return "no pictures from his camera"
        await asyncio.sleep(0.1)
    return ""


# ── Updates and restarts, by voice (updates.py; the launcher's updater.py does the work) ──

update_offer = updates.Offer()


async def update_say(line: str, face: str = "neutral") -> None:
    """A fixed line of his, and he stays up for the answer."""
    global awake_until
    await send_to_robot({"type": "emotion", "name": face})
    print(f"{config.ROBOT_NAME} [{face}]: {line}")
    await say(line)
    awake_until = time.time() + config.AWAKE_SECONDS


async def update_talk(norm: str, called: bool, started_at: float) -> bool:
    """What you said, if it was about updating or restarting him: True when it's dealt with here. The language model
    has no part in this, so no conversation can talk him into one."""
    loop = asyncio.get_running_loop()
    ask = lambda what, body=None: loop.run_in_executor(None, updates.launcher, what, body)
    answer = update_offer.answer(norm, started_at)
    if answer == "no":
        await update_say(updates.LINES["later"])
        return True
    if answer == "yes":
        commit = update_offer.take()
        await wake_up()
        if not await update_allowed():
            await update_say(updates.LINES["who"], "skeptical")
            return True
        await update_say(updates.LINES["installing"], "excited")
        went = await ask("install", {"commit": commit})
        if not went.get("ok"):
            await update_say(updates.LINES["busy" if went.get("busy") else "cant"], "sad")
        return True
    what = updates.asked(norm, called, game.playing)
    if not what:
        return False
    await wake_up()
    if "check" in what:
        await send_to_robot({"type": "emotion", "name": "thinking"})
        found = await ask("check")
        if found.get("result") == "available":
            await update_say(updates.offer_line(found.get("says") or []), "excited")
            update_offer.make(found["commit"])
            return True
        if "restart" not in what:
            key = found.get("result")
            await update_say(updates.LINES.get(key, updates.LINES["cant"]), "happy" if key == "none" else "sad")
            return True
    await update_say(updates.LINES["restarting"])
    went = await ask("restart")
    if not went.get("ok"):
        await update_say(updates.LINES["busy" if went.get("busy") else "cant"], "sad")
    return True


def sure_speaker(spoken_at: float | None) -> str | None:
    """Who asked, only when he's sure (who.SURE takes a sure voice): memories go under a person only then. Not sure, or
    typed: None, and what's said is nobody's in particular (memory.py)."""
    s = who.asker.current()
    if spoken_at is None or s is None or s.started_at != spoken_at or s.confidence < who.SURE or not s.name:
        return None
    return None if people.recognizer.hides(s.name) else s.name


VISITORS_S = 20 * 60.0    # after two sentences in a voice that's nobody's from the home he takes it that there are visitors
_visitors_until = 0.0
_strange_at = (-math.inf, -math.inf)     # the newest such sentence: when he took it, and when it began


def visitor_spoke(spoken_at: float | None, asked_by: str | None) -> bool:
    """May this be a visitor's sentence? Then none of it is kept (memory's summaries, the night's study): about guests only
    what they agreed to (memory `meet`). While there are visitors only what he's sure who said is kept, and what was said
    just before by nobody in particular goes, too. One strange voice alone may be someone he knows, badly heard: only that
    sentence isn't kept. (Whether he answers has nothing to do with this.)"""
    global _visitors_until, _strange_at
    if spoken_at is None or asked_by:        # (he knows a voice only from someone who wanted that)
        return False
    turn, s = voices.recognizer.turn(spoken_at, wait=0), who.asker.current()
    said = said_who(spoken_at, s) or (s.name if s is not None and s.started_at == spoken_at and s.how.startswith("said") else None)
    now = time.time()
    strange = turn is not None and turn.guess.name and turn.seconds >= VISITOR_S and turn.guess.score < VISITOR_VOICE
    once = strange and not _only_home_in_view(turn)
    twice = once and now - _strange_at[0] < VISITORS_S and _strange_at[1] != spoken_at
    if once:
        _strange_at = now, spoken_at
    if twice or (said and not memory.store.may_keep(said)):
        if now >= _visitors_until:
            print("  (a voice that's nobody's from the home: what visitors say isn't kept)")
        _visitors_until = now + VISITORS_S
        memory.notebook.forget_unsure()
    return bool(strange) or now < _visitors_until


HOME_YES_S = 45.0    # s after one of the crew asked him something that a short "yes" is still theirs
_home_ok_at = -math.inf


def home_allowed(spoken_at: float | None, question: str) -> bool:
    """home_known(), or a word too short to tell whose ("yes", to "make it cozy, question?") right after a sentence
    that passed."""
    global _home_ok_at
    if home_known(spoken_at, question):
        if spoken_at is not None:
            _home_ok_at = time.time()
        return True
    if spoken_at is not None and spoken_at == _answer_turn:
        return False            # ("yes" with a show on: enough for what harms nobody, home_everyday)
    s = who.asker.current()
    return (spoken_at is not None and s is not None and s.started_at == spoken_at and s.how in ("face", "just spoke")
            and time.time() - _home_ok_at < HOME_YES_S and len(question.split()) <= 4)


HOME_SEEN_S = 30.0       # s that a face of the crew still counts when he can't place the voice
HOME_VOICE = 0.20        # and the voice must be at least this much like one of theirs (one of them, from the
                         # sofa with the TV on, was 0.27 to 0.60; how strangers score there hasn't been measured)


def home_everyday(spoken_at: float | None) -> bool:
    """What harms nobody (cozy, a light on, normal heat) he does for anyone who says his name, without asking who (as they
    wished, 2027-01-01). With the Apple TV on, the voice has to be at least a bit like one of the crew's: shows say things, too."""
    if spoken_at is not None and spoken_at in (_answer_turn, _corrected_turn):
        return True              # (he asked, and they said yes, much louder than the show)
    if spoken_at is None or spoken_at >= _call_until:
        return False
    s = who.asker.current()
    g = s.guess if s is not None and s.started_at == spoken_at else voices.NO_GUESS
    crew = {n for n, p in people.roster().items() if p["home"]}
    return not _over_show or ((g.name or "").lower() in crew and g.score >= WHO_VOICE)


def asks_off(norm: str) -> bool:
    return home._TURN_OFF.search(norm) is not None or home.good_night(norm)


WHO_S = 45.0             # s after he didn't know who asked that "Alex" is the answer to that
WHO_VOICE = 0.30         # and how much like Alex the voice has to be (from the sofa it was 0.42 to 0.53, and 0.50 is sure;
                         # 95% of TV voices were under 0.23 to either of them)
WHO_KNOWN_S = 10 * 60.0  # s he goes by that answer: he doesn't ask twice in one talk
_who_waits: tuple[str, float, who.Guess] | None = None      # what was asked of the house, until when, and how it sounded
_who_said: tuple[str, float, float] | None = None           # who it was then, until when, and the turn that said so


def home_waits(question: str, may: bool, spoken_at: float | None) -> None:
    """Something was asked of the house that he doesn't do for just anyone, and he isn't sure by whom: keep it until they say."""
    global _who_waits
    norm, s = normalize(question), who.asker.current()
    may = may or (home_everyday(spoken_at) and not asks_off(norm))
    if may or spoken_at is None or not (home.about_home(norm) or devices.about_one(norm)) or home_guest(spoken_at):
        return
    _who_waits = (question, time.time() + WHO_S, s.guess if s is not None and s.started_at == spoken_at else voices.NO_GUESS)


def who_answer(norm: str, started_at: float) -> str | None:
    """"Alex." or "it's Alex", right after he didn't know who asked: who they say they are, if that's the whole of it."""
    if _who_waits is None or started_at >= _who_waits[1]:
        return None
    rest = [w for w in norm.split() if w not in ("it's", "its", "it", "is", "i'm", "im", "i", "am", "this", "here", "me", "rocky", "hey",
                                                 "asking", "your", "crew", "speaking", "the", "one", "and", "yes", "yeah", "that's")]
    return voices.name_in(rest[0]) if len(rest) == 1 else None


async def who_answered(name: str, started_at: float) -> str | None:
    """They said who they are. What they had asked, when the voice fits that, or the face he sees; else None."""
    global _who_waits, _who_said
    question, _, before = _who_waits
    turn = await voice_turn(started_at)
    p = people.roster().get(name.lower())
    fits = [g.score for g in (before, turn.guess if turn is not None else voices.NO_GUESS) if g.name == name]
    other = turn is not None and turn.guess.sure and turn.guess.name != name
    seen = people.recognizer.lately({name.lower()}, started_at - HOME_SEEN_S, time.time())[0] is not None
    print(f"  (they say they're {name}; the voice is like theirs: {', '.join(f'{x:.2f}' for x in fits) or 'no'}; seen: {'yes' if seen else 'no'})")
    if other or not p or not p["home"] or not (seen or max(fits, default=0.0) >= WHO_VOICE):
        return None
    _who_waits, _who_said = None, (name, time.time() + WHO_KNOWN_S, started_at)
    return question


async def home_look_first(question: str, started_at: float) -> None:
    """Asked something of the house by someone he can't place, while he's still turning to them: see who it is before
    he decides. (Called from across the room he used to say no, and recognized them two seconds later.)"""
    norm = normalize(question)
    if finder is None or not finder.active or not (home.about_home(norm) or devices.about_one(norm)):
        return
    if not (home.controller.wanted() or devices.controller.wanted()):
        return
    who.asker.hear(await voice_turn(started_at), norm, started_at)
    if home_allowed(started_at, question) or home_guest(started_at) or (home_everyday(started_at) and not asks_off(norm)):
        return
    print(f"{config.ROBOT_NAME} [curious]: {home.LINES['look first']}")
    await say(home.LINES["look first"])
    until = time.time() + config.FIND_MAX_S
    while finder.active and time.time() < until:
        await asyncio.sleep(0.1)


def said_who(spoken_at: float | None, s: who.Speaker | None) -> str | None:
    """Whom he goes by because they told him, for this turn: that answer itself, or the same voice a little later."""
    if _who_said is None or spoken_at is None:
        return None
    name, until, turn = _who_said
    if turn == spoken_at:
        return name
    same = s is not None and s.started_at == spoken_at and s.guess.name == name and s.guess.score >= WHO_VOICE
    return name if spoken_at < until and same and s.name in (None, name) else None


def home_known(spoken_at: float | None, question: str) -> bool:
    """Whether whoever asked may change things at home (home.py): someone who lives here, by their voice; or, when he
    can't place the voice, his name said, and one of them in view or seen just before (home_seen()). Saying "I'm Alex"
    isn't enough, and neither is his name alone while he can't tell people apart (right after a start). Typed on this
    computer: yes; a note from the brain itself, that nobody asked: no."""
    if spoken_at is None:
        return not from_us(question)
    crew = {n for n, p in people.roster().items() if p["home"]}
    s = who.asker.current()
    if s is not None and s.started_at == spoken_at and s.name and not s.how.startswith("said"):
        return s.name.lower() in crew
    if said_who(spoken_at, s):
        return True
    if spoken_at >= _call_until:
        return False         # (without his name, a voice he can't place could be the TV)
    view, _ = people.recognizer.during(spoken_at, time.time())
    return any(n.lower() in crew for n in view) or home_seen(spoken_at, crew, s)


def home_seen(spoken_at: float, crew: set[str], s: who.Speaker | None) -> bool:
    """One of the crew was recognized in the last HOME_SEEN_S, no one else since, and the voice doesn't say otherwise."""
    if s is None or s.started_at != spoken_at:
        why = "no word on the voice"
    elif s.how.startswith("said") and (s.name or "").lower() not in crew:
        why = "they say they're someone else"
    elif s.guess.name and s.guess.name.lower() not in crew:
        why = "sounds more like a guest"
    elif s.guess.name and s.guess.score < HOME_VOICE:
        why = f"sounds like none of the crew ({s.guess.score:.2f})"
    else:
        name, at, why = people.recognizer.lately(crew, spoken_at - HOME_SEEN_S, time.time())
        if name:
            print(f"  (home: counts as {name}, recognized {max(0.0, spoken_at - at):.0f} s before)")
            return True
    print(f"  (home: not sure it's one of the crew: {why})")
    return False


def home_guest(spoken_at: float | None) -> bool:
    """He knows the voice, and they don't live here."""
    s = who.asker.current()
    if s is None or s.started_at != spoken_at or not s.name or s.how.startswith("said"):
        return False
    p = people.roster().get(s.name.lower())
    return not (p and p["home"])


async def home_good_night(started_at: float, norm: str) -> str:
    """"Good night, Rocky": the lights, heating and music off. Returns what he says about it."""
    who.asker.hear(await voice_turn(started_at), norm, started_at)
    if not home_allowed(started_at, norm):
        return home.LINES["guest night" if home_guest(started_at) else "who night"]
    return home.night_line(await asyncio.get_running_loop().run_in_executor(None, home.controller.off))


def _ask_for_summary(prompt: str) -> str:
    """One plain call to the model, for memory.py's summary of a conversation (on a worker thread)."""
    out = brain.client.chat.completions.create(model=config.MODEL, max_tokens=700, extra_body=brain._extra,
                                               messages=[{"role": "user", "content": prompt}])
    return out.choices[0].message.content or ""


def first_meetings() -> dict[str, tuple[float, str]]:
    """Whom he has met already, for their profiles: the first hello (first_hello.py)."""
    if first_hello.name and first_hello.done_at:
        gift = f", {config.HUMAN_NAME}'s {config.FIRST_HELLO_GIFT} gift to them" if config.FIRST_HELLO_GIFT else ""
        return {first_hello.name: (first_hello.done_at, f"at your first hello: you were introduced{gift}")}
    return {}


def forgot_person(name: str) -> int:
    """"Forget everything about me": what memory.py doesn't keep itself goes too. How many entries of what they asked."""
    knowing.ability.forget(name)
    clips.store.delete(name)
    return habits.store.forget_person(name) if habits.ENABLED else 0


def delete_person(name: str) -> dict:
    """The dashboard's delete on a person: their profile and memories. A guest's voice numbers, the pictures he
    took of them and what he learned of their face go too, so nothing about them is left but photos someone put in server/people/ by hand. People in
    the settings keep their face and voice; they get an empty profile again at the next start."""
    p, notes, summaries = memory.store.delete_person(name)
    knowing.ability.forget(name)   # (what he asked them about is open again)
    if p is None and not notes and not summaries:
        raise ValueError(f"no profile or memories for {name}")
    out = {"notes": len(notes), "summaries": len(summaries), "voice": False, "face_learned": False}
    if p is not None and p.get("kind") == "guest":
        out["voice"] = voices.recognizer.voices.forget(name)
        who.asker.forget(name)
        out["face_learned"] = people.recognizer.forget_face(name) > 0
    out["habits"] = habits.store.forget_person(name)   # what they asked for, and when
    print(f"(memory: deleted {name}'s profile: {out})")
    return out


async def memory_loop() -> None:
    """Once a conversation has gone quiet (memory.QUIET_S), its summary and any notes worth keeping."""
    loop = asyncio.get_running_loop()
    while True:
        await asyncio.sleep(20)
        if memory.notebook.due() and not thinking:
            try:
                kept = await loop.run_in_executor(None, memory.notebook.summarize, _ask_for_summary)
            except Exception as e:   # that conversation's summary is lost; the loop goes on. No one's words in the log.
                print(f"(memory: summary failed: {type(e).__name__}; carrying on)")
                continue
            if kept["summary"] or kept["notes"]:
                print(f"(memory: kept a summary{' and ' + str(len(kept['notes'])) + ' notes' if kept['notes'] else ''})")


def clip_speaker(spoken_at: float, asked_by: str | None) -> tuple[str | None, str]:
    """Whose sentence this was, for keeping its sound (clips.py), and what that goes by. Beyond "sure" (voice and
    face, as for everything personal), and never while the TV is on (a show he answered would be kept as theirs):
    they said who they are, or theirs was the only face in view, recognized, with nobody unknown beside it."""
    if asked_by:
        return asked_by, "sure"
    s = who.asker.last
    if _over_show or s is None or s.started_at != spoken_at:
        return None, ""
    if s.name and s.how.startswith("said so") and "another voice" not in s.how:
        return s.name, "said who they are"
    view, strangers = people.recognizer.during(s.started_at, s.ended_at)
    if len(view) == 1 and not strangers and (s.guess.name in (None, view[0]) or not s.guess.clear):
        return view[0], "the only face in view"
    return None, ""


def wants_to_ask() -> str:
    """One thing he may ask in this answer: something to get to know them (knowing.py), or else something that
    would make him better at his job (study.py, from his night's study). Only someone who lives here, and not when he
    only guesses that this was said to him. Never raises."""
    if _unsure:
        return ""
    try:
        line = knowing.ability.hint()
        if line or not knowing.ability.lives_here(memory.context.speaker):
            return line
        return study.study.ask()
    except Exception:
        return ""


def speak_mind() -> str:
    """A line for this answer: may he say what he thinks, unasked? (learning.Opinions: learned from how it's met.)
    Only once he has views of his own (memory notes of kind "self"). Not when he only guesses that this was said to him:
    then he may say nothing at all, and a view on a show's talk is the last thing wanted. Never raises."""
    if _unsure:
        return ""
    try:
        own = memory.store.select(about=memory.ROCKY, kind="self") if memory.ENABLED else []
        line = learning.mind.hint(bool(own))
        return f"\n\n{line}" if line else ""
    except Exception:
        return ""


def keep_clip(spoken_at: float | None, asked_by: str | None, question: str) -> None:
    """The sound of a sentence he answered: kept if he knows whose it is and they live here; held a little while if
    not, for a sure sentence in the same voice; else dropped (clips.py). Never raises."""
    if spoken_at is None or not clips.ENABLED:
        return
    if _guessing:       # (only a guess that it was for him: it may have been them talking to each other)
        clips.store.hold(spoken_at, None)
        return
    try:
        name, by = clip_speaker(spoken_at, asked_by)
        turn = voices.recognizer.turn(spoken_at, wait=0)
        sound = turn.print if turn is not None else None
        if name:
            lives = knowing.ability.lives_here(name)
            clips.store.keep(spoken_at, name, lives, question, by=by)
            if by == "sure":
                clips.store.settle(name, sound, lives)      # earlier ones in this talk, in the same voice
        else:
            clips.store.hold(spoken_at, sound, question)
    except Exception as e:
        print(f"(clips: {type(e).__name__}; nothing kept)")


def hold_try(spoken_at: float | None, question: str) -> None:
    """A sentence he let pass: its sound waits (clips.py, 90 s at most) in case a request that works right after
    shows it was a try at the same thing, in the same voice. Not with a show on: it may be the show. Never raises."""
    if spoken_at is None or not clips.ENABLED:
        return
    try:
        turn = None if _over_show else voices.recognizer.turn(spoken_at, wait=0)
        clips.store.hold(spoken_at, turn.print if turn is not None else None, question, try_=True)
    except Exception as e:
        print(f"(clips: {type(e).__name__}; nothing kept)")


def fix_clips(spoken_at: float | None, asked_by: str | None) -> None:
    """Tries that the request just answered put right (study.day.fixed): their clips get the words that worked. A
    try he had let pass is kept only if he is sure who asked just now, and it is the same voice. Never raises."""
    try:
        fixes = study.day.fixed()
        if not fixes or not clips.ENABLED or spoken_at is None:
            return
        name, by = clip_speaker(spoken_at, asked_by)
        turn = voices.recognizer.turn(spoken_at, wait=0)
        sure = bool(name) and by == "sure"
        for said_at, meant in fixes:
            clips.store.fix(said_at, meant, name if sure else None, turn.print if turn is not None else None,
                            sure and knowing.ability.lives_here(name))
    except Exception as e:
        print(f"(clips: {type(e).__name__}; nothing changed)")


def _ask_for_study(prompt: str) -> str:
    """One plain call for the nightly study session (study.py), to STUDY_MODEL if set (on a worker thread)."""
    messages = [{"role": "user", "content": prompt}]
    if config.STUDY_MODEL and config.STUDY_MODEL != config.MODEL:
        # A stronger model thinks before it answers and can't be told not to: no "reasoning off" (some refuse it),
        # and room for the thinking, which counts toward the limit. The day's words are gone once read, so if this
        # model can't be reached, his everyday one studies the night instead.
        try:
            out = brain.client.chat.completions.create(model=config.STUDY_MODEL, max_tokens=STUDY_TOKENS,
                                                       messages=messages, timeout=180)
            if text := (out.choices[0].message.content or "").strip():
                return text
            print(f"(study: {config.STUDY_MODEL} gave no answer; asking the everyday model)")
        except Exception as e:
            print(f"(study: {config.STUDY_MODEL} couldn't be asked: {type(e).__name__}; asking the everyday model)")
    out = brain.client.chat.completions.create(model=config.MODEL, max_tokens=1500,
                                               extra_body=brain._extra, messages=messages)
    return out.choices[0].message.content or ""


STUDY_TOKENS = 8000     # for STUDY_MODEL: its thinking and the answer together


_trained_on = [""]      # the day his models were last trained
_answered_at = 0.0      # when he last finished an answer


async def study_loop() -> None:
    """Each day that is over gets studied once (study.py): from STUDY_HOUR on, or whenever the brain is next up."""
    loop = asyncio.get_running_loop()
    while True:
        await asyncio.sleep(300)
        if thinking:
            continue
        try:
            for date in study.study.waiting():
                report = await loop.run_in_executor(None, study.study.run, _ask_for_study, date)
                if report is not None:
                    print(f"(study: {date}: {report['score']} {len(report['lessons'])} new lessons, "
                          f"{len(report['heard_as'])} misheard words, {len(report['suggestions'])} suggestions)")
            await loop.run_in_executor(None, study.study.tidy)
            today = time.strftime("%Y-%m-%d")
            if learning.ENABLED and _trained_on[0] != today and time.localtime().tm_hour >= study.STUDY_HOUR:
                _trained_on[0] = today      # once a day, from the same hour as the study
                for r in await loop.run_in_executor(None, learning.night):
                    print(f"(learning: {r['says']})")
        except Exception as e:   # a failed night is tried again in five minutes; no one's words in the log
            print(f"(study: failed: {type(e).__name__}; carrying on)")


lesson = voices.Lesson()          # someone is recording their voice (voices.py)
_naming: tuple[voices.Turn, float] | None = None   # they asked, and he asked who they are: their turn, and until when


async def voice_say(key: str, name: str = "", face: str = "happy") -> None:
    global awake_until
    line = personality.VOICE_LINES[key].format(name=name)
    print(f"{config.ROBOT_NAME} [{face}]: {line}")
    await send_to_robot({"type": "emotion", "name": face})
    await say(line)
    awake_until = max(awake_until, time.time() + config.AWAKE_SECONDS)


async def voice_turn(started_at: float) -> voices.Turn | None:
    return await asyncio.get_running_loop().run_in_executor(None, voices.recognizer.turn, started_at)


async def voice_talk(norm: str, called: bool, started_at: float) -> bool:
    """What you said, if it was about learning or forgetting a voice: True when it's dealt with here, without the
    language model."""
    global _naming
    r = voices.recognizer
    naming, _naming = _naming, None
    if naming and started_at < naming[1]:
        if name := voices.name_in(norm):
            await voice_learn(name, naming[0])
            return True
        if len(norm.split()) <= 4 and not called:     # an answer, but no name he has; anything longer is something else
            await voice_say("unknown", face="sad")
            return True
    what = voices.asked(norm)
    if what is None or (what[0] == "forget" and not called):
        return False
    await wake_up()
    if what[0] == "forget":
        name = voices.name_in(norm)
        if name is None and what[1]:
            name = who.asker.hear(await voice_turn(started_at), started_at=started_at).name
        if name is None:
            await voice_say("whose", face="curious")
        else:
            who.asker.forget(name)
            await voice_say("forgot" if r.voices.forget(name) else "none", name, "neutral")
        return True
    if not what[1]:
        await voice_say("own", face="neutral")
        return True
    if not r.ready:
        await voice_say("off", face="sad")
        return True
    turn = await voice_turn(started_at)
    name = voices.name_in(norm)
    theirs = None                    # who it is by their voice, when that's sure: no need to ask
    if turn is not None and turn.guess.sure:
        theirs = turn.guess.name
    if {"face", "faces"} & set(norm.split()) and (name or theirs) and name in (None, theirs or name) and people.recognizer.enabled \
            and people.recognizer.ready and memory.store.may_keep(name or theirs):
        await voice_say("look", name or theirs, "curious")
        kept, _ = await learn_face(name or theirs)
        await voice_say("face" if kept else "no face", name or theirs, "excited" if kept else "sad")
        if theirs:
            return True              # (their voice, he knows already)
    if turn is None or turn.print is None:
        await voice_say("again", face="curious")
        return True
    if name or theirs:
        await voice_learn(name or theirs, turn)
    else:
        await voice_say("name", face="curious")
        _naming = (turn, time.time() + 20)
    return True


async def voice_learn(name: str, turn: voices.Turn) -> None:
    """Start listening to them, unless it's plainly someone else's voice, or someone he has no profile on: nothing
    is kept about a guest, voice numbers included, until they've said he may remember them (memory.py)."""
    global awake_until
    if not memory.store.may_keep(name):
        await voice_say("guest", name, "curious")
        return
    r = voices.recognizer
    like = r.voices.like(name, turn.print)
    if like is not None and like < voices.MAYBE:
        await voice_say("changed", name, "skeptical")
        return
    if turn.guess.sure and turn.guess.name.lower() != name.lower():
        await voice_say("other", turn.guess.name, "skeptical")
        return
    await voice_say("start", name)
    lesson.begin(name, turn)
    awake_until = max(awake_until, time.time() + lesson.left + 5)
    await send_to_robot({"type": "emotion", "name": "curious"})
    asyncio.create_task(voice_timeout(lesson.id))


async def voice_timeout(which: float) -> None:
    """Not enough of their voice in time (or they left): he says so and keeps nothing."""
    await asyncio.sleep(lesson.left)
    while ears is not None and ears.hearing and lesson.left > -15:
        await asyncio.sleep(0.2)
    if lesson.active and lesson.id == which:
        await voice_end("short", "sad")


phrase_lesson = phrases.Lesson()     # someone teaches him how they say something (phrases.py)


async def phrase_say(key: str, phrase: str, face: str = "happy") -> None:
    global awake_until
    line = personality.PHRASE_LINES[key]
    line = (line if isinstance(line, str) else line[phrase_lesson.count % len(line)]).format(phrase=phrase)
    print(f"{config.ROBOT_NAME} [{face}]: {line}")
    await send_to_robot({"type": "emotion", "name": face})
    await say(line)
    awake_until = max(awake_until, time.time() + config.AWAKE_SECONDS)


async def phrase_talk(norm: str, started_at: float) -> bool:
    """"Learn how I say cozy mode", or "forget how I say it": True when it's dealt with here."""
    what = phrases.asked(norm)
    if what is None:
        return False
    await wake_up()
    if what[0] == "forget":
        await phrase_say("forgot" if phrases.phrases.forget(what[1]) else "none", what[1])
        return True
    speaker = who.asker.hear(await voice_turn(started_at), started_at=started_at)
    await phrase_say("start", what[1])
    phrase_lesson.begin(what[1], speaker.name or "")
    asyncio.create_task(phrase_timeout(phrase_lesson.id))
    return True


async def phrase_heard(text: str) -> None:
    """One more try of the phrase he's being taught."""
    global awake_until
    phrase = phrase_lesson.phrase
    if voices.STOP.match(normalize(text)):
        phrase_lesson.end()
        await phrase_say("stop", phrase, "neutral")
        return
    how = phrase_lesson.hear(text, phrases.phrases)
    print(f"  (learning \"{phrase}\": {how}; {phrase_lesson.count} so far, understood the last {phrase_lesson.row})")
    if how == "odd":
        if phrase_lesson.told == phrase_lesson.count:
            return          # (said once; a TV could keep him at it)
        phrase_lesson.told = phrase_lesson.count
    if how in ("done", "enough"):
        phrase_lesson.end()
    await phrase_say(how, phrase, {"done": "excited", "enough": "sad", "odd": "curious"}.get(how, "happy"))
    if how == "next":
        phrase_lesson.wait()
    awake_until = max(awake_until, time.time() + phrase_lesson.TIME + 5)


async def phrase_timeout(which: int) -> None:
    while phrase_lesson.active and phrase_lesson.id == which:
        if phrase_lesson.left <= 0 and not (speaking_now() or _answering or (ears is not None and ears.hearing)):
            phrase = phrase_lesson.phrase
            phrase_lesson.end()
            await phrase_say("quiet", phrase, "neutral")
            return
        await asyncio.sleep(0.5)


_last_question: tuple[str, float] = ("", 0.0)      # what he last took for a question, as written down, and when it was said
CORRECT_S = 60.0


def corrected(question: str, started_at: float) -> str | None:
    """"No, I said lamp on": what was meant, when he had written down something else just before."""
    before, at = _last_question
    meant = phrases.correction(question, before) if started_at - at < CORRECT_S else None
    if meant is None:
        return None
    learned = phrases.phrases.correct(before, meant)
    if clips.ENABLED:
        clips.store.correct(at, meant)      # (the sound of it, if it was kept: what the overnight training learns from)
    print(f"  (he had heard \"{before}\", they said \"{meant}\"{': learned' if learned else ''})")
    return meant


async def voice_end(key: str, face: str = "happy") -> None:
    global awake_until
    name = lesson.name
    lesson.end()
    awake_until = time.time() + config.AWAKE_SECONDS
    await voice_say(key, name, face)


async def voice_lesson(norm: str, started_at: float) -> None:
    """They're talking so he can learn their voice: he keeps how it sounds, and drops the words."""
    if voices.STOP.match(norm):
        await voice_end("stop", "neutral")
        return
    turn = await voice_turn(started_at)
    if not lesson.active:      # ended meanwhile
        return
    if not lesson.add(turn):
        print("(learning a voice: that was too short, or didn't sound like them)")
        return
    print(f"(learning {lesson.name}'s voice: {lesson.seconds:.0f} of {lesson.ENOUGH:.0f} s)")
    if not lesson.enough:
        await send_to_robot({"type": "emotion", "name": "happy"})   # he heard: go on
        return
    guess = voices.recognizer.voices.match(lesson.voice())
    if guess.sure and guess.name.lower() != lesson.name.lower():
        lesson.name = guess.name       # (whose voice it is, for what he says)
        await voice_end("other", "skeptical")
        return
    voices.recognizer.voices.save(lesson.name, lesson.voice())
    print(f"voices: learned {lesson.name}'s voice (numbers only, on this computer)")
    await voice_end("done", "excited")


async def update_allowed(wait: float = 5.0) -> bool:
    """Whether someone who may say yes to an update is in view (settings: rocky.updates_by). It tells who is there,
    not whose voice it was, which is enough: only approved versions can come."""
    until = time.time() + wait      # his camera may only just have come on
    while not updates.allowed(current_settings["rocky"]["updates_by"], people.recognizer.here(), people.roster()):
        if time.time() > until:
            return False
        await asyncio.sleep(0.2)
    return True


async def update_result(result: str, says: list) -> None:
    """The launcher is done: he says how it went, once he's free."""
    if result not in updates.RESULTS:
        return
    for _ in range(60):
        if not thinking and not speaking_now():
            break
        await asyncio.sleep(0.5)
    await wake_up()
    await update_say(updates.RESULTS[result], "sad" if result == "not_installed" else "happy")


async def gesture_seen(name: str) -> None:
    """From perception: a wave, while he's asleep, wakes him; an open hand held up at him while he talks stops him,
    which works however loud he is."""
    global awake_until
    if name == "stop":
        reply = talking_reply
        if config.GESTURE_REACTIONS and reply is not None and reply.interruptible and not reply.stopped:
            print(f"(saw a hand held up — {config.ROBOT_NAME} stops)")
            await reply.stop_talking(np.zeros(0, dtype=np.float32))
        return
    if (not config.GESTURE_REACTIONS or name != "wave" or robot_socket is None or thinking or speaking_now()
            or focus.active   # a focus session: he only speaks up about the phone
            or opener.opening or first_hello.armed or first_hello.delivering):   # (waving at him mustn't get a plain "Question?" first)
        return
    if time.time() < awake_until:
        return   # awake already: nothing to do
    print(f"(saw a wave — {config.ROBOT_NAME} wakes up)")
    awake_until = time.time() + config.AWAKE_SECONDS
    await wake_up()
    await send_to_robot({"type": "emotion", "name": "surprised"})
    await say(personality.LINES["wake"])
    awake_until = time.time() + config.AWAKE_SECONDS


async def converse(question: str, ended_at: float | None = None, heard_at: float | None = None,
                   interruptible: bool = True, hold_off: bool = True, keep_up: bool = True, spoken_at: float | None = None,
                   hello: bool = False) -> bool:
    """Ask the brain, show the face, and speak the answer as it forms.
    Returns False if the human started talking again before Rocky spoke
    (the reply was dropped and the question is still open). Not
    interruptible: focus mode's lines, which talk nearby doesn't cancel.
    hold_off: whether talk before his first sound makes him wait for the rest.
    keep_up: he listens for AWAKE_SECONDS after it (unless he was put to sleep meanwhile).
    spoken_at: when the turn that asked began, so he can tell whose voice it was.
    hello: to someone who just came into view; anything you say goes first (_question_first)."""
    global awake_until, _hello_reply, _search_next, _search_who, _search_other, _search_refused, _doubts, _answered_at
    global _again_at, _reply_until, _asked_until
    _search_next, _search_who, _search_other, _search_refused = None, None, False, False
    sleeps = times_put_to_sleep
    computer.controller.new_turn(question)
    habits.recorder.used = []   # the abilities this reply uses (habits.py)
    loop = asyncio.get_running_loop()
    tl = Timeline(ended_at or time.time())
    if heard_at is not None:
        tl.marks["heard"] = heard_at
    speech_started.clear()
    if not game.playing:
        await clear_drawing()   # a new question: his face back from the last drawing (not mid-game: you're guessing)
    await send_to_robot({"type": "emotion", "name": "thinking"})
    camera_wanted = config.SEND_CAMERA_TO_BRAIN and wants_camera(question)
    passive = False
    if camera_wanted:
        # The still taken as you stopped talking. If none was (turn_ended), it's asked for now, and takes longer to come.
        jpeg = await best_picture(since=ended_at, wait=1.0 if snapshot_asked_at >= (ended_at or 0.0) else 1.5)
    elif config.SEND_CAMERA_TO_BRAIN and config.VISION_EVERY_QUESTION:
        jpeg = eyes.latest()   # for context only: the live stream frame, no waiting, and lighter for the model
        passive = jpeg is not None
    else:
        jpeg = None
    if jpeg is not None:
        tl.mark("picture")
    if camera_wanted and jpeg is None:
        print("  (camera has no fresh frame — telling him he can't see right now)")
    # The face detector's note, only next to a picture (a question about seeing, or one along for context): with
    # other questions it only invited him to talk about how you look in answers that had nothing to do with it.
    notes = perception.describe() \
        if perception is not None and config.PERCEPTION and (camera_wanted or jpeg is not None) else ""
    if camera_wanted:
        await faces_told()
    faces_note = people.recognizer.note(seeing=jpeg is not None and camera_wanted)   # names only (never a face), with
    #                                         every question: who he's talking to
    voice_note = ""
    if spoken_at is not None:
        turn = await voice_turn(spoken_at)
        speaker = who.asker.hear(turn, normalize(question), spoken_at)
        voice_note = who.asker.note(speaker)
        print(f"  (who: {speaker.name or 'not sure'}, {speaker.confidence:.0%}"
              f"{f', maybe {speaker.maybe}' if speaker.maybe else ''}; {speaker.how or 'nothing to go by'})")
        who.asker.learn(turn, speaker)
    may = home_allowed(spoken_at, question)
    home.controller.new_turn(may, home_guest(spoken_at), question, home_everyday(spoken_at))
    home_waits(question, may, spoken_at)
    if spoken_at is not None and (told := said_who(spoken_at, speaker)):
        voice_note = f"(The one talking is {people.describe(told)}: they told you. Don't ask again who it is.)"
    elif spoken_at is not None and (may or (home_everyday(spoken_at) and not asks_off(normalize(question)))) and not speaker.name and (home.about_home(n := normalize(question)) or devices.about_one(n)):
        voice_note = "(What they ask of the house, they may: do it, and don't ask who it is.)"
    asked_by = sure_speaker(spoken_at)      # a name only when he's sure, else None (typed: always None)
    memory.context.speaker = asked_by       # whose memories he may use in this reply
    if spoken_at is not None:               # what the last answer met with, and how long this one may be (learning.py)
        met = learning.length.then(question)
        learning.mind.then(question)            # ... and whether saying what he thinks went down well (learning.Opinions)
        study.day.then(learning.reaction(question, False, time.time() - _answered_at) if met is None else met)
        learning.length.asked(asked_by, learning.kind(question, bool(clear_request(question))), config.REPLY_SECONDS)
        learning.mind.asked(asked_by, learning.kind(question, bool(clear_request(question))))
    memory.context.in_view = [n for n in people.recognizer.around() if not people.recognizer.hides(n)]
    notes = " ".join(n for n in (faces_note, voice_note, personality.language_note(question), notes,
                                  devices.unclear(question), online.hint(question) if not camera_wanted else "") if n)
    if notes:
        print("  " + notes)
    if hello and _hello_off:
        return False
    reply = SpokenReply(loop, tl)
    reply.by_distance, reply.asked_at = True, spoken_at
    if hello:
        _hello_reply = reply
    reply.think_and_speak(question, jpeg, camera_wanted, notes, passive, _unsure and spoken_at is not None)
    if body is not None:
        body.ponder()   # after the picture: a glance up while he thinks
    global thinking
    thinking = True
    try:
        finished = await reply.play(interruptible, hold_off)
    except Exception as e:  # a speaker hiccup shouldn't kill the server
        print(f"(could not speak: {e})")
        finished = True
    finally:
        thinking = False
        if body is not None:
            body.quiet()
    if not finished:
        if getattr(reply, "stopped", False):
            learning.mind.said(True)
            learning.length.said(True)      # talked over: that counts against the length this answer had
        print("  (you said something first: no hello)" if hello else
              "  (you kept talking — Rocky will hear the rest and answer once)")
        await send_to_robot({"type": "emotion", "name": "neutral"})
        return False
    if reply.passed:
        print("  (it makes no sense as something said to him: he says nothing)")
        study.day.turn(asked_by, question, "", passed=True, spoken_at=spoken_at,
                       words=not visitor_spoke(spoken_at, asked_by))
        hold_try(spoken_at, question)
        learning.for_him.outcome(False)     # he took it up, and it made no sense as said to him
        await send_to_robot({"type": "emotion", "name": "neutral"})
        if clear_request(question) and time.time() - _again_at > AGAIN_EVERY_S and times_put_to_sleep == sleeps:
            # It begins like a request ("turn the, um, the living room"): someone may be waiting for him. Two words, and
            # then silence again for a while, as a show asks things too.
            _again_at = time.time()
            await say(personality.LINES_AGAIN)
            _reply_until = time.time() + config.REPLY_S
            awake_until = max(awake_until, _reply_until + 2)
        else:
            _doubts = max(0, _doubts - 1)       # (he said nothing the show could go on from)
        return True
    if reply.text:
        eyes.last_said = reply.text
        if spoken_at is not None and may_ask_on() and _ASKS_BACK.search(reply.text):
            _asked_until = time.time() + ASKED_S    # (he asked: what they say next is the answer)
            if not _over_show:
                _reply_until = max(_reply_until, _asked_until)
        if spoken_at is not None:
            near = memory.context.in_view
            opener.talked(time.time(), asked_by or (near[0] if len(near) == 1 else ""))
        if not (visitor := visitor_spoke(spoken_at, asked_by)):
            memory.notebook.heard(asked_by, question, reply.text)   # in RAM until the conversation is summarized
        _answered_at = time.time()
        study.day.turn(asked_by, question, reply.text, numbers={   # counts; words only if it went wrong (study.py)
            "words": len(reply.text.split()),
            "seconds": round(len(b"".join(reply.pcm)) / 32000, 1) if getattr(reply, "pcm", None) else None,
            "first_sound": round(tl.marks["first audio"] - tl.t0, 2) if "first audio" in tl.marks else None,
            "limit": learning.length.chosen[1] if learning.length.chosen else None},
            calls=list(c) if isinstance(c := getattr(brain, "calls_made", None), list) else [], spoken_at=spoken_at,
            words=not visitor)
        fix_clips(spoken_at, asked_by)              # tries this request put right: their clips get the true words
        learning.length.said(getattr(reply, "stopped", False))
        learning.mind.said(getattr(reply, "stopped", False))
        learning.for_him.outcome(True)                          # (if taking it up was his own call: it was right)
        # its sound, to learn from: only said to him, by someone he's sure of who lives here (clips.py)
        keep_clip(spoken_at, asked_by, question)
        if asked_by and memory.ENABLED:
            memory.store.talked(asked_by)                        # their profile: when he last talked with them
        if config.DEBUG_TTS_CHECK and reply.pcm:
            loop.run_in_executor(None, check_tts, reply.text, b"".join(reply.pcm))
    if not hello and habits.ENABLED:
        habits.recorder.flush(asked_by, habits.store)   # what he was asked to do, by whom (if sure) and when
    if spoken_at is not None and times_put_to_sleep == sleeps and not game.playing \
            and promised_sleep(question, reply.text):
        print("  (he said he goes quiet, so he does)")
        online.controller.hush()
        opener.hush(time.time(), math.inf)
        await fall_asleep()
        awake_until = 0.0
    if (keep_up or (_in_talk and lives_here(spoken_at))) and times_put_to_sleep == sleeps:
        awake_until = max(awake_until, time.time() + config.AWAKE_SECONDS)   # a drawing may keep him up longer
    if _search_next is not None and _search_who is None:
        _search_who = sought_person(question)              # (it left out the name)
    elif _search_next is None and not _search_refused and (sought := promised_search(question, reply.text)) is not None:
        print(f"  (he said he's looking for {sought or 'them'}, so he does)")
        _search_next, _search_who = False, sought or None
    if _search_next is not None and times_put_to_sleep == sleeps:
        start_search(_search_next, who=_search_who, other=_search_other)
    tl.report()
    return True


async def say(text: str) -> bytes:
    """Speak a fixed line: through the robot's speaker when it's connected,
    else the Mac. Ears are muted meanwhile so Rocky doesn't hear himself."""
    reply = SpokenReply(asyncio.get_running_loop(), Timeline(time.time()))
    reply.speak_fixed(text)
    try:
        await reply.play(interruptible=False)
    except Exception as e:
        print(f"(could not speak: {e})")
    return b"".join(reply.pcm)


_tts_checker = None


def check_tts(text: str, pcm: bytes) -> None:
    """Transcribe what the voice model produced and compare it with the text
    it was given. Extra words = the model hallucinated (a laugh, "hello", a
    sound). Runs in a worker thread; prints only when something's off."""
    global _tts_checker
    from .ears import Transcriber
    if _tts_checker is None:
        _tts_checker = Transcriber("base.en")
    import numpy as np
    audio = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
    heard_text = _tts_checker.transcribe(audio)
    words = lambda t: set(re.findall(r"[a-z']+", t.lower()))
    said, got = words(mouth.clean_for_tts(text)), words(heard_text)
    extra = got - said
    missing = said - got
    # Transcription is imperfect: only shout when several words are foreign.
    if len(extra) >= 3 or (len(extra) >= 2 and len(extra) >= len(got) / 3):
        print(f"  !! TTS CHECK: audio contains words not in the text: {sorted(extra)}")
        print(f"     text : {text}\n     heard: {heard_text}")
    elif len(missing) >= max(3, len(said) // 2):
        print(f"  !! TTS CHECK: audio is missing much of the text. heard: {heard_text}")


def volume_now() -> float:
    """What the robot's speaker is set to: the volume you chose, less a bit when you're close (loudness.py)."""
    return round(speaker_volume * loudness.factor, 3)


async def loudness_for_reply(asked_at: float | None) -> None:
    """Before he answers: as loud as suits how far away they are."""
    was, asker = loudness.factor, who.asker.current()
    name = asker.name if asker is not None and asked_at is not None and asker.started_at == asked_at else None
    now = loudness.next(name, noisy=asked_at is not None and _background(asked_at) >= config.LOUDNESS_NOISY)
    if abs(now - was) > 0.01:
        _echo.w *= now / was          # his voice at his microphone changes just as much
        at = "no one in view" if loudness.meters is None else f"about {loudness.meters:.1f} m away"
        print(f"  (loudness: {loudness.db:+.1f} dB, {at})")
        await send_to_robot({"type": "volume", "level": volume_now()})


async def loudness_loop() -> None:
    """Keeps an eye on how far away people are."""
    while True:
        await asyncio.sleep(0.3)
        if tracker is not None and time.time() < awake_until:
            loudness.look(tracker.view, tracker.face)


async def set_volume(level: float) -> None:
    global speaker_volume
    speaker_volume = max(0.0, min(1.0, level))
    await send_to_robot({"type": "volume", "level": volume_now()})
    persist("rocky", "volume", speaker_volume)


# ── The live-view console (the brain's own page on :8767; the launcher's on :8766) 

def console_state() -> dict:
    """Extra fields for /status: everything the page shows beyond the camera."""
    now = time.time()
    return {
        "robot": robot_socket is not None,
        "listening": ears is not None,
        "mic": ears.source if ears is not None else None,
        "mic_device": ears.device_name if ears is not None and ears.has_mac_mic else None,
        "deaf": isinstance(ears, Ears) and not ears.alive,     # the listening thread ended (mic_watch starts it again)
        "mic_errors": ears.errors if isinstance(ears, Ears) else 0,
        "mic_missing": ears.device_missing if ears is not None else None,
        "level": ears.level if ears is not None else 0.0,
        "speech_prob": ears.speech_prob if ears is not None else 0.0,
        "hearing": ears.hearing if ears is not None else False,
        # the dashboard strip's bar: the whole last quarter second, not just its newest 32 ms
        **dict(zip(("level_recent", "speech_recent", "voice_recent"), ears.recent() if ears is not None else (0.0, 0.0, False))),
        "speaking": ears.muted.is_set() if ears is not None else False,
        "thinking": thinking,
        "listening_mark": listening_mark,     # the "!" on his face: off, on or hears
        "awake": now < awake_until,
        "cooling": cooling.active,
        "awake_for": max(0.0, awake_until - now),
        "emotion": current_emotion,
        "emotions": config.EMOTIONS,
        "notices": perception.summary() if perception is not None and config.PERCEPTION else None,
        "voice": {k: getattr(config, k) for k in VOICE_TUNABLE},
        "head_held": head_held,
        "tilt_locked": tracker.tilt_locked if tracker is not None else False,
        "neck_busy": tracker.checking if tracker is not None else False,
        "tracking_enabled": tracker.enabled if tracker is not None else False,
        "finder": {"on": config.FACE_TALKER, "looking": finder.active, "last": finder.last,
                   "facing": tracker.who if tracker.attending else None,
                   "neck_resting_s": round(max(0.0, tracker.stuck_until - now))} if finder is not None else None,
        "volume": speaker_volume,
        "loudness": {"db": round(loudness.db, 1), "meters": loudness.meters and round(loudness.meters, 1)},
        "speaker_out": speaker_out,
        "camera_rotate": config.CAMERA_ROTATE,
        "limits": {"pan": [config.TRACK_PAN_MIN, config.TRACK_PAN_MAX], "tilt": [config.TRACK_TILT_MIN, config.TRACK_TILT_MAX]},
        "tuning": {k: getattr(config, k) for k in TUNABLE},
        "speech": speech_now.snapshot() if speech_now is not None else None,   # his words as he says them
        "computer": computer.controller.status(),
        "online": online.controller.status(),
        "focus": focus.status(),
        "first_hello": first_hello.status(),
        "opener": {**opener.status(now), "camera_fps": camera_rate[0],
                   "last_look": perception.gaze.last if perception is not None else ""},
        "voices": voices.recognizer.status(),
        "interrupt": interrupt_log,
        "who": who.asker.status(),
        "memory": memory.store.status(),
        "habits": habits.store.status(),
        "study": study.study.status(),
        "clips": clips.store.status(),
        "learning": learning.status(),
        "robot_mic_ago": round(time.time() - robot_mic_at, 1) if robot_mic_at else None,
    }


def console_command(action: str, payload: dict) -> dict:
    """A control from the page. Runs on the HTTP thread; hops onto the event
    loop. Raises ValueError for anything the page shouldn't have asked."""
    fut = asyncio.run_coroutine_threadsafe(_console_command(action, payload), main_loop)
    return fut.result(timeout=10)


def _number(payload: dict, key: str, lo: float, hi: float) -> float:
    try:
        v = float(payload[key])
    except (KeyError, TypeError, ValueError):
        raise ValueError(f"{key} must be a number")
    if not (lo <= v <= hi):
        raise ValueError(f"{key} must be between {lo:g} and {hi:g}")
    return v


async def _console_command(action: str, payload: dict) -> dict:
    global awake_until, speaker_out
    if action == "emotion":
        name = payload.get("name")
        if name not in config.EMOTIONS:
            raise ValueError(f"emotions: {', '.join(config.EMOTIONS)}")
        await send_to_robot({"type": "emotion", "name": name})
    elif action == "face_preview":
        # The dashboard's face editor: show an unsaved pack on the robot (not kept in its flash), awake, with this
        # emotion. face_restore puts the chosen pack back.
        pack = faces.clean(payload.get("pack"))
        name = payload.get("emotion") or "neutral"
        if name not in config.EMOTIONS:
            raise ValueError(f"emotions: {', '.join(config.EMOTIONS)}")
        if robot_socket is None:
            raise ValueError("the robot isn't connected")
        if time.time() >= awake_until:
            awake_until = time.time() + config.AWAKE_SECONDS
            await wake_up()
        await send_to_robot(faces.robot_message(pack, save=False))
        await send_to_robot({"type": "emotion", "name": name})
    elif action == "face_restore":
        await send_face_pack()
    elif action == "head":
        pan = _number(payload, "pan", config.TRACK_PAN_MIN, config.TRACK_PAN_MAX)
        tilt = _number(payload, "tilt", config.TRACK_TILT_MIN, config.TRACK_TILT_MAX)
        if head_off():
            raise ValueError(head_off())
        if tracker is not None and tilt != tracker.tilt and not tracker.may_tilt(tilt):
            raise ValueError("his neck is resting: try again in a few seconds")
        let_go()
        if body is not None:
            body.stop()
        if tracker is not None and tracker.enabled:
            await set_tracking(False)
        await set_head_held(True)
        await send_to_robot({"type": "pan", "deg": pan})
        await send_to_robot({"type": "tilt", "deg": tilt})
        if tracker is not None:
            tracker.note_pose(pan=pan, tilt=tilt, judge=False)
        if watcher.active:
            watch_here(pan, tilt)
    elif action == "center":
        if head_off():
            if not tracker.checking:        # (level is always allowed: it's where the motor lets go)
                await send_to_robot({"type": "tilt", "deg": 0.0}, sure=True)
            raise ValueError(f"only told him to look level: {head_off()}" if not tracker.checking else head_off())
        let_go()
        if body is not None:
            body.stop()
        if tracker is not None and tracker.enabled:
            await set_tracking(False)
        await set_head_held(False)
        await send_to_robot({"type": "pan", "deg": 0})
        await send_to_robot({"type": "tilt", "deg": 0})
        if tracker is not None:
            tracker.note_pose(pan=0, tilt=0, judge=False)
    elif action == "gesture":
        # Try one emotion's body language: his face shows it and the head plays its gesture and a few seconds of
        # sway (wakes him if he's asleep; nothing moves while tracking is on).
        name = payload.get("name")
        if name not in config.EMOTIONS:
            raise ValueError(f"emotions: {', '.join(config.EMOTIONS)}")
        if time.time() >= awake_until:
            await wake_up()
        awake_until = max(awake_until, time.time() + config.AWAKE_SECONDS)
        await send_to_robot({"type": "emotion", "name": name})
        if body is not None:
            body.test(name)
    elif action == "dance":
        # the dashboard's Dance button (a routine at random, or {"name": ...}); wakes him if he's asleep
        if time.time() >= awake_until:
            await wake_up()
            await send_to_robot({"type": "emotion", "name": "happy"})
        awake_until = max(awake_until, time.time() + config.AWAKE_SECONDS)
        name = payload.get("name")
        picked = start_dance(name if isinstance(name, str) else None)
        if picked is None:
            raise ValueError("the robot isn't connected")
        return {"dance": picked}
    elif action == "volume":
        await set_volume(_number(payload, "level", 0.0, 1.0))
    elif action == "speaker_out":
        out = payload.get("out")
        if out not in ("robot", "computer"):
            raise ValueError("out must be robot or computer")
        speaker_out = out
        persist("rocky", "speaker_out", out)
        print(f"console: voice plays on the {out}")
    elif action == "camera_rotate":
        deg = int(_number(payload, "deg", 0, 270))
        if deg not in (0, 90, 180, 270):
            raise ValueError("deg must be 0, 90, 180 or 270")
        config.CAMERA_ROTATE = deg
        persist("rocky", "camera_rotate", deg)
        print(f"console: camera turned {deg} deg clockwise")
    elif action == "track":
        on = bool(payload.get("on", True))
        if on and time.time() >= awake_until:
            awake_until = time.time() + config.AWAKE_SECONDS
            await wake_up()
            await send_to_robot({"type": "emotion", "name": "neutral"})
        if not on:
            let_go()
        await set_tracking(on)
    elif action == "neck_check":
        # {"reach": 20}: measure how far the head really turns, up to that many degrees each way (neck.py). The answer
        # is in the log and in /status (neck_check). {"axis": "tilt", "reach": 30}: the same up and down; reach 85
        # finds how far he can go and still come back ("up", "down" in the answer), as far as the two settings allow
        reach = _number(payload, "reach", 15, min(-config.TRACK_PAN_MIN, config.TRACK_PAN_MAX))
        if robot_socket is None or tracker is None:
            raise ValueError("the robot isn't connected")
        tilting = payload.get("axis") == "tilt"
        if tracker.checking or (tracker.tilt_locked and not tilting):
            raise ValueError(head_off())
        eyes.tracking_info.pop("neck_check", None)
        if tilting:         # (locked: a smaller check than this doesn't end it)
            tracker.checking = True
            reach = max(reach, TILT_CHECK_REACH) if tracker.tilt_locked else reach
        asyncio.create_task(_neck_task(neck_check(reach, "tilt" if tilting else "pan")))
    elif action == "neck_trials":
        # {"rounds": 3}: which turns fail, and whether the order or the motor is to blame (neck_trials.py), some 8 minutes
        rounds = int(_number(payload, "rounds", 1, 10))
        if robot_socket is None or tracker is None:
            raise ValueError("the robot isn't connected")
        if head_off():
            raise ValueError(head_off())
        eyes.tracking_info.pop("neck_trials", None)
        asyncio.create_task(_neck_task(try_neck(rounds)))
    elif action == "tilt_free":
        # His head is stuck and stays still: small slow tilts to see if it comes loose. Someone should be watching.
        if robot_socket is None or tracker is None:
            raise ValueError("the robot isn't connected")
        if tracker.checking or not tracker.tilt_locked:
            raise ValueError(head_off() or "his head isn't stuck")
        eyes.tracking_info.pop("tilt_free", None)
        tracker.checking, tracker.judging = True, False
        asyncio.create_task(_neck_task(tilt_free()))
    elif action == "sleep":
        if payload.get("on", True):
            awake_until = 0.0
            opener.hush(time.time(), math.inf)   # sent to bed: quiet until someone says his name
            await send_to_robot({"type": "emotion", "name": "sleepy"})
            await fall_asleep()
        else:
            awake_until = time.time() + config.AWAKE_SECONDS
            await wake_up()
            await send_to_robot({"type": "emotion", "name": "neutral"})
    elif action in ("say", "ask"):
        text = str(payload.get("text", "")).strip()
        if not text or len(text) > 300:
            raise ValueError("text must be 1 to 300 characters")
        print(f"console: {action} {text}")
        asyncio.create_task(say(text) if action == "say" else converse(text))
    elif action == "tune":
        key = payload.get("key")
        if key not in TUNABLE:
            raise ValueError(f"tunable: {', '.join(TUNABLE)}")
        value = _number(payload, "value", *TUNABLE[key])
        setattr(config, key, value)
        if ears is not None:
            ears.apply_config()
        if key == "AWAKE_SECONDS":
            persist("rocky", "awake_seconds", value)
        else:
            persist(_TUNE_SECTION[key], key, value)
        print(f"console: {key} = {value:g} (saved)")
    elif action == "voice":
        # Speaker tuning; takes effect on the next reply.
        key = payload.get("key")
        if key not in VOICE_TUNABLE:
            raise ValueError(f"voice settings: {', '.join(VOICE_TUNABLE)}")
        value = _number(payload, "value", *VOICE_TUNABLE[key])
        setattr(config, key, value)
        persist("voice", key, value)
        print(f"console: {key} = {value:g} (saved)")
    elif action == "focus":
        # the dashboard's Focus card: {"on": true, "minutes": 25} starts a session, {"on": false} ends it
        if payload.get("on", True):
            if not decisions.available():
                raise ValueError("focus mode needs OPENAI_API_KEY in server/.env (then restart the server)")
            if robot_socket is None:
                raise ValueError("the robot isn't connected: focus mode watches through its camera")
            await start_focus(_number(payload, "minutes", 1, 180), announce=True)
        elif focus.active:
            note = focus.note("stopped")
            focus.stop()
            asyncio.create_task(converse(note, interruptible=False))
    elif action == "first_hello":
        # the dashboard's First hello card: {"do": "arm" | "cancel" | "practice"}. Arming is silent, unlike by voice.
        do = payload.get("do")
        if not first_hello.name:
            raise ValueError("set FIRST_HELLO in server/.env first (then restart the server)")
        if do == "arm":
            if robot_socket is None:
                raise ValueError("the robot isn't connected")
            first_hello_arm()
            awake_until = 0.0
            await fall_asleep()
        elif do == "cancel":
            first_hello.disarm()
        elif do == "practice":
            if robot_socket is None:
                raise ValueError("the robot isn't connected")
            asyncio.create_task(say_first_hello(practice=True))
        else:
            raise ValueError("do must be arm, cancel or practice")
    elif action == "memory":
        # the dashboard's Memory page: {"delete": "<id>"} deletes one note or summary; {"person": "<name>"} a profile
        if payload.get("person"):
            return {"deleted": delete_person(str(payload["person"]))}
        if payload.get("routine"):   # {"routine": "<key>"}: he never brings that one up again
            habits.store.mute(str(payload["routine"]))
            return {}
        if not memory.store.delete(str(payload.get("delete") or "")):
            raise ValueError("no such memory (deleted already?)")
    elif action == "clips":
        # the dashboard's "Sound clips" card: {"delete": "all"} or {"delete": "<name>"}
        what = str(payload.get("delete") or "")
        if not what:
            raise ValueError("delete must be all or a name")
        gone = await asyncio.get_running_loop().run_in_executor(None, clips.store.delete, None if what == "all" else what)
        print(f"(clips: deleted {gone})")
        return {"deleted": gone}
    elif action == "online":
        return online.controller.page(payload)   # the dashboard's Browser page: history, look something up, stop, delete
    elif action == "study":
        # the dashboard's "What he learned" list: {"delete": "<id>"} deletes one lesson or misheard-words pair
        if not study.study.delete(str(payload.get("delete") or "")):
            raise ValueError("no such lesson (deleted already?)")
    elif action == "update_result":
        asyncio.create_task(update_result(str(payload.get("result")), payload.get("says") or []))   # the launcher's
    elif action == "settings_reload":
        await reload_settings()
    else:
        raise ValueError(f"no such control: {action}")
    return {}


# ── Listening ────────────────────────────────────────────────────────────────

async def mic_meter() -> None:
    """Three seconds of live mic level and speech probability, so you can see
    whether it hears you."""
    if ears is None:
        print("(not listening — type `listen` first)")
        return
    which = "robot mic" if ears.source == "robot" else f"Mac mic \"{ears.device_name}\""
    print(f"{which}: talk for 3 seconds...")
    peak_level = 0.0
    peak_prob = 0.0
    for _ in range(12):
        await asyncio.sleep(0.25)
        level, prob = ears.level, ears.speech_prob
        peak_level = max(peak_level, level)
        peak_prob = max(peak_prob, prob)
        print(f"  level {level:.3f} {'#' * min(40, int(level * 500)):40s} speech {prob:.2f}")
    print(f"peak level {peak_level:.3f}, peak speech probability {peak_prob:.2f} (needs > {config.VAD_THRESHOLD}) ->",
          "speech detected" if peak_prob > config.VAD_THRESHOLD else
          ("NOT DETECTED: raise MIC_GAIN in firmware config.h, or get closer" if ears.source == "robot" else
           "NOT DETECTED: wrong mic, gain down, or no mic permission"))
    if ears.source == "mac":
        import sounddevice as sd
        print("other inputs:", ", ".join(f"[{i}] {d['name']}" for i, d in enumerate(sd.query_devices()) if d["max_input_channels"] > 0))


async def start_listening() -> None:
    global ears
    loop = asyncio.get_running_loop()
    langs = "English, Hindi and Punjabi" if config.MULTILINGUAL else "English"
    print(f"loading speech model {config.STT_MODEL} ({langs}) and the turn-taking models (first run downloads them)...")
    try:
        ears = await loop.run_in_executor(
            None,
            lambda: Ears(
                on_utterance=lambda text, t0, t1, level: loop.call_soon_threadsafe(
                    heard.put_nowait, (text, t0, t1, time.time(), level)
                ),
                on_speech_start=lambda: loop.call_soon_threadsafe(speech_began),
                on_turn_end=lambda: loop.call_soon_threadsafe(turn_ended),
                device=config.MIC_DEVICE,
                floor=nearby_floor,
                on_name=lambda t0: loop.call_soon_threadsafe(name_heard, t0),
                voices=voices.recognizer,
                mac_allowed=config.MIC_SOURCE != "robot",
            ),
        )
        mic = await loop.run_in_executor(None, ears.start)
        if clips.ENABLED and hasattr(ears, "on_clip"):     # (the hook in ears.py: each turn's sound, as the mic gave it)
            ears.on_clip = clips.store.heard
    except Exception as e:
        ears = None
        print(f"(could not start listening: {e})")
        print("  check: mic plugged in? Is your terminal allowed to use the microphone (macOS:")
        print("  System Settings > Privacy & Security > Microphone)? MIC_DEVICE in server/.env?")
        return
    ears.on_missed = lambda sound: loop.call_soon_threadsafe(sound_missed, sound)
    if not ears.mac_allowed:
        print("listening only through the robot's own mic: this computer's is not opened")
    elif ears.mac_error:
        print(f"(Mac mic unavailable: {ears.mac_error})")
        print("  the robot's mic still works; for a Mac fallback check MIC_DEVICE in server/.env,")
        print("  plug the interface in, or allow the Terminal to use the microphone")
    else:
        print(f"listening on \"{mic}\" — say \"hey {config.ROBOT_NAME}\"")
    if ears.device_missing:
        print(f"(\"{ears.device_missing}\" isn't plugged in: listening on the default input until it is)")
    pick_mic_source()
    await update_robot_mic()


def stop_listening() -> None:
    global ears
    if ears is not None:
        ears.stop()
        ears = None
    print("stopped listening")


async def head_loop() -> None:
    """Sends the tracker's head moves to the robot, and says when a face is found or lost."""
    was_tracking = False
    while True:
        pan, tilt, tracking = await head_moves.get()
        if tracking is None:         # the neck didn't turn: back to where it really is, whoever moved it
            for axis, deg in (("pan", pan), ("tilt", tilt)):
                if deg is not None:
                    await send_to_robot({"type": axis, "deg": deg})
            continue
        if tracker is not None and not (tracker.enabled or tracker.attending):
            continue
        if tracking != was_tracking:
            print("tracking: face found — head follows" if tracking else "tracking: face lost — head stays put")
            was_tracking = tracking
            if not tracking and finder is not None and config.FACE_TALKER and not head_held:
                finder.lost()            # not far, probably
        if pan is not None:
            await send_to_robot({"type": "pan", "deg": pan})
        if tilt is not None:
            await send_to_robot({"type": "tilt", "deg": tilt})
        eyes.tracking_info["tracking"] = tracking


camera_pace = CameraPace()
_cool = True             # cool enough for the full rate while he's facing someone who talks to him
camera_rate = (0.0, "")   # what the robot was last asked for: pictures a second, and their size


async def send_camera_rate(only_if_changed: bool = False) -> None:
    """Ask the robot for the pictures a second he needs right now (pace.py)."""
    global camera_rate
    # (staying on whoever is talking: the full rate while they walk about, and as long as he's cool, all through the talk)
    global _cool
    warm = eyes.temperature or 0.0
    _cool = warm < (config.CAMERA_COOL_C if _cool else config.CAMERA_COOL_C - 3)
    busy = (tracker is not None and (tracker.enabled or tracker.lively(time.time()) or (
        _cool and tracker.attending and tracker.tracking and time.time() < awake_until))) or watcher.active or \
        focus.active or (finder is not None and finder.active)
    was_hot = camera_pace.hot
    fps = camera_pace.fps(time.time() < awake_until or facing_someone(), busy, eyes.temperature, cooling.warm,
                          cooling.active, watcher.active or focus.active)
    if camera_pace.hot != was_hot:
        print(f"camera: chip at {eyes.temperature:.0f} C, " + ("fewer pictures until he cools down" if camera_pace.hot
                                                               else "cooled down, back to the normal rate"))
    size = config.CAMERA_STREAM_SIZE
    if not fps and time.time() < _camera_on_until and not camera_pace.hot:
        fps = config.CAMERA_FPS_AWAKE
    if not fps and opener_allowed() and opener.peek(time.time(), eyes.temperature):
        fps = PEEK_FPS   # asleep, and it's time to see whether someone is looking at him
    if first_hello.armed:   # watching for someone in his sleep: a few pictures, but bigger ones
        fps, size = fps or config.FIRST_HELLO_FPS, config.FIRST_HELLO_SIZE
    if only_if_changed and (fps, size) == camera_rate:
        return
    camera_rate = (fps, size)
    await send_to_robot({"type": "stream", "on": fps > 0, "fps": fps, "size": size, "ages": True})


async def camera_rate_loop() -> None:
    """Change the camera rate when he wakes, dozes off, starts following a face, or gets hot."""
    while True:
        await asyncio.sleep(0.5)
        if robot_socket is not None:
            await send_camera_rate(only_if_changed=True)


def facing_someone() -> bool:
    """He's looking at someone he knows: he doesn't nod off in their face, for STAY_UP_S at most and not when he's
    warm. (He stays up only to look: talking to him takes his name again, as if he'd dozed off.)"""
    now = time.time()
    return (tracker is not None and tracker.attending and tracker.tracking and now - tracker.known_at < 15
            and not cooling.active
            and awake_until <= now < awake_until + config.STAY_UP_S
            and (eyes.temperature is None or eyes.temperature < config.STAY_UP_MAX_C))


MARK_FW = (0, 4, 9)          # the firmware that can show the "!" and the newer faces
MARK_AGAIN_S = 2.0           # said again this often while it's on (the robot puts it out after 5 s without)
MARK_FACING_S = 1.5          # someone turned to him this recently counts as facing him: their blink doesn't put it out
listening_mark = ""          # the "!" on his face now: "" (off), "on", or "hears" (someone is talking, and it's for him)
_waiting_for_rest = False    # he was cut off while thinking, and waits for the rest of the sentence
_music_on = False            # music was playing when last asked (only asked while it matters, mark_loop)
_mark_turn = False           # the sentence being said now began while the "!" was up


def takes_in(now: float) -> bool:
    """Whether what someone begins to say now, without his name, is for him, as far as that can be told beforehand:
    the same rules as _handle_heard and _meant go by once it has been said."""
    if now >= awake_until or focus.active or first_hello.delivering:
        return False
    if now - _called_at < CALLED_S or now < _call_until or now - _stopped_him_at < CALLED_S:
        return True                       # his name was just said
    if music.controller.wanted() and not music.controller.hushed and _music_on:
        return False                      # over the music at its normal volume he wants his name (_music_talking)
    if now < _reply_until or now < _asked_until or game.playing or lesson.active or phrase_lesson.active:
        return True                       # he just said something, or asked
    if config.FOLLOW_UPS == "any" or ears is None or ears.source != "robot":
        return True
    looks, _, turned = _in_view(now - MARK_FACING_S, now)
    if _over_show:
        return turned >= 3 and turned >= 0.6 * looks and _doubts < 2
    return turned >= 2 and turned >= 0.4 * looks      # (no pictures: _meant lets talk through, but it's no promise)


def mark_now(now: float) -> str:
    """What the "!" on his face should be: up exactly while he listens. Not asleep, not while he talks or thinks, and
    down as soon as he has your sentence, so you see that he got it."""
    global _mark_turn
    if (ears is None or not getattr(ears, "alive", True) or speaking_now()
            or ((thinking or _answering) and not _waiting_for_rest) or getattr(ears, "transcribing", False)):
        _mark_turn = False
        return ""
    talking = bool(ears.talking)
    if not talking:
        _mark_turn = False
    if _mark_turn or _waiting_for_rest or takes_in(now):
        _mark_turn = talking              # (a long sentence keeps it up to its end)
        return "hears" if talking else "on"
    return ""


async def mark_loop() -> None:
    """Keeps the "!" on his face true."""
    global listening_mark, _music_on
    sent_to, sent_at, failed_at, music_at = None, 0.0, -1e9, 0.0
    while True:
        await asyncio.sleep(0.1)
        try:
            now = time.time()
            if now < awake_until and now - music_at >= 2 and music.controller.wanted() and not music.controller.hushed:
                music_at = now
                _music_on = await asyncio.get_running_loop().run_in_executor(None, music.controller.is_playing)
            mark = mark_now(now)
            changed = mark != listening_mark or robot_socket is not sent_to
            listening_mark = mark
            if robot_socket is None or not fw_at_least(robot_fw, MARK_FW):
                sent_to = None
                continue
            if changed or (mark and now - sent_at >= MARK_AGAIN_S):
                sent_to, sent_at = robot_socket, now
                await send_to_robot({"type": "listening", "on": bool(mark), "hears": mark == "hears"})
        except Exception as e:            # a nice-to-have: never take the brain down
            if time.time() - failed_at > 60:
                failed_at = time.time()
                print(f"(the \"!\" on his face: {type(e).__name__}: {e})")
            await asyncio.sleep(1)


cooling = Cooling()
_chip_logged = (0.0, 0.0)      # when the temperature was last logged, and what it was
_attended_at = 0.0             # when he last answered someone, or was called


def chip_reading(c: float) -> None:
    """A new chip temperature. Logged once a minute while he's up or rests, else every 10 minutes."""
    global _chip_logged
    now = time.time()
    what = cooling.reading(c, now)
    up = now < awake_until or cooling.active or cooling.due
    if what or now - _chip_logged[0] >= (60 if up else 600) - 5:
        doing = "cooling down" if cooling.active else "awake" if now < awake_until else "asleep"
        print(f"chip: {c:.1f} C ({fahrenheit(c)} F), {doing}, {camera_rate[0]:g} pictures a second")
        _chip_logged = now, c
    if what == "due":
        print("cooling: hot: he rests at the next pause")
    elif what == "done":
        print("cooling: cool enough, back to normal")


def _being_talked_to(now: float) -> bool:
    """Someone talks with him: he's called, thinks, speaks, or what was heard is still being dealt with."""
    return (thinking or speaking_now() or _answering or lesson.active or phrase_lesson.active or learning_stills is not None
            or (heard is not None and not heard.empty()) or (ears is not None and ears.transcribing)
            or now < _asked_until or (bool(_called_at) and now < _called_at + CALLED_S))     # (called, the question to come)


async def cool_step(now: float) -> None:
    """Once or twice a second: begin the rest when it's due and nobody is talking; while he rests, back to sleep soon
    after each answer."""
    global awake_until, _attended_at
    talking = _being_talked_to(now)
    hearing = ears is not None and ears.hearing
    if talking:
        _attended_at = now
    if cooling.stale(now):
        print("cooling: no temperature from him for a while: not resting any longer")
        cooling.since = 0.0
    if cooling.active:
        # (what he was asked to watch meanwhile keeps him up: doze_loop. A TV mustn't.)
        if not talking and not (hearing and now - _attended_at < 2 * config.COOL_AWAKE_S):
            awake_until = min(awake_until, _attended_at + config.COOL_AWAKE_S)
        return
    if robot_socket is None or not cooling.due or (tracker is not None and tracker.checking):
        return
    up = now < awake_until or facing_someone() or focus.active or watcher.active or watcher.reminding or game.playing
    if not up:
        print("cooling: he's asleep already, and stays that way until he's cool")
        cooling.start(now)
        return
    busy = (focus.active or watcher.active or watcher.reminding or game.playing or now < drawing_until
            or first_hello.armed or first_hello.delivering or (finder is not None and finder.active)
            or (dancer is not None and dancer.dancing)
            or (tracker is not None and not tracker.judging))       # (neck trials)
    # (right after an answer they may be about to go on)
    soon = now < max(_call_until, _named_at + CALLED_S) or (not cooling.urgent and now - _attended_at < 3.0)
    if not cooling.may_start(now, talking or soon, hearing, busy):
        return
    print(f"cooling: {cooling.last:.1f} C ({fahrenheit(cooling.last)} F): resting now")
    cooling.start(now)
    line = personality.COOL_LINES[cooling.announce(now)]
    if focus.active or watcher.active or watcher.reminding:
        line += personality.COOL_LINES["stops"]
    focus.stop()
    watcher.stop()
    print(f"{config.ROBOT_NAME} [sleepy]: {line}")
    await send_to_robot({"type": "emotion", "name": "sleepy"})
    began = time.time()
    await say(line)
    if _named_at < began and _called_at < began and heard.empty() and not _answering:
        awake_until = 0.0        # (doze_loop puts him to sleep)


async def cool_loop() -> None:
    while True:
        await asyncio.sleep(0.5)
        try:
            await cool_step(time.time())
        except websockets.ConnectionClosed:
            pass
        except Exception as e:           # one bad moment mustn't end it: it's what keeps him from overheating
            print(f"(cooling: {e})")


async def doze_loop() -> None:
    """When the awake clock runs out, he nods off on his own (sleepy face,
    no announcement). Saying "hey Rocky" wakes him again. Not during a focus
    session: his face stays up until it ends."""
    was_awake = False
    while True:
        await asyncio.sleep(1)
        awake = (time.time() < awake_until or focus.active or watcher.active   # dozing would center the head
                 or (was_awake and (thinking or speaking_now()))               # not in the middle of an answer
                 or (was_awake and facing_someone()))
        if was_awake and not awake:
            print(f"({config.ROBOT_NAME} dozed off — say \"hey {config.ROBOT_NAME}\" to wake him)")
            await fall_asleep()
        was_awake = awake


CALLED_S = config.CALLED_S   # s after "hey Rocky" that what you say next still goes with it
_called_at = 0.0     # when you last said just that
_call_until = 0.0    # until then, whoever last said his name is heard from where they are...
_call_floor = 0.0    # ...down to this level
_crowd_floor = 0.0   # talk without his name has to be this loud: he was last called over a TV or music this loud
_named_turn = -1.0   # when the turn began in which the ears caught his name over other sound
_named_at = 0.0      # when they did
_music_down_until = 0.0   # the music stays down until then, and while he answers
_stopped_him_at = 0.0     # when someone last talked over him and he stopped
_JUST_STOP = re.compile(r"(?:(?:no|okay|ok|hey|rocky|please|just|wait|and) )*(?:stop(?: it| talking| that)?|enough|quiet|be quiet|"
                        r"shut up|shush|never ?mind|that'?s enough|hold on|wait)(?: (?:rocky|please|now|stop|okay))*")
MUSIC_DOWN_S = 8.0   # after his answer, so you can follow up without his name


def nearby_floor(at: float | None = None) -> float:
    """How loud talk that began at `at` (now) has to be to count as nearby (0 = any)."""
    at = at or time.time()
    if ears is None or ears.source != "robot" or at - _called_at < CALLED_S:
        return 0.0       # (his name was all they said so far: what comes next counts, however softly it's said)
    if at < _call_until:
        return max(min(config.NEARBY_LEVEL, _call_floor), _crowd_floor)
    return max(config.NEARBY_LEVEL, _crowd_floor)


def _called(level: float, background: float = 0.0) -> None:
    """Someone said "hey Rocky", this loud: for CALLED_S, talk down to a third as loud is them, wherever they are. Said
    over a TV or music (`background`), only talk that stands out from it like they did is them."""
    global _call_until, _call_floor, _crowd_floor, _caller_level, _caller_room
    _caller_level, _caller_room = level, background
    _call_until, _call_floor = time.time() + CALLED_S, level / 3
    _crowd_floor = crowd_gate(level, background)


def _background(started_at: float) -> float:
    """How loud the room already was when that turn began."""
    return ears.background(started_at) if isinstance(ears, Ears) else 0.0


def name_heard(started_at: float) -> None:
    """The ears caught his name over a TV or music (on the event loop); the question is still being said. Show that he
    heard, and turn the music down so the rest comes through."""
    global _named_turn, _named_at, _called_at, awake_until
    _named_turn, _named_at = started_at, time.time()
    if focus.active or first_hello.armed or first_hello.delivering:
        return
    _called_at = _named_at       # (should the rest of that turn come out without words)
    awake_until = max(awake_until, time.time() + config.AWAKE_SECONDS)
    asyncio.ensure_future(_show_heard())
    asyncio.ensure_future(music_down())


async def _show_heard() -> None:
    try:
        await wake_up()
        await send_to_robot({"type": "emotion", "name": "surprised"})
    except websockets.ConnectionClosed:
        pass


_name_log: asyncio.Task | None = None
MOTOR_OFF_S = 1.5    # the firmware holds the head this long after a turn before it lets go of the motor


class HeadLog:
    """When his head turned, from the angles it's sent to (all its turns: looking round, following, gestures). For the
    log: is it his motors that hide a soft voice? Only reads the tracker, whose own thread moves the angles on."""

    def __init__(self) -> None:
        self.axes = dict(tracker.motion) if tracker is not None else {}
        self.aims = {axis: m.target for axis, m in self.axes.items()}
        self.times: list[float] = []         # each look ...
        self.did: list[str] = []             # ... and what his head was doing
        self.turns: list[list] = []          # when, until, axis, from, to (following someone is one long one)
        self._until = -1e9

    def look(self, now: float) -> None:
        for axis, m in self.axes.items():
            if (aim := m.target) != (was := self.aims[axis]):
                until = now + abs(aim - m.pos) / m.speed + m.speed / m.accel     # (about: speeding up, and slowing down)
                last = next((t for t in reversed(self.turns) if t[2] == axis), None)
                if last is not None and now <= last[1]:
                    last[1], last[4] = until, aim
                else:
                    self.turns.append([now, until, axis, was, aim])
                self._until, self.aims[axis] = max(self._until, until), aim
        self.times.append(now)
        self.did.append("turning" if now < self._until else "just stopped" if now - self._until < MOTOR_OFF_S else "still")

    def at(self, when: float) -> str:
        return self.did[max(0, bisect.bisect(self.times, when) - 1)] if self.did else "still"

    def said(self) -> str:
        return ", ".join(f"{clock(a)}-{clock(b)[-4:]} {axis} {was:.0f} to {aim:.0f}" for a, b, axis, was, aim in self.turns) or "none"


NOT_FOUND_S = 4.0    # after a search that found nobody, what's said this long still goes with his name
_waiting: asyncio.Task | None = None


async def _wait_while_looking() -> None:
    """His name, and he looks round for them: people wait with their question until he looks at them. So the time for it
    (CALLED_S) begins when he has found them, not when they called, and what they say during the search counts too."""
    global _called_at, _call_until, awake_until
    mine = _called_at

    def hold(seconds: float) -> None:
        nonlocal mine
        global _called_at, _call_until
        now = time.time()
        mine = _called_at = max(_called_at, now - CALLED_S + seconds)
        _call_until = max(_call_until, now + seconds)
        if isinstance(ears, Ears):
            ears.expect_question(seconds)
    while finder is not None and finder.active:
        await asyncio.sleep(0.1)
        if _called_at != mine or time.time() >= awake_until:
            return                       # (asked, called again, or put to sleep meanwhile)
        hold(NOT_FOUND_S)
    if finder is not None and finder.facing():
        hold(CALLED_S)
        awake_until = max(awake_until, time.time() + CALLED_S)
        print(f"  (found them: {CALLED_S:.0f} s for the question from now)")
        await music_down()


def _expect_question() -> None:
    """His name and nothing else: the ears listen for soft speech too, and the log says what they got."""
    global _name_log, _waiting
    if _waiting is not None:
        _waiting.cancel()
    _waiting = asyncio.ensure_future(_wait_while_looking())
    if not isinstance(ears, Ears):
        return
    ears.expect_question()
    head = HeadLog()

    async def report() -> None:
        began = time.time()
        while (now := time.time()) < max(began + CALLED_S, _called_at + CALLED_S):       # (longer, if he looked for them)
            head.look(now)
            await asyncio.sleep(0.05)
        print(f"  (the {now - began:.0f} s after his name: {ears.since_name(head.at)})")
        print(f"  (his head's turns in that time: {head.said()})")
    if _name_log is not None:
        _name_log.cancel()
    _name_log = asyncio.ensure_future(report())


_NAME_WORDS = {w for p in config.WAKE_PHRASES for w in normalize(p).split()} | {normalize(config.ROBOT_NAME)}
_NO_WORDS = _NAME_WORDS | {"um", "uh", "hm", "hmm", "mm", "so", "you"}      # ("you": what the speech model makes of a hum)


def _just_his_name(said: str) -> bool:
    """Nothing to answer yet: his name again, an "um", or nothing at all."""
    words = normalize(said).split()       # (none of it in English letters: Hindi, say, or a number)
    return set(words) <= _NO_WORDS if words else not any(c.isalnum() for c in said)


async def music_down(seconds: float = CALLED_S) -> None:
    """The music goes down while someone talks to him; music_loop brings it back."""
    global _music_down_until
    _music_down_until = max(_music_down_until, time.time() + seconds)
    if music.controller.wanted():
        await asyncio.get_running_loop().run_in_executor(None, music.controller.hush)


async def music_loop() -> None:
    """Brings the music back up once the conversation is over."""
    while True:
        await asyncio.sleep(0.5)
        now = time.time()
        if (not music.controller.hushed or now < _music_down_until or thinking or speaking_now()
                or (ears is not None and (ears.talking or ears.transcribing) and now < _music_down_until + 15)):
            continue     # (singing can sound like someone still talking: that holds it for 15 s at most)
        if not await asyncio.get_running_loop().run_in_executor(None, music.controller.unhush):
            await asyncio.sleep(5)


CALL_S = 1.6                 # a call by itself has at most this much speech in it
CHECK_S = 6.0                # the music stays down this long to hear whether that was a call ...
CHECK_REST_S = 30.0          # ... and not again for this long, or CHECK_LONG_REST_S after three in a row for nothing
CHECK_LONG_REST_S = 600.0
_checking_until = 0.0        # the music is down only to listen: words without his name still aren't for him
_check_after = 0.0           # no such check before then
_checks = 0                  # how many in a row were for nothing


def _log_missed(sound: tuple[float, float, float, float], what: str) -> None:
    """Something that may have been "hey Rocky" and didn't count: in numbers, never words."""
    seconds, level, background, score = sound
    print(f"  (near miss, {'awake' if time.time() < awake_until else 'asleep'}: {what}; {seconds:.1f} s, level {level:.4f}, "
          f"background {background:.4f}, speech score {score:.2f}{', music down' if music.controller.hushed else ''})")


_missed_at = 0.0
_missed_more = 0


ALMOST_SPEECH = (0.25, 0.4)     # the speech detector's score: from here up to where a turn starts
ALMOST_S = 0.3                  # ... held this long (a real missed sentence on 2027-01-01 was 0.4 s at 0.34)
HOME_LIKE = 0.33                # a voice this much like someone from the home (the measure used over the TV)


def _missed_answer(started_at: float) -> None:
    """He was awake, someone spoke, and nothing said it was for him. Mostly the TV or people talking to each other,
    so it's counted only when the voice was a bit like someone from the home, or he had just been looking at
    someone he knows. A number for the night's study. Never raises."""
    try:
        if started_at >= awake_until:
            return
        turn = voices.recognizer.turn(started_at, wait=0)
        like = turn is not None and turn.guess.name and turn.guess.score >= HOME_LIKE
        seen = tracker is not None and time.time() - tracker.known_at < 15
        if like or seen:
            study.day.missed("no_answer")
    except Exception:
        pass


def sound_missed(sound: tuple[float, float, float, float]) -> None:
    """The ears: a sound that stood out, but wasn't words. (Drums do that all the time: a line every 5 s at most.)"""
    global _missed_at, _missed_more
    try:        # for the night's study: nearly speech, by the detector's own score (a number, never the sound)
        if sound[0] >= ALMOST_S and ALMOST_SPEECH[0] <= sound[3] < ALMOST_SPEECH[1]:
            study.day.missed("speech_almost")
    except Exception:
        pass
    if time.time() - _missed_at < 5:
        _missed_more += 1
        return
    _log_missed(sound, "a sound, not taken for speech" + (f" (and {_missed_more} more since the last)" if _missed_more else ""))
    _missed_at, _missed_more = time.time(), 0


def _in_check(started_at: float) -> bool:
    return started_at < _checking_until + 2


async def _maybe_a_call(text: str, started_at: float, level: float) -> None:
    """A sentence without his name that isn't for him. Over his own music it may have been "hey Rocky", misheard: if it was
    short and reads a good deal like it, the music goes down for a moment, without a sign, so the next try gets through.
    (Not for anything short and loud: that's most of what people say to each other.)"""
    global _checking_until, _check_after, _checks
    seconds, score = ears.talk(started_at) if isinstance(ears, Ears) else (0.0, 0.0)
    if not 0 < seconds <= CALL_S:
        return
    background, now = _background(started_at), time.time()
    like = like_his_name(text)
    _log_missed((seconds, level, background, score), "words, a bit like his name" if like else "words, nothing like his name")
    if (not like or now < _check_after or music.controller.hushed or not music.controller.wanted() or _over_show
            or _in_check(started_at)):
        return
    if not await asyncio.get_running_loop().run_in_executor(None, music.controller.is_playing):
        return
    _checks += 1
    _check_after = now + (CHECK_LONG_REST_S if _checks % 3 == 0 else CHECK_REST_S)
    _checking_until = now + CHECK_S
    print("  (that may have been his name: the music goes down for a moment)")
    await music_down(CHECK_S)


async def _music_talking(woke: bool, called: bool) -> bool:
    """Words without his name while the music plays at its normal volume: likely the song. While it's down for a
    conversation, they count."""
    if woke or called or not music.controller.wanted():
        return False
    if music.controller.hushed:
        return time.time() < _checking_until + 17    # (down only to hear whether that was his name; 17 s: see music_loop)
    return await asyncio.get_running_loop().run_in_executor(None, music.controller.is_playing)


def _dropped_as_faraway(item: tuple, woke: bool) -> bool:
    """Talk from far away that isn't for him. Said in the log without its words."""
    if woke or item[4] >= nearby_floor(item[1]):
        return False
    print("(heard faraway talk: dropped, its words not kept)")
    return True


_replies = 0         # answers in a row that only counted because they came right after his
ASKED_S = 15.0       # s that what they say next answers a question of his
ANSWER_S = 2.5       # with the Apple TV on only something this short does ("yes") ...
ANSWER_ROOM = 2.0    # ... and this much louder than the room was: a show says "yes" too
# "You want cozy mode, question?" "Say yes, I search now."
_ASKS_BACK = re.compile(r"(?:\?|\bquestion[.!]?)\W*$|(?:^|[.!?,:]\s*)(?:say|tell me) (?:yes|no|which|when|what|how)\b[^.!?]*[.!?]*\s*$", re.IGNORECASE)
_asked_until = 0.0   # until then he waits for the answer to what he asked
_corrected_turn = -1.0     # the turn that put right what he had heard: "no, I said lamp on"
_answer_turn = -1.0  # the turn that only counted as that, with a show on
_reply_until = 0.0   # what someone begins to say until then answers what he just said
_spoke_from = 0.0    # ... unless they began before he did: then it was said to someone else, or by someone he knows
_in_talk = False     # what he's answering was said to him, by a sign that holds when he sees: see lives_here()
_guessing = False    # he's answering something that only counted for that reason: his answer doesn't buy another
_NAMED = re.compile(rf"(?:{re.escape(normalize(config.ROBOT_NAME))}\b.*|.*\b{re.escape(normalize(config.ROBOT_NAME))})")


_SAYS_NAME = re.compile(rf"\b{re.escape(normalize(config.ROBOT_NAME))}\b")
_over_show = False           # the Apple TV is on: a show may be talking all the time
_tv_look: asyncio.Task | None = None
# His name with no "hey" and no request is weak when it's softer than this at the robot's mic and he's asleep: on 2026-12-31 a faint
# "I'm ... Rocky." (0.0036) at 1:15 woke him, and he answered the next remark. The softest real talk to him that evening: 0.0088.
# (WEAK_NAME in ears.py)
_weak_at = -1e9              # when he was last called that weakly: then only a clear request counts as the question
SHOW_FLOOR = 0.4             # over a show, the request after "hey Rocky" is at least this loud, as a share of the call


async def look_at_tv(wait: float) -> bool:
    """Is the Apple TV on? Off or not known: he listens as always. An answer that takes longer than `wait` s counts from
    then on, and until then the last one does."""
    global _tv_look, _over_show
    if not appletv.wanted():
        _over_show = False
        return False

    async def ask() -> None:
        global _over_show
        _over_show = await asyncio.get_running_loop().run_in_executor(None, appletv.controller.awake) is True
    if _tv_look is None or _tv_look.done():
        _tv_look = asyncio.ensure_future(ask())
    await asyncio.wait({_tv_look}, timeout=wait)
    return _over_show


def lives_here(spoken_at: float | None) -> bool:
    """Whether that was said by someone who lives here, by the voice itself. Their real reply keeps him up like his name
    does (converse): a TV can't, and their talk to each other never gets that far (_meant)."""
    s = who.asker.current()
    return (spoken_at is not None and s is not None and s.started_at == spoken_at and bool(s.name)
            and s.how.startswith(("voice", "likely voice")) and s.name.lower() in {n for n, p in people.roster().items() if p["home"]})


def _in_view(start: float, end: float) -> tuple[int, int, int]:
    """Pictures looked at for faces in that time, those with a face, and those with one turned to him."""
    looks = [p for p in list(tracker.turned) if start <= p[0] <= end] if tracker is not None else []
    return len(looks), sum(p[1] for p in looks), sum(p[2] for p in looks)


def _view_log(start: float, end: float) -> str:
    """What _meant went by, in numbers: whether its limits are right shows only over real sentences."""
    looks = [p for p in list(tracker.turned) if start - 0.5 <= p[0] <= end + 0.5] if tracker is not None else []
    faces = [p[3] for p in looks if len(p) > 3 and p[3]]
    offs = sorted(min(f) for f in faces)
    return (f"{len(looks)} pictures, {sum(p[1] for p in looks)} with a face, {sum(p[2] for p in looks)} turned to him"
            + (f", at most {max(map(len, faces))} at once, squarest face off by {offs[len(offs) // 2]:.2f} (middle), "
               f"{offs[-1]:.2f} (most)" if faces else "") + f"; {end - start:.1f} s of talk")


SHOW_VOICE = 0.33            # over a show: as alike as this to someone from the home. TV talk is hardly ever over 0.28
AGAIN_EVERY_S = 60.0         # "Say again?" at most this often
_again_at = 0.0
_unsure = False              # what he's answering may be the show, or people talking to each other: thinking.PASS_NOTE
_doubts = 0                  # sentences in a row that counted over a show with neither his name nor a voice he knows


def _surely_home(started_at: float) -> bool:
    """Was that the voice of someone from the home, for sure?"""
    turn = voices.recognizer.turn(started_at, wait=0)
    return (turn is not None and turn.guess.name is not None and turn.guess.sure
            and turn.guess.name.lower() in {n for n, p in people.roster().items() if p["home"]})


def _meant_over_show(norm: str, started_at: float, ended_at: float, level: float) -> str:
    """The same while the Apple TV is on. A show talks all the time, and "replies" to him: it takes more than usual, and
    without his name or a voice he knows, only two sentences in a row, so a show can't keep a talk with him going."""
    if _SAYS_NAME.search(norm):
        return "his name, over the TV"
    if asks_sleep(norm, False) or asks_quiet(norm, False):
        return "go to sleep"          # (from anyone: if it was the show, he's only asleep)
    looks, faces, turned = _in_view(started_at - 0.5, ended_at + 0.5)
    recent, room = started_at < _reply_until, _background(started_at)
    heard_as = voices.recognizer.turn(started_at, wait=0)      # (known by now: it takes less time than the words)
    if heard_as is not None and (g := heard_as.guess).name and g.clear \
            and g.score >= (SHOW_VOICE if faces else voices.SURE) \
            and g.name.lower() in {n for n, p in people.roster().items() if p["home"]} \
            and (recent or (turned >= 2 and turned >= 0.25 * looks)):       # (else they may be talking to each other)
        return f"{'' if g.score >= voices.SURE else 'maybe '}a voice from the home, over the TV"
    if turned >= 3 and turned >= 0.6 * looks and level >= 1.2 * room and _doubts < 2:
        return "facing him, over the TV"
    if started_at < _asked_until and ended_at - started_at <= ANSWER_S and level >= max(0.5 * _caller_level, ANSWER_ROOM * room):
        return "a reply to his question, over the TV"
    if recent and faces and level >= max(0.6 * _caller_level, 2 * room) and _doubts < 1:
        return "a reply, over the TV"
    return ""


def _meant(norm: str, started_at: float, ended_at: float, level: float = 0.0) -> str:
    """Why a sentence without "hey Rocky" is for him, or "" if nothing says so: then it's people talking to each other,
    maybe in the next room. Their voices don't tell (it's the same people), nor does loudness (someone asking from
    across the room is no louder than the kitchen)."""
    if config.FOLLOW_UPS == "any" or ears is None or ears.source != "robot":
        return "anything counts"
    if _over_show:
        return _meant_over_show(norm, started_at, ended_at, level)
    if started_at < _call_until or started_at - _stopped_him_at < CALLED_S:     # (or just stopped him)
        return "just called"
    if _NAMED.fullmatch(norm) or asks_sleep(norm, False) or asks_quiet(norm, False):
        return "his name, or go to sleep"
    looks, _, turned = _in_view(started_at - 0.5, ended_at + 0.5)
    if not looks:
        return "he can't see"         # no camera: he can't be choosy
    if turned >= 2 and turned >= 0.4 * looks:
        return "facing him"
    return "a reply" if started_at < _reply_until and (started_at >= _spoke_from or _surely_home(started_at)) else ""


_HARD = ("anything counts", "he can't see", "just called", "his name, or go to sleep", "his name, over the TV",
         "go to sleep")


def _learned_meant(why: str, text: str, started_at: float, ended_at: float, level: float) -> str:
    """The same question put to the model learned from his own days (learning.for_him). The rule's answer stands
    unless that task is live (LEARN_LIVE), and always where the rule has a hard reason; either way the numbers and
    what comes of it are kept as an example. Never raises."""
    if why in _HARD or not learning.ENABLED:
        return why
    try:
        looks, faces, turned = _in_view(started_at - 0.5, ended_at + 0.5)
        room = _background(started_at)
        heard_as = voices.recognizer.turn(started_at, wait=0)
        g = heard_as.guess if heard_as is not None else voices.NO_GUESS
        home_voice = bool(g.name) and g.name.lower() in {n for n, p in people.roster().items() if p["home"]}
        x = {"pictures": looks, "with_face": faces, "turned": turned, "turned_share": turned / looks if looks else 0.0,
             "level_over_room": min(20.0, level / room) if room > 0 else 0.0,
             "level_over_call": min(5.0, level / _caller_level) if _caller_level > 0 else 0.0,
             "just_replied": float(started_at < _reply_until), "over_show": float(bool(_over_show)),
             "words": len(text.split()), "seconds": ended_at - started_at,
             "voice_score": float(g.score or 0.0), "voice_from_home": float(home_voice and bool(g.clear)),
             "asks_something": float(bool(clear_request(text)))}
    except Exception as e:
        print(f"  (learning: for_him: {type(e).__name__}; going by the rule)")
        return why
    decided, _ = learning.for_him.watch(x, bool(why))
    if decided == bool(why):
        return why
    print(f"  (the learned model says {'it is for him' if decided else 'it is not for him'}; the rule said "
          f"{'yes: ' + why if why else 'no'})")
    return ("maybe for him, learned" + (", over the TV" if _over_show else "")) if decided else ""


def may_ask_on() -> bool:
    """Whether a question at the end of this answer opens the window for its answer (ASKED_S). Not for ever: people talking to
    each other right after his answer would keep him going with every "question?" of his."""
    return not _guessing or (_replies <= 2 and not _unsure)


def _not_for_him() -> None:
    """People are talking to each other. With nobody in view he goes back to sleep soon."""
    global awake_until
    print("(heard talk that doesn't seem to be for him: dropped, its words not kept)")
    now = time.time()
    if not (_in_view(now - 5, now)[1] or watcher.active or now < drawing_until
            or (dancer is not None and dancer.dancing) or (finder is not None and finder.active)
            or (tracker is not None and not tracker.judging)):       # (the people watching his neck trials talk)
        awake_until = min(awake_until, now + config.UNSEEN_S)


async def _next_heard(longest: float = 30.0, quiet: float = 4.0, first: float | None = None) -> tuple[str, float, float, float, float] | None:
    """Wait for the rest of an interrupted question. Keeps waiting while the
    ears still hear speech nearby; gives up after a few quiet seconds, or as soon as it's clear that whoever talks now isn't
    the one whose question began at `first`."""
    global _waiting_for_rest
    started = time.monotonic()
    _waiting_for_rest = True      # (the "!" on his face: go on)
    try:
        while True:
            try:
                item = await asyncio.wait_for(heard.get(), timeout=0.5)
                if not _dropped_as_faraway(item, strip_wake_word(item[0])[0] or bool(addressed(item[0])[0]) or item[1] == _named_turn):
                    return item
            except asyncio.TimeoutError:
                waited = time.monotonic() - started
                hearing = ears is not None and ears.talking
                if (not hearing and waited >= quiet) or waited >= longest:
                    return None
                if hearing and first is not None and isinstance(ears, Ears) and _someone_else(first, ears.talking_since, so_far=True):
                    print("  (that's someone else talking)")
                    return None
    finally:
        _waiting_for_rest = False


def look_for_talker(called: bool, question: str = "") -> bool:
    """Someone is talking to him: turn to them (finder.py), unless they're asking about what he sees now, or he was
    told where to look. True if his head is on its way, or on someone already."""
    if finder is None or not config.FACE_TALKER or cooling.active or held() or (question and wants_camera(question)):
        return False
    if finder.facing():
        return True
    finder.spoken_to(called)
    return finder.active


OTHER_S = 60.0       # this long after a search "that's not me" is about it


async def places_loop() -> None:
    """Keeps where he sees people, and in time forgets those whose face he has forgotten."""
    while True:
        await asyncio.sleep(1.0)
        if finder is None:
            continue
        try:
            if people.recognizer.ready and people.recognizer.gallery is not None:
                finder.memory.only(list(people.recognizer.gallery.names))
            await finder.notice()
        except Exception as e:           # a nice-to-have: never take the brain down
            print(f"(places: {e})")
            await asyncio.sleep(60)


def _may_look_round() -> bool:
    return (robot_socket is not None and time.time() < awake_until and not watcher.active and not focus.active
            and not cooling.active
            and not head_off() and not first_hello.armed and not first_hello.delivering
            and not (dancer is not None and dancer.dancing))


async def say_found(how: str, name: str, later: bool = False, who: str | None = None) -> None:
    """He was asked to look at them, and did what he could. later: he'll look for them whenever they talk."""
    line, face = find_line("later" if later and how not in ("found", "someone", "far") else how, name, who)
    print(f"{config.ROBOT_NAME} [{face}]: {line}")
    await send_to_robot({"type": "emotion", "name": face})
    await say(line)


async def voice_loop() -> None:
    """Turns what the ears hear into conversations. A bug in one turn must
    not kill the loop (then nothing you say would get through), so each turn
    is guarded."""
    global _answering, _guessing
    while True:
        item = await heard.get()
        _answering = True
        try:
            await _handle_heard(item)
        except Exception as e:
            import traceback
            traceback.print_exc()
            print(f"(voice loop error, ignoring that turn: {e})")
        finally:
            _answering = _guessing = False


def put_right(question: str) -> str:
    """Short requests for the TV or a light that the speech recognizer wrote down as something else."""
    return devices.heard(appletv.heard(question))


async def _handle_heard(item: tuple[str, float, float, float, float]) -> None:
    global awake_until, _called_at, _music_down_until, _guessing, _in_talk, _checking_until, _checks, _doubts, _unsure, _weak_at, _replies
    global _answer_turn, _asked_until
    global _last_said, _last_question, _corrected_turn
    _guessing = _in_talk = _unsure = False
    text, started_at, ended_at, heard_at, level = item
    opener.sound(ended_at)   # people are talking, to him or not
    woke, question = strip_wake_word(text)
    question = put_right(question)
    if not woke and told_to_others(text):
        print("(his name, but told to someone else: dropped, its words not kept)")
        return
    if not woke and started_at == _named_turn:
        woke = True     # the ears caught his name in it, though the whole of it reads differently
    how, weak = "", False
    if not woke and not (home.controller.wanted() and home.calls_him(normalize(text))):
        # "Rocky, ..." without the "hey": anyone's, asleep or awake
        how, rest = addressed(text)
        weak = level < WEAK_NAME and ears is not None and ears.source == "robot"
        if how == "begins" or (how == "ends" and not await look_at_tv(0.5)):    # ("Come on, Rocky!" may be the film)
            woke, question = True, put_right(rest)
        elif how == "after":        # "Pause the TV. Rocky." is a call. "I'm Alex. Rocky.", faint or from a show: not enough to wake him
            asks = clear_request(text)
            if asks or started_at < awake_until or not (weak or await look_at_tv(0.5)):
                woke, question = True, put_right(text) if asks else ""
    if not woke and home.controller.wanted() and home.calls_him(normalize(text)):
        woke = True     # "Rocky, I'm home", without the "hey"
    if started_at >= awake_until and woke:
        print(f"  (began with his name: yes, {'without' if how else 'with'} the hey)")
    if (not woke and (almost_his_name(text) or (_in_check(started_at) and like_his_name(text)))
            and isinstance(ears, Ears) and ears.talk(started_at)[0] <= CALL_S and not await look_at_tv(0.5)):
        woke, question = True, ""
        print("  (written down as something else, but it sounds like \"hey Rocky\")")
    if woke and started_at >= awake_until and started_at != _named_turn and isinstance(ears, Ears) and ears.name_in_doubt(started_at):
        woke = False
        print(f"  (his name, but faint ({level:.4f}), and not there on a second look: not waking)")
        study.day.missed("faint_name")
    # (over a show, how loud it has to be is up to _meant_over_show)
    if _dropped_as_faraway(item, woke or _over_show
                           or (started_at < awake_until and _NAMED.fullmatch(normalize(text)) is not None)):
        if started_at < awake_until:
            watcher.heard()   # ("the water is boiling!" - "coming!" from the kitchen still stops his reminders)
        return
    if first_hello.during(started_at):
        print(f"(heard during the first hello, not answering: {text})")
        return
    if lesson.active:
        await voice_lesson(normalize(text), started_at)
        return
    if phrase_lesson.active:
        if await look_at_tv(0.5) and not woke and level < GOES_ON_LEVEL * _caller_level:
            print(f"(heard the TV, likely: {level:.4f} loud, the call was {_caller_level:.4f}. Not learned)")
            return
        if phrase_lesson.phrase == "good night" or not asks_sleep(question or text, woke):
            await phrase_heard(text)
            return
        phrase_lesson.end()      # ("Rocky, go to sleep")
    if focus.active:
        # A focus session: he answers nothing (talk to people, or to yourself), only "hey Rocky, stop focus".
        if woke and any(p in normalize(question) for p in config.FOCUS_STOP_PHRASES):
            print(f"{config.HUMAN_NAME}: {text}")
            note = focus.note("stopped")
            focus.stop()
            await converse(note, interruptible=False)
        else:
            print(f"(focus mode, not answering: {text})")
        return
    # Judge the follow-up window by when you STARTED talking, not by when
    # the transcript arrived — long sentences shouldn't time out.
    if not woke and started_at >= awake_until:
        print(f"(heard, ignoring: {text})")
        print(f"  (began with his name: no; has it somewhere: {'yes' if _SAYS_NAME.search(normalize(text)) else 'no'})")
        await _maybe_a_call(text, started_at, level)
        return
    # "Hey Rocky." and then the rest often arrive as two sentences: just called counts as called.
    called = woke or started_at - _called_at < CALLED_S
    if woke:
        _weak_at = ended_at if how == "begins" and weak and not question and started_at >= awake_until else -1e9
    elif started_at - _weak_at < CALLED_S and not clear_request(text):
        print("(his name was faint, and this doesn't ask for anything: still listening)")
        return
    show = await look_at_tv(0.5 if woke else 2.5)
    if show and called and not woke and level < SHOW_FLOOR * _caller_level \
            and not _meant_over_show(normalize(text), started_at, ended_at, level):      # (softer now that he faces them)
        print(f"(heard the TV, likely: {level:.4f} loud, the call was {_caller_level:.4f}. Still listening for your question)")
        return
    if await _music_talking(woke, called):
        print("(heard words over the music without his name: ignored)")
        await _maybe_a_call(text, started_at, level)
        return
    if called and _just_his_name(question):
        question = ""
        if not woke:     # "um..." after his name: the question is still to come
            print("(nothing asked yet: still listening for your question)")
            return
    told = who_answer(normalize(question), started_at)       # "Alex.", to his "who is asking?"
    if told is not None:
        study.day.missed("unknown_face")    # he had to ask who it was: he hadn't known them by face or voice
    answer, why = opener.answers(started_at) or told is not None, ""    # to what he started himself: as good as his name
    learning.for_him.current = None                 # (with his name it isn't his own call: nothing to learn)
    if woke:
        learning.for_him.called()                   # what he let pass just before was for him after all
    if not (called or answer or game.playing):
        why = _learned_meant(_meant(normalize(text), started_at, ended_at, level), text, started_at, ended_at, level)
        if not why:
            if not show:
                watcher.heard()   # ("the water is boiling!" - "coming!" stops his reminders, whoever it was for)
            print(f"  (nothing says it's for him: {_view_log(started_at, ended_at)})")
            _not_for_him()
            _missed_answer(started_at)
            await _maybe_a_call(text, started_at, level)
            return
        print(f"  (without his name: {why}; {_view_log(started_at, ended_at)})")
        _guessing = why.startswith("a reply")
        _replies = _replies + 1 if _guessing else 0
        if why.startswith("a reply to his question"):
            _answer_turn, _asked_until = started_at, 0.0         # (one answer to a question)
        _doubts = _doubts + 1 if why.startswith(("a reply", "facing")) else 0
        # (the Apple TV isn't the only thing that talks: the same without it)
        _unsure = why.startswith(("a reply", "facing", "maybe", "he can't see")) and not _surely_home(started_at)
        _in_talk = why not in ("anything counts", "he can't see")
    elif called and not woke:       # after his name alone: the question, or whatever else was said then
        _replies = 0
        _unsure = not _surely_home(started_at) and not (home.about_home(normalize(question)) or devices.about_one(normalize(question)))
    searching = stop_search()
    await _question_first()
    print(f"{config.HUMAN_NAME}: {text}")
    if question and (meant := corrected(question, started_at)):
        question = text = put_right(meant)
        _unsure, _corrected_turn = False, started_at
    if question:
        _last_question = question, started_at
    eyes.last_heard = text
    watcher.heard()   # your answer to "the water is boiling!": no more reminders
    # Only his name keeps him listening for longer (and the voice of someone who lives here: converse). Anything else he
    # hears in that time he answers, but it doesn't buy more: a TV used to keep him up, and answering it, for as long as it was on.
    if called or answer or game.playing:
        awake_until = max(awake_until, time.time() + config.AWAKE_SECONDS)
    if called:
        _checking_until, _checks = 0.0, 0
    if woke:
        _doubts = _replies = 0
        background = _background(started_at)
        _called(level, background)
        if _crowd_floor:
            print(f"  (called over other sound: level {level:.4f}, background {background:.4f}; without his name, "
                  f"only talk over {_crowd_floor:.4f} counts)")
        asyncio.ensure_future(music_down())
    if told:
        if (waiting := await who_answered(told, started_at)) is None:
            print(f"{config.ROBOT_NAME} [skeptical]: {home.LINES['who no']}")
            await send_to_robot({"type": "emotion", "name": "skeptical"})
            await say(home.LINES["who no"])
            return
        print(f"  (so that's who asked for: {waiting})")
        question = text = eyes.last_heard = waiting
        _unsure = False
    norm = normalize(text)
    opener.heard(time.time(), by_name=woke)
    if woke and not question:
        _called_at = ended_at
    if what := first_hello.asked(normalize(question), called):
        await first_hello_asked(what)
        return
    if await update_talk(normalize(question), called, started_at):
        return
    if await voice_talk(normalize(question), called, started_at) or await phrase_talk(normalize(question), started_at):
        return
    for on, phrases in ((False, config.OPENERS_OFF_PHRASES), (True, config.OPENERS_ON_PHRASES)):
        if any(p in norm for p in phrases):
            await set_openers(on)
            return
    if any(p in norm for p in config.HUSH_PHRASES):
        opener.hush(time.time())
    lines = personality.LINES
    if not watcher.active and not game.playing and asks_quiet(question or text, True):    # (it was for him: _meant)
        # Or that it was the TV, or "never mind". Not one word more, not even "okay". His name brings him back.
        awake_until = 0.0
        print("  (told to be quiet: asleep without a word)")
        online.controller.hush()             # (nor what he was looking up)
        await fall_asleep()
        awake_until = 0.0
        return
    if (watcher.active or watcher.reminding) and any(p in norm for p in config.WATCH_STOP_PHRASES) \
            and not any(p in norm for p in config.TRACK_ON_PHRASES):
        # "stop watching" is face tracking's too (TRACK_OFF_PHRASES): while he watches something, it means that.
        if woke:
            await wake_up()
        event = watcher.event
        watcher.stop()
        await converse(f"({config.HUMAN_NAME} asked you to stop watching for {event}, so you have stopped. Say so in "
                       "one short line, in character. Use no abilities.)", interruptible=False)
        return
    if await asked_to_turn(question, woke):
        return
    if any(p in norm for p in config.FACE_TALKER_ON_PHRASES) and not any(p in norm for p in config.TRACK_OFF_PHRASES):
        if woke:
            await wake_up()
        await set_face_talker(True)
        start_search(later=True)
        return
    follow = any(p in norm for p in config.TRACK_ON_PHRASES) and not any(p in norm for p in config.TRACK_OFF_PHRASES)
    if follow or re.fullmatch(config.FIND_ME, normalize(question)):
        if woke:
            await wake_up()
        await send_to_robot({"type": "emotion", "name": "curious"})
        start_search(follow)
        return
    if tracker is not None and re.fullmatch(config.THAT_IS_TV, normalize(question)):
        if woke:
            await wake_up()
        faces_now = tracker.view.faces
        shown = max(faces_now, key=lambda f: f.box[2] * f.box[3]) if faces_now else None
        pan, tilt = (shown.pan, shown.tilt) if shown else (tracker.motion["pan"].head, tracker.motion["tilt"].head)
        tracker.screens.told(pan, tilt, time.time())
        tracker.last_spot = None
        print(f"(told that there's a TV at pan {pan:.0f}, tilt {tilt:.0f}: nobody on it counts)")
        start_search()
        return
    if re.fullmatch(config.FIND_OTHER, normalize(question)) or (
            finder is not None and time.time() - finder.ended_at < OTHER_S
            and re.fullmatch(config.FIND_OTHER_AFTER, normalize(question))):
        if woke:
            await wake_up()
        await send_to_robot({"type": "emotion", "name": "curious"})
        start_search(other=True)
        return
    asked = re.fullmatch(config.FIND_WHO, normalize(question))
    if asked and (named := wanted_person(asked["who"])):
        if woke:
            await wake_up()
        await send_to_robot({"type": "emotion", "name": "curious"})
        start_search(who=named)
        return
    if any(p in norm for p in config.TRACK_OFF_PHRASES):
        if config.FACE_TALKER:
            await set_face_talker(False)
        let_go()                 # ("look at me" keeps him on them with that switched off, too)
        await set_tracking(False)
        print(f"{config.ROBOT_NAME} [neutral]: {lines['track_off']}")
        await send_to_robot({"type": "emotion", "name": "neutral"})
        await say(lines["track_off"])
        return
    if asks_sleep(question or text, called or _SAYS_NAME.search(norm) is not None):
        # "Rocky, sleep": goodnight line, sleepy face, and only "hey Rocky"
        # wakes him. No brain call.
        awake_until = 0.0
        online.controller.hush()
        opener.hush(time.time(), math.inf)   # quiet until someone says his name
        print(f"{config.ROBOT_NAME} [sleepy]: {lines['sleep']}")
        if tracker is not None and tracker.enabled:
            await set_tracking(False)   # stop following now, not after the goodnight line
        await send_to_robot({"type": "emotion", "name": "sleepy"})
        line = lines["sleep"]
        # (his name, a pause, then "good night" is one sentence to whoever says it)
        if called and home.controller.wanted() and home.good_night(normalize(question)):
            line = await home_good_night(started_at, normalize(question))
            print(f"{config.ROBOT_NAME} [sleepy]: {line}")
        await say(line)
        await fall_asleep()
        awake_until = 0.0  # say() doesn't touch it, but be explicit
        return
    if cooling.active and cooling.urgent and not (home.about_home(normalize(question))
                                                  or devices.about_one(normalize(question))):
        # Close to his limit: no answer worth more heat, except for the house (heat or lights to be switched off).
        print(f"{config.ROBOT_NAME} [sleepy]: {personality.COOL_LINES['too hot']}")
        awake_until = 0.0
        await say(personality.COOL_LINES["too hot"])
        return
    if woke:
        # Heard his name: eyes open, head back to eye level. Not when he was told where to look (head_held) or is
        # watching something: "hey Rocky, tell me when this pot boils" mustn't lift his eyes off the pot.
        await wake_up()
        await send_to_robot({"type": "emotion", "name": "surprised"})
        if not look_for_talker(True, question) and (tracker is None or not tracker.tracking) and not head_held \
                and not watcher.active:
            await send_to_robot({"type": "tilt", "deg": 0})
            if tracker is not None:
                tracker.note_pose(tilt=0)
    else:
        look_for_talker(False, question)
    if woke and not question:
        # Just "hey Rocky" — wait for the actual question. Without a word: he can't hear while he talks, so a spoken
        # "Question?" here swallowed the start of yours. His wide-open eyes and raised head say he's listening.
        _expect_question()
        print(f"({config.ROBOT_NAME} is listening for your question)")
        return
    if (searching or (_stopped_him_at and started_at < _stopped_him_at + 3)) and _JUST_STOP.fullmatch(normalize(question)):
        await send_to_robot({"type": "emotion", "name": "neutral"})
        return           # they only wanted him quiet: he is
    _called_at = 0.0     # that was the question: the next thing said without his name is a follow-up
    try:
        # (over a show he stays with them too: _doubts ends that if it was the show)
        stay = why.endswith("over the TV") and not _guessing
        if called:
            await home_look_first(question, started_at)
        # (a guess that it was for him doesn't take in more of the same talk)
        _last_said = None if _guessing else (ended_at, _more_level(level, started_at))
        await _answer(question, ended_at, heard_at, started_at, called or answer or game.playing or stay)
    finally:
        _last_said = None
        # the music: back at once if it was about the music, else after time for a follow-up
        about_music = time.monotonic() - music.controller.used_at < time.time() - heard_at
        _music_down_until = time.time() + (1.0 if about_music else MUSIC_DOWN_S)


async def _answer(question: str, ended_at: float, heard_at: float, started_at: float, named: bool) -> None:
    global awake_until, _unsure, _last_said
    asked_at = first = started_at
    asked_end, joins = ended_at, 0
    if unfinished := _UNFINISHED.search(normalize(question)) is not None:
        print("  (that isn't the whole of it: waiting for the rest)")
    finished = not unfinished and await converse(question, ended_at, heard_at, keep_up=named, spoken_at=started_at)
    while not finished:
        # He was cut off while thinking: wait for the rest of the sentence
        # and answer the whole thing once.
        item = await _next_heard(JOIN_WAIT_SHOW_S if _over_show else 30.0, 2.0 if unfinished else 4.0, first)
        unfinished = False
        if item is None:
            print("  (didn't catch the rest — answering what I heard)")
            _last_said = None
            # (in a room full of people someone is always talking)
            finished = await converse(question, keep_up=named, spoken_at=asked_at, hold_off=False)
            continue
        text, started_at, ended_at, heard_at, level = item
        more_of_it = _last_said is not None and 0 <= started_at - _last_said[0] < GOES_ON_S and level >= GOES_ON_LEVEL * _last_said[1] \
            and not _someone_else(first, started_at)
        joins += 1
        # (as loud as the first part: else a show could take over, each sentence measured by the one before)
        _last_said = (ended_at, _last_said[1]) if _last_said and joins < (JOINS_SHOW if _over_show else JOINS) else None
        again, more = strip_wake_word(text)
        if not again and addressed(text)[0] == "begins":
            again, more = True, addressed(text)[1]
        again = again or started_at == _named_turn
        if not (again or more_of_it or game.playing) and (
                _someone_else(first, started_at) or not _meant(normalize(text), started_at, ended_at, level)):
            # Others talking while he was thinking: he answers what he was asked, and they can't cut that off again.
            print("(heard talk that doesn't seem to be for him: dropped, its words not kept)")
            finished = await converse(question, keep_up=named, spoken_at=asked_at, hold_off=False)
            continue
        asked_at = started_at
        if asks_sleep(text, again) or asks_quiet(text, again):
            await _handle_heard(item)   # "no, go to sleep": that, not one long question with it at the end
            return
        if again:
            named, _unsure = True, False
            _called(level, _background(started_at))
        print(f"{config.HUMAN_NAME}: {text}")
        question = f"{question} {more}".strip()
        eyes.last_heard = question
        if named:
            awake_until = max(awake_until, time.time() + config.AWAKE_SECONDS)
        # (four times in a row, 20 s in all, a lively room kept him from answering: Jan 1 2027)
        last = not _over_show and joins >= 2 and ended_at - asked_end >= JOIN_LAST_S
        finished = await converse(question, ended_at, heard_at, keep_up=named, spoken_at=started_at, hold_off=not last)


async def console_loop() -> None:
    loop = asyncio.get_running_loop()
    while True:
        line = await loop.run_in_executor(None, sys.stdin.readline)
        if not line:  # EOF
            break
        if not await handle_console_line(line):
            break


async def main() -> None:
    print(f"{config.ROBOT_NAME} brain server — model {config.MODEL}")
    print(f"listening for the robot on ws://0.0.0.0:{config.PORT}")
    eyes.state_provider = console_state
    eyes.command_handler = console_command
    eyes.serve(config.LIVE_VIEW_PORT, config.LIVE_VIEW_BIND)
    print(f"live view + controls: http://localhost:{config.LIVE_VIEW_PORT}/  (this computer only; the launcher's "
          f"dashboard on :8766 adds settings and a Start button)")
    if not os.environ.get("ROBOT_TOKEN"):
        print("WARNING: ROBOT_TOKEN is not set in server/.env — the robot will be refused")
    global tracker, brain, main_loop, perception, body, dancer, finder
    apply_settings(settings.load())
    loop = asyncio.get_running_loop()
    main_loop = loop
    if memory.ENABLED:
        memory.store.load()
        memory.store.seed(people.roster(), first_meetings())   # you, the household and family; who he has met
        print(f"long memory ({memory.MODE}): {len(memory.store.notes)} notes, {len(memory.store.summaries)} summaries")
    if habits.ENABLED:
        habits.store.load()
        memory.ability.stop_offering = lambda what, who: [habits.store.describe(r) for r in
                                                         habits.store.mute_like(what, who)]
        print(f"habits: {len(habits.store.events)} things logged, {len(habits.store.routines())} routines")
    if memory.ENABLED:
        knowing.ability.load()
        memory.ability.forgot_person = forgot_person
    if learning.ENABLED:
        learning.load()
        context.load()      # the picture of the home right now (context.py): what searches taught him about places
        # (the Apple TV as it was last asked: never a new question from here, that can take seconds)
        context.sources["tv"] = lambda: (getattr(appletv.controller, "_awake", None) or (0, None))[1]
    if study.ENABLED:
        study.study.load()
        print(f"nightly study: {len(study.study.lessons)} lessons, {len(study.study.heard_as)} misheard words")
    brain = RobotBrain(
        habits.recorder.wrap(ABILITIES) if habits.ENABLED else ABILITIES, quick=computer.QUICK | music.QUICK | appletv.QUICK,
        extra_tools=lambda: [weather.tool(), days.TOOL] + music.tools() + appletv.tools() + home.tools() + devices.tools() \
            + online.tools() + music.beside(computer.tools(computer.controller, online.available())) + (
            [focus_mode.TOOL, watch_mode.TOOL] if decisions.available() else []) + (
            [people.TOOL] if people.recognizer.enabled else []) + (   # both need the Decisions API
            [memory.TOOL, knowing.TOOL] if memory.ENABLED else []),
        # Pictionary: he never names the drawing up now, and says nothing before checking a guess (he'd guess the
        # result, or the answer)
        unsayable=lambda sentence: game.playing and pictionary.names(game.secret, sentence),
        # (nor beside what has its own line)
        wordless=lambda: {"pictionary"} if game.playing else (
            {"home", "home_device"} if devices.controller.wanted() and (
                home.about_home(n := normalize(eyes.last_heard or "")) or devices.about_one(n)) else set()) | (
            {"go_online"} if online.may_need(eyes.last_heard or "") else set()),
        extra_prompt=lambda: first_hello.persona() + memory.store.prompt(memory.context)
        + ("" if cooling.active else wants_to_ask())
        + study.study.prompt() + habits.store.prompt(memory.context) + ("" if cooling.active else speak_mind())
        + cooling.prompt())
    if learning.ENABLED:
        brain.seconds_limit = learning.length.limit      # how long an answer may take to say, learned (learning.py)
    tracker = Tracker(eyes, lambda p, t, on: loop.call_soon_threadsafe(head_moves.put_nowait, (p, t, on)))
    tracker.tilt_locked = current_settings["rocky"]["tilt_locked"]
    tracker.on_tilt_lock = lambda: asyncio.run_coroutine_threadsafe(tilt_lock(True), loop)
    body = Body(send_to_robot, tracker)
    tracker.needed = lambda: watcher.active
    tracker.free = lambda: robot_socket is not None and not finder.active    # (he follows them while he talks, too)
    tracker.quiet = lambda: ears is not None and ears.hearing                 # (the servos hum)
    tracker.bodies = bodies.bodies.people
    tracker.screens.find = bodies.bodies.look
    finder = Finder(tracker, send_to_robot)
    finder.memory = Places(places.FILE)
    finder.hold = lambda: body.hold(looked=False)   # (once he's found them, his head moves with what he says)
    finder.allowed = _may_look_round
    finder.speaker = voices.recognizer.speaking   # whose voice it is, once they've had him learn it
    finder.knows = lambda: people.recognizer.ready and bool(people.recognizer.gallery.names)
    finder.hot = lambda: camera_pace.hot or cooling.warm
    finder.listening = lambda: ears is not None and ears.hearing
    finder.started = lambda: send_camera_rate(only_if_changed=True)
    finder.scores = context.scores          # which direction is likelier right now (context.py)
    finder.searched = context.searched      # ... learned from how each search ended
    dancer = Dancer(send_to_robot, tracker)
    dancer.ready = lambda: not thinking and not speaking_now()
    dancer.before = _before_dancing
    body.allowed = lambda: (robot_socket is not None and time.time() < awake_until and not tracker.enabled
                            and not head_off() and not cooling.active
                            and current_emotion != "sleepy" and not dancer.dancing
                            and not watcher.active)   # watching: his eyes stay on it
    body.why = lambda: ("the robot isn't connected" if robot_socket is None else "asleep" if time.time() >= awake_until
                        else "following a face (track me)" if tracker.enabled else "sleepy face"
                        if current_emotion == "sleepy" else "dancing" if dancer.dancing else "watching something"
                        if watcher.active else "the head is switched off" if head_off() else "")
    body.hot = lambda: camera_pace.hot or cooling.warm
    body.listening = lambda: ears is not None and ears.hearing
    eyes.has_annotator = True
    perception = Perception(eyes, lambda name: asyncio.run_coroutine_threadsafe(gesture_seen(name), loop))
    perception.awake = lambda: time.time() < awake_until
    perception.heads = lambda: tracker.seen_faces
    perception.on_screen = lambda img, x, y: tracker.screens.point(
        img, x, y, (tracker.motion["pan"].head, tracker.motion["tilt"].head))
    perception.talking = lambda: talking_reply is not None and talking_reply.interruptible
    perception.paused = lambda: ((ears is not None and ears.transcribing)
                                 or (body.moving() and not perception.talking())   # (moving: blur, fake waves)
                                 or time.time() < roam_moving_until or dancer.dancing)
    perception.wants_gaze = lambda: opener_allowed() and not (opener.opening or thinking or speaking_now())
    perception.on_gaze = on_gaze
    perception.enabled = config.PERCEPTION
    tracker.perception = perception   # its boxes go on the live view
    tracker.closer.enabled = config.CLOSER_LOOKS
    tracker.closer.budget = closer_look_budget
    tracker.closer.ask, tracker.closer.allowed = ask_closer_look, closer_look_allowed
    # a face he looked at more than once without a name, and then knew: a miss, for the night's study (a number only)
    tracker.closer.missed = lambda: study.day.missed("unknown_face")
    people.recognizer.placed, people.recognizer.sides = tracker.closer.names, tracker.sides
    tracker.people = people.recognizer   # who each face is: notes for the model, names on the live view
    people.recognizer.on_arrival = lambda name: asyncio.run_coroutine_threadsafe(person_arrived(name), loop)
    people.recognizer.on_look = first_hello.look if first_hello.name else None
    people.recognizer.hides = first_hello.hides
    people.recognizer.start()
    voices.recognizer.start()
    music.controller.start()
    appletv.controller.start()
    home.controller.resume()
    devices.controller.warm()
    arrival.start()
    focus.frame = eyes.latest
    focus.busy = focus_busy
    focus.react = focus_react
    watcher.frame = eyes.latest
    watcher.busy = lambda: focus_busy() or body.moving()
    watcher.listening = lambda: ears is not None and ears.hearing
    watcher.aim = watch_aim
    watcher.react = watch_react
    online.controller.load()
    online.controller.question.busy = lambda: focus_busy() or (ears is not None and (ears.hearing or ears.transcribing))
    online.controller.tell = lambda note: asyncio.run_coroutine_threadsafe(online_found(note), loop)
    perception.start()
    tracker.start()
    print("face tracking:", "on" if config.TRACKING else f"off — say \"{config.ROBOT_NAME}, track me\" or type `track on`")
    print("type `ask <question>` to talk to the brain right now\n")
    # The robot's WebSocket library always sends "Origin: file://"; a browser always sends its page's origin.
    # Accepting only that (or none) keeps web pages from connecting and posing as the robot.
    async with websockets.serve(handle_robot, "0.0.0.0", config.PORT, max_size=1024 * 1024,  # snapshots ~40-300 KB
                                origins=["file://", None]):
        voice_task = asyncio.create_task(voice_loop())
        doze_task = asyncio.create_task(doze_loop())
        mark_task = asyncio.create_task(mark_loop())
        cool_task = asyncio.create_task(cool_loop())
        head_task = asyncio.create_task(head_loop())
        rate_task = asyncio.create_task(camera_rate_loop())
        mic_task = asyncio.create_task(mic_watch())
        opener_task = asyncio.create_task(opener_loop())
        music_task = asyncio.create_task(music_loop())
        loudness_task = asyncio.create_task(loudness_loop())
        places_task = asyncio.create_task(places_loop())
        hello_task = asyncio.create_task(first_hello_loop()) if first_hello.name else None
        memory_task = asyncio.create_task(memory_loop()) if memory.SUMMARIES else None   # not with MEMORY=asked
        study_task = asyncio.create_task(study_loop()) if study.ENABLED else None
        if config.LISTEN_ON_START:
            await start_listening()
        try:
            await console_loop()
        finally:
            voice_task.cancel()
            doze_task.cancel()
            mark_task.cancel()
            cool_task.cancel()
            head_task.cancel()
            rate_task.cancel()
            mic_task.cancel()
            opener_task.cancel()
            music_task.cancel()
            loudness_task.cancel()
            places_task.cancel()
            await asyncio.get_running_loop().run_in_executor(None, music.controller.unhush)
            if hello_task is not None:
                hello_task.cancel()
            if memory_task is not None:
                memory_task.cancel()
            if study_task is not None:
                study_task.cancel()
            if ears is not None:
                stop_listening()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
