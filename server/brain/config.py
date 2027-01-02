"""Central knobs for the desk-robot brain."""

import os
import re
from pathlib import Path

# ── Secrets ──────────────────────────────────────────────────────────────────
# API keys live in server/.env (git-ignored; see .env.example), one KEY=VALUE
# per line. Anything already exported in the shell wins over the file.
_ENV_FILE = Path(__file__).resolve().parent.parent / ".env"
if _ENV_FILE.is_file():
    for _line in _ENV_FILE.read_text().splitlines():
        _line = _line.strip()
        if not _line or _line.startswith("#") or "=" not in _line:
            continue
        _k, _v = _line.split("=", 1)
        _v = _v.strip().strip("'\"")
        if _v:  # a blank line in .env means "not set", not "set to nothing"
            os.environ.setdefault(_k.strip(), _v)

from . import settings as _settings
from . import characters as _characters

# Who he is: Rocky (built in, personality.py), or a character made in the dashboard's Personalities tab
# (server/characters/<id>.json), which brings its own name, voice and wake words (they replace Rocky's below).
# Read once at start: switching characters restarts the brain.
CHARACTER_ID, CHARACTER = _characters.active(_settings.load()["character"]["id"])

# The robot's name — the wake word is "hey <name>".
ROBOT_NAME = CHARACTER["name"] if CHARACTER else "Rocky"

# Your name — Rocky calls you this. Set it in the dashboard (Settings > Rocky; saved in server/settings.json), or as
# HUMAN_NAME in server/.env; "friend" until you do. Read once at start: the character prompt is built from it.
HUMAN_NAME = _settings.load()["rocky"]["human_name"] or os.environ.get("HUMAN_NAME", "friend")

# Other people who live with you (comma-separated, e.g. "Sandra"), as HOUSEHOLD in server/.env. Rocky treats them as
# crew he knows by name, not as guests. He asks when it matters who is talking and he can't tell.
# Each name can say who they are in brackets: "Sandra (wife)".
HOUSEHOLD_RAW = os.environ.get("HOUSEHOLD", "")
HOUSEHOLD = [re.sub(r"\s*\(.*", "", n).strip() for n in re.split(r",(?![^()]*\))", HOUSEHOLD_RAW) if n.strip()]
# Family who don't live with you, same way: "Walter (dad), Nora (mom)". Rocky knows them by name (and, with
# photos in server/people/, by face: brain/people.py).
FAMILY_RAW = os.environ.get("FAMILY", "")

# Face recognition (brain/people.py): who's in view, from photos in server/people/<name>/. All on this computer.
# FACE_RECOGNITION=off in server/.env turns it off. Rocky greets someone he knows by name when they show up after
# GREET_AFTER_S away (only while he's awake and not busy).
# FACE_MODEL=sface goes back to the smaller face model (people.py).
FACE_RECOGNITION = os.environ.get("FACE_RECOGNITION", "on").strip().lower() not in ("off", "0", "false", "no")
FACE_MODEL = os.environ.get("FACE_MODEL", "").strip().lower()
GREET_AFTER_S = 30 * 60
# The first hello (brain/first_hello.py): FIRST_HELLO=<name> in server/.env gives that person (their folder's name in
# server/people/) one special greeting, once, when you say you're ready. FIRST_HELLO_SCRIPT picks the words.
FIRST_HELLO = os.environ.get("FIRST_HELLO", "").strip()
FIRST_HELLO_SCRIPT = os.environ.get("FIRST_HELLO_SCRIPT", "eyes").strip().lower()
# He's a gift for them: what for ("Christmas"). He learns that only once the first hello has happened.
FIRST_HELLO_GIFT = os.environ.get("FIRST_HELLO_GIFT", "").strip()
FIRST_HELLO_MINUTES = 60    # how long he watches for them once you've said so
FIRST_HELLO_FPS = 2         # pictures a second meanwhile: he's asleep, so he stays cool
FIRST_HELLO_SIZE = "vga"    # bigger pictures than the everyday stream: he knows a face from about twice as far
# Rocky keeps learning faces: now and then, when he's sure who he's looking at, he saves that camera picture to their
# folder (server/people/<name>/auto-*.jpg, the newest 20 kept), so he keeps up with haircuts, glasses and light.
# LEARN_FACES=off in server/.env turns it off.
LEARN_FACES = os.environ.get("LEARN_FACES", "on").strip().lower() not in ("off", "0", "false", "no")

# A face he can't place (across the room it's only some 30 pixels) gets a sharp still, now and then, to tell who it is
# (brain/closer.py). CLOSER_LOOKS=off in server/.env turns it off.
CLOSER_LOOKS_A_MINUTE = ((65.0, 3), (70.0, 1))    # below this chip temperature, that many; above, none
CLOSER_LOOKS = os.environ.get("CLOSER_LOOKS", "on").strip().lower() not in ("off", "0", "false", "no")

# Voice recognition (brain/voices.py): who is talking, for whoever recorded their voice ("hey Rocky, learn my voice").
# All on this computer. VOICE_RECOGNITION=off in server/.env turns it off.
VOICE_RECOGNITION = os.environ.get("VOICE_RECOGNITION", "on").strip().lower() not in ("off", "0", "false", "no")

# He gets better at voices by himself: moments when the voice and the face are both surely the same person become
# examples (numbers only, 12 a person; brain/who.py). LEARN_VOICES=off in server/.env turns it off.
LEARN_VOICES = os.environ.get("LEARN_VOICES", "on").strip().lower() not in ("off", "0", "false", "no")

# Language model. The brain speaks the OpenAI-style chat API, which
# OpenRouter, Anthropic and OpenAI all serve, so pick a provider and put its
# key in server/.env as LLM_API_KEY. OpenRouter is the default because one key
# reaches every model, and the model is just a string. To use another, set
# LLM_BASE_URL and LLM_MODEL in server/.env (or change the defaults below):
#
#   provider    LLM_BASE_URL                       MODEL (examples)
#   OpenRouter  https://openrouter.ai/api/v1       anthropic/claude-haiku-5.5   (fast, stays in character, ~$0.0005 a question)
#                                                  google/gemini-2.5-flash-lite (cheapest that still sounds like Rocky)
#                                                  openai/gpt-4.1-mini          (middle ground)
#   Anthropic   https://api.anthropic.com/v1/      claude-haiku-5-5             (the same Haiku 5.5, billed by Anthropic)
#   OpenAI      https://api.openai.com/v1          gpt-4.1-mini
#
# The model must accept images (Rocky sends camera frames) and tool calls
# (he moves his head with them).
LLM_BASE_URL = os.environ.get("LLM_BASE_URL") or "https://openrouter.ai/api/v1"
MODEL = os.environ.get("LLM_MODEL") or "anthropic/claude-haiku-5.5"
# Haiku 5.5 thinks before it answers unless told not to: hidden reasoning that delays his first word by a second or
# more, and with a picture can use up the whole reply so he says nothing. His replies are a few sentences in
# character, not puzzles, so it's off. Sent to OpenRouter (its "reasoning" option) and Anthropic (its "thinking"
# option; without it a question with a picture can come back empty); other providers get nothing.
LLM_REASONING = False

# Looking things up online (brain/online.py), with Anthropic's web search, and his own browser for longer tasks
# (brain/browser.py). ONLINE=off in server/.env turns both off, ONLINE_BROWSER=off the browser. A search costs about 2
# to 5 cents, a browser task about 10 to 50.
ONLINE = os.environ.get("ONLINE", "on").strip().lower() not in ("off", "0", "false", "no")
ONLINE_BROWSER = os.environ.get("ONLINE_BROWSER", "on").strip().lower() not in ("off", "0", "false", "no")
ONLINE_BROWSER_SHOW = os.environ.get("ONLINE_BROWSER_SHOW", "off").strip().lower() in ("on", "1", "true", "yes")
ONLINE_MODEL = os.environ.get("ONLINE_MODEL") or "claude-sonnet-5-6"
ONLINE_PRICES = (2.0, 10.0, 2.5, 0.1)     # $ per million tokens of that model: read, written, cached, read from the cache
ONLINE_SEARCH_S = 40.0                    # s for a search ...
ONLINE_BROWSER_S = 300.0                  # ... and for a browser task,
ONLINE_BROWSER_STEPS = 40                 # which also ends after this many turns of the model
ONLINE_BROWSER_USD = 0.50                 # or once it has cost this much
ONLINE_AN_HOUR = {"search": 30, "shop": 12, "browser": 6}     # (shop: shopping.py, with its own time and searches)

# The nightly study session (study.py): the model that looks back at his day and writes his lessons. One call a night,
# so a stronger, slower model than MODEL costs little here. "" = MODEL. STUDY=off in server/.env turns the study off.
STUDY_MODEL = os.environ.get("STUDY_MODEL") or ""

# WebSocket port the robot connects to.
PORT = 8765

# Rocky's voice and how much he says. The character itself (system prompt,
# canned lines) is in personality.py.
#   TTS_VOICE_ID  Fish Audio (fish.audio) voice: open the voice's page on the
#                 site and copy the 32-char ID from the URL. Needs
#                 FISH_AUDIO_API_KEY in server/.env.
#   TTS_TEMPERATURE / TTS_TOP_P
#                 Fish generation settings. Lower = steadier, fewer
#                 hallucinated sounds/laughs/extra words (a known quirk of
#                 generated speech); higher = more expressive. Fish's
#                 defaults are 0.7 / 0.7.
#   REPLY_SECONDS how long an ordinary answer may take to say. The one setting
#                 for it: the prompt asks for two short sentences of about as
#                 many words as fit, and a sentence that would take him more
#                 than a quarter past it isn't said (spoken.py estimates it,
#                 numbers written out). Stories and long answers have their own
#                 limits, in sentences, below.
#   TTS_LEVEL     loudness the voice is held to (RMS, 0..1; see TTS_MAX_GAIN).
#   TTS_HIGHPASS_HZ
#                 bass cut before the speaker (24 dB/octave), 0 = off. Set for
#                 the Dayton Audio CE32A-8 (1-1/4", 8 ohm): it resonates at
#                 274 Hz and its cone moves only 0.7 mm, so anything lower
#                 can't be heard, only felt as rattle and distortion. A
#                 different small speaker: just above its resonance (Fs).
#   TTS_PRESENCE_DB
#                 boost above ~1.5 kHz, where speech clarity lives, 0 = off.
#                 Lifts a muffled voice; too much sounds thin and hissy.
# The console page has sliders for level / bass cut / presence that apply
# live; set the winners here to keep them.
TTS_VOICE_ID = "6dd07916890445e59c5f019ad0fc7879"
TTS_MODEL = ""    # Fish's model (its `model` header): "" = Fish's default, "drama-3" = Drama 3. A character sets its own
TTS_ACTING = False  # the voice model performs [directions] and <whisper>...</whisper> (Drama 3), so they're kept in
TTS_TEMPERATURE = 0.4
TTS_TOP_P = 0.6
REPLY_SECONDS = 9.0
REPLY_STORY_SENTENCES = 8    # when they ask for a story
REPLY_LONG_SENTENCES = 12    # when they ask for a long one ("tell me a long story", "in detail")
TTS_LEVEL = 0.12
TTS_HIGHPASS_HZ = 300.0
TTS_PRESENCE_DB = 0.0
# Any voice, not just Rocky's (mouth.Leveler / Equalizer):
#   TTS_CONE_LIMIT  how far the speaker's cone may travel (relative; 0 = off). Loud, deep syllables (a laugh, a
#                   shout, a voice with a lot of body) push the small cone past its limit and it distorts; above this
#                   only the low part of the voice is turned down. 0.15 is where Rocky's loudest lines sit.
#   TTS_AUTO_PRESENCE  learn each voice's balance and lift its 1-4 kHz (clarity) when it's heavy in the low mids,
#                   which sounds muffled on this speaker, toward TTS_CLARITY_DB (clarity energy vs 300 Hz-1 kHz, dB;
#                   Rocky's voice is about -1.2) by at most TTS_AUTO_PRESENCE_MAX dB, on top of TTS_PRESENCE_DB.
TTS_CONE_LIMIT = 0.15
TTS_AUTO_PRESENCE = True
TTS_CLARITY_DB = -1.5
TTS_AUTO_PRESENCE_MAX = 6.0

# Text-to-speech. The voice comes from Fish Audio (TTS_VOICE_ID above).
TTS_FALLBACK_VOICE = "Fred"  # built-in voice used until Fish Audio is set up: a macOS `say`
                             # voice name (`say -v ?` lists them); Windows and Linux use their default
# Loudness. Fish's level wanders from line to line, so the audio goes through
# an automatic gain control (mouth.Leveler) that holds it near TTS_LEVEL
# (RMS, 0..1) using at most TTS_MAX_GAIN of boost, with a soft limiter on
# the peaks. 0.12 / 6.0 are the values of the original build (2026-09-06),
# which sounded right on the robot's speaker; 0.26 drove every peak into
# the limiter and the amp near clipping (crackly, muffled). Raise the
# robot's `volume` for everyday loudness, not this.
TTS_MAX_GAIN = 6.0
# The loudest a sample may get (0..1 of full scale) before the robot's volume. The MAX98357A amp at its default
# 9 dB gain asks for about 1.6 W into an 8 ohm speaker at full scale but stays clean only to about 1.4 W, and less
# when the servos pull the 5 V supply down, so the very top is reserved: peaks stop about 2 dB short of it.
TTS_PEAK = 0.8
# Quieter to someone close by (loudness.py). The volume that's set is for LOUDNESS_FULL_M and farther.
LOUDNESS_BY_DISTANCE = True
LOUDNESS_FULL_M = 2.5
LOUDNESS_DB = 3.0           # this much quieter each time the distance halves ...
LOUDNESS_CLOSE_DB = 6.0     # ... and never more than this
LOUDNESS_STEP_DB = 2.0      # the most it changes from one answer to the next
LOUDNESS_NOISY = 0.008      # the room this loud when he was asked (a TV, music): no quieter than set
# Diagnostics, both off by default so nothing is written to disk. DEBUG_SAVE_TTS
# saves each spoken clip and its text to server/debug/tts/ (git-ignored, keeps
# the last 30); DEBUG_TTS_CHECK also transcribes each clip afterwards to flag
# audio that doesn't match the text, i.e. the voice model made something up.
# The check runs a second speech model right after every reply, which slows
# the next transcription if you answer quickly.
DEBUG_SAVE_TTS = False
DEBUG_TTS_CHECK = False

# Listening. The robot's mic when it is connected, the computer's otherwise.
LISTEN_ON_START = True
WAKE_PHRASES = [  # what speech-to-text tends to hear for "hey Rocky"
    "hey rocky",
    "hey rocket",
    "hey rocking",
    "hi rocky",
    "a rocky",
    "hey ricky",
]
# "hey Rocky" as the speech model writes it in a Hindi or Punjabi sentence (only with LANGUAGES "en_hi_pa").
WAKE_PHRASES_HI = ["हे रॉकी", "हे राकी", "हे रोकी", "हेय रॉकी", "हाय रॉकी", "ऐ रॉकी", "ए रॉकी", "हे रॉकि",
                   "ਹੇ ਰੌਕੀ", "ਹੇ ਰਾਕੀ"]
if CHARACTER:
    TTS_VOICE_ID = CHARACTER["voice_id"]
    TTS_MODEL = CHARACTER["tts_model"]
    TTS_ACTING = TTS_MODEL in _characters.ACTING_MODELS
    WAKE_PHRASES = CHARACTER["wake_words"]
    WAKE_PHRASES_HI = []
# Languages (dashboard: Settings > Rocky > Languages; restart): "en" = English only, "en_hi_pa" = he also hears
# and answers Hindi and Punjabi. English only uses a small English model; the multilingual one is bigger and hears
# which language you spoke first, so it is a little slower (about 1 s on an Apple Silicon Mac, using its GPU).
LANGUAGES = _settings.load()["rocky"]["languages"]
MULTILINGUAL = LANGUAGES != "en"
STT_MODEL = "small" if MULTILINGUAL else "base.en"   # faster-whisper model: base.en ~0.3 s per utterance on an
                         # Apple Silicon Mac; small (multilingual) ~1 s there with the GPU, ~2.5 s without
# The Hugging Face commit of that model to download (Systran/faster-whisper-<STT_MODEL>).
# Pinned so a changed upload can't be loaded unnoticed; set to None to take the latest.
STT_REVISIONS = {"base.en": "3d3d5dee26484f91867d81cb899cfcf72b96be6c",
                 "small": "536b0662742c02347bc0e980a01041f333bce120"}
STT_REVISION = STT_REVISIONS.get(STT_MODEL)
STT_THREADS = 8          # CPU threads for transcription (0 = library default of 4)
# Name hint for the speech model: the robot's name, and the people in your life (HUMAN_NAME, HOUSEHOLD, FAMILY), so
# "Sandra" doesn't come out as "Saundra" or "Nora" as "an aura".
_STT_NAMES = [n for n in dict.fromkeys(
    [HUMAN_NAME if HUMAN_NAME != "friend" else ""] + HOUSEHOLD
    + [re.sub(r"\s*\(.*", "", n).strip() for n in re.split(r",(?![^()]*\))", FAMILY_RAW)]) if n]
STT_PROMPT = f"Hey {ROBOT_NAME}. {ROBOT_NAME} is a robot." + (f" {', '.join(_STT_NAMES)}." if _STT_NAMES else "")
# The same hint for Hindi and Punjabi speech (written in Devanagari: without it the model drops "hey Rocky" from a
# Hindi sentence, and he would never hear his name).
STT_PROMPT_HI = "हे रॉकी। रॉकी एक रोबोट है।" if ROBOT_NAME == "Rocky" else f"Hey {ROBOT_NAME}."
MIC_SOURCE = "auto"      # "robot" = the robot's mic, "mac" = MIC_DEVICE below,
                         # "auto" = robot when it's connected, else this computer
                         # (the dashboard's "He listens through" sets both: settings rocky.mic / mic_device)
SPEAKER_OUT = "robot"    # where Rocky's voice plays: "robot" = the robot's speaker when it's connected
                         # (else this computer), "computer" = always this computer. The live view
                         # switches it too (until restart).
MIC_DEVICE = os.environ.get("MIC_DEVICE") or None  # local input by name (set MIC_DEVICE in
                         # server/.env); None = system default. List devices: python -m sounddevice
# Speech detection (server/brain/turn.py). A Silero VAD model decides whether
# each 32 ms chunk is speech (VAD_THRESHOLD, 0..1: lower = more sensitive).
# Once speech starts, a cutoff 0.15 lower keeps softer syllables from being
# mistaken for a pause. Microphone level and background noise still matter.
# When you pause for TURN_PAUSE_SECONDS the Smart Turn model listens to the
# whole sentence and
# decides whether you sound finished (probability above TURN_THRESHOLD ->
# Rocky answers now). If it thinks you're mid-thought it keeps listening,
# re-checking every TURN_RECHECK_SECONDS, and gives up waiting after
# TURN_MAX_SILENCE seconds of quiet. If Rocky keeps cutting you off, raise
# TURN_THRESHOLD; if he waits too long after you finish, lower it.
VAD_THRESHOLD = 0.4
TURN_PAUSE_SECONDS = 0.2
TURN_RECHECK_SECONDS = 0.6
TURN_MAX_SILENCE = 2.5
TURN_THRESHOLD = 0.5
# The model is seldom in doubt, even where someone only paused (his dull microphone makes that worse). When it is, below
# TURN_SURE, he waits for 0.8 s of quiet in all. In one evening that was 5 of 29 sentences, the two cut short among them.
TURN_SURE = 0.95
# If you start talking again while Rocky is still thinking (before he speaks),
# speech that lasts this long cancels his reply and he listens to the rest.
CANCEL_MIN_SPEECH = 0.3
# Only people nearby: talk quieter than this at the robot's mic counts as faraway (the next room) and is dropped on this
# computer, never sent to the language model and its words never logged, unless it has "hey Rocky" in it: that works
# from any distance, and for CALLED_S after it so does whoever said it. 0 = off: he takes in the whole room.
# Homes differ: `python -m brain.nearby` measures yours; the dashboard has a slider (Settings > Advanced). The
# computer's own mic has its own loudness, so there this doesn't apply.
NEARBY_LEVEL = 0.0
CALLED_S = 12.0
CALLED_VAD = 0.25        # in that time speech begins at this score already, not VAD_THRESHOLD: a very soft question counts
# While he's awake, a sentence without his name is for him only if something says so (main.py, _meant): it follows
# what he said himself, or someone in view is turned to him while it's said. The rest is people talking to each other:
# dropped like faraway talk. FOLLOW_UPS=any in server/.env: he answers everything he hears while awake.
FOLLOW_UPS = os.environ.get("FOLLOW_UPS", "signs").strip().lower()
REPLY_S = 8.0            # s after he stops talking in which what someone begins to say answers him ...
UNSEEN_S = 10.0          # ... and s he stays up after talk that wasn't for him, with nobody in view
# A TV or music with singing is speech that never pauses: he also looks for "hey Rocky" in the middle of it, about
# twice a second, on this computer (ears.py). False = only once the sound pauses, or after 15 s of it.
NAME_IN_NOISE = True
# Stopping when someone talks over him (interrupt.py; needs firmware 0.4.7): "off", "measure" (he talks on, and
# `python -m brain.interrupt` shows how well his own voice could be taken out of what he hears) or "on".
INTERRUPT = os.environ.get("INTERRUPT", "off").strip().lower()
INTERRUPT_S = 0.35            # talk over him this long stops him
INTERRUPT_PAUSE_S = 0.5       # he leaves this much quiet between his sentences: his own voice hides yours otherwise ...
INTERRUPT_PAUSE_TALK_S = 0.16 # ... and this much talk in such a quiet moment stops him,
INTERRUPT_PAUSE_MORE_S = 0.5  # how much longer the next one is once someone seems to be talking in one
INTERRUPT_AGAIN_S = 7.0       # half of that in two pauses in a row, no further apart, also does
INTERRUPT_PAUSE_MIN = 0.006   # at least this loud (and INTERRUPT_OVER_ROOM)
INTERRUPT_OVER_SELF = 2.5     # it has to be this many times as loud as what's usually left of his own voice,
INTERRUPT_OVER_ROOM = 2.2     # ...as the TV or music was before he began,
INTERRUPT_MIN = 0.012         # ...and at least this loud (the ears' levels, as in the log)
MIC_GAIN = 6.0                # the firmware's (config.h): what it sends while he talks comes without it
DEBUG_SAVE_UTTERANCE = ""  # set to "debug/last_utterance.wav" to keep the last thing heard, for mic tuning
AWAKE_SECONDS = 60.0     # after "hey Rocky" he stays awake; each thing you say
                         # resets this clock, and when it runs out he dozes off
STAY_UP_S = 120.0        # ... but not while he's facing someone he recognizes: this much later at most (0 = off),
STAY_UP_MAX_C = 73.0     # and only while his chip is cooler than this
_NAME = ROBOT_NAME.lower()
# Openers (opener.py): look at him for a couple of seconds and he starts talking. Dashboard: Rocky card.
OPENERS = True
OPENERS_ASLEEP = False   # also while he's asleep: his camera then comes on briefly every few seconds (some heat)
OPENERS_OFF_PHRASES = ["stop starting conversations", "don't start conversations", "do not start conversations",
                       "only talk when i talk to you", "only speak when i speak to you"]
OPENERS_ON_PHRASES = ["start conversations again", "you can start conversations", "you may start conversations"]
HUSH_PHRASES = ["be quiet", "stop talking", "quiet please", "leave me alone", "shut up", "not now"]
# ... asked for just that (ears.asks_quiet), he goes quiet at once, without a word, until someone says his name. He starts
# no conversation for an hour after any sentence with one of them.
SLEEP_PHRASES = [        # asking for any of these puts him to sleep until the next "hey <name>" (ears.asks_sleep)
    f"{_NAME} sleep",
    f"{_NAME} go to sleep",
    "go to sleep",
    "goodnight",
    "good night",
    "stop listening",
]
# What he says as he goes to sleep: personality.py, LINES.

# Emotions the firmware knows how to display (firmware/src/face.cpp; their look comes from the face pack,
# server/faces/). The model picks one per reply from this list.
from .faces import EMOTIONS  # noqa: E402

# Camera. The robot streams JPEGs while connected; the live view
# is at http://localhost:<LIVE_VIEW_PORT>/ on this computer.
CAMERA_FPS = 10             # pictures a second while the head follows a face, he watches for something, or focus mode
# The rest of the time he sends fewer: sending them is what heats the chip most (it reached 84 C in the closed head
# at a steady 10). See pace.py. "hey Rocky" always wakes him.
CAMERA_FPS_AWAKE = 5
CAMERA_FPS_ASLEEP = 0       # 0 = camera off (it gets hot): no waking him with a wave, no hello when you come back
CAMERA_FPS_HOT = 2          # from CAMERA_HOT_C up, whatever he's doing, until he's down to CAMERA_COOL_C
CAMERA_HOT_C = 75.0
CAMERA_COOL_C = 70.0
# Cooling himself down (cooling.py). Measured closed up, firmware 0.4.7: 3 to 6 C more a minute while he talks (72 C after
# about 3.5), 4 to 5 C less in the first 1 to 5 minutes asleep, where he settles at 57 to 60 C. COOL_DOWN=off in
# server/.env: he never rests by himself (the slower camera from CAMERA_HOT_C stays).
COOL_DOWN = os.environ.get("COOL_DOWN", "on").strip().lower() not in ("off", "0", "false", "no")
COOL_WARM_C = 67.0          # from here (153 F) he saves quietly, until 3 C below
COOL_HOT_C = 72.0           # from here (162 F) he says he's hot and rests, at the next pause
COOL_DONE_C = 64.0          # rested, at 147 F
COOL_URGENT_C = 80.0        # no more waiting for what he was asked to watch; and his name only gets a fixed line
COOL_WAIT_S = 60.0          # talk that may be the TV's holds the rest up for this long at most
COOL_MIN_S = 120.0          # a rest takes at least this long
COOL_MAX_S = 15 * 60.0      # ... and no longer than this, if he's 3 C below the limit by then
COOL_TELL_AGAIN_S = 30 * 60.0   # hot again so soon: only a few words
COOL_AWAKE_S = 8.0          # called while he rests: he listens this long after his answer, then rests on
CAMERA_FPS_WARM = (3, 6)    # warm: pictures a second while awake, and while following a face
CAMERA_STREAM_SIZE = "vga"   # "vga" 640x480 (sharper face tracking, ~170 KB/s of WiFi) or "qvga" 320x240
LIVE_VIEW_PORT = 8767   # the brain's own page + API. The launcher (server/launcher.py) serves the dashboard on 8766
                        # and passes these through; without the launcher, open this port directly
LIVE_VIEW_BIND = "127.0.0.1"  # this computer only. "0.0.0.0" would show the page and camera to the whole LAN
                              # (the controls still answer this computer only).
SEND_CAMERA_TO_BRAIN = True  # let Rocky see the camera at all (False = no picture ever goes to the model)
# Seeing better (dashboard: Settings > Vision).
#   VISION_EVERY_QUESTION  attach the camera's picture to every question while he's awake, not only ones about
#                          seeing, so he knows what you're doing (a small picture costs ~100 tokens, a sharp one
#                          ~1,000, about $0.0001 on Haiku 5.5; the picture goes to the model provider either way)
#   SNAPSHOT_SIZE          the sharp still for questions about seeing and for `look` (taken the moment you stop
#                          talking, while your words are turned into text, so it costs no time): "svga" 800x600,
#                          "xga" 1024x768, "uxga" 1600x1200, "" = stream frame. A context picture (above) is the
#                          stream frame: a sharp one makes every answer ~0.4 s slower
#   PERCEPTION             watch the stream with two small local models (brain/perception.py): faces (a short
#                          note next to the picture with questions about seeing) and hands (for a wave)
#   GESTURE_REACTIONS      a wave wakes him, an open hand held up while he talks stops him (objects and what you hold come from the picture, read by the model)
VISION_EVERY_QUESTION = False
SNAPSHOT_SIZE = "xga"
PERCEPTION = True
PERCEPTION_FPS = 8.0         # looks per second (hands every look; faces every other)
GESTURE_REACTIONS = True
# A question with any of these phrases (whole words, anywhere in it) is about seeing: he waits for a sharp still
# and is told to look at it. Other questions get the picture only for context (VISION_EVERY_QUESTION), or none.
# Phrases, not single words: "see", "look", "watch", "who is" and "how many" alone sent a picture with "see you
# later", "look, I had a rough day", "who is Grace?" and "how many legs does a spider have?", and he described the
# room. He can always use his `look` ability to get a fresh picture on his own.
# "Look at" something to buy or compare is about the internet instead (main.wants_online).
CAMERA_WORDS = [
    # asking what he sees
    "what do you see", "what can you see", "can you see", "do you see", "what you see", "are you seeing",
    "what is this", "what's this",
    "what are you looking at", "what do you notice", "do you notice", "notice anything",
    # pointing him at something
    "look at", "take a look", "have a look", "look around", "watching me",
    # what the human shows or wears
    "what am i holding", "what i'm holding", "what is this i'm holding", "what am i wearing", "what i'm wearing",
    "how do i look", "do i look", "how many fingers", "what color is this", "what colour is this",
    "what color is my", "what colour is my", "what color am i", "what colour am i",
    "who is this", "who is that", "who's this", "who's that", "who is here", "who's here", "who is with me",
    "recognize me", "recognise me", "recognize this", "recognise this", "recognize that", "recognise that",
    "describe what", "describe this", "describe that", "describe me", "describe my",
    "my outfit", "my dress", "my shirt", "my hair", "my makeup", "my nails", "my sweater", "am i smiling",
    "what do you think of this", "do you like this", "anyone here", "anybody here",
    # the camera, and places in view
    "behind me", "next to me",
    "your camera", "the camera", "a picture", "a photo", "in front of you", "behind you", "on my desk",
    "on the desk", "in the room", "whiteboard", "on the screen", "on my screen",
    "read this", "read that", "read what", "can you read",
]

# Body language (body.py): small head moves that go with his emotion and his catchphrases while he talks, and a thinking glance while he
# works out a reply. Never while asleep, tracking, or while a look is taking its picture. Dashboard: Rocky card.
BODY_LANGUAGE = True

# Focus mode (focus.py): during a focus session he checks the camera picture every few seconds with OpenAI's
# Decisions API (decisions.py; OPENAI_API_KEY in server/.env) and tells you off when you're on your phone. A frame
# is ~640 tokens: a 25-minute session costs about 3 cents. Start it by voice ("help me focus for 25 minutes") or the
# dashboard's Focus card.
DECISIONS_MODEL = "gpt-6-luna"     # the only model the Decisions API runs (2026-11)
DECISIONS_BASE_URL = "https://api.openai.com/v1"
DECISIONS_TIMEOUT = 5.0            # s; it answers in under 1, and a late answer is about an old picture
FOCUS_MINUTES = 25.0               # a session's length when none is asked for
FOCUS_CHECK_EVERY = 3.0            # s between looks
FOCUS_PHONE_PROB = 0.8             # a look counts as "on the phone" at this probability or more
FOCUS_STREAK = 3                   # ...this many looks in a row (~8 s) before he says anything: a glance is fine
FOCUS_PUT_DOWN_PROB = 0.3          # after he caught you: below this two looks running = put down (he approves)
FOCUS_NAG_EVERY = 30.0             # s at least between two tellings-off, if you keep at it
FOCUS_TURN_S = 1.2                 # s of face tracking to turn to you before he tells you off
# During a session he answers nothing he hears, so you can talk to people; "hey Rocky, stop focus" (any of these
# after his name) is the one thing that still works: it ends the session.
FOCUS_STOP_PHRASES = ["stop focus", "end focus", "stop the focus", "end the focus", "cancel focus",
                      "stop focusing", "focus off", "turn off focus"]

# Watching for something ("Rocky, tell me when the water boils", brain/watch.py): a yes/no question about the camera
# picture, asked of the Decisions API every few seconds (needs OPENAI_API_KEY, like focus mode).
WATCH_MINUTES = 30.0               # how long he watches when no time is asked for
WATCH_CHECK_EVERY = 3.0            # s between looks
WATCH_LOG_EVERY_LOOK = False       # print every look's score (True, for testing; False: only 0.5 and up)
WATCH_YES_PROB = 0.8               # a look counts as "it happened" at this probability or more
WATCH_STREAK = 2                   # ...this many looks in a row before he tells you (one odd frame isn't enough)
WATCH_NO_PROB = 0.3                # yeses only count after a look below this (it wasn't so yet)
WATCH_REMIND_EVERY = 45.0          # s between reminders when you haven't answered him
WATCH_REMINDERS = 3                # reminders at most
WATCH_URGENT_EVERY = 3.0           # urgent things (water boiling): s after his last line before he says it again,
WATCH_URGENT_REMINDERS = 40        # ...more panicked each time, until you answer (or this many times: a few minutes)
WATCH_MAX_FAILURES = 20            # looks in a row that fail (no internet...) before he gives up and says so
# While he watches something these stop the watch (without his name too, in the follow-up window), not tracking.
WATCH_STOP_PHRASES = ["stop watching", "quit watching", "stop looking", "you can stop", "cancel the watch",
                      "stop the watch", "never mind the", "nevermind the"]
WATCH_SETTLE_S = 1.0               # s after turning the head back to the watched spot before the next look

# Drawing on his face ("Rocky, draw a spaceship", brain/drawing.py): the language model draws it as strokes, and the
# screen shows it appearing line by line in place of his eyes. Needs firmware 0.4.4 or later.
DRAW_MODEL = ""                    # "" = MODEL; a stronger model draws better, a slower one keeps you waiting
DRAW_TIMEOUT = 12.0                # s for the model to answer (it takes ~5)
DRAW_MAX_STROKES = 60
DRAW_ANIMATE_S = 3.0               # s for the pen to draw it all
DRAW_FRAMES = 30                   # pictures sent while it draws (each ~1.4 KB)
DRAW_HOLD_S = 10.0                 # s the finished drawing stays up before his face comes back
# Pictionary ("Rocky, let's play Pictionary", brain/pictionary.py): he draws something secret and you guess.
PICTIONARY_HOLD_S = 60.0           # s a drawing stays up for you to guess (the firmware's longest)
PICTIONARY_IDLE_S = 300.0          # no new drawing for this long: the game is over

# Face tracking: the head follows the biggest face in the picture.
# Off until you ask ("Rocky, track me"); phrases below switch it without a
# brain call, and Rocky can also switch it himself when asked in other words.
TRACKING = False
TRACK_ON_PHRASES = ["track me", "follow me", "watch me", "keep your eyes on me", "look at me"]
# ... and these, said by themselves ("can you find me?", not "find me a recipe"), make him look for whoever says it.
FIND_ME = (r"(?:(?:hey|rocky|please|can you|could you|will you|try to|now|just|okay|ok|no|come on|and|but|so) )*"
           r"(?:(?:look at|look for|find|turn to|turn around to|turn towards|turn toward|face) (?:me|us)|"
           r"(?:can|do) you see (?:me|us)|look (?:over )?here|where am i|(?:i am|i.?m|we are|we.?re) (?:over |right )?here|"
           r"(?:why )?(?:are|aren.?t) you (?:not )?looking at (?:me|us)|you(?:.re| are)(?: not|n.?t) looking at (?:me|us))"
           r"(?: (?:rocky|please|now|again|over here|right here|here|then|when i(?: am|.?m) talking))*")
# "Find Sam", "can you look for Sam?" by itself: he looks for that person, if it's a name he knows (main.wanted_person).
FIND_WHO = (r"(?:(?:hey|rocky|please|can you|could you|will you|would you|try to|go|now|just|okay|ok|no|not me|come on|and|"
            r"but|so) )*(?:look at|look for|find|search for|turn to|(?:can|do) you see) (?P<who>\w+(?: \w+)??)"
            r"(?: (?:for me|rocky|please|now|again|over there|there|here|then))*")
# ... or somewhere in a longer sentence. The model answers that one, and he looks if it says so (main.promised_search).
SEEK_WHO = (r"\b(?:look(?:ing)? (?:at|around for|for)|find(?:ing)?|search(?:ing)?(?: around| the room)?(?: for)?|turn to|see|"
            r"where is|where.?s|locate|spot) (?:\w+ )?(?P<who>%s)\b(?!.?s\b)")
# "No, turn around", "the other side": whoever he's looking at isn't the one, so he searches the other side first.
_NO = r"(?:(?:hey|rocky|please|can you|could you|will you|now|just|okay|ok|no|not me|not there|wrong|and|but|so) )*"
FIND_OTHER = (_NO + r"(?:turn (?:all the way )?around|(?:(?:look|turn|go|check|try|search) )?(?:(?:to|on|at|in) )?(?:the )?other "
              r"(?:side|way|direction)|(?:i am|i.?m|we are|we.?re) (?:over )?(?:on the other side|behind you)|behind you|"
              r"wrong (?:side|way|direction))(?: (?:rocky|please|now|again))*")
# ... and these, only right after a search (main.OTHER_S): "that's not me".
FIND_OTHER_AFTER = _NO + r"(?:not me|not there|wrong|(?:that is|that.?s|it.?s|i am|i.?m) not (?:me|there|here))(?: rocky)*"
# "That's the TV": whoever he's looking at is on a screen (screens.py).
THAT_IS_TV = (_NO + r"(?:(?:that is|that.?s|it.?s|this is|you.?re looking at|you are looking at|stop (?:looking|staring) at|"
              r"(?:do not|don.?t) look at|ignore) (?:only |just )?(?:the |a |my |our )?(?:tv|t v|television|telly|screen)"
              r"(?: screen)?)(?: (?:not (?:me|us|a person)|rocky|please|now|again))*")
SEARCH_PROMISE = r"\b(?:search\w*|look|looking|find|finding|scan\w*|hunt\w*|seek\w*|check|checking)\b"
SEARCH_YOU = r"\b(?:search\w*|look|looking|scan\w*|hunt\w*) (?:around )?for you\b|\bfind you(?: now| again)?$"
SEARCH_DENIED = r"\b(?:not|no|never|cannot|can.?t|won.?t|don.?t|didn.?t|if|you find|you look|when)\b"
TRACK_OFF_PHRASES = ["stop tracking", "stop following", "stop watching", "stop looking at me"]
# What he says when tracking starts/stops: personality.py, LINES.
# Camera field of view in HEAD degrees (how far the head turns to move something edge to edge), along the sensor's
# long and short sides; the brain swaps them itself when CAMERA_ROTATE turns the picture 90 degrees. Measured on this
# robot on 2026-12-30 by turning the head and matching the room between pictures: 5.8 to 6.6 pixels a degree at the
# middle of a 480 pixel wide picture. (The template's 104 / 92 is another lens: with it, every turn onto a face went
# half as far again as it should.) neck.py measures it.
TRACK_HFOV = 86.0
TRACK_VFOV = 70.0
# The V2 head holds the camera on its side, so the brain turns every frame upright as it arrives (before the
# live view, face tracking and Rocky's own look at the camera use it). Degrees clockwise: 0, 90, 180 or 270.
# The live view's Rotate button changes it until restart.
CAMERA_ROTATE = 270
# The picture also comes out mirrored left-right (panning the head right moved the room right in the frame, where
# a true view moves it left). Mirroring it back keeps Rocky's left and right true, for face tracking and for what
# he says he sees. To check a new head: `pan 15` must shift the room LEFT in the picture, `tilt 15` DOWN.
CAMERA_MIRROR = True
TRACK_START = 9.0          # a face this many degrees off the middle is close enough: the head only turns beyond it.
                           # Must be more than TRACK_PAN_PLAY is wrong by, or the head hunts from side to side.
TRACK_PAN_PLAY = 8.0       # deg the pan gear turns before the head follows, after a change of direction. Kept below the
                           # ~15 measured on 2026-12-30, so tightening the neck doesn't upset it (0 to 16 all work).
                           # brain/neck.py measures it
TRACK_PAN_SIGN = 1         # flip to -1 if the head turns AWAY from you
TRACK_TILT_SIGN = 1        # flip to -1 if it nods the wrong way
# The head's range, used everywhere the brain moves it (tracking, `look`, the dashboard's sliders, what the model
# is told it can do).
PAN_REACH = 95.0           # all the neck can do: must match PAN_MIN/MAX_DEG in firmware config.h
# How far he turns to his left (-) and right, whoever moves the head. Set in Settings > Vision (vision.pan_left, pan_right).
TRACK_PAN_MIN, TRACK_PAN_MAX = -PAN_REACH, PAN_REACH
# Tilt: the lowest and highest he looks, whoever moves the head. Set in Settings > Vision (vision.tilt_down, tilt_up);
# the firmware's own limit is 85 each way (TILT_MIN/MAX_DEG), and by design the head clears 94 down and 99 up.
# neck.measure_tilt() finds how far it really goes and still comes back. These are the settings' defaults: as far as
# the real head has passed so far (2026-12-30). (settings.py has them too)
TRACK_TILT_MIN = -57.0
TRACK_TILT_MAX = 40.0
TRACK_LOST_SECONDS = 4.0   # no face this long → he stops following and the head stays where it is
TILT_HIGH = 20.0           # tipped back this far or more, its weight leans on the neck: on the way down up to the first
TILT_HIGH_PLAY = 10.0      # ... this many deg are lost (measured 2026-12-30: 3 of 10 at 20 up, 6 at 30, 9 at 50)
# Coming down from up there the head sometimes stays where it is, and the servo then ignores every command until its
# signal has been off (2026-12-30, on Rocky). At level the robot switches the signal off after 1.5 s at rest
# (firmware config.h, TILT_RELAX_MS). So: level, this long at rest, and level once more; that has always freed it.
TILT_AGAIN_S = 2.5
TILT_AGAIN_MAX = 2         # ... this often at most, then the head is left alone (tracker.tilt_locked)
TILT_UP_MAX_S = 60.0       # looking up holds the motor under load: with no one there, he goes level after this long
TILT_REST_S = 5.0          # the head didn't tilt when told to: no tilt is sent for this long. The second time in a row
                           # the head is left alone until a tilt check passes (tracker.tilt_locked)
# A frame shows where the head was a moment ago (exposure, JPEG, WiFi). The tracker keeps a copy of the firmware's
# motion (speed + acceleration limits, firmware config.h), and only believes frames that arrive at least this long
# after the head came to rest.
TRACK_LATENCY_S = 0.4      # camera -> brain delay plus servo lag, seconds (measured 0.18-0.38)
TRACK_PAN_SPEED, TRACK_PAN_ACCEL = 150.0, 450.0     # = PAN_MAX_SPEED, PAN_ACCEL
TRACK_TILT_SPEED, TRACK_TILT_ACCEL = 160.0, 600.0   # = TILT_MAX_SPEED, TILT_ACCEL
NECK_REST_S = 30.0         # the neck failed to turn three times in a row: only one try this often (tracker.RESTS)
PAN_JAM_FAILS = 3          # this many times in a row ...
PAN_JAM_FROM = 40.0        # it failed to turn from this far out or further: that side ends ...
PAN_JAM_LESS = 20.0        # ... this many deg before that spot ...
PAN_JAM_S = 120.0          # ... for this long, or until someone says his name or where to turn (the people may be there,
                           # and the camera alone can be wrong: 2027-01-01 half an hour of it kept him from the sofa)
DIRECTION_HOLD_S = 60.0    # told where to turn he stays there this long: he doesn't look for whoever talks meanwhile

# Facing whoever talks to him (finder.py): spoken to and no one he knows in view, he looks round until he finds them,
# then stays on them. Off until switched on: Settings > Vision, or "look at us when we talk".
FACE_TALKER = False
FACE_TALKER_ON_PHRASES = ["look at me when i talk", "look at us when we talk", "look at whoever"]
FIND_MAX_S = 15.0          # the longest he looks round, once per time he's spoken to
FIND_AGAIN_S = 8.0         # found no one: not again for this long, unless you say his name
FIND_TILT = 15.0           # looks a little up: he sits on a desk, faces are above him

def pan_in(deg: float) -> float:
    """A pan command, kept inside how far he may turn."""
    return max(TRACK_PAN_MIN, min(TRACK_PAN_MAX, deg))


# How many conversation turns to remember before forgetting the oldest.
MAX_HISTORY_TURNS = 20
