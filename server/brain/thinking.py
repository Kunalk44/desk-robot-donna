"""Thinking: sends a question (and the newest camera frame) to the language
model and hands back what Rocky should say and feel, one sentence at a time
as the model writes it.

The request is the OpenAI-style chat API, which OpenRouter, Anthropic and
OpenAI all serve, so the provider is a base URL and the model is a string
(config.LLM_BASE_URL / config.MODEL; the key is LLM_API_KEY in server/.env).

Rocky has two real abilities the model can call (tool use): `look` moves
the head and comes back with a fresh camera frame from the new angle, and
`track_face` starts/stops following the human. main.py supplies the
functions that actually do those things, plus more tools that change while
running (the computer abilities in computer.py, offered as `extra_tools()`).
Abilities in `quick` that succeed after he has said his line end the reply
there: no second call to the model just to say "done".
"""

from __future__ import annotations

import base64
import json
import os
import re
import threading
import time
from collections.abc import Callable, Iterable, Iterator

import openai

from . import config
from . import online
from . import personality
from .spoken import seconds

_PASS = re.compile(r"\s*(?:\[\w+\]\s*)?\[pass\]", re.I)     # "that wasn't for me": see reply(), may_pass
PASS_NOTE = ("(It isn't sure that this was said to you: it may be the TV, or people talking to each other. If it's a question, a "
             "request or a remark that makes sense said to you, or an answer to what you just said, even one word, reply "
             "as always, and briefly. If it's a fragment that makes no sense said to you, or plainly a line from a show "
             "or a talk between others, don't ask what they meant and do nothing: write only [pass].)")
_EMOTION_TAG = re.compile(r"^\s*\[(\w+)\]\s*", re.S)
# A sentence ends at . ! ? or a Hindi/Punjabi danda (। ॥) followed by a space — but not at an ellipsis
# ("just... clear answer." is one sentence, not two) or a title like "Mr."
# ("play Mr. Blue Sky" is one sentence too).
_SENTENCE_END = re.compile(r"(?<=[!?\u0964\u0965])\s+|(?<=[^.]\.)(?<!\bMr\.)(?<!\bMrs\.)(?<!\bMs\.)(?<!\bDr\.)(?<!\bSt\.)"
                           r"(?<!\bJr\.)(?<!\bSr\.)(?<!\bvs\.)\s+", re.IGNORECASE)

# The model thinking out loud about its instructions instead of talking to its human ("The question is 'what is
# this?' and the detector note says a thumbs down, but the question is about seeing. I should look to get a
# picture."). The prompt says not to; a sentence like this is dropped before it's spoken, as a backstop.
_REASONING = re.compile(r"\b(?:detectors?|the note|note says|the question is|question is about|is an? (?:\w+ )?question about|"
                        r"knowledge question|the user|clock note|system context|"
                        r"your request is (?:the (?:part|thing|one)|what)|"
                        r"my instructions|the instructions say|system prompt|"
                        r"(?:calling|using|checking|check) (?:the )?(?:tool|ability|pictionary)|guess check|"
                        r"i should (?:look|use|call|check|get|describe|answer))\b", re.IGNORECASE)


# "Your request is the part to act on: two days, human." What's after the colon is the answer: only the front goes.
_LEAD_IN = re.compile(r"^\s*(?:so,? )?your request is (?:the (?:part|thing|one)|what)\b[^:.!?]*:\s*", re.IGNORECASE)


def _is_reasoning(sentence: str, abilities: Iterable[str] = ()) -> bool:
    """Also one that says an ability's name as it's written in code ("Question for count_days, ..."); a plain word
    like "look" or "music" is just a word."""
    return bool(_REASONING.search(sentence)) or any(
        "_" in name and re.search(rf"\b{re.escape(name)}\b", sentence) for name in abilities)


def _thinking_aloud(sentence: str, abilities: Iterable[str] = ()) -> bool:
    if _is_reasoning(sentence, abilities):
        print(f"  (not said, thinking out loud: {sentence[:120]})")
        return True
    return False


def _without_thinking(text: str, abilities: Iterable[str] = ()) -> str:
    """The model's text with those sentences taken out, for his memory: so he doesn't pick the habit up from it."""
    parts = (_LEAD_IN.sub("", p) for p in _SENTENCE_END.split(text))
    return " ".join(p for p in parts if p.strip() and not _is_reasoning(p, abilities)).strip()


_LONG = re.compile(r"\b(?:(?:a ?long|long|longer|longest|detailed|in[- ]depth) (?:(?!is |was |are |day |time |way |ago )\w+ ){0,2}?(?:story|stories|tale|answer|version|explanation|one|reply|poem|speech)|"
                   r"(?:in|more|full|with) (?:\w+ )?details?|at length|the (?:whole|full|entire) story|(?:talk|answer|speak) (?:for )?longer|"
                   r"(?:tell|say) me everything|make it long(?:er)?|long and detailed)\b", re.IGNORECASE)
_NOT_LONG = re.compile(r"\b(?:not|no|without|don't|less|isn't|skip)\b[^.!?]{0,20}\b(?:long|longer|detail|details|detailed)\b|"
                       r"long story short|\b(?:what's|what is|what was|which is) (?:the|your) longest\b", re.IGNORECASE)
_BRIEF = re.compile(r"long story short|\b(?:short|brief|quick)\b", re.IGNORECASE)
# Asking for a story: not "I'll tell you a story", or "what's the story with this chip".
_STORY = re.compile(r"\b(?:tell|give|read|make up|invent|share|hear|want|need|got|have|know|how about|do)\b[^.!?]{0,40}\b(?:story|stories|tale)\b|"
                    r"^\W*(?:(?:a|an|another|one more|please|bedtime|new|the|rocky|okay|ok|yes)[, ]+)*(?:story|tale)\b(?:[, ]+(?:time|please|about\b.*|(?:but )?not too long))?\W*$",
                    re.IGNORECASE)
_NOT_STORY = re.compile(r"\b(?:tell|telling|give|read|share) you\b|\b(?:i|we)(?: \w+)? (?:got|know|told|heard|read)\b[^.!?]{0,15}\bstory\b|"
                        r"(?<!can )(?<!could )(?<!may )\b(?:i|we) have (?:a|an|this|another)\b[^.!?]{0,15}\bstory\b", re.IGNORECASE)
_GO_ON = re.compile(r"\b(?:another one|one more|go on|keep going|continue|the rest|tell me more|and then|what happen(?:s|ed) (?:next|then|after))\b",
                    re.IGNORECASE)


_LOOKING = re.compile(r"\W*(?:(?:okay|ok|yes|good|sure|now)\W+)*(?:(?:i|let me|i will|i'll|we) )?(?:go )?(?:now )?"
                      r"(?:look(?:ing)?|search(?:ing)?|check(?:ing)?)(?: (?:it|this|that|up|now|online|for|you|news|internet|web|on|the)){0,5}\W*$"
                      r"|\W*(?:one|little|just a) (?:moment|wait|second)(?: \w+){0,2}\W*$", re.IGNORECASE)
_YES = re.compile(r"^\W*(?:yes|yeah|yep|sure|okay|ok|please|of course|go ahead)\b", re.IGNORECASE)


def from_us(question: str) -> bool:
    """A note from the brain in place of a question ("(Nobody said anything. ...)"): nobody asked."""
    return question.startswith("(")


_WRONG = re.compile(r"(?:rocky|no|nope|hey|ok|okay|oh|sorry|but|well|um|uh|[,.! ])*"
                    r"(?:(?:that|this|it|he|she)(?:'?s| is| was)(?: not|n't)|i'?m not|i am not|not)(?: really)? "
                    r"(?:(?-i:[A-Z])[\w'-]+|me|him|her|them|it|you|us|right|true|correct|what i (?:said|asked|meant|say))"
                    r"(?:[,.! ]+(?:(?:that|this|it)(?:'?s| is) (?:(?-i:[A-Z])[\w'-]+|me|him|her)|rocky))?[,.! ]*"
                    r"|(?:rocky|no|nope|[,.! ])*(?:(?:that|you)(?:'?s|'?re| is| are) )?(?:wrong|incorrect|mistaken)(?: person| name)?(?:[,.! ]+rocky)?[,.! ]*", re.IGNORECASE)
_GO_AHEAD = re.compile(r"(?:rocky|ok|okay|yes|yeah|sure|please|[,.! ])*go ahead(?:[,.! ]+(?:rocky|please))*[,.! ]*", re.IGNORECASE)
_OFFER = re.compile(r"\b(?:want|wants|shall|should i|i can|can i|may i|tell you|show you|like me to|i tell|i do)\b", re.IGNORECASE)


def little_to_say(question: str, before: str = "") -> bool:
    """He's corrected, or told "go ahead" with nothing to go ahead with (`before`: what he said last). One sentence, and
    no question back: the prompt says so too, but the model always asked (2027-01-01: "Who is this, friend?")."""
    return bool(_WRONG.fullmatch(question.strip()) or _GO_AHEAD.fullmatch(question.strip()) and not _OFFER.search(before))


def reply_size(question: str, after_story: bool = False) -> str:
    """"long" (they clearly ask for a long answer), "story" (a story, or more of the one he just told), or ""."""
    if _BRIEF.search(question):
        return ""
    if _LONG.search(question) and not _NOT_LONG.search(question) and not _NOT_STORY.search(question):
        return "long"
    if (_STORY.search(question) and not _NOT_STORY.search(question)) or (after_story and _GO_ON.search(question)):
        return "story"
    return ""


def size_rule(size: str, most: int) -> str:
    what = "a long answer" if size == "long" else "a story"
    return (f"\n\nThis time your human asks for {what}, so the rules about one or two "
            f"short sentences and few words do not apply: give {most - 2} to {most} full sentences"
            + (", with a beginning, a middle and a clear ending" if size == "story" else ", and finish the thought")
            + ". Say nothing about the length.")


def _exclaims(sentence: str) -> bool:
    """One word called out ("Amaze!", "Yes yes yes!"): not a sentence to count."""
    words = re.findall(r"[\w']+", re.sub(r"\[[^\]]*\]|<[^>]*>", " ", sentence).lower())
    return sentence.rstrip("\"')>] ").endswith("!") and len(set(words)) <= 1


# An action returns (text for the model, optional fresh camera JPEG), or (text, JPEG, done): done = nothing more to
# say about it (a head turn with no picture), so the reply ends there once he has said his line, like a quick action.
Action = Callable[[dict], tuple]

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "look",
            "description": (
                "Move your head. Use it whenever you are asked to turn, move or point your "
                "head, to look left/right/down/up/around, or to look at, check or find something. "
                "Never use it on your own to answer a question: when your human mentions a thing "
                "(\"this capacitor\", \"which way does this LED go\") and asks how it works or how to "
                "use it, answer from what you know without looking. Always call it when asked, even if you think "
                "you are already there: the result tells you where your head really "
                "is and whether it is at a limit. Never say that you turned, or how far, unless you called it for this request "
                "and it says so. With see true you get a fresh camera image "
                "afterwards; describe only what that image shows. With see false there is "
                "no picture: just say where your head went, nothing about the room. Your neck turns up "
                f"to {config.PAN_REACH:.0f} degrees left or right and tilts up to "
                f"{config.TRACK_TILT_MAX:.0f} degrees up or {-config.TRACK_TILT_MIN:.0f} down. "
                "When a person asks you to look at them or find them, use direction person: you search all round "
                "for them, right after your line, and tell them then whether you found them. So only say that you will "
                "look, never that you see them or that your eyes are on them. To find a certain person (\"find Sam\"), use "
                "direction person with their name: never say that you search for someone without calling this. When they say that "
                "they are not where you look (\"no, turn around\", \"I'm on the other side\"), use direction other_side."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "direction": {
                        "type": "string",
                        "enum": ["left", "right", "up", "down", "level", "center", "behind", "person", "other_side"],
                        "description": (
                            "person = search for whoever is talking to you, or for the person in name, and face them; "
                            "other_side = the same, but not where you look now: on the other side first; "
                            "behind = as far round as your neck goes (you can't look right behind you: say so briefly); "
                            "left/right turn the head only (no nod); up/down/level nod only (no turn); "
                            "center = straight ahead and level"
                        ),
                    },
                    "name": {
                        "type": "string",
                        "description": "With direction person: whom to find, if it isn't whoever is talking to you.",
                    },
                    "degrees": {
                        "type": "number",
                        "description": (
                            "How much FURTHER to move from where your head is now (\"a little more down\": 10). "
                            "Omit for a normal look that way, or to go a bit further if you're already looking "
                            "that way."
                        ),
                    },
                    "see": {
                        "type": "boolean",
                        "description": (
                            "true when your human wants to know what is there (look at the door, check "
                            "something, what is over there). false when they only tell you to move, turn "
                            "or point your head (turn left, look up, head down) and ask nothing about "
                            "what is there."
                        ),
                    },
                },
                "required": ["direction", "see"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "dance",
            "description": (
                "Dance with your head for about 10 seconds: one of your four routines, picked at random. Use it "
                "when your human asks you to dance, groove, vibe to music or show your moves. Say one short excited "
                "line first (or nothing); the dance starts when you finish it. Don't describe the dance."
            ),
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "draw",
            "description": (
                "Draw a simple picture on your face screen: it appears line by line in place of your eyes and stays "
                "about 10 seconds. Use it when your human asks you to draw, sketch or doodle something, or to show "
                "them a picture of it. Say one short line first (or nothing); the drawing appears as you finish it. "
                "Don't describe the drawing. For Pictionary, use `pictionary` instead."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "subject": {
                        "type": "string",
                        "description": (
                            "What to draw, in a few plain words (\"a spaceship\", \"a cat sleeping\"). The screen is "
                            "tiny: ask for the simplest version (\"a blinking LED circuit\", not every part in it)."
                        ),
                    },
                },
                "required": ["subject"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "pictionary",
            "description": (
                "Play Pictionary: you draw a secret thing on your face screen and your human guesses what it is. "
                "You don't know what you drew (it's picked at random) until a guess or giving up reveals it: this "
                "ability checks their guesses for you. Use it when they want to play Pictionary or a drawing "
                "guessing game (start); whenever they guess what the drawing is (guess, with their words: one guess "
                "per drawing, and the next one goes up straight away); when they give up on one (give_up); when they "
                "ask for a hint (hint); and when they're done playing (stop). For guess, give_up, hint and stop, use "
                "it straight away with no words before it (you don't know the answer until it tells you), and never "
                "mention using it or checking. Before start, one short line that you're drawing. Anything else they "
                "say mid-game is not a guess: just answer it."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": ["start", "guess", "give_up", "hint", "stop"]},
                    "guess": {
                        "type": "string",
                        "description": "With guess: what they think it is, in their words (\"a toaster\").",
                    },
                },
                "required": ["action"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "track_face",
            "description": "Start or stop following the human's face with your head.",
            "parameters": {
                "type": "object",
                "properties": {"on": {"type": "boolean"}},
                "required": ["on"],
            },
        },
    },
]


class Interrupted(Exception):
    """The human started talking again; drop this reply."""


def _image_part(jpeg: bytes) -> dict:
    data = base64.standard_b64encode(jpeg).decode()
    return {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{data}"}}


def time_note(now: float | None = None) -> str:
    """The day, date and time on this computer, put in front of the question being asked. Without it he has no clock
    at all (the one on his screen is run by the robot, and he can't see it). Nothing but the time: told here what to
    do with it, he talked about "the clock note" out loud. The rules are in the prompt (personality.CLOCK_RULES)."""
    t = time.localtime(now)
    clock = f"{t.tm_hour % 12 or 12}:{t.tm_min:02d} {'AM' if t.tm_hour < 12 else 'PM'}"
    return f"({time.strftime('%A, %B', t)} {t.tm_mday}, {t.tm_year}, {clock})"


def reasoning_switch() -> dict:
    """The request's extra body that keeps the model's hidden reasoning off, unless config.LLM_REASONING. Each
    provider has its own switch for it (OpenRouter's "reasoning", Anthropic's "thinking"); other providers get
    nothing extra. Left on, a model can decide a request is hard and think first: slower, and the thinking counts
    against max_tokens (a drawing of a schematic ran out before it drew anything)."""
    if config.LLM_REASONING:
        return {}
    if "openrouter.ai" in config.LLM_BASE_URL:
        return {"reasoning": {"enabled": False}}
    if "api.anthropic.com" in config.LLM_BASE_URL:
        return {"thinking": {"type": "disabled"}}
    return {}


class RobotBrain:
    def __init__(self, actions: dict[str, Action] | None = None,
                 extra_tools: Callable[[], list[dict]] | None = None, quick: set[str] | None = None,
                 unsayable: Callable[[str], bool] | None = None,
                 wordless: Callable[[], set[str]] | None = None,
                 extra_prompt: Callable[[], str] | None = None) -> None:
        """unsayable(sentence): True drops that sentence (a game's answer). wordless(): abilities whose lead-in isn't
        said right now (a Pictionary guess: he doesn't know yet if it's right). While there are any, his words wait
        until the reply is written, to see whether one of them comes after. extra_prompt(): more of who he is, that
        can change while he runs (first_hello.py)."""
        self.client = openai.OpenAI(
            base_url=config.LLM_BASE_URL,
            api_key=os.environ.get("LLM_API_KEY", "missing"),
            default_headers={"X-Title": "desk-robot"},  # shows up in OpenRouter's usage page; others ignore it
        )
        self._extra = reasoning_switch()
        self.history: list[dict] = []
        self.passed = self._may_pass = False
        self.actions = actions or {}
        self.extra_tools = extra_tools or (lambda: [])
        self.quick = quick or set()
        self.unsayable = unsayable or (lambda sentence: False)
        self.wordless = wordless or set
        self.extra_prompt = extra_prompt or (lambda: "")
        self.seconds_limit = None       # () -> how long this answer may take to say, or None (learning.length, set by main)
        self.calls_made: list[tuple[str, dict]] = []   # the abilities used in the answer in progress, with what they were given
        self.emotion = "neutral"        # emotion of the reply in progress
        self._inflight: tuple[int, dict] | None = None  # (index, user message) being answered
        self._size = ""          # reply_size() of the last question
        self._offered = False    # the last thing he said was his own idea (from_us), maybe to go on with a story
        self._stopped = False    # he was stopped while saying this answer

    def reply(
        self,
        question: str,
        jpeg: bytes | None = None,
        on_emotion: Callable[[str], None] | None = None,
        cancelled: threading.Event | None = None,
        camera_wanted: bool = False,
        notes: str = "",
        passive: bool = False,
        may_pass: bool = False,
    ) -> Iterator[str]:
        """Rocky's reply, one sentence at a time as the model writes it.

        on_emotion(name) is called as soon as the emotion tag at the start of
        the reply is known — before the first sentence — so the face can
        change while he's still composing. Set `cancelled`, or close the
        generator early, and the question is dropped from his memory as if it
        was never asked. `camera_wanted` with no `jpeg` means the question
        was about seeing but the camera had no fresh picture; he's told so,
        otherwise he answers from memory and claims to see things. `notes` is perception's line about what the
        camera's detectors notice; `passive` = the picture came along for context, not because he was asked to look.
        `may_pass`: it may not have been said to him, and then he may say nothing. It's forgotten, and `passed` is True.
        """
        content: list[dict] = [{"type": "text", "text": question}]
        if notes:
            content.append({"type": "text", "text": notes})
        if may_pass:
            content.append({"type": "text", "text": PASS_NOTE})
        if jpeg is not None and passive:
            content.append({"type": "text", "text": "(Live picture from your camera, taken just now, for context. Use it if it helps; don't describe it unless the question is about it.)"})
            content.append(_image_part(jpeg))
        elif jpeg is not None:
            content.append({"type": "text", "text": "(Live picture from your camera, taken just now, because the question seems to be about what you can see. If it isn't, ignore the picture and don't mention it.)"})
            content.append(_image_part(jpeg))
        elif camera_wanted:
            content.append({"type": "text", "text": "(Your camera has no fresh picture right now, so you cannot see anything at the moment.)"})
        user_msg = {"role": "user", "content": content}
        self.history.append(user_msg)
        mark = len(self.history) - 1
        self._inflight = (mark, user_msg)
        self._stopped = self.passed = False
        self._may_pass = may_pass
        self.emotion = "neutral"
        spoken: list[str] = []
        error: tuple[str, str] | None = None

        before = next((m["content"] for m in reversed(self.history[:mark]) if m.get("role") == "assistant"), "")
        little, enough = little_to_say(question, before if isinstance(before, str) else ""), False
        self._saying, looked = spoken, False
        gen = self._converse(on_emotion, cancelled or threading.Event(), user_msg)
        try:
            for sentence in gen:
                if little and (enough or sentence.rstrip("\"') ").endswith("?")):
                    continue         # (read to the end, for an ability he may use)
                enough = len(sentence.split()) > 1       # ("Oh." isn't it yet)
                if _LOOKING.match(sentence):             # "I look now. Searching. One moment.": once is enough
                    if looked:
                        continue
                    looked = True
                spoken.append(sentence)
                yield sentence
        except (Interrupted, GeneratorExit):
            gen.close()
            if self._stopped and spoken and self.history[mark:mark + 1] == [user_msg]:
                del self.history[mark + 1:]
                self.history.append({"role": "assistant", "content": f"[{self.emotion}] {' '.join(spoken)}"})
                self._inflight = None
                self._strip_images()
                self._trim_history()
            else:
                self._forget(mark, user_msg)
            raise
        except openai.APIConnectionError:
            error = ("Brain cannot reach internet. Bad bad bad.", "sad")
        except openai.AuthenticationError:
            error = ("Brain has no key. Set LLM_API_KEY, human.", "sad")
        except openai.APIStatusError as e:
            error = (f"Ow. Brain hurts. API error {e.status_code}.", "sad")
        finally:
            gen.close()
            content[:] = [part for part in content if part.get("text") != PASS_NOTE]     # (only for this question)

        if error is not None:
            self._forget(mark, user_msg)
            self.emotion = error[1]
            if on_emotion is not None:
                on_emotion(self.emotion)
            yield error[0]
            return

        if self.passed:
            self._forget(mark, user_msg)
            return
        if little and not spoken:
            spoken.append("Okay.")
            yield "Okay."
        if spoken:
            # Remember what was actually said, so he can't refer back to a
            # part that got cut.
            self.history.append({"role": "assistant", "content": f"[{self.emotion}] {' '.join(spoken)}"})
        self._inflight = None
        self._strip_images()
        self._trim_history()

    def stop_here(self) -> None:
        """Someone stopped him while he was saying the answer: what he had so far stays in his memory."""
        self._stopped = True

    def abandon(self) -> None:
        """Forget the question being answered right now (the human kept talking)."""
        if self._inflight is not None:
            self._forget(*self._inflight)

    def _forget(self, mark: int, user_msg: dict) -> None:
        # Only cut if that question is still where we left it: a newer one may
        # already have taken its place.
        if mark < len(self.history) and self.history[mark] is user_msg:
            del self.history[mark:]
        self._inflight = None

    def _converse(self, on_emotion: Callable[[str], None] | None, cancelled: threading.Event,
                  asked: dict) -> Iterator[str]:
        """One question (`asked`, its message in the history), possibly several model calls if it uses its
        abilities. Yields sentences as they complete."""
        # The time goes out with this question only. It's never kept in the history, so there is no old time to mix
        # up, and never in the system prompt, whose start has to stay the same for a provider to cache it.
        timed = {**asked, "content": [{"type": "text", "text": time_note()}, *asked["content"]]}
        nudged = False
        question = asked["content"][0]["text"]
        unasked = from_us(question)
        from_web = question.startswith(online.NOTE)   # a web page's words are in it: he only talks
        if unasked:
            size = ""            # (and what he last told stays: they may say yes to more of it)
        else:
            size = reply_size(question, bool(self._size))
            if not size and self._offered and self._size and _YES.search(question):
                size = "story"
            self._size = size
        self._offered = unasked
        # An ordinary answer is limited by how long it takes to say, whatever its sentences (spoken.py). A bit over what the
        # prompt asks for: better a second more than an answer without its end.
        longest = config.REPLY_SECONDS * 1.25
        self.calls_made = []
        if not size and self.seconds_limit is not None:    # a length learned for this person and kind of question:
            try:                                           # never more than REPLY_SECONDS
                longest = max(2.0, min(config.REPLY_SECONDS, float(self.seconds_limit() or config.REPLY_SECONDS))) * 1.25
            except Exception:                              # (learning must never cost him an answer)
                pass
        # A story or a long answer: by its sentences, with room to reach the ending, and for twice as many when they're
        # fragments ("Ship fly far.": under 10 words each).
        most = {"long": config.REPLY_LONG_SENTENCES, "story": config.REPLY_STORY_SENTENCES}.get(size, 0)
        limit = most + 2
        room, enough = limit * 2, 10 * limit
        said = 0                 # sentences spoken so far in this reply, across rounds
        for _ in range(5):
            if cancelled.is_set():
                raise Interrupted()
            stream = self.client.chat.completions.create(
                model=config.MODEL,
                max_tokens=900 if size else 500,  # backstop; the sentence limit does the real work (abilities' arguments need room)
                messages=[{"role": "system", "content": personality.SYSTEM_PROMPT + self.extra_prompt()
                           + (size_rule(size, most) if size else "")},
                          *(timed if m is asked else m for m in self.history)],
                tools=[*TOOLS, *self.extra_tools()] if self.actions else openai.NOT_GIVEN,
                stream=True,
                extra_body=self._extra,
            )
            buf = ""                 # text not yet released as a sentence
            quiet = self.wordless()
            held: list[str] | None = [] if quiet else None   # sentences waiting to see if a wordless call follows
            raw: list[str] = []      # everything the model wrote this round
            tag_decided = False
            calls: dict[int, dict] = {}
            spoken = 0
            capped = False           # said all he may; still listen for an ability he asks for after it
            more = False             # ... and there was more to say
            words = 0                # in what he said
            counted = 0              # sentences, without the exclamations (some: no endless "Amaze!")
            takes = 0.0              # s, to say it
            try:
                for chunk in stream:
                    if cancelled.is_set():
                        raise Interrupted()
                    if not chunk.choices:
                        continue
                    delta = chunk.choices[0].delta
                    for tc in delta.tool_calls or []:
                        entry = calls.setdefault(tc.index, {"id": "", "name": "", "arguments": ""})
                        if tc.id:
                            entry["id"] = tc.id
                        if tc.function is not None:
                            if tc.function.name:
                                entry["name"] = tc.function.name
                            if tc.function.arguments:
                                entry["arguments"] += tc.function.arguments
                    if not delta.content or capped:
                        more = more or bool((delta.content or "").strip())
                        continue
                    raw.append(delta.content)
                    buf += delta.content
                    if self._may_pass and not said and _PASS.match("".join(raw)):
                        self.passed = True
                        return
                    if not tag_decided:
                        buf, tag_decided = self._take_emotion_tag(buf, final=False)
                        if not tag_decided:
                            continue
                        if on_emotion is not None:
                            on_emotion(self.emotion)
                    parts = _SENTENCE_END.split(buf)
                    while len(parts) > 1:  # everything but the last piece is a whole sentence
                        s = _LEAD_IN.sub("", parts.pop(0)).strip()
                        if s and not self._drop(s):
                            if not size and spoken and takes + seconds(s) > longest:
                                capped = True
                                break
                            takes += seconds(s)
                            counted += not _exclaims(s) or spoken - counted >= limit
                            spoken += 1
                            said += 1
                            words += len(s.split())
                            if held is None:
                                yield s
                            else:
                                held.append(s)
                        capped = (counted >= room or (counted >= limit and words >= enough)) if size else spoken >= 9
                        if capped:
                            break
                    buf = " ".join(parts)
                    if capped:
                        more = bool(buf.strip())
                        print(f"  (trimmed reply to {spoken} sentences, about {takes:.0f} s)")
                        buf = ""
            finally:
                stream.close()

            if not tag_decided:
                buf, _ = self._take_emotion_tag(buf, final=True)
                if on_emotion is not None and (buf.strip() or not calls):
                    on_emotion(self.emotion)

            buf = _LEAD_IN.sub("", buf)
            if not size and spoken and takes + seconds(buf) > longest:     # the last sentence counts too
                print(f"  (trimmed reply to {spoken} sentences, about {takes:.0f} s)")
                buf = ""
            if calls:
                # He decided to do something: say any lead-in, run it, tell him what happened.
                if buf.strip() and not self._drop(buf.strip()):
                    said += 1
                    if held is None:
                        yield buf.strip()
                    else:
                        held.append(buf.strip())
                    buf = ""
                for c in calls.values():
                    try:
                        json.loads(c["arguments"] or "{}")
                    except json.JSONDecodeError:   # cut off (max_tokens): sent back as it is, the next call is a 400
                        print(f"  ({c['name']} came with broken arguments: {c['arguments'][:120]})")
                        c["arguments"] = "{}"
                written = "".join(raw)
                if held and any(c["name"] in quiet for c in calls.values()):
                    print(f"  (not said, words before {'/'.join(sorted(quiet))}: {' '.join(held)[:120]})")
                    said -= len(held)
                    written = ""
                else:
                    yield from held or []
                self.history.append({
                    "role": "assistant",
                    "content": _without_thinking(written, self.actions) or (f"[{self.emotion}]" if written.strip() else ""),
                    "tool_calls": [
                        {"id": c["id"], "type": "function",
                         "function": {"name": c["name"], "arguments": c["arguments"] or "{}"}}
                        for _, c in sorted(calls.items())
                    ],
                })
                fresh: bytes | None = None
                all_quick = True
                line = ""                # an ability's own words for what it did, to say as they are
                for _, c in sorted(calls.items()):
                    if cancelled.is_set():
                        raise Interrupted()
                    try:
                        args = json.loads(c["arguments"] or "{}")
                    except json.JSONDecodeError:
                        args = {}
                    action = self.actions.get(c["name"])
                    self.calls_made.append((c["name"], args if isinstance(args, dict) else {}))
                    ok = done = False
                    if from_web:
                        text = "Not now: this is only to tell them what you found. Say it, and use no abilities."
                    elif action is None:
                        text = f"unknown ability {c['name']}"
                    else:
                        try:
                            result = action(args)
                            text, img = result[0], result[1]
                            done = len(result) > 2 and bool(result[2])
                            if len(result) > 3 and len(calls) == 1:
                                line = result[3]
                                # a fifth: only if he hasn't said as much himself (for a question: asked one)
                                if len(result) > 4 and any("?" in s or "?" not in line for s in self._saying):
                                    line = ""
                            ok = True
                        except Exception as e:  # the robot didn't cooperate; say so
                            text, img = f"could not do that: {e}", None
                        if img:
                            fresh = img
                    all_quick = all_quick and ok and (c["name"] in self.quick or done)
                    print(f"  [{c['name']} {args} -> {text}]")
                    self.history.append({"role": "tool", "tool_call_id": c["id"], "content": text})
                if fresh is not None:
                    self.history.append({
                        "role": "user",
                        "content": [{"type": "text", "text": "Camera view after moving:"}, _image_part(fresh)],
                    })
                if line:
                    self.emotion = "happy"
                    if on_emotion is not None:
                        on_emotion(self.emotion)
                    yield line
                    return
                if all_quick and said:
                    return   # done, and he already said so
                continue

            if not "".join(raw).strip() and not nudged:
                # Some models go quiet right after using an ability. Ask once.
                nudged = True
                self.history.append({"role": "user", "content": "(Tell your human what you just did, in one short line.)"})
                continue
            if nudged and self.history and self.history[-1].get("role") == "user":
                self.history.pop()  # don't keep the nudge in the transcript
            yield from held or []
            tail = buf.strip()
            if tail and self._drop(tail):
                tail = ""
            if tail:                 # (nothing is left in it once he's capped)
                yield tail
            elif more and size == "story":
                yield personality.STORY_CUT_LINE    # cut short: let it sound finished
            elif not spoken and not tail:
                self.emotion = "thinking"
                if on_emotion is not None:
                    on_emotion(self.emotion)
                yield "Hmm. Words did not come. Ask again."
            return

        self.emotion = "thinking"
        if on_emotion is not None:
            on_emotion(self.emotion)
        yield "Too many things at once. Ask again, human."

    def _drop(self, sentence: str) -> bool:
        """A sentence not to say: thinking out loud, or one `unsayable` won't have."""
        if _thinking_aloud(sentence, self.actions):
            return True
        if self.unsayable(sentence):
            print(f"  (not said, it gives the game away: {sentence[:120]})")
            return True
        return False

    def _take_emotion_tag(self, buf: str, final: bool) -> tuple[str, bool]:
        """Look for "[happy] " at the start of the reply. Returns (text with the
        tag removed, decided). Not decided means: need more text to know."""
        lead = buf.lstrip()
        if not lead:
            return buf, final
        if not lead.startswith("["):
            return buf, True
        if "]" in lead:
            m = _EMOTION_TAG.match(lead)
            if m:
                candidate = m.group(1).lower()
                if candidate in config.EMOTIONS:
                    self.emotion = candidate
                    return _EMOTION_TAG.sub("", lead, count=1), True
                if not config.TTS_ACTING:
                    return _EMOTION_TAG.sub("", lead, count=1), True
            if config.TTS_ACTING:
                return self._take_acting_lead(lead, final)
            return buf, True
        if final or len(lead) > 24:
            return buf, True  # a "[" with no "]" in sight: not a tag
        return buf, False

    def _take_acting_lead(self, lead: str, final: bool) -> tuple[str, bool]:
        """A voice that acts (config.TTS_ACTING): the model sometimes puts a direction where the emotion tag goes.
        "[excited, talking fast] Hah!" -> excited + "[talking fast] Hah!"; "[sighs] [sad] Oh." -> sad + "[sighs] Oh."
        Anything else stays as written, for the voice to perform."""
        m = re.match(r"\[([^\[\]]*)\]\s*", lead)
        if not m:
            return lead, True
        first, _, rest = m.group(1).partition(",")
        if first.strip().lower() in config.EMOTIONS:
            self.emotion = first.strip().lower()
            return (f"[{rest.strip()}] " if rest.strip() else "") + lead[m.end():], True
        after = lead[m.end():]
        if not after or (after.startswith("[") and "]" not in after):
            return lead, final or len(lead) > 80      # the emotion tag may be next: wait for it
        m2 = _EMOTION_TAG.match(after)
        if m2 and m2.group(1).lower() in config.EMOTIONS:
            self.emotion = m2.group(1).lower()
            return lead[:m.end()] + after[m2.end():], True
        return lead, True

    def _strip_images(self) -> None:
        """Replace old camera frames with a note. Keeping every image in the
        history would make each later question cost far more."""
        for m in self.history:
            if m.get("role") == "user" and isinstance(m.get("content"), list):
                parts = [p for p in m["content"] if p.get("type") == "text"]
                if len(parts) != len(m["content"]):
                    parts.append({"type": "text", "text": "(a camera image was attached here)"})
                m["content"] = parts

    def _trim_history(self) -> None:
        max_msgs = config.MAX_HISTORY_TURNS * 2
        if len(self.history) > max_msgs:
            cut = len(self.history) - max_msgs
            # Never start the history on a tool result: back up to a user turn.
            while cut < len(self.history) and self.history[cut].get("role") != "user":
                cut += 1
            del self.history[:cut]
