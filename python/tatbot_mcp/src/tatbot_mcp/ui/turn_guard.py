"""Limits for model proposals. Operator controls and backend interlocks stay independent."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Any

from tatbot_mcp.backend import ESTOP_LATCHES
from tatbot_mcp.scan_sites import SIDES, catalogue

# How people name a part where its plain names will not do. "arm" alone is the robot's own as often as the visitor's, so
# it needs a word before it; a right-hand side is no hand, and somebody on their back asks for no scan of it.
_PARTS = {"forearm": [r"(?:forearm|(?<=my )arm|(?<=left )arm|(?<=right )arm|(?<=left-)arm|(?<=right-)arm)"],
          "hand": [r"(?:back of (?:my|the|your|his|her|their) (?:(?:left|right) )?hand|(?<!by )(?<!other )(?<!a )hand(?![ -]side))"],
          "back": [r"(?:(?:upper|middle|mid|lower) back|spine|(?:(?<=scan my )|(?<=scan the )|(?<=scan of my ))back(?! of))"]}
_FAKE = "(?:silicone|silicon|practice|rubber|fake|dummy|plastic|mannequin)"
# Which way the head is turned is not the side to scan, and how to press or a promise to hold still is not a "no".
_HEAD_TURN = re.compile(
    r"\b(?:head|face|chin|nose|looking|facing|turned|tilted)(?:'s)?(?: (?:is|turned|tilted|pointing|facing|looking|a|bit|little"
    r"|slightly|already|now|over|all|the|way))*(?: to(?:wards?)?)?(?: (?:the|my|your))? (?:left|right)\b"
    r"(?! (?:side of|forearm|arm|neck|carotid))")
_MANNER = re.compile(
    r"\b(?:don't|do not) (?:press|push|go|be)(?: \w+)? (?:hard|deep|fast|rough)\b|\bnot (?:too|so) \w+\b"
    r"|\bi(?:'m| am| will|'ll) not (?:move|moving|going to move)\b|\bi won't move\b"
    r"|\b(?:don't|do not) start (?:twice|again)\b")   # a limit on repeats is not a cancellation of the request
_NOT_NOW = re.compile(
    r"\b(?:don't|do not|not|never|without|stop|cancel|planning|explain|instead|neither|avoid|skip|unless|wait|how|would happen)\b"
    r"|\bno (?:scan|motion|movement|action|start)\b")
_START = re.compile(
    r"\b(?:start|begin|run|perform|initiate|try|take an?|do (?:an?|one|the|my|his|her)|go ahead"
    r"|(?:scan|ultrasound) (?:my|the|that|his|her|their|it|both|left|right)"
    r"|(?:i want|i'd like|i would like|give me|can i (?:have|get)) (?:an?|one|the) (?:\w+ ){0,2}(?:scan|ultrasound|sweep))\b")


# A sentence that asks about a scan is not a request for one; "can you" and "would you" are.
_ASKS = re.compile(
    r"^\W*(?:(?:ok(?:ay)?|hey|hi|hello|so|and|but|well|um+|uh+|robot|tatbot|please|now)\W+)*"
    r"(?:did|does|is|are|am|was|were|should|shall|why|what|who|where|which|have|has|had|do (?:you|i|we|they)"
    r"|when (?:will|do|does|did|is|are|can|should))\b")
_WHOSE = "(?: (?:my|the|your|his|her|their))?"
# What may stand around a part or a side in an answer such as "the right one, please"; any other word makes it no answer.
_AROUND = re.compile(
    r"\b(?:yes|yeah|yep|ok(?:ay)?|please|thanks|thank you|just|now|first|so|um+|uh+|oh|sorry|actually|i mean|i meant|it's|it is"
    r"|the|my|his|her|their|your|a|on|of|one|side|hand|scan|do|both)\b|[\W_]+")
ASK_THE_REST = ("Ask the visitor for what is missing: the part, or left or right if they have two of it. Then end your turn: "
                "their answer alone, such as \"right\", is enough.")
ASK_AGAIN = ("Ask the visitor to say the whole request in one sentence, with the part, and left or right if they have two of "
             "it, such as: scan my right forearm, or: scan the block.")
_ANSWER_S = 120.0   # a "right" later than this answers something else, or is somebody else's


def _names_side(text: str, part: str, side: str) -> bool:
    return bool(re.search(
        rf"\b{side}(?:-hand)?(?: side)?(?: of)?{_WHOSE}[ -]+{part}\b"
        rf"|\b{part}(?: scan| ultrasound)?,?(?: on| at)?{_WHOSE} {side}\b", text))


def _asks_for_a_start(text: str) -> bool:
    return any(_START.search(sentence) and not _ASKS.search(sentence) for sentence in re.split(r"[.!?;]", text))


def _pattern(phrase: str) -> str:
    """What a visitor says for one of a part's names (config/scan-sites.json): its plural, "my" or the side inside "back
    of my right knee", and any word for a part that is nobody's before a silicone one."""
    words = phrase.replace("silicone ", f"{_FAKE} (?:(?:left|right) )?", 1)
    words = words.replace(" of ", f" of{_WHOSE} (?:(?:left|right) )?", 1)
    return words if words.endswith("s") else words + "s?"


def _parts_named(text: str, parts: dict[str, list[str]]) -> tuple[dict[str, set[str]], str]:
    """Each part named in the text, with the sides said of it, and the text without them. The longest names are read
    first and taken out, so a silicone arm is not a forearm too, nor the back of a knee a knee."""
    named: dict[str, set[str]] = {}
    for pattern, part in sorted(((p, part) for part, ps in parts.items() for p in ps), key=lambda row: -len(row[0])):
        said = [m.group(0) for m in re.finditer(rf"\b{pattern}\b", text)]
        if said:
            named.setdefault(part, set()).update(
                side for side in SIDES if _names_side(text, pattern, side) or any(re.search(rf"\b{side}\b", s) for s in said))
            text = re.sub(rf"\b{pattern}\b", " _ ", text)
    return named, text


@dataclass(frozen=True)
class ScanRequest:
    """What a visitor's words say of a scan: its one part, the sides said of that part, and every side said. `answered`
    is a side given alone in answer to the kiosk, which holds for the part they name next."""

    part: str | None
    sides: frozenset[str] = frozenset()
    said: frozenset[str] = frozenset()
    answered: frozenset[str] = frozenset()

    def site(self, sites: tuple[str, ...]) -> str | None:
        """The one site asked for, or None while the part, or its side where a person has two, is missing."""
        if self.part in sites:   # a part with no sides
            return self.part
        site = f"{self.part}:{next(iter(self.sides), '')}"
        return site if len(self.said) == 1 and self.said == self.sides and site in sites else None


def _asked_part(text: str, sites: tuple[str, ...], practice: bool) -> tuple[ScanRequest, str]:
    """The one part the text names, with its sides, and the text without it. On a practice part, as the screen's switch
    says, "the arm" is the silicone one."""
    known = catalogue()   # a simulator's scene has places of its own, called by their names
    rows = {p: known.get(p) or {"say": [p.replace("-", " ")]} for p in dict.fromkeys(site.partition(":")[0] for site in sites)}
    named, rest = _parts_named(text, {p: _PARTS.get(p) or [_pattern(w) for w in row["say"]] for p, row in rows.items()})
    if not named and practice:
        bare = {p: [rf"(?<!robot )(?<!robot's )(?<!your ){w.removeprefix('silicone ')}" for w in row["say"] if "silicone " in w]
                for p, row in rows.items()}
        named, rest = _parts_named(text, bare)
    said = frozenset(re.findall(r"\b(left|right)\b", text))
    if len(named) != 1:
        return ScanRequest(None, said=said), rest
    part, sides = named.popitem()
    stand_in = next((p for p, row in rows.items() if practice and not sides and row.get("of") == part), part)
    return ScanRequest(stand_in, frozenset(sides), said), rest


def _plain(text: str) -> str:
    text = re.sub(r"\bright now\b", "now", text.casefold().replace("’", "'"))
    return _MANNER.sub("", _HEAD_TURN.sub("", text))


def scan_request(text: str, sites: tuple[str, ...], practice: bool = False) -> ScanRequest | None:
    """What a request to start a scan names, or None when the text is no such request."""
    text = _plain(text)
    if not re.search(r"\b(?:scan(?:ning)?|ultrasound|sweep)\b", text) or _NOT_NOW.search(text) or not _asks_for_a_start(text):
        return None
    return _asked_part(text, sites, practice)[0]


def requested_site(text: str, sites: tuple[str, ...] = ("forearm:left", "forearm:right"), *, practice: bool = False,
                   ) -> str | None:
    """The single scan site this request names, with its side where a person has two. A practice part has no side."""
    asked = scan_request(text, sites, practice)
    return asked.site(sites) if asked else None


def _asks_side(reply: str, part: str | None, sites: tuple[str, ...]) -> tuple[bool, str | None]:
    """Whether the kiosk's words ask for a side, and of which part: the visitor's own, or the one the question names when
    they named none. Another part's side is not theirs to have answered."""
    asks = " ".join(s for s in re.split(r"[.!?;\n]", _plain(reply))
                    if re.search(r"\bwhich (?!way\b)\w+", s) or {"left", "right"} <= set(re.findall(r"\w+", s)))
    asks = re.sub(r"\bmy arm\b", "", asks)   # its own arm is no visitor's
    named = _asked_part(re.sub(r"\b(?:which|(?<!part of )your) arm\b", "left arm", asks), sites, False)[0].part
    return bool(asks) and (part is None or named in (part, None)), part or named


def _short_answer(text: str, before: ScanRequest, reply: str, sites: tuple[str, ...], practice: bool) -> ScanRequest | None:
    """The request `before` as this answer to the kiosk's `reply` completes it ("right", "the left one", "my right calf"),
    or None when the text says anything more than a part or a side."""
    answer, rest = _asked_part(_plain(text), sites, practice)
    if "?" in text or _AROUND.sub("", re.sub(r"\b(?:left|right)\b", "", rest)):
        return None
    if answer.part:
        if answer.said and answer.part == "hand" and before.part not in ("hand", None) and "hand" not in reply.casefold():
            return None   # "right hand", said of another part, may be its right-hand side
        return answer if answer.said else ScanRequest(answer.part, *[before.answered] * 3)
    said = frozenset(SIDES) if re.search(r"\bboth\b", rest) else answer.said
    asked, part = _asks_side(reply, before.part, sites)
    return ScanRequest(part, said, said, said) if said and asked else None


def motion_request(name: str, args: dict[str, Any]) -> bool:
    if name == "calibrate":
        return args.get("action", "calibrate") == "calibrate"
    return name == "draw" or (name == "ultrasound_scan" and args.get("action") == "start")


def interlock(live: dict[str, Any], name: str = "") -> str | None:
    """Why `name` may not move the arm now. A calibration starts a stopped stack itself, and the arm's wake checks the
    E-stop, so a stack that is down stops every start but that one. Its start also lands an arm that a stop, released
    since, left latched."""
    arm = live.get("arm") or {}
    starts_afresh = name == "calibrate"
    if live.get("reachable") is not True:
        return "The robot is unreachable."
    if arm.get("estop_ok") is not True:
        return "The E-stop is pressed or its release is unconfirmed. Ask: can you release the palette's emergency stop button?"
    if arm.get("latched") is not False and not (starts_afresh and arm.get("latch_reason") in ESTOP_LATCHES):
        return "The safety latch is not clear."
    if arm.get("controller_error") is not False:
        return "The controller has not reported clear."
    if arm.get("stack_up") is not True and not starts_afresh:
        return "The drawing stack is not up."
    if any((live.get(k) or {}).get("status") == "running" for k in ("active_draw", "active_scan", "active_calibrate")):
        return "A task is running. Check its status."
    return None


@dataclass
class TurnGuard:
    site: str | None
    request: ScanRequest | None = None   # what this turn's words asked to scan, whole or not
    replied: str = ""         # the kiosk's words that ended this turn, and when
    replied_s: float = 0.0
    polled: set[str] = field(default_factory=set)
    attempted: bool = False
    stopped: bool = False
    said_stop: bool = False   # the visitor's own words this turn were a stop
    landing: str = ""         # "asked" of the arm, then "only" when it stopped no run
    blocked: bool = False

    def next_turn(self, text: str, sites: tuple[str, ...], *, practice: bool = False, said_stop: bool = False) -> TurnGuard:
        """The guard of the visitor's next message. A short answer to the kiosk's question completes the request it
        follows; any other message, a stop or a start already sent leaves nothing to complete."""
        request = scan_request(text, sites, practice)
        waits = self.request is not None and not (self.attempted or self.stopped or said_stop)
        if request is None and waits and time.monotonic() - self.replied_s < _ANSWER_S:
            request = _short_answer(text, self.request, self.replied, sites, practice)
        return TurnGuard(request.site(sites) if request else None, request, said_stop=said_stop)

    def reply(self, words: str) -> None:
        self.replied, self.replied_s = words, time.monotonic()

    def check(self, name: str, args: dict[str, Any], live: dict[str, Any] | None) -> dict[str, Any] | None:
        if live is None:
            return self._moves_nothing(name, args.get("action", "status"))
        if self.attempted or self.stopped or self.blocked or self._landing_ends_it(name):
            return _deny("repeat", "No further starts this turn. Check status once if the result is uncertain.")
        if reason := interlock(live, name):
            self.blocked = True
            return _deny("interlock", reason + " Wait for fresh state and a new visitor request.")
        if name == "ultrasound_scan":
            if not self.site:
                return _deny("clarify", ASK_THE_REST if self.request else ASK_AGAIN)
            if args.get("site_id") != self.site:
                return _deny("site", f"The request requires site_id={self.site}. No start was sent.")
        self.attempted = True
        # A preflight read does not consume the one post-start acknowledgement check.
        self.polled.discard("ultrasound_scan" if name == "ultrasound_scan" else "task_status")
        return None

    def _moves_nothing(self, name: str, action: str) -> dict[str, Any] | None:
        """A stop, which is never held back and ends this turn's starts, or a look, which is allowed once."""
        if name == "stop_or_land":
            self.landing = "asked"
        if name == "ultrasound_scan" and action == "stop":
            self.stopped = True
        if name == "task_status" or (name == "ultrasound_scan" and action == "status"):
            if name in self.polled:
                return _deny("poll_limit", "Already checked. Report the last result now and wait for the visitor.")
            self.polled.add(name)
        return None

    def answered(self, name: str, result: dict[str, Any]) -> None:
        """Note a landing that stopped no run."""
        if name == "stop_or_land" and result.get("status") in ("landed", "already_landed") and not result.get("task"):
            self.landing = "only"

    def _landing_ends_it(self, name: str) -> bool:
        """Whether a landing this turn leaves no start after it. One that stopped nothing leaves the calibration it was
        asked for with: a person who had released the button had to ask for that once more. `stopped`, which a visitor's
        stop sets at any moment, is not this method's to undo."""
        return bool(self.landing) and (self.landing != "only" or name != "calibrate" or self.said_stop)


def _deny(reason: str, message: str) -> dict[str, Any]:
    return {"ok": False, "status": "refused", "guard": reason, "message": message, "dispatched": False}
