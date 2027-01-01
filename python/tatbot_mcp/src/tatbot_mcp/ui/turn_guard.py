"""Limits for model proposals. Operator controls and backend interlocks stay independent."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Any

from tatbot_mcp.backend import ESTOP_LATCHES, TOOL_WORDS
from tatbot_mcp.scan_sites import SIDES, catalogue, site_words
from tatbot_mcp.ui.ink_words import unsaid_inks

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
    r"|(?:i want|i'd like|i would like|give me|can i (?:have|get)|(?:my \w+|he|she|they) (?:wants?|needs?|would like)|(?:he|she|they)'d like)"
    r" (?:an?|one|the) (?:\w+ ){0,2}(?:scan|ultrasound|sweep)"
    r"|(?:wants?|needs?|like) (?:to (?:have|get) )?(?:my|his|her|their) (?:\w+ ){1,5}scanned)\b")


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
ASK_YES = ("Nothing was started, because their words do not ask for a scan outright. Ask them exactly this, and end your turn: "
           "\"Shall I scan the {where} now?\" Their yes is enough.")
# A yes to that question, and nothing more.
_YES = re.compile(r"\b(?:yes|yeah|yep|yup|sure|ok(?:ay)?|please(?: do)?|go ahead|go for it|do (?:it|that)|let's (?:do it|do that|go)"
                  r"|sounds good|of course|absolutely|definitely)\b")
_ANSWER_S = 120.0   # a "right" later than this answers something else, or is somebody else's
_PUT_RIGHT_S = 600.0   # the time to switch the probe on, or to find the button, after a start refused for it

# "Go on", and what a person says once they have put right what kept their scan from starting.
_THE_SCAN = r"(?: (?:it|that|this|the (?:scan|ultrasound|sweep)))?"
_GO_ON = re.compile(
    r"\b(?:continue|carry on|go (?:on|ahead)|proceed|resume|retry|keep going|let's go"
    rf"|(?:try|start|begin|run|do|scan){_THE_SCAN}(?: (?:again|now|once more))+"
    rf"|(?:try|start|begin|run){_THE_SCAN}(?: please)?(?=\W*$))\b")
# Of a scan that did start, only these: "ready" and "go ahead" may answer something else by then.
_AGAIN = re.compile(rf"\b(?:continue|carry on|go on|resume|keep going|re-?start{_THE_SCAN}"
                    rf"|(?:try|start|begin|run|do|scan){_THE_SCAN}(?: (?:again|once more))+)\b")
_IS_RIGHT = re.compile(
    r"\b(?:probe|wand|ultrasound|it|that|everything|button|stop|stickers?|i)(?:'s|'m| is| are| am)"
    r"(?: (?:now|already|all|back|fully|just))*"
    r" (?:on|ready|connected|joined|streaming|running|working|fitted|attached|mounted|out|released|clear|visible|uncovered|done|fixed|set)\b"
    r"|(?:'s| is| has been|'s been| was)(?: (?:now|just|already))* (?:turned|switched|powered|plugged) (?:back )?(?:on|in)\b"
    r"|\bi(?:'ve| have)?(?: just| now)* (?:turned|switched|powered|plugged|released|twisted|pulled|connected|reconnected|unfroze"
    r"|fixed|charged|cleared|uncovered|fitted|attached|mounted|put)\b"
    r"|^\W*(?:(?:ok(?:ay)?|now|all|and|i'm|we're)\W+)*(?:yes|yep|yeah|ready|done|fixed)(?:\W+(?:now|please|thanks|thank you))*\W*$")
_NOT_YET = re.compile(r"\b(?:\w+n't|will|later|before|after|when|if|once(?! more)|until|almost|nearly|about to|going to"
                      r"|in a (?:minute|moment|second|bit|while))\b|'ll\b")
_OTHER_TASK = re.compile(r"\b(?:calibrat\w*|draw\w*|tattoo\w*|design\w*|preview\w*|print\w*|measur\w*|explain|tell|show|sleep|shut)\b")

# What people call a tool, the longest names first. The palette's touch probe is no tool of the arm's.
_TOOLS = (("rotary_pen", r"tattoo(?:ing)? (?:pen|machine|gun)|rotary(?: pen)?|needles?|(?:needle )?cartridge"),
          ("ultrasound_probe", r"(?:ultrasound )?(?:probe|wand)|ultrasound"),
          ("marker", r"(?:(?:felt|marker|paint)(?:[ -]tip)? )?pen|marker(?: pen)?|paint stick"))
_TOOL = "(?:" + "|".join(f"(?P<{kind}>{names})" for kind, names in _TOOLS) + r")(?: tool)?\b"
_LEAD = r"(?:(?:on|in|back|the|a|an|my|our|your|this|that|new|other|black|felt) )*"
_PLACE = r"(?:arm|robot|mount|holder|wrist)"
_AWAY = rf"(?! (?:down|away|aside|off|on the (?!{_PLACE})|in (?:the|its|a) (?!{_PLACE})))"
_NOW = r"(?: (?:now|already|all|back|currently|still|just))*"
_IS_ON = rf"(?:'s| is| has been){_NOW} (?:attached|mounted|fitted|installed|equipped|(?:on|in) the {_PLACE})\b"
_MOUNTED = tuple(re.compile(pattern) for pattern in (
    # "I attached the pen tool", "just put the probe on the arm"; "put gel on the probe" mounts nothing
    rf"\b(?:attached|mounted|fitted|installed|equipped|loaded|put(?: on)?) {_LEAD}{_TOOL}{_AWAY}",
    # "I swapped the probe for the marker", "switched to the pen"
    rf"\b(?:swapped|switched|changed|replaced)\b.*?\b(?:to|for|with) {_LEAD}{_TOOL}",
    # "the marker is on the arm", "the pen is attached"
    rf"\b{_TOOL}{_IS_ON}",
    # "the tool on the arm is the marker", "the currently equipped tool is the marker"
    rf"\btool(?: (?:on|in) the {_PLACE})?(?:'s| is){_NOW} {_LEAD}{_TOOL}"))
# "The tool is on the robot": one is on, and nobody said which.
_SOME_TOOL = re.compile(rf"\btool(?:{_IS_ON}|(?:'s| is){_NOW} on\b)"
                        r"|\b(?:attached|mounted|fitted|installed|equipped|loaded|swapped|switched|changed|put(?: on)?)"
                        rf" {_LEAD}tool\b")
_NOT_THIS_TOOL = re.compile(rf",? (?:and )?not {_LEAD}{_TOOL}")   # "the marker, not the probe" names the marker
# "The pen is on" is a tool on the arm; of a probe it says that it is switched on.
_PEN_ON = re.compile(rf"\b{_TOOL}(?:'s| is)(?: (?:now|back))* on\b(?! the (?!{_PLACE}))")
_NOT_MOUNTED = re.compile(r"\b(?:not|never|\w+n't|will|going to|want to|need to|before|when|if|once|until|should|could|let me|how)\b")
_CALIBRATE_IT = re.compile(rf"\b(?:re)?calibrat\w+ (?:of |for |with )?(?:it|this|that|{_LEAD}(?:{_TOOL}|tool\b))")
WHICH_TOOL = ("They did not say which tool is on the arm, and the robot cannot sense it. Record and start nothing: say which "
              "tool the robot has on record (`fitted_tool_kind`), and ask whether that is the one on the arm now.")


def _statements(text: str) -> list[str]:
    """The sentences that may say what is on the arm: no question, no plan and no "not yet"."""
    sentences = re.split(r"[.!?;\n]", _NOT_THIS_TOOL.sub("", _plain(text).replace("touch probe", "ball")))
    return [s for s in sentences if not _ASKS.search(s) and not _NOT_MOUNTED.search(s)]


def tools_named(text: str) -> set[str]:
    """Every kind of tool these words name, but for one they say it is not."""
    words = _NOT_THIS_TOOL.sub("", _plain(text).replace("touch probe", "ball"))
    return {kind for match in re.finditer(rf"\b{_TOOL}", words) for kind, _ in _TOOLS if match[kind]}


def mounted_tool(text: str) -> str | None:
    """The kind of tool these words say is on the arm now, or None. The robot cannot sense a swap, and a calibration
    asked for with one ran on the tool before it (2026-12-28: "I attached the pen tool. Can you calibrate it?")."""
    kinds = set()
    for sentence in _statements(text):
        said = next(filter(None, (pattern.search(sentence) for pattern in _MOUNTED)), None)
        on = _PEN_ON.search(sentence) if said is None else None
        if match := said or (on if on and not on["ultrasound_probe"] else None):
            kinds.add(next(kind for kind, _ in _TOOLS if match[kind]))
    return kinds.pop() if len(kinds) == 1 else None


def tool_to_calibrate(text: str) -> str:
    """The kind of tool these words ask to calibrate, "it" for one they do not name, or ""."""
    asked = _CALIBRATE_IT.search(_plain(text).replace("touch probe", "ball"))
    return next((kind for kind, _ in _TOOLS if asked[kind]), "it") if asked else ""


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
    """The one part the text names, with its sides, and the text without it. With a practice part on the
    screen "the arm" is the silicone one, and "my arm" is still theirs."""
    practice = practice and not re.search(r"\bmy\b", text)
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
    if not re.search(r"\b(?:scan(?:ning|ned)?|ultrasound|sweep)\b", text) or _NOT_NOW.search(text) or not _asks_for_a_start(text):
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


def _asked_which(said: str, reply: str) -> bool:
    """Whether the kiosk's `reply` asks which part to scan, of a visitor whose words were about a scan and no start of one
    ("can you look inside my arm with the ultrasound?"): the part they then name is the start."""
    about = re.search(r"\b(?:scan(?:ning)?|ultrasound)\b", _plain(said)) and not _NOT_NOW.search(_plain(said))
    asks = [q for q in re.findall(r"[^.!?\n]*\?", reply.casefold())
            if re.search(r"\b(?:which|what part|where)\b|\bleft\b.*\bright\b|\bright\b.*\bleft\b", q)]
    return bool(about and asks) and not any(re.search(r"\b(?:draw\w*|design|picture)\b", q) for q in asks)


def _says_yes(text: str, site: str, reply: str, sites: tuple[str, ...], practice: bool) -> ScanRequest | None:
    """The scan of `site` the kiosk's `reply` offered, when this answer is a yes to it or names it, and says no more."""
    words, (part, _, side) = _plain(text), site.partition(":")
    if site not in sites or "?" not in reply or site_words(site) not in reply.casefold() or "?" in text or _NOT_NOW.search(words):
        return None
    answer, rest = _asked_part(words, sites, practice)
    sides = frozenset({side} - {""})
    named = answer.part == part and answer.said in (frozenset(), sides)
    if not (named or (answer.part is None and not answer.said and _YES.search(words))):
        return None
    if _AROUND.sub("", re.sub(rf"\b{side or part}\b", "", _YES.sub("", rest))):
        return None
    return ScanRequest(part, sides, sides)


def _goes_on(text: str, before: ScanRequest, sites: tuple[str, ...], practice: bool, ran: bool = False) -> bool:
    """Whether these words ask for the scan `before` to go on, or say that what kept it from starting is put right. One
    that `ran` waits for nothing: only words that ask for it again do. A "no", a "not yet", another part or side, or
    another task is none of that."""
    words = re.sub(r"\b(?:all|that's) right\b", "ok", _plain(text))
    tool = mounted_tool(text)
    # Another tool put on puts nothing right for a scan: "I put the marker back on" took up one refused for the probe.
    if _NOT_NOW.search(words) or _NOT_YET.search(words) or _OTHER_TASK.search(words) or tool not in (None, "ultrasound_probe"):
        return False
    said = [s for s in re.split(r"[.!?;,\n]", words) if not _ASKS.search(s)]
    if not (any(_AGAIN.search(s) for s in said) if ran else
            tool or any(_GO_ON.search(s) or _IS_RIGHT.search(s) for s in said)):
        return False
    for mounted in _MOUNTED:   # "I put the probe on the arm" names no part to scan
        words = re.sub(rf"{mounted.pattern}(?: (?:on|in|to|onto) the {_PLACE}\b)?", " ", words)
    asked, rest = _asked_part(words, sites, practice)
    same_part = asked.part == before.part or (asked.part is None and " _ " not in rest)   # none named, not several
    return same_part and asked.said in (frozenset(), before.said)


def _only_asks(text: str) -> bool:
    """A question that asks for nothing else, such as how to switch the probe on."""
    words = _plain(text)
    return ("?" in text or bool(_ASKS.search(words))) and not _OTHER_TASK.search(words) and not re.search(
        r"\b(?:stop|cancel|never|instead|skip|don't|do not|no)\b", words)


def motion_request(name: str, args: dict[str, Any]) -> bool:
    if name == "calibrate":
        return args.get("action", "calibrate") == "calibrate"
    return name == "draw" or (name == "ultrasound_scan" and args.get("action") == "start")


# Yes to a restart of the arm's software, or a request for one: it wakes the arm, and somebody had pressed the red button.
_RESTART = re.compile(
    r"\b(?:yes|yeah|yep|yup|sure|ok(?:ay)?|go ahead|of course|absolutely|definitely|sounds good|re-?start|re-?boot|reset|fix|wake"
    r"|start (?:it|up|again|the (?:arm|robot|software))|try (?:it |that )?again"
    r"|(?:turn|switch|bring|power)\b.{0,30}\b(?:on|back|up))\b")
ASK_RESTART = ("Nothing was restarted, because they have not said yes to it. Tell them what keeps the arm from working, ask them "
               "to twist the red button on its control box out if it is in, and ask: \"May I restart the arm's software?\" "
               "Then end your turn. Their yes is enough.")
BUSY = "A task is running. Check its status."


def interlock(live: dict[str, Any], name: str = "") -> str | None:
    """Why `name` may not move the arm now. A stack that is down is no reason: a calibration, a scan and a drawing each start
    it, and the arm's wake checks the E-stop. A calibration also lands an arm that a stop, released since, left latched, and
    its start clears the red button's on the control box."""
    arm = live.get("arm") or {}
    starts_afresh = name == "calibrate"
    if live.get("reachable") is not True:
        return "The robot is unreachable."
    if arm.get("estop_ok") is not True:
        return "The E-stop is pressed or its release is unconfirmed. Ask: can you release the palette's emergency stop button?"
    if arm.get("control_box_stop") is True and arm.get("stack_up") is not False:
        if not starts_afresh:
            return ("The red button on the arm's control box was pressed, and the arm's software has not restarted since. Say "
                    "so, ask them to twist it out, and ask whether you may restart it. On their yes call "
                    "calibrate(action='restart_stack').")
    elif arm.get("latched") is not False and not (starts_afresh and arm.get("latch_reason") in ESTOP_LATCHES):
        return "The safety latch is not clear."
    elif arm.get("controller_error") is not False:
        return "The controller has not reported clear."
    if any((live.get(k) or {}).get("status") == "running" for k in ("active_draw", "active_scan", "active_calibrate")):
        return BUSY
    if arm.get("overhead_moved") is True and name in ("draw", "ultrasound_scan"):   # the arm would wake, wait and never go on
        return ("The overhead camera has moved since it was calibrated, and the arm does not go on until it is calibrated. Say so, "
                "and ask whether to calibrate the overhead camera now. On their yes call calibrate(what='overhead_camera').")
    return None


@dataclass
class TurnGuard:
    site: str | None
    request: ScanRequest | None = None   # what this turn's words asked to scan, whole or not
    held_up: bool = False     # that scan was refused before it started: it waits for what they put right
    waiting: ScanRequest | None = None   # a scan held up earlier, while they ask how to put it right
    ran: ScanRequest | None = None       # the scan last started here, for "start it again"
    offered: str = ""         # the site of a start held back this turn until they say yes to it
    replied: str = ""         # the kiosk's words that ended this turn, and when
    replied_s: float = 0.0
    polled: set[str] = field(default_factory=set)
    attempted: bool = False
    stopped: bool = False
    said_stop: bool = False   # the visitor's own words this turn were a stop
    landing: str = ""         # "asked" of the arm, then "only" when it stopped no run
    blocked: bool = False
    unplaced: bool = False    # the place or spot they asked for this turn was refused
    mounted: str | None = None      # the kind of tool this turn's words put on the arm, until it is recorded
    unnamed: bool = False           # they say a tool is on the arm, and not which
    named: set[str] = field(default_factory=set)   # the tools a swap may record: named now, or by the kiosk just before
    calibrates: str = ""            # the tool they ask to calibrate (tool_to_calibrate)
    swaps_to: str = ""              # the tool the kiosk last read a swap's checklist for
    said: str = ""                  # this turn's words, and what both said just before them
    before: str = ""
    palette: dict[str, str] = field(default_factory=dict)   # the caps on record, where the robot state shows them

    def next_turn(self, text: str, sites: tuple[str, ...], *, practice: bool = False, said_stop: bool = False) -> TurnGuard:
        """The guard of the visitor's next message. A short answer to the kiosk's question completes the request it
        follows, and "it's on now, go on" takes up a whole one that was refused, or that waited for the probe. Any other
        message, a stop or a start already sent leaves nothing to complete; a scan that ran is only started again."""
        request, held_up, waiting = scan_request(text, sites, practice), False, None
        before = None if said_stop or self.stopped or (self.attempted and not self.held_up) else self.request or self.waiting
        if before is None and not (said_stop or self.stopped or self.attempted) and _asked_which(self.said, self.replied):
            before = ScanRequest(None)
        since = time.monotonic() - self.replied_s
        ran = None if _OTHER_TASK.search(_plain(text)) else self.ran
        if before is not None and since < (_PUT_RIGHT_S if self.held_up or "ultrasound_probe" in tools_named(text) else _ANSWER_S):
            if (request is None or request.part is None) and before.site(sites) and _goes_on(text, before, sites, practice):
                request, held_up = before, self.held_up
            elif request is None:
                request = _short_answer(text, before, self.replied, sites, practice) if since < _ANSWER_S else None
                held_up = self.held_up and request is None and _only_asks(text)
                waiting = before if held_up else None
        if request is None and self.offered and not (said_stop or self.stopped) and since < _ANSWER_S:
            request, waiting = _says_yes(text, self.offered, self.replied, sites, practice), None
        if ran and (request is None or request.part is None) and not said_stop and since < _PUT_RIGHT_S and _goes_on(
                text, ran, sites, practice, ran=True):
            request, waiting = ran, None
        return TurnGuard(request.site(sites) if request else None, request, held_up, waiting, ran, said_stop=said_stop, said=text,
                         before=f"{self.said}\n{self.replied}", **self._tool_said(text))

    def forget(self, ran: bool = False) -> None:
        """Leave no scan for the next words to complete or to take up again, nor, with `ran`, one to start again."""
        self.request, self.waiting, self.offered = None, None, ""
        if ran:
            self.ran = None

    def _tool_said(self, text: str) -> dict[str, Any]:
        """What these words say of the tool on the arm. Asked which one it is, a person answers with its name alone, and
        the calibration they had asked for with it still stands."""
        mounted, named, calibrates = mounted_tool(text), tools_named(text), tool_to_calibrate(text)
        if self.unnamed and mounted is None and len(named) == 1 and "?" not in text:
            mounted, calibrates = next(iter(named)), calibrates or self.calibrates
        unnamed = mounted is None and not named and any(_SOME_TOOL.search(s) for s in _statements(text))
        if unnamed and self.swaps_to:   # "the new tool is on", after the checklist for one
            mounted, unnamed = self.swaps_to, False
        return {"mounted": mounted, "unnamed": unnamed, "calibrates": calibrates, "swaps_to": self.swaps_to if not mounted else "",
                "named": named | tools_named(self.replied) | {self.swaps_to, mounted or ""} - {""}}

    def reply(self, words: str) -> None:
        self.replied, self.replied_s = words, time.monotonic()

    def check(self, name: str, args: dict[str, Any], live: dict[str, Any] | None) -> dict[str, Any] | None:
        if live is None:
            if name == "calibrate" and args.get("action") == "restart_stack" and (self.said_stop or not (
                    _RESTART.search(_plain(self.said)) or _IS_RIGHT.search(_plain(self.said)))):
                return _deny("restart", ASK_RESTART)   # "draw option 2" was taken for a yes (2026-12-31)
            return self._wrong_tool(name, args) or self._unsaid_ink(name, args) or self._moves_nothing(name, args.get("action", "status"))
        if self.attempted or self.stopped or self.blocked or self._landing_ends_it(name):
            return _deny("repeat", "No further starts this turn. Check status once if the result is uncertain.")
        if reason := interlock(live, name):
            self.blocked = True
            self.held_up |= name == "ultrasound_scan" and reason != BUSY
            return _deny("interlock", reason + " Wait for fresh state and a new visitor request.")
        if denied := self._wrong_tool(name, args, live):
            return denied
        if self.unplaced and name in ("draw", "ultrasound_scan"):   # it went where they had not asked for it (2026-12-31)
            return _deny("spot", "The place they asked for was refused, so nothing was started. Tell them why in its own words, "
                                 "and ask whether it should go where it would go now instead.")
        if name == "ultrasound_scan":
            if not self.site:
                if self.request or _NOT_NOW.search(_plain(self.said)) or not args.get("site_id"):
                    return _deny("clarify", ASK_THE_REST if self.request else ASK_AGAIN)
                self.offered = str(args["site_id"])
                return _deny("clarify", ASK_YES.format(where=site_words(self.offered)))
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

    def _unsaid_ink(self, name: str, args: dict[str, Any]) -> dict[str, Any] | None:
        unsaid = unsaid_inks(args, self.palette, self.said, self.before) if name == "palette" else []
        return _deny("ink", f"Nobody has just said that they loaded {' and '.join(unsaid)}. An older message may be another "
                            "visitor's: read palette() for what the caps hold now. An ink on record there needs no new "
                            "record. For one that is missing, record nothing: say which, and ask them to load it and tell "
                            "you its cap.") if unsaid else None

    def _wrong_tool(self, name: str, args: dict[str, Any], live: dict[str, Any] | None = None) -> dict[str, Any] | None:
        """What to do first when these words put a tool on the arm that the robot has not recorded. With `live`, the
        call would move the arm; without, only a swap that records another tool is held back."""
        swap = name == "calibrate" and args.get("action") == "guide_tool_swap"
        if self.mounted is None:
            if (self.unnamed and live is not None and name == "calibrate") or (
                    swap and args.get("apply") and args.get("target") not in self.named):
                return _deny("tool", WHICH_TOOL)
            return self._other_tool(live) if name == "calibrate" and live is not None else None
        words = TOOL_WORDS[self.mounted]
        if live is None and not (swap and args.get("target") != self.mounted):
            return None
        if live is not None and live.get("fitted_tool_kind") == self.mounted:
            if name == "calibrate" and self.calibrates and args.get("what", "due") == "due" and not args.get("resume_from"):
                return _deny("part", f"They mean the {words} they just put on: call calibrate(what='tool').")
            return None
        if self.mounted == "rotary_pen":
            return _deny("tool", "They say a tattoo pen is on the arm. Only the operator can record one, because its "
                                 "needle cartridge has to be named. Say so and start nothing.")
        then = ", then calibrate(what='tool')" if self.calibrates else ""
        return _deny("tool", f"They say the {words} is on the arm, and the robot has another tool recorded. First call "
                             f"calibrate(action='guide_tool_swap', target='{self.mounted}', apply=True){then}.")

    def _other_tool(self, live: dict[str, Any]) -> dict[str, Any] | None:
        """A calibration asked for by the name of a tool the robot does not have recorded: only they can say which is on."""
        recorded = live.get("fitted_tool_kind")
        if self.calibrates not in TOOL_WORDS or recorded not in TOOL_WORDS or recorded == self.calibrates:
            return None
        asked = TOOL_WORDS[self.calibrates]
        return _deny("tool", f"They ask to calibrate the {asked}, and the robot has the {TOOL_WORDS[recorded]} recorded. "
                             f"Start nothing: ask whether the {asked} is on the arm now, and record it when they say yes.")

    def answered(self, name: str, result: dict[str, Any]) -> None:
        """Note a landing that stopped no run, the tool a swap's checklist was read for, a place refused, and a scan refused
        before it started. One turned down for a run in progress (6) or stopped by hand (0) waits for nothing."""
        if name == "ultrasound_scan" and self.attempted and result.get("dispatched") is not False:
            self.held_up = result.get("action") == "start" and result.get("status") == "refused" and result.get("exit_code") not in (0, 6)
            if result.get("action") == "start" and result.get("status") == "started":
                self.ran = self.request
        if name == "draw" and result.get("status") in ("started", "resumed"):
            self.ran = None   # "start it again" is the drawing now
        if result.get("action") == "guide_tool_swap" and result.get("checklist"):
            self.swaps_to = str(result.get("target") or "")
        if name == "choose_place":
            self.unplaced = result.get("ok") is False
        if name == "stop_or_land" and result.get("status") in ("landed", "already_landed") and not result.get("task"):
            self.landing = "only"

    def _landing_ends_it(self, name: str) -> bool:
        """Whether a landing this turn leaves no start after it. One that stopped nothing leaves the calibration it was
        asked for with: a person who had released the button had to ask for that once more. `stopped`, which a visitor's
        stop sets at any moment, is not this method's to undo."""
        return bool(self.landing) and (self.landing != "only" or name != "calibrate" or self.said_stop)


def _deny(reason: str, message: str) -> dict[str, Any]:
    return {"ok": False, "status": "refused", "guard": reason, "message": message, "dispatched": False}
