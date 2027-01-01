"""Whether a visitor's words are behind an ink the model wants to record. The robot cannot see what is in a cap, so a
record is only as good as the words it rests on (2026-12-28: "I loaded true blue in M1", said by an earlier visitor and
the cap emptied since, was recorded again for the next one, and the drawing started without blue)."""

from __future__ import annotations

import re
from typing import Any

from tatbot_mcp.backend import parse_palette_updates

_NUMBERS = ("", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten")
_SIZES = {"L": "l|large", "M": "m|em|medium", "S": "s|es|small"}
_SHADES = {"true", "bright", "dark", "light", "deep", "ink"}   # words of an ink's name that name no colour
# "Done", "it's in", said to a kiosk that has just asked for an ink. A bare "okay" is a promise to load it.
_DONE = re.compile(r"\b(?:yes|yeah|yep|done|finished|ready|all set|loaded|filled|poured|added|put|did|(?:is|are|'s|'re|it) in|in there)\b")
_NOT_DONE = re.compile(r"\b(?:not|never|\w+n't|no|will|going to|want to|need to|before|when|if|once|until|how)\b")


def _colours(ink: str) -> set[str]:
    words = set(re.split(r"[\W_]+", ink.casefold())) - {""}
    return words - _SHADES or words


def _names(words: str, cap: str, ink: str) -> bool:
    """Whether these words name the cap or its ink: "M1", "m one" and "medium cap 1" are one cap."""
    if cap == "CUP":
        return bool(re.search(r"\b(?:water|cup|rinse)\b", words))
    number = cap[1:]
    said_cap = rf"\b(?:{_SIZES[cap[0]]})(?: cap)?[ -]?(?:{number}|{_NUMBERS[int(number)]})\b"
    return bool(re.search(said_cap, words) or any(re.search(rf"\b{re.escape(c)}\b", words) for c in _colours(ink)))


def unsaid_inks(args: dict[str, Any], palette: dict[str, str], now: str, before: str) -> list[str]:
    """The inks in this `palette` call that nobody says are loaded: not `now`, by the ink or its cap, nor as the answer
    to what was said just `before`. Emptying a cap, and what is on record already, needs no words."""
    now, before = now.casefold(), before.casefold()
    answers = _DONE.search(now) is not None and not _NOT_DONE.search(now)
    loads, _ = parse_palette_updates(args.get("assignments"), None, resolve_inks=False)
    return [f"{ink} in {cap}" for cap, ink in loads.items()
            if ink not in ("none", "absent", "empty") and not _colours(ink) & _colours(str(palette.get(cap) or ""))
            and not _names(now, cap, ink) and not (answers and _names(before, cap, ink))]
