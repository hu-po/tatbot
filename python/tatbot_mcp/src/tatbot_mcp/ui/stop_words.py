"""What a visitor says to make the robot stop. The kiosk acts on it before any model reads it: the model may still be
answering something else, and one answered "that hurts" by asking whether it should stop."""

from __future__ import annotations

import re

_QUESTION = re.compile(r"^\W*(?:(?:and|so|but|um+|uh+|ok(?:ay)?|wait)\W+)*(?:how|when|why|what|where|who|which|if|does|did|is|are"
                       r"|was|will|would|should)\b")
_STOP = re.compile(r"\b(?:stop|halt|abort|cancel)\b")
_KEEP_GOING = re.compile(
    r"\b(?:don't|do not|didn't|did not|doesn't|does not|never|not|won't|no need to|without)"
    r"(?: (?:you|want|say|mean|need|have|it|this|that|to|ever|please|let|make|me|us)){0,4} (?:stop\w*|halt|abort|cancel)\b"
    r"|\b(?:until|unless|if|before|after|when|once) (?:\w+ ){0,3}(?:stops?|halts?|cancels?)\b"
    r"|\bstop (?:worrying|laughing|smiling|talking|shaking|by|signs?)\b")
# Said of the button, not to the robot: "the emergency stop is released, go on" stopped what it asked for, and so did "I
# reset the e-stop, go on" and "e-stop is not pressed anymore, go on".
_BUTTON = r"(?:(?:emergency |e[- ]?)stops?(?: buttons?)?|stop buttons?)"
_RELEASED = re.compile(
    rf"\b{_BUTTON}(?:'s|'re)?(?: (?:is|are|was|were|has|have|been|now|both|already|back)){{0,3}}"
    r" (?:released|out|off|clear|free|reset|up|unlocked|fine|ok(?:ay)?|(?:not|no longer) (?:pressed|in|down))\b"
    rf"|\b(?:released|reset|unlocked|let go of|twisted(?: out)?|pulled(?: out)?)(?: (?:the|both|that|your|red|palette's|arm's))"
    rf"{{0,3}} {_BUTTON}(?: out| up)?\b")
_CRY = re.compile(r"\b(?:ow+|ouch|owie|argh+|aa+h+)\b")
_PAIN = re.compile(
    r"\b(?:hurts?|hurting|painful|pain|too hard|too much pressure|pinch(?:es|ing)|chok(?:es?|ing)|dizzy|faint"
    r"|(?:can't|cannot|can not|hard to) (?:breathe?|breath|swallow)|let go|off (?:of )?me|(?:get|take) (?:it|that|this|the probe) off)\b")
_NO_PAIN = re.compile(
    r"\b(?:no|not|doesn't|does not|don't|didn't|isn't|never|without|if|less)(?: \w+)? "
    r"(?:hurts?|hurting|painful|pain|too hard|too much pressure|pinching|choking|dizzy|faint)\b")


def _plain(text: str) -> str:
    return " ".join(text.casefold().replace("’", "'").split())


def says_stop(text: str) -> bool:
    """A command to stop, not a question about stopping or a wish to go on."""
    words = _plain(text)
    return bool(_STOP.search(_KEEP_GOING.sub("", _RELEASED.sub("", words)))) and not _QUESTION.search(words)


def says_it_hurts(text: str) -> bool:
    """A cry, or words for pain or trouble breathing, about the person now."""
    words = _plain(text)
    if _CRY.search(words):
        return True
    return bool(_PAIN.search(_NO_PAIN.sub("", words))) and not _QUESTION.search(words)
