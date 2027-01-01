"""The one place the kiosk works on: a part of a person, or a practice part (a silicone limb or head, the block).

It is chosen by name, on the screen or by the scan somebody asked for, and everything else follows from it: whether
anybody is there (nobody is over a practice part), the body the 3D view draws, and what can be drawn or only scanned.
"""

from __future__ import annotations

from typing import Any

from tatbot_mcp.scan_sites import catalogue, is_practice, planned_sites, site_words
from tatbot_mcp.ui.scene import SITE_PRESETS


def _region(place: str | None) -> str:
    return (place or "").partition(":")[0]


def _copied(place: str | None) -> str | None:
    """The part of the body a practice part is a copy of ("silicone-arm": "forearm"); None for the block."""
    return catalogue().get(_region(place), {}).get("of")


def is_place(place: str) -> bool:
    return place in SITE_PRESETS or place in planned_sites()


def works_on(place: str | None) -> str:
    """Told to the robot with every drawing and scan: with a "practice" part no tracker of people is read, for they see
    whoever stands behind it."""
    return "practice" if is_practice(place) else "person"


def body_site(place: str, shown: str | None = None) -> str | None:
    """The site whose body the 3D view draws there, and a drawing is laid out for: for a silicone limb the limb it is a
    copy of, on the side already `shown`; None where there is no such body, as for the block or a belly."""
    if place in SITE_PRESETS:
        return place
    sides = [site for site in SITE_PRESETS if _region(site) == _copied(place)]
    return shown if shown in sides else next(iter(sides), None)


def stands_for(place: str | None, site: str | None) -> bool:
    """Whether `site` is this place, or the part of the body this practice part is a copy of ("the right calf", said of
    the silicone one)."""
    return bool(site) and (site == place or _copied(place) == _region(site))


def _choice(place: str) -> dict[str, Any]:
    words, body = site_words(place), body_site(place)
    drawn = body is not None and not SITE_PRESETS[body].get("scan_only")
    choice = {"id": place, "label": words[:1].upper() + words[1:], "body": body is not None,
              "kind": "practice" if is_practice(place) else "body" if drawn else "scan"}
    size = catalogue().get(_region(place), {}).get("size_mm")   # a plain block, drawn as one
    return {**choice, "size_mm": size} if size else choice


def choices() -> dict[str, Any]:
    """Every place the screen offers, those a drawing can go on first."""
    return {place: _choice(place) for place in dict.fromkeys([*SITE_PRESETS, *planned_sites()])}


def for_plan(place: str) -> dict[str, Any]:
    """What the page is told of the place, with the scene's plan."""
    offered = choices()
    return {"place": offered.get(place) or _choice(place), "places": list(offered.values())}
