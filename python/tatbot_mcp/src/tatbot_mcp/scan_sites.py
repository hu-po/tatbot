"""Which places a scan can be asked for, and how they are said to a person.

They are the rows of config/scan-sites.json: every part of the body, and the practice parts (the block, the silicone
limbs and head). The tool, the guide, the kiosk's guard and the scan button all take their sites from here, so offering
another place is one line there. A practice part has no side and is nobody's: no tracker of people is asked about it.
"""

from __future__ import annotations

import logging
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any

# A copy without the ultrasound software: the mock's scan alone.
FOREARM_ONLY: dict[str, dict[str, Any]] = {"forearm": {"plan": "forearm", "sides": True, "say": ["forearm"]}}
FOREARMS = ("forearm:left", "forearm:right")
SIDES = ("left", "right")
_SIDE_OF = frozenset({"neck", "ribs"})         # one body part with two sides, not a pair of them
_SAID = {"knee-back": "back of the knee", "bicep": "upper arm"}


def scan_plans(repo: Path) -> Any:
    """`tatbot_ultrasound.scan_plan`; ImportError in a copy without the ultrasound software."""
    src = str(repo / "python" / "tatbot_ultrasound" / "src")
    if src not in sys.path:
        sys.path.append(src)
    from tatbot_ultrasound import scan_plan  # type: ignore[import-not-found]

    return scan_plan


def repo_root() -> Path | None:
    return next((p for p in Path(__file__).resolve().parents if (p / "config" / "body-sites.json").is_file()), None)


@lru_cache(maxsize=4)
def catalogue(repo: Path | None = None) -> dict[str, dict[str, Any]]:
    """The parts a scan can be asked for (`tatbot_ultrasound.scan_plan.sites`), each with a plan that reads."""
    root = repo or repo_root()
    if root is None:
        return FOREARM_ONLY
    try:
        saved = scan_plans(root)
        rows: dict[str, dict[str, Any]] = saved.sites(root)
        for name in rows:
            saved.for_site(root, name)
    except ImportError:
        return FOREARM_ONLY
    except (OSError, ValueError, KeyError) as why:   # one bad plan must not keep the kiosk from starting
        logging.getLogger(__name__).error("the scan sites cannot be read, so only a forearm is offered: %s", why)
        return FOREARM_ONLY
    return rows


def planned_sites(repo: Path | None = None) -> tuple[str, ...]:
    """Every site a scan may name ("neck:left", "neck:right", "block")."""
    return tuple(site for part, row in catalogue(repo).items()
                 for site in ([f"{part}:{side}" for side in SIDES] if row.get("sides") else [part]))


def is_practice(site: str | None) -> bool:
    """Whether the site is a practice part by its own name, whatever the screen's switch says."""
    return bool(catalogue().get((site or "").partition(":")[0], {}).get("practice"))


def hold_still(site: str | None) -> str:
    """What a scan's step asks of the person under the probe; a practice part is nobody."""
    return "" if is_practice(site) else " Hold still."


def starting_words(site: str | None) -> str:
    return "Starting the scan. The robot is getting ready." + hold_still(site)


def site_words(site: str | None) -> str:
    """The site as a person says it: "right forearm", "right side of the neck", "scalp", "silicone arm"."""
    region, _, side = (site or "").partition(":")
    part = _SAID.get(region) or region.replace("-", " ").replace("_", " ")
    if not side:
        return part or "skin"
    if region == "knee-back":
        return f"back of the {side} knee"
    return f"{side} side of the {part}" if region in _SIDE_OF else f"{side} {part}"


def is_limb(site: str, repo: Path) -> bool:
    """An arm's or a leg's site: its stickers lie in a patch at each end, whose line is the way the limb runs."""
    src = str(repo / "python" / "tatbot_contracts" / "src")
    if src not in sys.path:
        sys.path.append(src)
    from tatbot_contracts import body_sites  # type: ignore[import-not-found]

    return body_sites.is_limb(site, repo)


def listed(sites: tuple[str, ...]) -> str:
    """The parts of these sites as a sentence's list, each once: "forearm, neck or block"."""
    words = list(dict.fromkeys(site_words(site.partition(":")[0]) for site in sites))
    return words[0] if len(words) == 1 else f"{', '.join(words[:-1])} or {words[-1]}"


def for_guide(sites: tuple[str, ...]) -> str:
    """The sites as the guide states them: the parts that need a side once, then those that take none."""
    sided = list(dict.fromkeys(site.partition(":")[0] for site in sites if ":" in site))
    whole = [site for site in sites if ":" not in site]
    said = [f"with ':left' or ':right' after it: {', '.join(sided)}"] if sided else []
    return "; ".join([*said, *([f"with no side: {', '.join(whole)}"] if whole else [])])
