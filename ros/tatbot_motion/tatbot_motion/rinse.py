"""The rinse holder: a cup of water in a freestanding printed holder with its own fiducial (cad/mini-rinse-palette-v1,
urdf/rinse.urdf, config/fiducials.json `rinse`). Every rinse dips there (ros/README.md section 6).

Nothing touches the holder. The station fix reads its tag in the same overhead shots as the palette's
(tatbot_bridge.station), so the two stand in one camera's view a few hundred millimetres apart, and the palette is
where the arm's touches found it (station.touched_palette). A rinse therefore aims at the holder as the overhead
places it against the palette, carried to the touched palette (`carried`): the overhead's error against the arm, 3-8
mm across and as much in height, leaves with the palette's own, and what stays is the registration's tilt over the
distance between them, against a cup 76 mm across.

Nothing checks that the cup is in its holder: it is clear, and the overhead's depth reads through it to the pocket's
floor (2026-11-14). A rinse with the cup lifted out dwells in the air over the pocket.
"""
from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from tatbot_contracts.dip import RINSE_SLOT
from tatbot_description.transforms import rpy_matrix

from tatbot_motion import _kernels
from tatbot_motion.station import StaleStationError

URDF = "urdf/rinse.urdf"
SLOT = RINSE_SLOT                # the slot (config/palette.yaml), and the URDF frame of the floor the cup stands on
DECK_RADIUS_M = 0.046            # the tag's deck, 63.2 mm square: the circle about its corners
CUP_FLARE_M = 0.010              # the cup's rim stands this far outside its bottom at most (the CAD's reference rim)


def frame(urdf: Path, link: str) -> np.ndarray:
    """rinse_root <- link, a fixed frame of urdf/rinse.urdf (rinse_tag, rinse_cup)."""
    for joint in ET.parse(urdf).getroot().iter("joint"):
        child, parent, origin = joint.find("child"), joint.find("parent"), joint.find("origin")
        if child is not None and child.get("link") == link:
            if joint.get("type") != "fixed" or parent is None or parent.get("link") != "rinse_root" or origin is None:
                raise ValueError(f"{urdf}: {link} must be fixed to rinse_root with an origin")
            return rpy_matrix([float(v) for v in origin.get("xyz", "0 0 0").split()],
                              [float(v) for v in origin.get("rpy", "0 0 0").split()])
    raise ValueError(f"{urdf}: no joint to {link}")


def carried(fix, base_from_palette: np.ndarray) -> np.ndarray:
    """<arm>/base_link <- rinse_root for aiming at the cup: the fix's holder moved as the touched palette
    (`base_from_palette`, station.touched_palette) stands from the same fix's palette. StaleStationError when the fix did
    not place the holder."""
    if fix.rinse is None:
        why = (fix.detail.get("rinse") or {}).get("why", "this stack has no rinse holder (config/fiducials.json)")
        raise StaleStationError(f"the station fix did not place the rinse holder: {why}")
    return fix.posed(base_from_palette, fix.ball).rinse


def parts(repo: Path, base_from_rinse) -> list[tuple[str, np.ndarray, float, bool]]:
    """The holder's keep-outs as station.parts gives the palette's (name, centre in the base, radius, post): the cup
    as a post to its rim, out to its flare, under its slot's name (a dip into it leaves it out for the tool, as it
    does its own cap); and the tag's deck. The cup's outside is config/palette.yaml's. Empty list where no fix placed the
    holder (`base_from_rinse` None)."""
    import yaml

    if base_from_rinse is None:
        return []
    palette = yaml.safe_load((Path(repo) / "config" / "palette.yaml").read_text())
    size, urdf = palette["sizes"][palette["slots"][SLOT]["size"]], Path(repo) / URDF
    return _kernels.native.station_rinse(SLOT, base_from_rinse, frame(urdf, SLOT), frame(urdf, "rinse_tag"),
                                         float(size["height_m"]), float(size["diameter_m"]),
                                         CUP_FLARE_M, DECK_RADIUS_M)
