"""What makes a simulated scan's setup one that could stand in a room: the one judge of SonoBench's visits and of the
saved scan plans' campaign. The rows it reads are measured by ``tatbot_sim2.scan_setup``."""

from __future__ import annotations

REST_DEPTH_MM = 4.0
"""Deepest a limb lies in a removable rest: past it the rest does not fit the limb."""
LENS_DEPTH_MM = 10.0
"""Deepest any part of the probe goes into skin that does not give: twice what the arm lets its middle be planned to
(``planning.max_depth_below_surface_m``), for a wide lens over a curved limb."""
ON_SKIN_S = 1.0
"""A scan that ran to its end spent this long on the skin, at least: a saved plan's taps last longer together."""
GAPS = {
    "body_mm": "the arm touches the body away from the probe",
    "furniture_mm": "the arm touches the bed or chair",
    "table_mm": "the bed or chair stands in the robot's table",
    "gown_mm": "the arm touches the gown",
    "gown_fixture_mm": "the gown lies in the bed's boards or the robot's table",
}
"""Each must be a gap (mm, above zero) between what its words name."""


def faults(row: dict) -> list[str]:
    """Everything that rules a measured setup out, in words. Empty: it could stand, and the arm kept clear."""
    found = [f"{limb}: {why}" if why else limb for limb, why in dict(row["support_faults"]).items()]
    if row["crossings"]:
        found.append("limbs pass through each other or the trunk")
    if row["pad_depth_mm"] >= REST_DEPTH_MM:
        found.append(f"a limb lies {row['pad_depth_mm']:.0f} mm deep in its rest")
    if row["deepest_mm"] > LENS_DEPTH_MM:
        found.append(f"the probe is pushed {row['deepest_mm']:.0f} mm into the skin")
    if row["checks"] <= 0 or row["frames"] <= 0:
        found.append("nothing was measured")
    return found + [words for key, words in GAPS.items() if not row[key] > 0]


def missed(row: dict) -> list[str]:
    """What rules out a scan that ran to its end, in words: that the probe was hardly ever on the skin."""
    return [f"the probe was on the skin for {row['on_skin_s']:.1f} s"] if row["on_skin_s"] < ON_SKIN_S else []
