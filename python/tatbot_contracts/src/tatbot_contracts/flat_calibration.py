"""Evidence shared by the flat lens's station touches and the cartridge owner."""
from __future__ import annotations

import math

from tatbot_contracts.convex_calibration import FIX_HEIGHT_M as FIX_HEIGHT_M

LENGTH_SOURCE = "flat-face-optical-ball/1"
TOUCHES = 4                  # the middle, each end of the array, the middle again: the face is soft
END_SHARE = 0.30             # the end touches, this share of the array's length from its middle
NEAR_M = 0.003               # once the face is found, a touch starts this far over it
MAX_REPEAT_M = 0.0006        # the middle's two readings
MAX_FLAT_MISS_M = 0.0008     # the ends' mean against the middle: more is no flat face, or not this head
MAX_LEAN_RAD = math.radians(4.0)
MAX_LENGTH_SIGMA_M = 0.0025  # the length's standard error: the ball's height, as both wrist cameras saw it


def check_evidence(fit: dict, contacts) -> None:
    """Reject a partial or inconsistent measurement before it is written or adopted."""
    if contacts != TOUCHES:
        raise ValueError("incomplete flat lens contact count")
    for key, limit in (("repeat_m", MAX_REPEAT_M), ("flat_miss_m", MAX_FLAT_MISS_M), ("lean_x_rad", MAX_LEAN_RAD)):
        value = fit.get(key)
        if type(value) not in (float, int) or not abs(value) <= limit:
            shown = f"{math.degrees(value):.2f} deg" if key == "lean_x_rad" and value is not None else value
            raise ValueError(f"flat lens {key} is {shown}, over its limit")
    if fit.get("length_measured") is not True:
        return
    if fit.get("length_source") != LENGTH_SOURCE:
        raise ValueError("invalid flat lens length source")
    value = fit.get("length_sigma_m")
    if type(value) not in (float, int) or not 0 <= value <= MAX_LENGTH_SIGMA_M:
        raise ValueError("flat lens length_sigma_m is missing or over its limit")
