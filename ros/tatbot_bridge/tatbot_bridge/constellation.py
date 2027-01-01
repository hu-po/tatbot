"""The overhead constellation observer's corner stream on the bus (`constellationd`, `tatbot.overhead-corners/1`), for
the kiosk's limb page and `page_watch`. The session gets the same readings from the C++ bridge, over ROS."""
from __future__ import annotations

import json
import math
import re

import numpy as np

TOPIC = "tatbot/tracking/constellation/overhead"
SCHEMA = "tatbot.overhead-corners/1"
DEFAULT_SIGMA_M = 0.0012
_TAG_ID_RE = re.compile(r"0|[1-9][0-9]*")


def _parse_corners(corners_raw, source: str) -> dict[int, np.ndarray] | None:
    if corners_raw is None:
        return {} if source == "lost" else None
    if not isinstance(corners_raw, dict):
        return None
    if source == "lost":
        return {} if not corners_raw else None
    if not corners_raw:
        return None
    corners: dict[int, np.ndarray] = {}
    for key, val in corners_raw.items():
        if not (isinstance(key, str) and _TAG_ID_RE.fullmatch(key)):
            return None
        mid = int(key)
        if not 0 <= mid <= 586 or mid in corners:
            return None
        arr = np.asarray(val, dtype=float)
        if arr.shape != (4, 3) or not np.all(np.isfinite(arr)):
            return None
        corners[mid] = arr
    return corners


def _parse_sigma(payload: dict) -> float | None:
    raw = payload.get("sigma_m")
    if raw is None:
        raw = payload.get("translation_sigma_m")
    sigma_m = DEFAULT_SIGMA_M if raw is None else float(raw)
    if not (math.isfinite(sigma_m) and sigma_m > 0.0):
        return None
    return sigma_m


def parse(data: bytes | str) -> dict | None:
    """Parse one `tatbot.overhead-corners/1` envelope into stamp, source, corners_world, and sigma_m.

    Returns None for another schema, a non-world frame, malformed corners/sigmas,
    or any payload claiming motion authority.
    """
    try:
        envelope = json.loads(data)
        payload = envelope["payload"]
        if (envelope.get("schema") != SCHEMA or not isinstance(payload, dict)
                or payload.get("motion_authority") is not False
                or payload.get("frame", "world") != "world"):
            return None
        source = payload.get("source")
        if source not in ("measured", "lost"):
            return None
        sigma_m = _parse_sigma(payload)
        corners = _parse_corners(payload.get("corners_world"), source)
        if sigma_m is None or corners is None:
            return None
        capture_ns = int(payload.get("capture_ns") or 0)
        stamp_ns = int((envelope.get("stamp") or {}).get("wall_ns") or capture_ns)
        return {
            "stamp_ns": stamp_ns,
            "capture_ns": capture_ns,
            "source": source,
            "corners_world": corners,
            "sigma_m": sigma_m,
        }
    except (ValueError, KeyError, TypeError, AttributeError):
        return None


def base_from_world_corners(world_from_arm_base: np.ndarray,
                            corners_world: dict[int, np.ndarray]) -> dict[int, np.ndarray]:
    """Express `corners_world` in the arm's base frame via the adopted registration."""
    base_from_world = np.linalg.inv(np.asarray(world_from_arm_base, dtype=float))
    rot, trans = base_from_world[:3, :3], base_from_world[:3, 3]
    return {int(mid): np.asarray(pts, dtype=float) @ rot.T + trans for mid, pts in corners_world.items()}
