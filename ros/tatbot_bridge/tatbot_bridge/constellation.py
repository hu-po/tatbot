"""The overhead constellation observer's corner stream (`constellationd`, `tatbot.overhead-corners/1`).

Read-only: parsed into a dict of `{tag_id: (4, 3) world_corners}` and sigma so
`tatbot_bridge` can transform them into the arm's base frame and publish
`/tatbot/constellation_overhead` (`std_msgs/msg/String` JSON) without granting
motion authority or adding a custom `.msg` interface.

Pure Python, no ROS import: the node and the tests share it.
"""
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


def _parse_curved(curved_raw) -> dict[int, np.ndarray]:
    """The curved-sticker model's world corners by tag. One that does not parse is left out: it is a second reading."""
    curved: dict[int, np.ndarray] = {}
    for key, reading in (curved_raw.items() if isinstance(curved_raw, dict) else ()):
        try:
            corners = _parse_corners({key: reading["corners_world"]}, "measured")
        except (KeyError, TypeError, ValueError):
            corners = None
        curved.update(corners or {})
    return curved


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
            "curved_world": _parse_curved(payload.get("curved")) if source == "measured" else {},
        }
    except (ValueError, KeyError, TypeError, AttributeError):
        return None


def base_from_world_corners(world_from_arm_base: np.ndarray,
                            corners_world: dict[int, np.ndarray]) -> dict[int, np.ndarray]:
    """Express `corners_world` in the arm's base frame via the adopted registration."""
    base_from_world = np.linalg.inv(np.asarray(world_from_arm_base, dtype=float))
    rot, trans = base_from_world[:3, :3], base_from_world[:3, 3]
    return {int(mid): np.asarray(pts, dtype=float) @ rot.T + trans for mid, pts in corners_world.items()}


def encode_ros_payload(
    parsed: dict,
    *,
    frame: str,
    corners: dict[int, np.ndarray],
    curved: dict[int, np.ndarray] | None = None,
    body_turns: list[dict] | None = None,
) -> str:
    """Serialize one `/tatbot/constellation_overhead` JSON string payload."""
    msg: dict = {
        "schema": SCHEMA,
        "stamp_ns": int(parsed["stamp_ns"]),
        "capture_ns": int(parsed["capture_ns"]),
        "frame": frame,
        "source": parsed["source"],
        "sigma_m": float(parsed["sigma_m"]),
        "corners": {str(mid): np.asarray(pts, dtype=float).tolist() for mid, pts in sorted(corners.items())},
    }
    if curved:
        msg["curved"] = {str(mid): np.asarray(pts, dtype=float).tolist() for mid, pts in sorted(curved.items())}
    if body_turns:
        msg["body"] = {"turns": body_turns}
    return json.dumps(msg, allow_nan=False, separators=(",", ":"))
