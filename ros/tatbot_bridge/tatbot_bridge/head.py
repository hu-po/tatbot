"""The head-pose observer's pose on the tatbot bus (headd, `tatbot.head-pose/1`).

Read-only: parsed into a rigid 4x4 transform and sigmas so `tatbot_bridge` can
publish `/tatbot/head` (`geometry_msgs/PoseWithCovarianceStamped`) in the arm's
base frame without granting motion authority.

Pure Python, no ROS import: the node and the tests share it.
"""
from __future__ import annotations

import json

import numpy as np

TOPIC = "tatbot/tracking/head/overhead"
SCHEMA = "tatbot.head-pose/1"
DEFAULT_SIGMA_M = 0.0012
DEFAULT_SIGMA_RAD = 0.009


def parse(data: bytes | str) -> dict | None:
    """Parse one measured `tatbot.head-pose/1` envelope into stamp, 4x4 pose, and sigmas.

    Returns None for another schema, a lost sample, a non-world frame, a
    malformed matrix, or any payload claiming motion authority.
    """
    try:
        envelope = json.loads(data)
        payload = envelope["payload"]
        if (envelope.get("schema") != SCHEMA or payload.get("source") != "measured"
                or payload.get("frame") != "world" or payload.get("motion_authority") is not False):
            return None
        matrix = np.asarray(payload["world_from_head"], dtype=float)
        if matrix.shape != (4, 4) or not np.all(np.isfinite(matrix)):
            return None
        if not np.allclose(matrix[3], [0.0, 0.0, 0.0, 1.0], atol=1e-5):
            return None
        sigma_m = float(payload.get("translation_sigma_m") or DEFAULT_SIGMA_M)
        sigma_rad = float(payload.get("rotation_sigma_rad") or DEFAULT_SIGMA_RAD)
        if not (np.isfinite(sigma_m) and sigma_m > 0 and np.isfinite(sigma_rad) and sigma_rad > 0):
            return None
        return {
            "stamp_ns": int(envelope["stamp"]["wall_ns"]),
            "world_from_head": matrix,
            "translation_sigma_m": sigma_m,
            "rotation_sigma_rad": sigma_rad,
        }
    except (ValueError, KeyError, TypeError, AttributeError):
        return None


def base_from_head(world_from_arm_base: np.ndarray, world_from_head: np.ndarray) -> np.ndarray:
    """Express `world_from_head` in the arm's base frame via the adopted registration."""
    return np.linalg.inv(np.asarray(world_from_arm_base, dtype=float)) @ np.asarray(world_from_head, dtype=float)
