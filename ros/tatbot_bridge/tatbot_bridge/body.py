"""The body observer's skeleton on the tatbot bus (posed, `tatbot.body-pose/2`, docs/vision.md "Body observer"), cut
down to what a page message carries: each recent turn's confirmed arm and hand joints in the world. A number to read,
never a permission: the session only logs from it (tatbot_session.body).

Pure, no ROS: the node and the tests share it."""
from __future__ import annotations

import json

TOPIC = "tatbot/tracking/body/overhead"
SCHEMA = "tatbot.body-pose/"
RECENT_S = 1.5   # a page message at ~1 Hz carries the turns since the last: posed's turn period is 200 ms at most


def parse(data: bytes | str) -> dict | None:
    """One measured turn as {"stamp_ns", "joints": {name: [x, y, z] mm in the world}} of the arm and hand joints it
    confirmed, or None: another schema, a lost turn, a frame that is not the world's, or none of them seen."""
    try:
        envelope = json.loads(data)
        payload = envelope["payload"]
        if (not str(envelope.get("schema", "")).startswith(SCHEMA) or payload.get("source") != "measured"
                or payload.get("frame") != "world"):
            return None
        joints = {name: [round(1000.0 * float(v), 1) for v in xyz]
                  for name, xyz, seen in zip(payload["joint_names"], payload["joints_m"], payload["visible"], strict=True)
                  if seen and name.startswith(("Left", "Right")) and ("Hand" in name or name.endswith("ForeArm"))}
        return {"stamp_ns": int(envelope["stamp"]["wall_ns"]), "joints": joints} if joints else None
    except (ValueError, KeyError, TypeError, AttributeError):
        return None


def recent(turns: list[dict], now_ns: int) -> list[dict]:
    """The turns of the last RECENT_S, each with its age at `now_ns` in s and its stamp, oldest first."""
    return [{"stamp_ns": t["stamp_ns"], "age_s": round((now_ns - t["stamp_ns"]) / 1e9, 3), "joints": t["joints"]}
            for t in sorted(turns, key=lambda t: t["stamp_ns"]) if 0 <= now_ns - t["stamp_ns"] <= RECENT_S * 1e9]
