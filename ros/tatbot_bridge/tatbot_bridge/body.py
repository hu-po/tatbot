"""The body observer's skeleton on the tatbot bus (posed, `tatbot.body-pose/2`, docs/vision.md "Body observer"), cut
down to what a page message carries: each recent turn's confirmed arm and hand joints in the world, and the bones of
the whole person, each marked as seen or as the model's guess. A number to read, never a permission: the session takes
the end of a wait from the first and which of the ways it could take keeps clear of the person from the second
(tatbot_session.body), and neither unless its program works on a person.

Pure, no ROS: the node and the tests share it."""
from __future__ import annotations

import json

TOPIC = "tatbot/tracking/body/overhead"
SCHEMA = "tatbot.body-pose/"
BONES = ("Hips", "Chest", "Neck1", "Neck2", "Head", "HeadEnd", "LeftEye", "RightEye", *(side + part for side in ("Left", "Right") for part in (
    "Arm", "ForeArm", "Hand", "HandMiddle4", "Leg", "Shin", "Foot", "ToeBase")))
RECENT_S = 1.5   # a page message at ~1 Hz carries the turns since the last: posed's turn period is 200 ms at most


def parse(data: bytes | str) -> dict | None:
    """One measured turn as {"stamp_ns", "joints": {name: [x, y, z] mm in the world}, "bones": {name: [x, y, z, 1 when
    the depth confirmed it, else 0]}}: of the arm and hand joints it confirmed, and of BONES. None: another schema, a
    lost turn, a frame that is not the world's, or no joint seen."""
    try:
        envelope = json.loads(data)
        payload = envelope["payload"]
        if (not str(envelope.get("schema", "")).startswith(SCHEMA) or payload.get("source") != "measured"
                or payload.get("frame") != "world"):
            return None
        rows = [(name, [round(1000.0 * float(v), 1) for v in xyz], bool(seen)) for name, xyz, seen in
                zip(payload["joint_names"], payload["joints_m"], payload["visible"], strict=True)]
        if not any(seen for _, _, seen in rows):
            return None
        return {"stamp_ns": int(envelope["stamp"]["wall_ns"]),
                "joints": {name: at for name, at, seen in rows
                           if seen and name.startswith(("Left", "Right")) and ("Hand" in name or name.endswith("ForeArm"))},
                "bones": {name: [*at, int(seen)] for name, at, seen in rows if name in BONES}}
    except (ValueError, KeyError, TypeError, AttributeError):
        return None


def recent(turns: list[dict], now_ns: int) -> list[dict]:
    """The turns of the last RECENT_S, each with its age at `now_ns` in s and its stamp, oldest first."""
    return [{"stamp_ns": t["stamp_ns"], "age_s": round((now_ns - t["stamp_ns"]) / 1e9, 3), "joints": t["joints"],
             "bones": t.get("bones", {})}
            for t in sorted(turns, key=lambda t: t["stamp_ns"]) if 0 <= now_ns - t["stamp_ns"] <= RECENT_S * 1e9]
