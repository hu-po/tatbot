"""An arm's state as the fleet bus carries it (`tatbot.arm-state/1` on `tatbot/arm/<arm>/state`): its joints,
every tf frame of the arm placed in the world, and the driver's safety summary. No ROS import.

A consumer off the ROS graph (the body observer, a display) reads where the arm is from this message alone: each
frame names its tf parent, so the chain of link origins is the arm's skeleton, without the URDF. The message
describes; it grants nothing: `motion_authority` is always false.
"""
from __future__ import annotations

import json

import yaml

SCHEMA = "tatbot.arm-state/1"
BASIS = "ros-clock"            # the stamp is the joint state's, in the stack's clock (wall time on real hardware)
MOVING_RAD_S = 0.005           # a joint faster than this is moving: above an idle arm's encoder noise
AT_REST_RAD = 0.02             # every joint this close to the model's rest pose, and still, is the arm at rest
SAFETY_FIELDS = ("estop_ok", "latched", "latch_reason", "guard_mode", "guard_tripped", "probe_triggered",
                 "landing", "landed", "controller_error", "machine_off", "machine_powered")


def topic(arm: str) -> str:
    return f"tatbot/arm/{arm}/state"


def arm_frames(frames_yaml: str, arm: str) -> dict[str, str]:
    """{frame: its tf parent} for every frame of `arm` (`<arm>/...`) in a tf buffer's `all_frames_as_yaml()`."""
    frames = yaml.safe_load(frames_yaml) or {}
    if not isinstance(frames, dict):
        return {}
    return {name: str(entry.get("parent", "")) for name, entry in sorted(frames.items())
            if name.startswith(f"{arm}/") and isinstance(entry, dict)}


def arm_joints(joint_names, positions, velocities, wanted, rest=None) -> dict | None:
    """The `wanted` joints of one JointState in `wanted`'s order, or None when one is missing: a broadcaster
    publishes every arm's joints in one message, in its own order. With the arm model's `rest` pose, also that
    pose and `at_rest`: every joint within AT_REST_RAD of it and none moving. That is where the arm is, whoever
    holds it there: the driver's `landed` says instead that a landing ran and the motors are idle, and is false
    for an arm a fresh stack holds at rest."""
    index = {name: i for i, name in enumerate(joint_names)}
    if any(name not in index for name in wanted) or len(positions) < len(index):
        return None
    velocities = list(velocities) if len(velocities) >= len(index) else [0.0] * len(index)
    speeds = [float(velocities[index[name]]) for name in wanted]
    angles = [float(positions[index[name]]) for name in wanted]
    moving = any(abs(speed) > MOVING_RAD_S for speed in speeds)
    out = {"joint_names": list(wanted), "positions_rad": angles, "velocities_rad_s": speeds, "moving": moving}
    if rest is not None and len(rest) == len(angles):
        out["rest_rad"] = [float(value) for value in rest]
        out["at_rest"] = not moving and all(abs(a - r) <= AT_REST_RAD for a, r in zip(angles, rest, strict=True))
    return out


def safety_summary(msg) -> dict | None:
    """The fields of a SafetyState a display or an observer reads; None before the first one."""
    if msg is None:
        return None
    return {field: (bool(value) if isinstance(value := getattr(msg, field), bool) else int(value))
            for field in SAFETY_FIELDS}


def payload(arm: str, joints: dict, links: list[dict], parent_frame: str, safety: dict | None) -> dict:
    """`links`: [{"frame", "parent", "pose"}] with `pose` the 4x4 of the frame in `parent_frame`."""
    return {"arm": arm, **joints, "frame": parent_frame,
            "links": [{"frame": link["frame"], "parent": link["parent"],
                       "pose": [[round(float(v), 6) for v in row] for row in link["pose"]]} for link in links],
            "safety": safety, "motion_authority": False}


def message(body: dict, producer: dict, seq: int, stamp_ns: int) -> bytes:
    """One SCHEMA envelope (tatbot_bus::Envelope's fields) at the joint state's stamp."""
    return json.dumps({"schema": SCHEMA, "producer": producer, "seq": int(seq),
                       "stamp": {"mono_ns": 0, "wall_ns": int(stamp_ns), "basis": BASIS}, "payload": body},
                      separators=(",", ":"), allow_nan=False).encode()
