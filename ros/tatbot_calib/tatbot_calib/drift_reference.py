"""Frozen, read-only checks for the overhead observer. Never supply a motion transform."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from tatbot_bridge import capture, stack
from tatbot_motion import station

from tatbot_calib import joint_registration, register


def verified(record):
    joint = record.get("joint") or {}
    check = joint.get("verification")
    if not check:
        raise ValueError("no joint verification")
    site = check["site"]
    binding = site["binding"]
    if (check["training_run"] != record["rig"]["capture"] or binding != joint["site"]["binding"]
            or binding["arm"] != record["arm"] or binding["bundle"] != record["calibration_id"]):
        raise ValueError("verification binding changed")
    return site


def _recover(record, kin, target):
    """Older joint records kept the hub score, but not its pose. Replay only their exact training run."""
    run_id = record["rig"]["capture"]
    if not run_id or run_id in (".", "..") or Path(run_id).name != run_id:
        raise ValueError("invalid source run")
    folder = stack.log_root() / register.WORKFLOW / run_id
    raw = (folder / "calibration.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != record["camera_bundle_sha256"]:
        raise ValueError("training bundle changed")
    k, dist, _ = register._bundle_optics(json.loads(raw))
    sightings = []
    for line in (folder / "holds.jsonl").read_text().splitlines():
        row = json.loads(line)
        if row["reached"] and row["still_rad"] <= register.STILL_RAD:
            if row["calibration_id"] != record["calibration_id"]:
                raise ValueError("training optics changed")
            for key, pixels in row["tags"].items():
                tag = int(key)
                points = register.corner_points(kin, kin.arm, row["q"], tag, target.edge_of(tag))
                sightings.append({"points": points, "pixels": np.asarray(pixels, float)})
    pose, kept = register.solve(sightings, k, dist)
    score = joint_registration.score(pose, record["joint"]["site"], k, dist)
    expected = record["joint"]["hub_only"]
    if len(kept) != record["fit"]["observations"] or any(
            not np.allclose(score[key], expected[key], atol=1e-3) for key in score):
        raise ValueError("training replay differs from saved hub fit")
    return pose


def hub(record, kin, target, repo):
    """Select a reference only for the tool and kinematics on which it was measured."""
    from tatbot_description import tool_spec

    binding = verified(record)["binding"]
    if binding["tool"] != tool_spec.active_tool_id(repo, kin.arm) or binding["offsets"] != station.joint_offsets(repo, kin.arm):
        raise ValueError("tool or joint offsets changed")
    joint = record["joint"]
    if "hub_camera_from_base" in joint:
        return stack.rigid(joint["hub_camera_from_base"]), "hub"
    return _recover(record, kin, target), "replayed hub"


def height(record, identity):
    """Reference the depth-observed tag height at verification. Its horizontal location may change."""
    site = verified(record)
    # The depth reference observes the tag surface. An updated ball leaves that surface unchanged.
    def surface(palette):
        return {k: v for k, v in palette.items() if k != "probe_m"}

    if surface(site["binding"]["palette"]) != surface(identity):
        raise ValueError("palette changed")
    # Through v2 optical_center meant the depth-adjusted point in optical coordinates.
    key = "depth_center" if record["joint"].get("method") == joint_registration.METHOD else "optical_center"
    center = np.asarray(site.get(key), float)
    if center.shape != (3,) or not np.isfinite(center).all() or center[2] <= 0:
        raise ValueError("invalid verification depth")
    return center


def depth_delta(info, frame, seen, inventory, identity, transform, center):
    """Signed height change from the D555's aligned range, independent of wrist visibility and FK."""
    import cv2
    from tatbot_bridge.station import _check_palette
    from tatbot_description import names

    target = inventory.target(identity["target"])
    _check_palette(seen, target, inventory)
    corners = [tag.corners_px for tag in seen if tag.tag_id in target.ids]
    if not corners:
        raise ValueError("palette hidden")
    if frame is None or frame.header.frame_id != names.WORLD or frame.format != "16UC1; png":
        raise ValueError("no matched depth")
    intr = info["intrinsics"]
    units = float(info["depth_units_m"])
    raw = cv2.imdecode(np.frombuffer(frame.data, np.uint8), cv2.IMREAD_UNCHANGED)
    if (raw is None or raw.dtype != np.uint16 or raw.shape != (intr["height"], intr["width"])
            or not 0 < units < 1):
        raise ValueError("invalid depth geometry or units")
    plane = station.tag_by_depth(corners[0], raw.astype(np.float32) * units, *capture.k_dist(intr))
    point = None if plane is None else plane[0]
    if point is None or not np.isfinite(point).all():
        raise ValueError("insufficient palette depth")
    return float((point - center) @ transform[:3, 2] * 1000)
