"""Physical workspace shared by ROS, Rerun and Sim 2. Lengths in metres, frames in the arm base.

The D555 head rides the optical transform, including a run's registration or sampled camera displacement.
The clamp stays on the table. Close the two MI01 links to the displaced pivot in their vertical plane.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

SCENE = "config/sim2/rig-scene-obstacles.yaml"
# What holds the overhead camera: a post under it, the table's boom solved from the camera's pose, or whatever the
# scene lists among its obstacles (a boom on its own foot), with nothing under the camera to keep off.
MOUNTS = ("post", "boom", "listed")


def _pose(part):
    pose = np.eye(4)
    pose[:3, :3] = Rotation.from_euler("xyz", part["rpy_rad"]).as_matrix()
    pose[:3, 3] = part["center_m"]
    return pose


def _boom(parts, pivot):
    """Choose the elbow outside the table. Incompatible measurements cannot define a guarded scene."""
    by_id = {p["id"]: (p, pose) for p, pose in parts}
    shoulder = by_id["hero_shoulder"][1][:3, 3].copy()
    lower, upper = (by_id[key][0]["height_m"] for key in ("hero_lower", "hero_upper"))
    offset = pivot - shoulder
    distance = np.linalg.norm(offset)
    if not abs(lower - upper) < distance <= lower + upper:
        raise ValueError("overhead pivot outside the boom reach: verify registration, clamp and link lengths")
    yaw = math.atan2(offset[1], offset[0])
    axis = offset / distance
    transverse = np.array([-math.sin(yaw), math.cos(yaw), 0.])
    along = (lower**2 - upper**2 + distance**2) / (2 * distance)
    elbow = shoulder + along * axis + math.sqrt(max(0, lower**2 - along**2)) * np.cross(axis, transverse)
    centers = {"hero_shoulder": shoulder, "hero_elbow": elbow, "hero_pivot": pivot}
    links = {"hero_lower": (shoulder, elbow), "hero_upper": (elbow, pivot)}
    for part, pose in parts:
        name = part["id"]
        if name in centers:
            pose[:3, 3] = centers[name]
            pose[:3, :3] = Rotation.from_euler("xyz", [-math.pi / 2, 0, yaw]).as_matrix()
        elif name in links:
            start, end = links[name]
            pose[:3, 3] = (start + end) / 2
            z = (end - start) / part["height_m"]
            pose[:3, :3] = np.column_stack([np.cross(transverse, z), transverse, z])
        yield part, pose


def _clamp_parts(rig, spec):
    """Move the socket with the lower table. An optional station offset runs along its +X edge."""
    table = next((row for row in spec["obstacles"] if row["id"] == "lower_table_top"), None)
    if table is None or table["kind"] != "box":
        raise ValueError("boom mount requires a lower_table_top box")
    reference = rig["lower_table"]
    delta = np.subtract(table["size_m"], reference["size_m"])
    offset = float(spec.get("boom_clamp_offset_m", 0.0))
    if not math.isfinite(offset):
        raise ValueError("expected a finite boom clamp offset")
    local = np.eye(4)
    local[:3, 3] = [delta[0] / 2, offset, delta[2] / 2]
    table_pose = _pose(table)
    new_from_old = table_pose @ local @ np.linalg.inv(_pose(reference))
    for part in rig["overhead"]["boom_parts"]:
        pose = new_from_old @ _pose(part)
        if part["id"] == "hero_socket":
            socket = (np.linalg.inv(table_pose) @ pose)[1, 3]
            if abs(socket) + part["radius_m"] > table["size_m"][1] / 2:
                raise ValueError("boom clamp outside the table edge")
        yield part, pose


def _optical(model, value):
    if value is None:
        return np.linalg.inv(model["optical_from_base"])
    pose = np.asarray(value, float)
    if (pose.shape != (4, 4) or not np.isfinite(pose).all() or not np.allclose(pose[3], [0, 0, 0, 1])
            or not np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1e-5)
            or np.linalg.det(pose[:3, :3]) < 0):
        raise ValueError("invalid overhead camera transform")
    return pose


def _mounted(rig, spec, optical):
    model = rig["overhead"]
    for part in model["head_parts"]:
        yield part, optical @ _pose(part), "head"
    if spec is not None:
        pivot = optical @ [*model["optical_pivot_m"], 1.]
        for part, pose in _boom(list(_clamp_parts(rig, spec)), pivot[:3]):
            section = "arm" if part["id"] in {"hero_lower", "hero_upper", "hero_elbow", "hero_pivot"} else "clamp"
            yield part, pose, section


def read_scene(repo, path=SCENE):
    import yaml

    path = Path(repo) / Path(path).expanduser()
    with path.open(encoding="utf-8") as stream:
        spec = yaml.load(stream, Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader)) or {}
    if spec.get("schema") != "tatbot.sim-scene-obstacles/1":
        raise ValueError(f"{path}: not a tatbot.sim-scene-obstacles/1 obstacle spec")
    if spec.get("overhead_mount", "post") not in MOUNTS:
        raise ValueError(f"{path}: overhead_mount must be one of {', '.join(MOUNTS)}")
    if not isinstance(spec.get("obstacles"), list):   # an empty room says so: a misspelt key is not one
        raise ValueError(f"{path}: it has no list of obstacles")
    return spec


def resolve_scene(repo, spec, base_from_optical=None):
    """Base-frame primitives with nominal dimensions, local position uncertainty and transit margins.

    Fixed survey envelopes remain in the guard alongside the articulated hardware. A post or listed scene
    supplies its own primitives. A nominal scene (None) has only the camera head.
    """
    fixed = list(spec.get("obstacles") or ()) if spec is not None else []
    if spec is not None and spec.get("overhead_mount", "post") != "boom":
        return fixed
    rig = json.loads((Path(repo) / "config/studio-scene.json").read_text())["rig"]
    model = rig["overhead"]
    envelopes = set((spec or {}).get("guard_only_ids", model["guard_only_ids"]))
    fixed = [{**row, "guard_only": row["id"] in envelopes} for row in fixed]
    optical = _optical(model, base_from_optical)
    uncertainty = {**model["uncertainty_m"], **(spec or {}).get("overhead_uncertainty_m", {})}
    if uncertainty.keys() != {"arm", "head", "clamp"} or any(
            not math.isfinite(v) or v <= 0 for v in uncertainty.values()):
        raise ValueError("expected positive finite arm, head and clamp overhead uncertainty")
    for part, pose, section in _mounted(rig, spec, optical):
        fixed.append({**part, "id": "overhead/" + part["id"], "center_m": pose[:3, 3].tolist(),
                      "rpy_rad": Rotation.from_matrix(pose[:3, :3]).as_euler("xyz").tolist(),
                      "uncertainty_m": [uncertainty[section]] * 3, "safety_margin_m": 0.0,
                      "basis": model["uncertainty_basis"]})
    return fixed


def display_scene(repo, spec, base_from_optical):
    """Split guard-only envelopes, visible furniture and mounted parts for both renderers."""
    hidden, furniture, mount = set(), [], []
    for row in resolve_scene(repo, spec, base_from_optical):
        if row.get("guard_only"):
            hidden.add(row["id"])
        elif row["id"].startswith("overhead/"):
            mount.append(({**row, "id": row["id"].removeprefix("overhead/")}, _pose(row)))
        else:
            furniture.append((row, _pose(row)))
    return hidden, furniture, mount


def placed(repo: Path, base_from_optical, *, boom=True, table=False, path=SCENE):
    """Physical shapes for display, omitting redundant survey envelopes for the articulated boom."""
    spec = read_scene(repo, path) if boom or table else None
    _, furniture, mount = display_scene(repo, spec, base_from_optical)
    if table:
        yield from furniture
    yield from mount
