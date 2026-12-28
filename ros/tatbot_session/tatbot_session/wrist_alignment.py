"""Read-only checks on paired RGB-D bursts taken at a stationary wrist pose.

Scene heights and colour rays use the hand-eye. Clearance uses the same tip-relative
curved gauge as drawing. None of these diagnostics writes a calibration.
"""
from __future__ import annotations

import json
from itertools import combinations

import numpy as np

from tatbot_session import curved, gauge

CELL_MM = 2
SIDE = 25


def summary(values):
    """Signed and absolute distances in mm. No overlap is a missing measurement."""
    a = np.asarray(values, float)
    a = a[np.isfinite(a)]
    if not a.size:
        return {"count": 0}
    return {"count": int(a.size), "median_mm": float(np.median(a)), "median_abs_mm": float(np.median(abs(a))),
            "p90_abs_mm": float(np.percentile(abs(a), 90))}


def surface(raw, meta, pose, tcp):
    """Native depth in a 50 mm square below the TCP. Exclude the tool and out-of-range returns."""
    import rgbd_geometry
    from scipy.stats import binned_statistic_2d

    h, w = raw.shape
    intr = rgbd_geometry.camera_intrinsics(meta["intrinsics"], w, h)
    ex = meta["color_from_depth"]
    if meta.get("aligned_to_color") or ex.get("rotation_layout", "column_major") != "column_major":
        raise ValueError("expected native depth with column-major extrinsics")
    y, x = np.mgrid[:h:2, :w:2]
    rays = rgbd_geometry.deproject_pixels(intr, np.stack((x, y), axis=-1)).reshape(-1, 3)
    z = raw[::2, ::2].ravel() * meta["depth_units_m"]
    rot = pose[:3, :3] @ np.asarray(ex["rotation"]).reshape(3, 3, order="F")
    center = pose[:3, 3] + pose[:3, :3] @ ex["translation_m"]
    pts = ((rays * z[:, None]) @ rot.T + center) * 1000
    rel = pts - tcp[:3, 3] * 1000
    ok = (z > .04) & (z < .40) & (rel[:, 2] < 0) & (abs(rel[:, :2]) < SIDE * CELL_MM / 2).all(axis=1)
    if not ok.any():
        return np.full((SIDE, SIDE), np.nan)
    edges = np.linspace(-SIDE / 2, SIDE / 2, SIDE + 1) * CELL_MM
    return binned_statistic_2d(*rel[ok, :2].T, pts[ok, 2], statistic="median", bins=(edges, edges)).statistic


def tag_rays(image, meta, pose, allowed):
    import rgbd_geometry

    from tatbot_session import track

    ci = meta["color_intrinsics"]
    k = np.asarray(ci["k"])
    intr = rgbd_geometry.camera_intrinsics(dict(ci, fx=k[0, 0], fy=k[1, 1], ppx=k[0, 2], ppy=k[1, 2]),
                                          image.shape[1], image.shape[0])
    corners = track._detect_constellation_markers(image, allowed)
    return {int(i): rgbd_geometry.deproject_pixels(intr, p.reshape(4, 2)) @ pose[:3, :3].T
            for i, p in corners.items()}


def compare(a, b):
    """Compare corresponding grid cells and distances between shared sticker corner rays."""
    shared = sorted(a["rays"].keys() & b["rays"].keys())
    baseline = (a["origin"] - b["origin"]) * 1000
    distances = []
    for i in shared:
        normals = np.cross(a["rays"][i], b["rays"][i])
        norm = np.linalg.norm(normals, axis=1)
        good = norm > 1e-6
        if np.linalg.norm(baseline) > 1e-6:
            distances.extend(normals[good] @ baseline / norm[good])
    return {"scene_z_difference": summary(a["grid"] - b["grid"]), "shared_tags": shared,
            "corner_ray_miss": summary(distances)}


def measure(burst, cal, mount, tcp, allowed, pool, reference_z_mm=None):
    """Report gauge clearance separately from the height of points in robot base."""
    hand_eye = curved.mount_from_camera(cal)
    if hand_eye is None or cal.get("serial", (cal.get("optical_ball") or {}).get("serial")) != burst.meta["serial"]:
        raise ValueError("missing hand-eye or camera serial mismatch")
    pose = mount @ hand_eye
    shots = gauge.WristGauge._pooled((burst.colors, burst.raw_depth, burst.meta), pool)
    frames = gauge.WristGauge._measured(shots, cal, True)
    gaps = [1000 * gauge.height(f, cal) for f in frames if f is not None]
    grid = surface(gauge.pool(burst.raw_depth), burst.meta, pose, tcp)
    result = {"run": cal.get("run"), "independent_hand_eye": bool(cal.get("independent_hand_eye")),
              "groups": len(frames), "gauge_clearance": summary(gaps), "scene_z": summary(grid)}
    if reference_z_mm is not None:
        result["scene_minus_reference"] = summary(grid - reference_z_mm)
        result["clearance_error"] = summary(np.asarray(gaps) - (tcp[2, 3] * 1000 - reference_z_mm))
    image = np.median(np.stack(burst.colors), axis=0).astype(np.uint8)
    return result, {"grid": grid, "origin": pose[:3, 3], "rays": tag_rays(image, burst.meta, pose, allowed)}


def check(arm, bursts, kin, q, reference_z_mm=None):
    """Best-effort report. A missing gauge must not lose a captured view."""
    from tatbot_description import repo_root

    from tatbot_session import config

    repo = repo_root(None)
    tool = config.fitted_tool(repo, arm)
    pool = int(curved.config(config.load_stack())["pool"])
    allowed, _, _ = fiducial_config(repo)
    mount = curved.tool_mount_pose(kin, arm, q)
    if mount is None:
        return {"unavailable": "missing tool mount FK"}
    readings, data = {}, {}
    for role, burst in bursts.items():
        try:
            cal = json.loads(gauge.calibration_path(arm, role).read_text())
            if cal.get("measured_with") != tool or cal.get("arm") != arm:
                raise ValueError("gauge belongs to another arm or tool")
            readings[role], data[role] = measure(burst, cal, mount, kin.fk(q), allowed, pool, reference_z_mm)
        except (OSError, KeyError, TypeError, ValueError, RuntimeError) as exc:
            readings[role] = {"unavailable": str(exc)}
    pairs = [{"roles": [a, b], **compare(data[a], data[b])} for a, b in combinations(sorted(data), 2)]
    return {"cameras": readings, "pairs": pairs, "reference_z_mm": reference_z_mm, "pool": pool}


def fiducial_config(repo):
    cfg_path = repo / "config" / "fiducials.json"
    data = json.loads(cfg_path.read_text())
    cfg = data.get("constellation") or {}
    allowed: set[int] = set()
    for lo, hi in cfg.get("id_ranges") or [[100, 586]]:
        allowed.update(range(max(0, int(lo)), int(hi) + 1))
    excluded = {int(i) for i in cfg.get("excluded_ids") or (0, 1, 4, 5, 30)}
    for target in (data.get("targets") or {}).values():
        excluded.update(int(i) for i in target.get("ids") or ())
    edge_sizes = [float(v) for v in (cfg.get("edge_sizes_m") or [0.012, 0.020])]
    default_edge = float(cfg.get("default_edge_m", 0.012))
    return allowed - excluded, edge_sizes, default_edge
