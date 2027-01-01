"""Live Zenoh fleet-bus telemetry bridge for the operator kiosk 3D viewport.

Subscribes to lightweight JSON topics and the binary splat cloud on ``tatbot-zenohd``
(never raw camera/depth frames, so the rig arm-controller LAN stays clear):
- ``tatbot/display/kiosk/plan`` & ``tatbot/display/kiosk/frame`` (from ``ros/tatbot_rerun``)
- ``tatbot/display/kiosk/ultrasound``, ``.../ultrasound_volume`` & ``.../ultrasound_status`` (from ``ros/tatbot_rerun``)
- ``tatbot/display/kiosk/splats`` (zlib-compressed ``TBSP`` blobs from ``ros/tatbot_rerun``)
- ``tatbot/tracking/constellation/overhead`` (3D AprilTag corners from D555)
- ``tatbot/tracking/limb/status`` (the ROS owner's limb watch)
- ``tatbot/vision/d405/*/markers`` (wrist camera decoded marker fit flags)
- ``tatbot/tracking/ee/xarm`` (fallback overhead EE pose)
- ``tatbot/tracking/body/overhead`` & ``tatbot/tracking/head/overhead`` (body/head presence)

Publishes ``tatbot/display/kiosk/splats/clear`` when the kiosk clears the cloud.

Strictly display-only: zero motion authority; any bus error degrades gracefully to
reconnecting status without ever gating or blocking MCP controls.
"""

from __future__ import annotations

import contextlib
import json
import math
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from tatbot_mcp.backend import CAMERA_MOVED_WORDS, DEPTH_HOLD_WORDS
from tatbot_mcp.ui import places, ultrasound
from tatbot_mcp.ui import splats as kiosk_splats
from tatbot_mcp.ui.scene import (
    CONSTELLATION_STATE_FILE,
    SITE_PRESETS,
    TRIM_LIMIT_M,
    load_constellation_state,
    load_place,
    load_site_state,
    patch_height,
    save_site_state,
)
from tatbot_mcp.ui.splats import SplatRelay
from tatbot_mcp.ui.ultrasound import UltrasoundRelay

PLAN_TOPIC = "tatbot/display/kiosk/plan"
FRAME_TOPIC = "tatbot/display/kiosk/frame"
CONSTELLATION_TOPIC = "tatbot/tracking/constellation/overhead"
LIMB_TOPIC = "tatbot/tracking/limb/status"   # the ROS owner's limb watch (tatbot ros constellation watch)
LIMB_FRESH_S = 5.0                           # the watch says where it got to every second
LIMB_FIT_MAX_RMS_M = 0.006                   # the limb's measured layout fits the stickers in view this well to lay
                                             # the 3D view by it
WRIST_MARKERS_TOPIC = "tatbot/vision/d405/*/markers"
EE_TOPIC = "tatbot/tracking/ee/xarm"
BODY_TOPIC = "tatbot/tracking/body/overhead"
HEAD_TOPIC = "tatbot/tracking/head/overhead"

DEFAULT_WIDTH_M = 0.092
DEFAULT_HEIGHT_M = 0.132
DEFAULT_CLEAR_W_M = 0.064
DEFAULT_CLEAR_H_M = 0.096
TAG_OCCLUDED_AFTER_S = 1.5
TAG_OCCLUDED_HOLD_S = 6.0
TAG_MEMORY_HOLD_IDLE_S = 10.0
TAG_MEMORY_HOLD_ACTIVE_S = 90.0
TAG_MEMORY_MAX_Z_M = 0.06
TAG_MEMORY_MAX_XY_M = 0.25
TAG_EDGE_MIN_M = 0.0085
TAG_EDGE_MAX_M = 0.028
TAG_EDGE_MAX_ASPECT = 1.65
ARM_MOVE_RESET_M = 0.018
TAG_RESTICK_RESET_M = 0.008
STALE_PLAN_DIVERGE_M = 0.015
STABILITY_WINDOW_S = 5.0
ROS_FRESH_S = 3.0
OBS_FRESH_S = 4.0


def _dist3(a: list[float], b: list[float]) -> float:
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)


_BODY_SITE_SEGMENTS: tuple[tuple[str, str, str, float, float], ...] = (
    # (start_joint, end_joint, site_id, expected_radius_m, max_dist_m)
    ("Head", "HeadEnd", "scalp", 0.095, 0.19),
    ("LeftArm", "LeftForeArm", "bicep:left", 0.062, 0.15),
    ("LeftForeArm", "LeftHand", "forearm:left", 0.045, 0.13),
    ("RightForeArm", "RightHand", "forearm:right", 0.045, 0.13),
    ("RightLeg", "RightShin", "thigh:right", 0.085, 0.20),
    ("RightShin", "RightFoot", "calf:right", 0.066, 0.16),
)
_LIMB_SITE_JOINTS: dict[str, tuple[str, str]] = {
    **{site_id: (start, end) for start, end, site_id, _, _ in _BODY_SITE_SEGMENTS if site_id != "scalp"},
    "wrist:left": ("LeftForeArm", "LeftHand"),
    "wrist:right": ("RightForeArm", "RightHand"),
}
SITE_INFER_MIN_STREAK = 3


def limb_axis_world(site_id: str, joints: dict[str, list[float]]) -> list[float] | None:
    """Return unit proximal -> distal world vector for a tracked limb site, or None if unavailable."""
    pair = _LIMB_SITE_JOINTS.get(site_id)
    if pair is None:
        return None
    a, b = joints.get(pair[0]), joints.get(pair[1])
    if a is None or b is None:
        return None
    return _vec_norm([b[0] - a[0], b[1] - a[1], b[2] - a[2]])


def project_limb_axis_xy(
    site_id: str,
    joints: dict[str, list[float]],
    world_from_page: list[list[float]] | None,
) -> list[float] | None:
    """Project a limb site's signed proximal -> distal world axis into the page XY tangent plane."""
    if world_from_page is None:
        return None
    axis_w = limb_axis_world(site_id, joints)
    if axis_w is None:
        return None
    # page_from_world rotation is the transpose of world_from_page's 3x3 rotation block.
    dx = world_from_page[0][0] * axis_w[0] + world_from_page[1][0] * axis_w[1] + world_from_page[2][0] * axis_w[2]
    dy = world_from_page[0][1] * axis_w[0] + world_from_page[1][1] * axis_w[1] + world_from_page[2][1] * axis_w[2]
    mag = math.hypot(dx, dy)
    if mag < 0.2:
        return None
    return [round(dx / mag, 4), round(dy / mag, 4)]


def _point_segment_distance(pt: list[float], a: list[float], b: list[float]) -> tuple[float, float]:
    ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]]
    len_sq = ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2]
    if len_sq < 1e-8:
        return _dist3(pt, a), 0.0
    ap = [pt[0] - a[0], pt[1] - a[1], pt[2] - a[2]]
    t = max(0.0, min(1.0, (ap[0] * ab[0] + ap[1] * ab[1] + ap[2] * ab[2]) / len_sq))
    closest = [a[0] + ab[0] * t, a[1] + ab[1] * t, a[2] + ab[2] * t]
    return _dist3(pt, closest), t


def _extract_world_joints(payload: dict[str, Any]) -> dict[str, list[float]]:
    if payload.get("source") != "measured" or payload.get("frame") != "world":
        return {}
    names = payload.get("joint_names")
    coords = payload.get("joints_m")
    visible = payload.get("visible")
    if not (isinstance(names, list) and isinstance(coords, list) and isinstance(visible, list)):
        return {}
    out: dict[str, list[float]] = {}
    for name, xyz, seen in zip(names, coords, visible, strict=False):
        if not seen or not isinstance(name, str) or not isinstance(xyz, list) or len(xyz) != 3:
            continue
        vals = [float(xyz[0]), float(xyz[1]), float(xyz[2])]
        if all(math.isfinite(v) for v in vals):
            out[name] = vals
    return out


def infer_site_from_body(page_world: list[float], joints: dict[str, list[float]]) -> str | None:
    """Match a world-frame constellation center to the nearest tracked anatomical site preset."""
    best_site: str | None = None
    best_score = float("inf")
    for start, end, site_id, radius_m, max_dist_m in _BODY_SITE_SEGMENTS:
        a = joints.get(start)
        b = joints.get(end)
        if a is None or b is None:
            continue
        dist, t = _point_segment_distance(page_world, a, b)
        if dist > max_dist_m:
            continue
        resolved = "wrist:left" if (site_id == "forearm:left" and t >= 0.78) else site_id
        if resolved not in SITE_PRESETS:
            continue
        score = max(0.0, dist - radius_m)
        if score < best_score:
            best_score = score
            best_site = resolved
    if best_site is None and "Head" in joints and "HeadEnd" not in joints:
        dist = _dist3(page_world, joints["Head"])
        if dist <= 0.18 and "scalp" in SITE_PRESETS:
            return "scalp"
    return best_site


def _median(values: list[float]) -> float:
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2 == 1:
        return ordered[mid]
    return (ordered[mid - 1] + ordered[mid]) * 0.5


def _samples_rms_mm(samples: list[tuple[float, list[float]]]) -> float | None:
    if len(samples) < 2:
        return None
    n = float(len(samples))
    mx = sum(p[0] for _, p in samples) / n
    my = sum(p[1] for _, p in samples) / n
    mz = sum(p[2] for _, p in samples) / n
    sq = sum((p[0] - mx) ** 2 + (p[1] - my) ** 2 + (p[2] - mz) ** 2 for _, p in samples)
    return round(math.sqrt(sq / n) * 1000.0, 2)


def _ros_nominal_matches(ros_nominal: list[dict[str, Any]], local_centers: dict[int, list[float]]) -> bool:
    """Return False when live tags contradict an idle ROS plan's frozen fiducials_nominal."""
    if not ros_nominal:
        return False
    if not local_centers:
        return True
    nom_by_id = {
        int(t["id"]): [float(v) for v in t["center_m"]]
        for t in ros_nominal
        if isinstance(t, dict) and "id" in t and isinstance(t.get("center_m"), list) and len(t["center_m"]) == 3
    }
    disps = [_dist3(c, nom_by_id[tid]) for tid, c in local_centers.items() if tid in nom_by_id]
    if not disps:
        return False
    return _median(disps) <= STALE_PLAN_DIVERGE_M


def _quad_edge_valid(quad: Any) -> bool:
    """Reject physically impossible or heavily distorted false-positive AprilTag quads."""
    if not isinstance(quad, list) or len(quad) != 4:
        return False
    edges: list[float] = []
    for idx in range(4):
        a = quad[idx]
        b = quad[(idx + 1) % 4]
        if not (isinstance(a, list) and len(a) == 3 and isinstance(b, list) and len(b) == 3):
            return False
        d = math.sqrt((b[0] - a[0]) ** 2 + (b[1] - a[1]) ** 2 + (b[2] - a[2]) ** 2)
        if not math.isfinite(d):
            return False
        edges.append(d)
    mean_edge = sum(edges) * 0.25
    min_edge = min(edges)
    if mean_edge < TAG_EDGE_MIN_M or mean_edge > TAG_EDGE_MAX_M or min_edge <= 1e-6:
        return False
    return (max(edges) / min_edge) <= TAG_EDGE_MAX_ASPECT


def _vec_sub(a: list[float], b: list[float]) -> list[float]:
    return [a[0] - b[0], a[1] - b[1], a[2] - b[2]]


def _vec_cross(a: list[float], b: list[float]) -> list[float]:
    return [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]


def _vec_dot(a: list[float], b: list[float]) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _vec_norm(v: list[float]) -> list[float] | None:
    length = math.sqrt(_vec_dot(v, v))
    if length < 1e-8:
        return None
    return [v[0] / length, v[1] / length, v[2] / length]


def invert_rigid_4x4(mat: list[list[float]]) -> list[list[float]]:
    """Invert a rigid 4x4 SE(3) matrix [R t; 0 1] as [R^T -R^T t; 0 1]."""
    r00, r01, r02, tx = mat[0]
    r10, r11, r12, ty = mat[1]
    r20, r21, r22, tz = mat[2]
    itx = -(r00 * tx + r10 * ty + r20 * tz)
    ity = -(r01 * tx + r11 * ty + r21 * tz)
    itz = -(r02 * tx + r12 * ty + r22 * tz)
    return [
        [r00, r10, r20, itx],
        [r01, r11, r21, ity],
        [r02, r12, r22, itz],
        [0.0, 0.0, 0.0, 1.0],
    ]


def transform_point(mat: list[list[float]], pt: list[float]) -> list[float]:
    x, y, z = float(pt[0]), float(pt[1]), float(pt[2])
    return [
        mat[0][0] * x + mat[0][1] * y + mat[0][2] * z + mat[0][3],
        mat[1][0] * x + mat[1][1] * y + mat[1][2] * z + mat[1][3],
        mat[2][0] * x + mat[2][1] * y + mat[2][2] * z + mat[2][3],
    ]


def pose_to_4x4(pose: Any) -> list[list[float]] | None:
    """Convert a bus pose (raw 4x4 JSON list, or dict with matrix / translation + quaternion) to 4x4."""
    if isinstance(pose, list) and len(pose) == 4 and all(isinstance(row, list) and len(row) == 4 for row in pose):
        return [[float(v) for v in row] for row in pose]
    if not isinstance(pose, dict):
        return None
    mat = pose.get("matrix")
    if isinstance(mat, list) and len(mat) == 4 and all(isinstance(row, list) and len(row) == 4 for row in mat):
        return [[float(v) for v in row] for row in mat]
    t = pose.get("translation_m") or pose.get("translation") or pose.get("position_m")
    q = pose.get("quaternion_xyzw") or pose.get("rotation_xyzw") or pose.get("orientation_xyzw")
    if not (isinstance(t, list) and len(t) == 3 and isinstance(q, list) and len(q) == 4):
        return None
    qx, qy, qz, qw = (float(v) for v in q)
    n = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if n < 1e-8:
        return None
    qx, qy, qz, qw = qx / n, qy / n, qz / n, qw / n
    return [
        [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw), float(t[0])],
        [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw), float(t[1])],
        [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy), float(t[2])],
        [0.0, 0.0, 0.0, 1.0],
    ]


def _dominant_eigenvector(sym: list[list[float]]) -> list[float]:
    """The eigenvector of a small symmetric matrix's largest eigenvalue, by Jacobi rotations."""
    n = len(sym)
    a = [row[:] for row in sym]
    vecs = [[float(i == j) for j in range(n)] for i in range(n)]
    scale = sum(v * v for row in a for v in row)
    for _ in range(32):
        if sum(a[i][j] ** 2 for i in range(n) for j in range(i + 1, n)) <= 1e-24 * scale:
            break
        for p in range(n - 1):
            for q in range(p + 1, n):
                theta = 0.5 * math.atan2(2.0 * a[p][q], a[q][q] - a[p][p])
                c, s = math.cos(theta), math.sin(theta)
                for m in (a, vecs):
                    for row in m:
                        row[p], row[q] = c * row[p] - s * row[q], s * row[p] + c * row[q]
                a[p], a[q] = (
                    [c * x - s * y for x, y in zip(a[p], a[q], strict=True)],
                    [s * x + c * y for x, y in zip(a[p], a[q], strict=True)],
                )
    top = max(range(n), key=lambda i: a[i][i])
    return [row[top] for row in vecs]


def fit_world_from_page(page_pts: list[list[float]], world_pts: list[list[float]]) -> list[list[float]] | None:
    """The rigid world_from_page that best carries page points onto where each is seen in world (Horn, 1987)."""
    n = len(page_pts)
    if n < 3 or n != len(world_pts):
        return None
    pc = [sum(p[k] for p in page_pts) / n for k in range(3)]
    wc = [sum(w[k] for w in world_pts) / n for k in range(3)]
    pairs = list(zip(page_pts, world_pts, strict=True))
    cov = [[sum((p[i] - pc[i]) * (w[j] - wc[j]) for p, w in pairs) for j in range(3)] for i in range(3)]
    (sxx, sxy, sxz), (syx, syy, syz), (szx, szy, szz) = cov
    qw, qx, qy, qz = _dominant_eigenvector([
        [sxx + syy + szz, syz - szy, szx - sxz, sxy - syx],
        [syz - szy, sxx - syy - szz, sxy + syx, szx + sxz],
        [szx - sxz, sxy + syx, -sxx + syy - szz, syz + szy],
        [sxy - syx, szx + sxz, syz + szy, -sxx - syy + szz],
    ])
    mat = pose_to_4x4({"translation_m": [0.0, 0.0, 0.0], "quaternion_xyzw": [qx, qy, qz, qw]})
    if mat is None:
        return None
    turned = transform_point(mat, pc)
    for k in range(3):
        mat[k][3] = wc[k] - turned[k]
    return mat


def _align_tangent_to_limb(
    u: list[float],
    n: list[float],
    limb_axis_w: list[float] | None,
) -> tuple[list[float], list[float]] | None:
    """Return orthonormal `(u, v)` in the tangent plane of `n`, aligning `v` with `limb_axis_w` when valid."""
    if limb_axis_w is not None:
        dot_n = limb_axis_w[0] * n[0] + limb_axis_w[1] * n[1] + limb_axis_w[2] * n[2]
        v_proj = _vec_norm([limb_axis_w[k] - dot_n * n[k] for k in range(3)])
        u_proj = _vec_norm(_vec_cross(v_proj, n)) if v_proj is not None else None
        if v_proj is not None and u_proj is not None:
            return u_proj, v_proj
    v = _vec_norm(_vec_cross(n, u))
    return (u, v) if v is not None else None


def _quad_up(quad: list[list[float]]) -> list[float] | None:
    """A sticker's face normal toward the overhead (its optical frame looks along +Z), or None for a degenerate quad."""
    u = _vec_norm(_vec_sub(quad[1], quad[0])) if len(quad) == 4 else None
    v_raw = _vec_norm(_vec_sub(quad[0], quad[3])) if len(quad) == 4 else None
    n = _vec_norm(_vec_cross(u, v_raw)) if (u is not None and v_raw is not None) else None
    return None if n is None else ([-n[0], -n[1], -n[2]] if n[2] > 0.0 else n)


def derive_anchor_from_corners(
    corners_world: dict[str, list[list[float]]],
    *,
    limb_axis_w: list[float] | None = None,
    keep_u_w: list[float] | None = None,
    origin_w: list[float] | None = None,
) -> list[list[float]] | None:
    """Derive a stable right-handed world_from_page frame directly from observed 3D AprilTag corners: its normal the
    stickers' mean, its origin `origin_w` when given, else their corners' mean.

    When `limb_axis_w` (signed proximal -> distal unit vector from posed) is provided and not parallel to the surface
    normal, align page +Y with the projected limb axis. Else page +X is `keep_u_w` (the scene's last anchor's, laid
    onto this plane) when given, and the first sticker's top edge only for a scene's first anchor: stickers lie at
    any turn to each other, and taking the turn of whichever sticker came first in view swung the 3D view 90 degrees
    and back as one dropped out of the overhead's frames and in again (2026-12-16).
    """
    valid_items = {k: q for k, q in corners_world.items() if _quad_edge_valid(q)}
    if not valid_items:
        return None
    all_pts = [pt for corners in valid_items.values() for pt in corners if len(pt) == 3]
    if len(all_pts) < 4:
        return None
    ups = [up for q in valid_items.values() if (up := _quad_up(q)) is not None]
    n = _vec_norm([sum(up[k] for up in ups) for k in range(3)]) if ups else None
    quad = valid_items[sorted(valid_items.keys())[0]]
    u = _vec_norm(_vec_sub(quad[1], quad[0])) if len(quad) == 4 else None
    if u is None or n is None:
        return None
    if keep_u_w is not None:
        along = keep_u_w[0] * n[0] + keep_u_w[1] * n[1] + keep_u_w[2] * n[2]
        u = _vec_norm([keep_u_w[k] - along * n[k] for k in range(3)]) or u
    else:
        along = u[0] * n[0] + u[1] * n[1] + u[2] * n[2]
        u = _vec_norm([u[k] - along * n[k] for k in range(3)]) or u
    tangent = _align_tangent_to_limb(u, n, limb_axis_w)
    if tangent is None:
        return None
    u, v = tangent
    if origin_w is not None:
        return _build_frame(list(origin_w), u, v, n)
    cx = sum(p[0] for p in all_pts) / len(all_pts)
    cy = sum(p[1] for p in all_pts) / len(all_pts)
    cz = sum(p[2] for p in all_pts) / len(all_pts)
    return _build_frame([cx, cy, cz], u, v, n)


_SCALP_ANCHOR_SITES: frozenset[str] = frozenset({"scalp"})
_SCALP_DEFAULT_RADIUS_M = 0.088
_HEAD_CROWN_SUPERIOR_M = 0.105
_HEAD_CROWN_POSTERIOR_M = 0.088
_HEAD_STICKER_MAX_DIST_M = 0.24
_SCALP_DOME_TILT_MIN_DEG = 16.0
_SCALP_ARC_THETA_RAD = math.radians(42.0)


def _is_rigid_4x4(mat: list[list[float]]) -> bool:
    if len(mat) != 4 or any(len(row) != 4 for row in mat):
        return False
    if any(not math.isfinite(v) for row in mat for v in row):
        return False
    if any(abs(mat[3][k] - (1.0 if k == 3 else 0.0)) > 1e-4 for k in range(4)):
        return False
    for i in range(3):
        for j in range(3):
            dot = sum(mat[k][i] * mat[k][j] for k in range(3))
            if abs(dot - (1.0 if i == j else 0.0)) > 1e-2:
                return False
    det = (
        mat[0][0] * (mat[1][1] * mat[2][2] - mat[1][2] * mat[2][1])
        - mat[0][1] * (mat[1][0] * mat[2][2] - mat[1][2] * mat[2][0])
        + mat[0][2] * (mat[1][0] * mat[2][1] - mat[1][1] * mat[2][0])
    )
    return abs(det - 1.0) <= 1e-2


def _solve_linear_3x3(a: list[list[float]], b: list[float]) -> list[float] | None:
    m = [a[i][:] + [b[i]] for i in range(3)]
    for col in range(3):
        piv = max(range(col, 3), key=lambda r: abs(m[r][col]))
        if abs(m[piv][col]) < 1e-12:
            return None
        m[col], m[piv] = m[piv], m[col]
        div = m[col][col]
        for j in range(col, 4):
            m[col][j] /= div
        for r in range(3):
            if r == col:
                continue
            f = m[r][col]
            for j in range(col, 4):
                m[r][j] -= f * m[col][j]
    return [m[0][3], m[1][3], m[2][3]]


def _quad_center_and_normal(quad: list[list[float]]) -> tuple[list[float], list[float]] | None:
    if len(quad) != 4:
        return None
    center = [sum(pt[k] for pt in quad) * 0.25 for k in range(3)]
    eu = [(quad[1][k] - quad[0][k]) + (quad[2][k] - quad[3][k]) for k in range(3)]
    ev = [(quad[0][k] - quad[3][k]) + (quad[1][k] - quad[2][k]) for k in range(3)]
    normal = _vec_norm(_vec_cross(eu, ev))
    return (center, normal) if normal is not None else None


def rigid_fit(src: list[list[float]], dst: list[list[float]]) -> tuple[list[list[float]], float]:
    """The rigid 4x4 taking points `src` onto `dst` in the least squares, and its rms (Horn's closed form: the
    rotation is the quaternion of the largest eigenvalue of a 4x4 symmetric matrix, here by Jacobi's method; this
    module stays free of numpy)."""
    n = len(src)
    cs = [sum(p[k] for p in src) / n for k in range(3)]
    cd = [sum(p[k] for p in dst) / n for k in range(3)]
    s = [[sum((p[i] - cs[i]) * (q[j] - cd[j]) for p, q in zip(src, dst, strict=True)) for j in range(3)]
         for i in range(3)]
    (sxx, sxy, sxz), (syx, syy, syz), (szx, szy, szz) = s
    big = [[sxx + syy + szz, syz - szy, szx - sxz, sxy - syx],
           [syz - szy, sxx - syy - szz, sxy + syx, szx + sxz],
           [szx - sxz, sxy + syx, -sxx + syy - szz, syz + szy],
           [sxy - syx, szx + sxz, syz + szy, -sxx - syy + szz]]
    values, vectors = _symmetric_eigen(big)
    best = max(range(4), key=lambda i: values[i])
    w, x, y, z = (vectors[k][best] for k in range(4))
    rot = [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
           [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
           [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]
    t = [cd[i] - sum(rot[i][k] * cs[k] for k in range(3)) for i in range(3)]
    err = sum(sum((sum(rot[i][k] * p[k] for k in range(3)) + t[i] - q2[i]) ** 2 for i in range(3))
              for p, q2 in zip(src, dst, strict=True))
    return [[*rot[0], t[0]], [*rot[1], t[1]], [*rot[2], t[2]], [0.0, 0.0, 0.0, 1.0]], math.sqrt(err / n)


def _symmetric_eigen(a: list[list[float]]) -> tuple[list[float], list[list[float]]]:
    """Eigenvalues and eigenvectors (columns) of a small symmetric matrix by Jacobi's rotations: exact for any
    matrix, where power iteration stalls on a start square to the answer (a half turn's quaternion, from identity)."""
    n = len(a)
    a = [row[:] for row in a]
    v = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    for _ in range(64):
        if sum(a[i][j] ** 2 for i in range(n) for j in range(n) if i != j) < 1e-30:
            break
        for p in range(n - 1):
            for q in range(p + 1, n):
                if abs(a[p][q]) < 1e-300:
                    continue
                theta = (a[q][q] - a[p][p]) / (2.0 * a[p][q])
                t = (1.0 if theta >= 0.0 else -1.0) / (abs(theta) + math.sqrt(theta * theta + 1.0))
                c = 1.0 / math.sqrt(t * t + 1.0)
                s = t * c
                rot = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
                rot[p][p], rot[q][q], rot[p][q], rot[q][p] = c, c, s, -s
                a = [[sum(rot[k][i] * a[k][m] * rot[m][j] for k in range(n) for m in range(n)) for j in range(n)]
                     for i in range(n)]
                v = [[sum(v[i][k] * rot[k][j] for k in range(n)) for j in range(n)] for i in range(n)]
    return [a[i][i] for i in range(n)], v


def _build_frame(
    origin: list[float],
    x_axis: list[float],
    y_axis: list[float],
    z_axis: list[float],
) -> list[list[float]]:
    return [
        [x_axis[0], y_axis[0], z_axis[0], origin[0]],
        [x_axis[1], y_axis[1], z_axis[1], origin[1]],
        [x_axis[2], y_axis[2], z_axis[2], origin[2]],
        [0.0, 0.0, 0.0, 1.0],
    ]


def _scalp_anchor_from_head(
    pts: list[list[float]],
    world_from_head: list[list[float]],
    radius_m: float,
) -> list[list[float]] | None:
    if not _is_rigid_4x4(world_from_head):
        return None
    head_origin = [world_from_head[k][3] for k in range(3)]
    p_bar = [sum(p[k] for p in pts) / len(pts) for k in range(3)]
    if _dist3(p_bar, head_origin) > _HEAD_STICKER_MAX_DIST_M:
        return None
    # Head observer frame: +X=patient left, +Y=superior (crown), +Z=anterior (forehead).
    crown_y = [world_from_head[k][0] for k in range(3)]
    crown_z = [world_from_head[k][1] for k in range(3)]
    crown_x = [world_from_head[k][2] for k in range(3)]
    p_nom = [
        head_origin[k] + _HEAD_CROWN_SUPERIOR_M * crown_z[k] - _HEAD_CROWN_POSTERIOR_M * crown_x[k]
        for k in range(3)
    ]
    z_shifts: list[float] = []
    for pt in pts:
        rel = _vec_sub(pt, p_nom)
        dx = _vec_dot(rel, crown_x)
        dy = _vec_dot(rel, crown_y)
        dz = _vec_dot(rel, crown_z)
        r_xy = min(math.hypot(dx, dy), 0.94 * radius_m)
        z_dome = math.sqrt(max(0.0, radius_m * radius_m - r_xy * r_xy)) - radius_m
        z_shifts.append(dz - z_dome)
    z_adj = max(-0.04, min(0.04, _median(z_shifts)))
    p_crown = [p_nom[k] + z_adj * crown_z[k] for k in range(3)]
    return _build_frame(p_crown, crown_x, crown_y, crown_z)


def _fit_dome_center_3d(pts: list[list[float]], normals: list[list[float]], radius_m: float) -> list[float]:
    n = len(pts)
    c0 = [sum(pts[i][k] - radius_m * normals[i][k] for i in range(n)) / n for k in range(3)]
    c = c0[:]
    if n < 3:
        return c
    damp = 1e-4
    for _ in range(40):
        h = [[damp if a == b else 0.0 for b in range(3)] for a in range(3)]
        g = [damp * (c[a] - c0[a]) for a in range(3)]
        for pt in pts:
            diff = _vec_sub(pt, c)
            d = max(1e-6, math.sqrt(_vec_dot(diff, diff)))
            j = [-diff[k] / d for k in range(3)]
            r = d - radius_m
            for a in range(3):
                g[a] += j[a] * r
                for b in range(3):
                    h[a][b] += j[a] * j[b]
        dc = _solve_linear_3x3(h, [-g[0], -g[1], -g[2]])
        if dc is None:
            break
        c = [c[k] + dc[k] for k in range(3)]
        if math.sqrt(_vec_dot(dc, dc)) < 1e-7:
            break
    return c


def _hairline_concave_axis_3d(pts: list[list[float]], m: list[float]) -> list[float] | None:
    """Detect an elongated curved hairline arc in the tangent plane of `m` and return its concave direction."""
    n = len(pts)
    if n < 3:
        return None
    p_bar = [sum(p[k] for p in pts) / n for k in range(3)]
    ref = [1.0, 0.0, 0.0] if abs(m[0]) < 0.8 else [0.0, 1.0, 0.0]
    t1 = _vec_norm(_vec_cross(m, ref))
    if t1 is None:
        return None
    t2 = _vec_cross(m, t1)
    xy = [(_vec_dot(_vec_sub(p, p_bar), t1), _vec_dot(_vec_sub(p, p_bar), t2)) for p in pts]
    cxx = sum(x * x for x, _ in xy)
    cxy = sum(x * y for x, y in xy)
    cyy = sum(y * y for _, y in xy)
    theta = 0.5 * math.atan2(2.0 * cxy, cxx - cyy)
    lat = (math.cos(theta), math.sin(theta))
    sag = (-lat[1], lat[0])
    ls = [x * lat[0] + y * lat[1] for x, y in xy]
    ss = [x * sag[0] + y * sag[1] for x, y in xy]
    span_lat = max(ls) - min(ls)
    span_sag = max(ss) - min(ss)
    if span_lat < 0.04 or span_lat / max(span_sag, 1e-4) < 1.6:
        return None
    s4 = sum(v**4 for v in ls)
    s3 = sum(v**3 for v in ls)
    s2 = sum(v**2 for v in ls)
    s1 = sum(ls)
    y2 = sum(v * v * s for v, s in zip(ls, ss, strict=True))
    y1 = sum(v * s for v, s in zip(ls, ss, strict=True))
    y0 = sum(ss)
    coef = _solve_linear_3x3([[s4, s3, s2], [s3, s2, s1], [s2, s1, float(n)]], [y2, y1, y0])
    if coef is None:
        return None
    sagitta = abs(coef[0]) * (span_lat * 0.5) ** 2
    if sagitta < 0.005:
        return None
    sign = 1.0 if coef[0] > 0.0 else -1.0
    return _vec_norm([sign * (sag[0] * t1[k] + sag[1] * t2[k]) for k in range(3)])


def _choose_scalp_crown_z(pts: list[list[float]], center: list[float], up_world: list[float]) -> list[float]:
    radials = [u for p in pts if (u := _vec_norm(_vec_sub(p, center))) is not None]
    m = (_vec_norm([sum(u[k] for u in radials) for k in range(3)]) if radials else None) or up_world
    tilt_deg = math.degrees(math.acos(max(-1.0, min(1.0, _vec_dot(m, up_world)))))
    if tilt_deg >= _SCALP_DOME_TILT_MIN_DEG:
        return up_world
    concave = _hairline_concave_axis_3d(pts, m)
    if concave is None:
        return up_world
    cand = _vec_norm([
        math.cos(_SCALP_ARC_THETA_RAD) * m[k] + math.sin(_SCALP_ARC_THETA_RAD) * concave[k]
        for k in range(3)
    ])
    return cand or up_world


def _crown_frame_from_center(
    pts: list[list[float]],
    center: list[float],
    crown_z: list[float],
    radius_m: float,
) -> list[list[float]] | None:
    p_crown = [center[k] + radius_m * crown_z[k] for k in range(3)]
    p_bar = [sum(p[k] for p in pts) / len(pts) for k in range(3)]
    to_s = _vec_sub(p_bar, p_crown)
    proj = _vec_dot(to_s, crown_z)
    to_s_h = [to_s[k] - proj * crown_z[k] for k in range(3)]
    dist_h = math.sqrt(_vec_dot(to_s_h, to_s_h))
    if dist_h >= 0.01:
        crown_x = [to_s_h[k] / dist_h for k in range(3)]
    else:
        ref = [1.0, 0.0, 0.0] if abs(crown_z[0]) < 0.8 else [0.0, 1.0, 0.0]
        crown_x = _vec_norm(_vec_cross(ref, crown_z)) or [1.0, 0.0, 0.0]
    crown_y = _vec_norm(_vec_cross(crown_z, crown_x))
    return _build_frame(p_crown, crown_x, crown_y, crown_z) if crown_y is not None else None


def derive_scalp_anchor_from_corners(
    corners_world: dict[str, list[list[float]]],
    *,
    radius_m: float = _SCALP_DEFAULT_RADIUS_M,
    world_from_head: list[list[float]] | None = None,
) -> list[list[float]] | None:
    """Derive a cranial-crown world_from_page anchor behind hairline stickers when no plan is loaded."""
    valid_items = {k: q for k, q in corners_world.items() if _quad_edge_valid(q)}
    samples = [cn for k in sorted(valid_items) if (cn := _quad_center_and_normal(valid_items[k])) is not None]
    if not samples:
        return None
    pts = [c for c, _ in samples]
    normals = [n for _, n in samples]
    r = max(0.06, float(radius_m) if radius_m > 0.0 else _SCALP_DEFAULT_RADIUS_M)
    if world_from_head is not None and (from_head := _scalp_anchor_from_head(pts, world_from_head, r)) is not None:
        return from_head
    n_mean = _vec_norm([sum(nm[k] for nm in normals) for k in range(3)])
    if n_mean is None:
        return derive_anchor_from_corners(valid_items)
    up_world = [0.0, 0.0, 1.0] if n_mean[2] >= 0.0 else [0.0, 0.0, -1.0]
    center = _fit_dome_center_3d(pts, normals, r)
    crown_z = _choose_scalp_crown_z(pts, center, up_world)
    return _crown_frame_from_center(pts, center, crown_z, r) or derive_anchor_from_corners(valid_items)


def _default_page_grid(
    radius_m: float,
    width_m: float = DEFAULT_WIDTH_M,
    height_m: float | None = None,
) -> dict[str, Any]:
    h_m = (DEFAULT_HEIGHT_M if radius_m > 0.0 else DEFAULT_WIDTH_M) if height_m is None else height_m
    ch_m = DEFAULT_CLEAR_H_M if radius_m > 0.0 else DEFAULT_CLEAR_W_M
    nx, ny = 21, 21
    heights: list[float] = []
    for iy in range(ny):
        y = -h_m / 2 + (h_m * iy / (ny - 1))
        for ix in range(nx):
            x = -width_m / 2 + (width_m * ix / (nx - 1))
            heights.append(round(patch_height(x, y, radius_m), 6))
    return {
        "width_m": width_m,
        "height_m": h_m,
        "clear_width_m": DEFAULT_CLEAR_W_M,
        "clear_height_m": ch_m,
        "radius_m": radius_m,
        "grid_nx": nx,
        "grid_ny": ny,
        "heights_m": heights,
    }


def _resolve_bus_config(repo_root: Path | None) -> tuple[str | None, tuple[str, str] | None]:
    if repo_root is None:
        return None, None
    lib_dir = str(repo_root / "scripts" / "lib")
    if lib_dir not in sys.path:
        sys.path.insert(0, lib_dir)
    try:
        from tatbot_cli import nodes  # type: ignore[import-not-found]

        nmap = nodes.load(repo_root)
        endpoint = nodes.bus_endpoint(nmap, address="lan")
        creds = nodes.bus_credentials()
        return endpoint, creds
    except Exception:
        return None, None


def _message_body(envelope: dict[str, Any]) -> dict[str, Any]:
    """The bus sample's payload, or the sample itself when it is already the payload."""
    body = envelope.get("payload")
    return body if isinstance(body, dict) else envelope


def _seen_tag_ids(corners: dict[str, Any]) -> set[int]:
    """Sticker ids among corner keys. A key that is not an integer is not a sticker."""
    return {int(key) for key in corners if str(key).lstrip("-").isdigit()}


@dataclass
class _SeenTag:
    tag_id: int
    corners_local: list[list[float]]
    center_local: list[float]
    last_seen_s: float
    residual_mm: float | None
    status: str = "used"


@dataclass
class LiveSceneBridge:
    """Real-hardware Zenoh telemetry bridge feeding ``tatbot.kiosk-scene/1`` SSE events."""

    repo_root: Path | None = None
    state_path: Path | None = None
    site_id: str = "forearm:left"
    auto_connect: bool = True
    plan_version: int = 1
    sim_mode: str = "idle"
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False)
    _stop: threading.Event = field(default_factory=threading.Event, init=False)
    _thread: threading.Thread | None = field(default=None, init=False)
    _started_s: float = field(default_factory=time.monotonic, init=False)
    _site_user_selected: bool = field(default=False, init=False)
    _bus_connected: bool = field(default=False, init=False)
    _bus_error: str | None = field(default=None, init=False)
    _ros_plan: dict[str, Any] | None = field(default=None, init=False)
    _ros_plan_stale: bool = field(default=False, init=False)
    _ros_frame: dict[str, Any] | None = field(default=None, init=False)
    _ros_frame_at: float = field(default=0.0, init=False)
    _plan_page_fit: list[list[float]] | None = field(default=None, init=False)
    _constellation_anchor: list[list[float]] | None = field(default=None, init=False)
    _constellation_anchor_count: int = field(default=0, init=False)
    _constellation_anchor_site: str = field(default="", init=False)
    _constellation_anchor_has_head: bool = field(default=False, init=False)
    _last_world_corners: dict[str, list[list[float]]] = field(default_factory=dict, init=False)
    _last_sigma_mm: float = field(default=1.2, init=False)
    _pixel_history: deque[tuple[int, dict[str, Any]]] = field(default_factory=lambda: deque(maxlen=32), init=False)
    _constellation_at: float = field(default=0.0, init=False)
    _constellation_epoch: int = field(default=1, init=False)
    _constellation_stamps: deque[float] = field(default_factory=deque, init=False)
    _tag_samples: dict[int, deque[tuple[float, list[float]]]] = field(default_factory=dict, init=False)
    _tags: dict[int, _SeenTag] = field(default_factory=dict, init=False)
    _constellation_memory: dict[int, _SeenTag] = field(default_factory=dict, init=False)
    _limb: dict[str, Any] | None = field(default=None, init=False)
    _limb_at: float = field(default=0.0, init=False)
    _anchor_limb: float | None = field(default=None, init=False)   # the watch's limb (changed) the anchor was laid by
    _anchor_locked: bool = field(default=False, init=False)   # laid by the limb's measured layout this frame
    _enrolled_key: tuple[int, str] | None = field(default=None, init=False)
    _enrolled: dict[str, Any] | None = field(default=None, init=False)
    _wrist_fit: dict[int, tuple[str, float]] = field(default_factory=dict, init=False)
    _ee_world: list[list[float]] | None = field(default=None, init=False)
    _ee_world_at: float = field(default=0.0, init=False)
    _body_joints: int = field(default=0, init=False)
    _body_at: float = field(default=0.0, init=False)
    _body_joint_pos: dict[str, list[float]] = field(default_factory=dict, init=False)
    _place: str | None = field(default=None, init=False)   # chosen by hand or by a scan, where it is not the site itself
    _inferred_site_candidate: str | None = field(default=None, init=False)
    _inferred_site_streak: int = field(default=0, init=False)
    _head_tracked: bool = field(default=False, init=False)
    _head_world: list[list[float]] | None = field(default=None, init=False)
    _head_at: float = field(default=0.0, init=False)
    _mcp_draw_active: bool = field(default=False, init=False)
    _mcp_latched: bool = field(default=False, init=False)
    _mcp_draw_held: str = field(default="", init=False)   # why the drawing or scan waits, in a visitor's words
    _mcp_draw_design: str | None = field(default=None, init=False)
    ultrasound: UltrasoundRelay = field(default_factory=UltrasoundRelay, init=False)
    splats: SplatRelay = field(default_factory=SplatRelay, init=False)
    _splat_clear_pub: Any = field(default=None, init=False)

    def __post_init__(self) -> None:
        loaded = load_site_state(self.state_path)
        if loaded is not None:
            self.site_id, site_auto = loaded
            self._site_user_selected = not site_auto
            self._place = None if site_auto else load_place(self.state_path)
        elif self.state_path is not None:
            # The site the screen starts on is the one a draw is compiled for: nobody has to tap it first.
            save_site_state(self.state_path, self.site_id, True)

    def start(self) -> None:
        if not self.auto_connect or self._thread is not None:
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run_bus_loop, name="kiosk-zenoh-bridge", daemon=True)
        self._thread.start()

    def close(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    @property
    def place_id(self) -> str:
        """The place chosen, or the body site the camera or a run chose."""
        return self._place or self.site_id

    @property
    def works_on(self) -> str:
        return places.works_on(self.place_id)

    def _person_joints(self, now: float) -> dict[str, list[float]]:
        """The body tracker's fresh joints of the person worked on; {} over a practice part, whoever it sees."""
        fresh = self.works_on == "person" and (now - self._body_at) <= OBS_FRESH_S
        return self._body_joint_pos if fresh else {}

    def set_site(self, site_id: str, now_s: float | None = None) -> dict[str, Any]:
        now = time.monotonic() if now_s is None else now_s
        if site_id == "auto":
            with self._lock:
                was_manual = self._site_user_selected
                prev_site = self.site_id
                self._site_user_selected, self._place = False, None
                self._inferred_site_candidate = None
                self._inferred_site_streak = 0
                hint = (self._ros_plan or {}).get("site_hint")
                if isinstance(hint, str) and hint in SITE_PRESETS:
                    self.site_id = hint
                elif joints := self._person_joints(now):
                    wfp = self._active_world_from_page(now)
                    if wfp is not None:
                        inferred = infer_site_from_body([wfp[0][3], wfp[1][3], wfp[2][3]], joints)
                        if inferred is not None:
                            self.site_id = inferred
                if was_manual or self.site_id != prev_site:
                    self.plan_version += 1
                self._reanchor_fallback(now)
                save_site_state(self.state_path, self.site_id, True)
            return {"ok": True, "site_id": self.site_id, "site_auto": True}
        if not places.is_place(site_id):
            return {"ok": False, "error": f"unknown place {site_id!r}"}
        with self._lock:
            was_auto = not self._site_user_selected
            self._site_user_selected = True
            self._inferred_site_candidate = None
            self._inferred_site_streak = 0
            if site_id != self.place_id or was_auto:
                self.site_id, self._place = places.body_site(site_id, self.site_id) or self.site_id, site_id
                self.plan_version += 1
            self._reanchor_fallback(now)
            save_site_state(self.state_path, self.site_id, False, place=site_id)
        return {"ok": True, "site_id": self.site_id, "site_auto": False, "place": site_id}

    def _clear_fallback_anchor(self, *, clear_corners: bool = False) -> None:
        self._constellation_anchor = None
        self._constellation_anchor_count = 0
        self._constellation_anchor_site = ""
        self._constellation_anchor_has_head = False
        if clear_corners:
            self._last_world_corners.clear()

    def reacquire(self) -> dict[str, Any]:
        """Clear stale constellation memory/anchor, bump epoch, and clear the splat cloud so moved stickers re-acquire cleanly."""
        with self._lock:
            self._tags.clear()
            self._constellation_memory.clear()
            self._clear_fallback_anchor(clear_corners=True)
            self._constellation_stamps.clear()
            self._pixel_history.clear()
            self._tag_samples.clear()
            if self._ros_plan is not None and not self._is_draw_active(time.monotonic()):
                self._ros_plan_stale = True
            self._constellation_epoch += 1
            self.plan_version += 1
            epoch = self._constellation_epoch
        self.clear_splats()
        return {"ok": True, "epoch": epoch}

    def waits_for_camera(self) -> bool:
        """Whether the run waits because the overhead camera moved, which only a calibration puts right."""
        return self._mcp_draw_held.startswith(CAMERA_MOVED_WORDS)

    def sync_live(self, live: dict[str, Any] | None) -> None:
        if not isinstance(live, dict):
            return
        draw, scan = live.get("active_draw"), live.get("active_scan")
        with self._lock:
            self._mcp_latched = bool((live.get("arm") or {}).get("latched"))
            self._mcp_draw_held = next((str(run["held_reason"]) for run in (scan, draw) if isinstance(run, dict) and run.get("held_reason")), "")
            if isinstance(scan, dict) and scan.get("status") in ("running", "held"):
                self._mcp_draw_active = True   # the arm moves for a scan as for a drawing
            elif isinstance(draw, dict):
                self._mcp_draw_active = draw.get("status") in ("running", "held")
                if draw.get("design"):
                    self._mcp_draw_design = str(draw["design"])
            else:
                self._mcp_draw_active = False

    def _run_bus_loop(self) -> None:
        while not self._stop.is_set():
            endpoint, creds = _resolve_bus_config(self.repo_root)
            if not endpoint:
                with self._lock:
                    self._bus_connected = False
                    self._bus_error = "no bus-router endpoint in config/nodes.json"
                self._stop.wait(5.0)
                continue
            self._connect_once(endpoint, creds)
            self._stop.wait(4.0)

    def _connect_once(self, endpoint: str, creds: tuple[str, str] | None) -> None:
        bus = None
        subs: list[Any] = []
        try:
            import zenoh

            cfg = zenoh.Config()
            settings: list[tuple[str, Any]] = [
                ("mode", "client"),
                ("connect/endpoints", [endpoint]),
                ("scouting/multicast/enabled", False),
                ("connect/timeout_ms", 3000),
                ("connect/exit_on_failure", False),
            ]
            if creds:
                settings += [
                    ("transport/auth/usrpwd/user", creds[0]),
                    ("transport/auth/usrpwd/password", creds[1]),
                ]
            for k, v in settings:
                cfg.insert_json5(k, json.dumps(v))
            bus = zenoh.open(cfg)
            topics = (
                (PLAN_TOPIC, self._on_ros_plan),
                (FRAME_TOPIC, self._on_ros_frame),
                (CONSTELLATION_TOPIC, self._on_constellation),
                (LIMB_TOPIC, self._on_limb),
                (WRIST_MARKERS_TOPIC, self._on_wrist_markers),
                (EE_TOPIC, self._on_ee),
                (BODY_TOPIC, self._on_body),
                (HEAD_TOPIC, self._on_head),
                (ultrasound.TOPIC, self._on_ultrasound),
                (ultrasound.VOLUME_TOPIC, self._on_ultrasound_volume),
                (ultrasound.STATUS_TOPIC, self._on_ultrasound_status),
                (kiosk_splats.TOPIC, self._on_splats),
            )
            subs = [bus.declare_subscriber(key, handler) for key, handler in topics]
            clear_pub = bus.declare_publisher(kiosk_splats.CLEAR_TOPIC)
            with self._lock:
                self._splat_clear_pub = clear_pub
                self._bus_connected = True
                self._bus_error = None
            while not self._stop.is_set():
                self._stop.wait(1.0)
        except Exception as exc:
            with self._lock:
                self._bus_connected = False
                self._bus_error = str(exc)
        finally:
            with self._lock:
                self._splat_clear_pub = None
            for sub in subs:
                with contextlib.suppress(Exception):
                    sub.undeclare()
            if bus is not None:
                with contextlib.suppress(Exception):
                    bus.close()
            with self._lock:
                self._bus_connected = False

    def _decode_json(self, sample: Any) -> dict[str, Any] | None:
        try:
            raw = sample.payload.to_bytes() if hasattr(sample.payload, "to_bytes") else bytes(sample.payload)
            parsed = json.loads(raw.decode("utf-8"))
            return parsed if isinstance(parsed, dict) else None
        except Exception:
            return None

    def _is_draw_active(self, now: float) -> bool:
        if self._mcp_draw_active or self.sim_mode != "idle":
            return True
        if self._ros_frame is not None and (now - self._ros_frame_at) < ROS_FRESH_S:
            return str(self._ros_frame.get("phase") or "IDLE") != "IDLE"
        return False

    def _use_ros_nominal(self) -> bool:
        return bool(self._ros_plan and not self._ros_plan_stale and self._ros_plan.get("fiducials_nominal"))

    def ingest_ros_plan(self, msg: dict[str, Any]) -> None:
        with self._lock:
            prev_ver = (self._ros_plan or {}).get("version")
            prev_run = (self._ros_plan or {}).get("run_id")
            self._ros_plan = msg
            changed = msg.get("version") != prev_ver or msg.get("run_id") != prev_run
            if changed:
                self._ros_plan_stale = False
                self._plan_page_fit = None
            if msg.get("run_id") != prev_run:
                self._constellation_memory.clear()
                self._tag_samples.clear()
            hint = msg.get("site_hint")
            if not isinstance(hint, str) or hint not in SITE_PRESETS:
                profile = str(msg.get("profile") or "")
                if profile.startswith("forearm") and self.site_id == "scalp":
                    hint = "forearm:left"
            if not self._site_user_selected and isinstance(hint, str) and hint in SITE_PRESETS and hint != self.site_id:
                self.site_id = hint
                self._inferred_site_candidate = None
                self._inferred_site_streak = 0
                save_site_state(self.state_path, self.site_id, True)
                changed = True
            if changed:
                self.plan_version += 1

    def ingest_ros_frame(self, msg: dict[str, Any], now_s: float | None = None) -> None:
        now = time.monotonic() if now_s is None else now_s
        with self._lock:
            self._ros_frame = msg
            self._ros_frame_at = now
            self.sim_mode = str(msg.get("sim_mode") or "idle")
            active = self.sim_mode != "idle" or str(msg.get("phase") or "IDLE") != "IDLE"
            if active and self._ros_plan_stale:
                self._ros_plan_stale = False
                self.plan_version += 1

    def _enrolled_constellation(self) -> dict[str, Any] | None:
        """The stickers the kiosk's constellation tool reported enrolled for this site, read again when the station's
        file changes (the MCP server writes it)."""
        if self.state_path is None:
            return None
        path = self.state_path.parent / CONSTELLATION_STATE_FILE
        try:
            stamp = path.stat().st_mtime_ns
        except OSError:
            return None
        key = (stamp, self.site_id)
        if self._enrolled_key != key:
            self._enrolled_key, self._enrolled = key, load_constellation_state(path, self.site_id)
        return self._enrolled

    def _remember_tag(self, tag: _SeenTag) -> bool:
        cx, cy, cz = tag.center_local
        if abs(cz) > TAG_MEMORY_MAX_Z_M or math.hypot(cx, cy) > TAG_MEMORY_MAX_XY_M:
            return False
        prev = self._constellation_memory.get(tag.tag_id)
        moved = prev is not None and _dist3(tag.center_local, prev.center_local) > TAG_RESTICK_RESET_M
        if moved:
            self._tag_samples.pop(tag.tag_id, None)
        self._constellation_memory[tag.tag_id] = tag
        return prev is None or moved

    def _record_stability(self, seen_centers: dict[int, list[float]], now: float) -> None:
        cutoff = now - STABILITY_WINDOW_S
        self._constellation_stamps.append(now)
        while self._constellation_stamps and self._constellation_stamps[0] < cutoff:
            self._constellation_stamps.popleft()
        for tid, center in seen_centers.items():
            buf = self._tag_samples.setdefault(tid, deque())
            buf.append((now, center))
        for tid, buf in list(self._tag_samples.items()):
            while buf and buf[0][0] < cutoff:
                buf.popleft()
            if not buf:
                del self._tag_samples[tid]

    def _tag_stability(self, tid: int, now: float) -> tuple[int, float | None]:
        cutoff = now - STABILITY_WINDOW_S
        while self._constellation_stamps and self._constellation_stamps[0] < cutoff:
            self._constellation_stamps.popleft()
        buf = self._tag_samples.get(tid)
        samples = [item for item in (buf or ()) if item[0] >= cutoff]
        total = max(1, len(self._constellation_stamps))
        seen_pct = min(100, round(100.0 * len(samples) / total))
        return seen_pct, _samples_rms_mm(samples)

    def _nominal_from_memory(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for tid, tag in sorted(self._constellation_memory.items()):
            c0, c1 = tag.corners_local[0], tag.corners_local[1]
            edge = math.sqrt((c1[0] - c0[0]) ** 2 + (c1[1] - c0[1]) ** 2 + (c1[2] - c0[2]) ** 2)
            out.append({
                "id": tid,
                "family": "tag36h11",
                "size_m": round(edge if edge > 0.004 else 0.012, 5),
                "center_m": tag.center_local,
                "corners_m": tag.corners_local,
            })
        return out

    def _memory_hold_s(self, now: float) -> float:
        return TAG_MEMORY_HOLD_ACTIVE_S if self._is_draw_active(now) else TAG_MEMORY_HOLD_IDLE_S

    def _prune_memory_in_step(self, now: float) -> bool:
        hold_s = self._memory_hold_s(now)
        changed = False
        for tid, tag in list(self._constellation_memory.items()):
            if now - tag.last_seen_s > hold_s:
                del self._constellation_memory[tid]
                self._tag_samples.pop(tid, None)
                changed = True
        return changed

    def _prune_constellation_tags(self, seen_now: set[int], now: float) -> bool:
        memory_changed = False
        # A sticker missing from this frame keeps its status: step() shows it occluded once it has been missing
        # TAG_OCCLUDED_AFTER_S, so one that drops out of a frame or two, as they do while the limb moves, stays.
        for tid, tag in list(self._tags.items()):
            if tid not in seen_now and now - tag.last_seen_s > TAG_OCCLUDED_HOLD_S:
                del self._tags[tid]
        hold_s = self._memory_hold_s(now)
        for tid, tag in list(self._constellation_memory.items()):
            if now - tag.last_seen_s > hold_s:
                del self._constellation_memory[tid]
                self._tag_samples.pop(tid, None)
                memory_changed = True
        if not self._tags:
            self._clear_fallback_anchor(clear_corners=True)
            if self._constellation_memory:
                self._constellation_memory.clear()
                self._tag_samples.clear()
                memory_changed = True
        return memory_changed

    def _limb_shift(self, local_centers: dict[int, list[float]]) -> list[float]:
        """The limb's move in the scene frame: the median shift of the stickers remembered and seen again now."""
        moved = [[local_centers[tid][k] - self._constellation_memory[tid].center_local[k] for k in range(3)]
                 for tid in local_centers if tid in self._constellation_memory]
        return [_median([m[k] for m in moved]) for k in range(3)] if moved else [0.0, 0.0, 0.0]

    def _carry_unseen(self, seen: set[int], shift: list[float], old_wfp: list[list[float]] | None,
                      new_wfp: list[list[float]] | None) -> None:
        """Carry the stickers this frame missed along with the limb (by `shift`, then into a re-derived anchor's
        frame): a move leaves them on screen about where they are, lost and fading until TAG_OCCLUDED_HOLD_S drops
        them, instead of dropping them at once. A sticker drops out of most frames while the limb moves."""
        rebase = old_wfp is not None and new_wfp is not None
        to_new = invert_rigid_4x4(new_wfp) if rebase else None
        for tid, tag in self._tags.items():
            if tid in seen:
                continue
            quad = [[p[k] + shift[k] for k in range(3)] for p in tag.corners_local]
            if rebase:
                quad = [transform_point(to_new, transform_point(old_wfp, p)) for p in quad]
            tag.corners_local = [[round(v, 5) for v in p] for p in quad]
            tag.center_local = [round(sum(p[k] for p in tag.corners_local) / 4.0, 5) for k in range(3)]

    def _detect_coherent_arm_move(self, local_centers: dict[int, list[float]]) -> bool:
        moved = [
            _dist3(center, self._constellation_memory[tid].center_local)
            for tid, center in local_centers.items()
            if tid in self._constellation_memory
        ]
        if len(moved) >= 2:
            return _median(moved) > ARM_MOVE_RESET_M
        if len(moved) == 1 and len(local_centers) == 1:
            return moved[0] > 0.025
        return False

    def _project_corners(
        self,
        valid_corners: dict[str, Any],
        pfw: list[list[float]],
    ) -> dict[int, tuple[list[list[float]], list[float]]]:
        projected: dict[int, tuple[list[list[float]], list[float]]] = {}
        for id_str, world_quad in valid_corners.items():
            try:
                tid = int(id_str)
            except ValueError:
                continue
            local_quad = [[round(v, 5) for v in transform_point(pfw, pt)] for pt in world_quad]
            center = [round(sum(p[axis] for p in local_quad) / 4.0, 5) for axis in range(3)]
            projected[tid] = (local_quad, center)
        return projected

    def _fit_plan_page(self, valid_corners: dict[str, Any], now: float) -> None:
        """Place a plan's page by its stickers while the ROS feed states no page.

        The feed states one only while it draws. Between runs the plan's stickers still say where its page
        lies on the body: fitted onto the ones seen now, they keep it there, and it follows a body that moves.
        Stickers hidden for a while leave the last fit standing."""
        if self._stated_world_from_page(now) is not None or not self._use_ros_nominal():
            self._plan_page_fit = None
            return
        page_pts: list[list[float]] = []
        world_pts: list[list[float]] = []
        seen = 0
        for tag in (self._ros_plan or {}).get("fiducials_nominal") or []:
            world_quad = valid_corners.get(str(tag.get("id"))) if isinstance(tag, dict) else None
            page_quad = tag.get("corners_m") if isinstance(tag, dict) else None
            if world_quad and isinstance(page_quad, list) and len(page_quad) == len(world_quad) == 4:
                page_pts += [[float(v) for v in pt] for pt in page_quad]
                world_pts += [[float(v) for v in pt] for pt in world_quad]
                seen += 1
        if seen >= 2:
            self._plan_page_fit = fit_world_from_page(page_pts, world_pts) or self._plan_page_fit

    def _check_stale_ros_plan(self, valid_corners: dict[str, Any], now: float) -> bool:
        """Bypass a stale IDLE ros_plan when live tags contradict its frozen nominal positions."""
        if not valid_corners or self._is_draw_active(now) or not self._use_ros_nominal():
            return False
        ros_wfp = self._authoritative_world_from_page(now)
        if ros_wfp is None or self._ros_plan is None:
            return False
        proj = self._project_corners(valid_corners, invert_rigid_4x4(ros_wfp))
        centers = {tid: pair[1] for tid, pair in proj.items()}
        if _ros_nominal_matches(list(self._ros_plan.get("fiducials_nominal") or []), centers):
            return False
        self._ros_plan_stale = True
        self._tags.clear()
        self._constellation_memory.clear()
        self._tag_samples.clear()
        self._clear_fallback_anchor()
        self._constellation_epoch += 1
        self.plan_version += 1
        return True

    def _fresh_head_world(self, now: float) -> list[list[float]] | None:
        if self.works_on == "person" and self._head_world is not None and (now - self._head_at) <= OBS_FRESH_S:
            return self._head_world
        return None

    def _fresh_limb_axis_world(self, now: float) -> list[float] | None:
        joints = self._person_joints(now)
        return limb_axis_world(self.site_id, joints) if joints else None

    def _limb_axis_xy(self, now: float) -> list[float] | None:
        if not (joints := self._person_joints(now)):
            return None
        return project_limb_axis_xy(self.site_id, joints, self._active_world_from_page(now))

    def _derive_fallback_anchor(
        self,
        valid_corners: dict[str, Any],
        now: float,
    ) -> tuple[list[list[float]] | None, bool]:
        if self.site_id in _SCALP_ANCHOR_SITES:
            preset = SITE_PRESETS.get(self.site_id, {})
            radius_m = float(preset.get("radius_m") or _SCALP_DEFAULT_RADIUS_M)
            head_w = self._fresh_head_world(now)
            used_head = False
            if head_w is not None:
                pts = [cn[0] for q in valid_corners.values() if (cn := _quad_center_and_normal(q)) is not None]
                if pts and _scalp_anchor_from_head(pts, head_w, radius_m) is not None:
                    used_head = True
            anchor = derive_scalp_anchor_from_corners(valid_corners, radius_m=radius_m, world_from_head=head_w)
            return anchor, used_head
        kept = self._constellation_anchor
        keep_u = [kept[0][0], kept[1][0], kept[2][0]] if kept is not None else None
        body_axis = self._fresh_limb_axis_world(now)
        axis, middle = self._limb_from_patches(valid_corners, now)
        if axis is not None and body_axis is not None and sum(a * b for a, b in zip(axis, body_axis, strict=True)) < 0:
            axis = [-a for a in axis]   # the body tracker knows which end is the wrist
        return derive_anchor_from_corners(valid_corners, limb_axis_w=axis or body_axis, keep_u_w=keep_u,
                                          origin_w=middle), False

    def _limb_from_patches(self, valid_corners: dict[str, Any], now: float
                           ) -> tuple[list[float] | None, list[float] | None]:
        """The limb as the limb watch learned it, read in this frame: its axis (from its second patch's centre to its
        first's) and the point midway between them, where a design goes; (None, None) unless both are in view. The
        3D view's forearm lies along that axis, centred there, whichever sticker comes first in view."""
        limb = self.limb_status(now)
        patches = (limb or {}).get("patches") or ()
        if len(patches) != 2:
            return None, None
        centres = []
        for patch in patches:
            seen = [cn[0] for m in patch if (q := valid_corners.get(str(m))) is not None
                    and (cn := _quad_center_and_normal(q)) is not None]
            if not seen:
                return None, None
            centres.append([sum(c[k] for c in seen) / len(seen) for k in range(3)])
        first, second = centres
        self._anchor_limb = (limb or {}).get("changed")   # laid by this limb: a new one lays it again
        return _vec_norm(_vec_sub(first, second)), [(first[k] + second[k]) / 2.0 for k in range(3)]

    def _limb_locked_anchor(self, valid_corners: dict[str, Any], now: float) -> list[list[float]] | None:
        """world_from_page laid, every frame, by the limb as measured: the watch's layout (its stickers in the limb's
        own frame) fitted to those in view, so that the forearm stays on its stickers as the arm moves, with nothing
        laid again to jump. Its origin on the limb's axis midway between the patches' inner sticker edges, as the
        draw places its page; +Y from the second patch to the first (turned end for end when the body tracker knows
        the wrist's end), +Z the skin's normal. None without a measured layout, two of its stickers in view, or a fit
        within LIMB_FIT_MAX_RMS_M."""
        layout = ((self.limb_status(now) or {}).get("layout")) or {}
        common = [m for m in layout if m in valid_corners and len(layout[m]) == 4]
        if len(common) < 2:
            return None
        world_from_limb, rms = rigid_fit([p for m in common for p in layout[m]],
                                         [p for m in common for p in valid_corners[m]])
        if rms > LIMB_FIT_MAX_RMS_M:
            return None
        near = [max(p[0] for p in c) for c in layout.values() if sum(p[0] for p in c) < 0.0]
        far = [min(p[0] for p in c) for c in layout.values() if sum(p[0] for p in c) > 0.0]
        x_mid = (max(near) + min(far)) / 2.0 if near and far else 0.0
        page = [[0.0, -1.0, 0.0, x_mid], [1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]
        body_axis = self._fresh_limb_axis_world(now)
        frame = [[sum(world_from_limb[i][k] * page[k][j] for k in range(4)) for j in range(4)] for i in range(4)]
        if body_axis is not None and sum(frame[i][1] * body_axis[i] for i in range(3)) < 0.0:
            for i in range(3):   # the wrist's end the other way: half a turn about the skin's normal
                frame[i][0], frame[i][1] = -frame[i][0], -frame[i][1]
        return frame

    def _limb_relearned(self, now: float) -> bool:
        """Whether the limb watch has learned the limb anew since the anchor was laid: lay it again by its patches."""
        limb = self.limb_status(now)
        return bool(limb and len(limb.get("patches") or ()) == 2 and limb.get("changed") != self._anchor_limb)

    def _reanchor_fallback(self, now: float, *, upgrade_head: bool = False) -> None:
        if self._authoritative_world_from_page(now) is not None or not self._last_world_corners:
            return
        if self._constellation_at and (now - self._constellation_at) > OBS_FRESH_S:
            return
        site_mode_changed = (self.site_id in _SCALP_ANCHOR_SITES) != (
            self._constellation_anchor_site in _SCALP_ANCHOR_SITES
        )
        head_upgrade = (
            upgrade_head
            and self.site_id in _SCALP_ANCHOR_SITES
            and not self._constellation_anchor_has_head
            and self._fresh_head_world(now) is not None
        )
        if not (site_mode_changed or head_upgrade):
            return
        anchor, used_head = self._derive_fallback_anchor(self._last_world_corners, now)
        if anchor is None or (head_upgrade and not site_mode_changed and not used_head):
            return
        self._constellation_anchor = anchor
        self._constellation_anchor_count = len(self._last_world_corners)
        self._constellation_anchor_site = self.site_id
        self._constellation_anchor_has_head = used_head
        self._tags.clear()
        self._constellation_memory.clear()
        self._tag_samples.clear()
        self._update_constellation_tags(self._last_world_corners, anchor, False, self._last_sigma_mm, now)

    def _update_constellation_tags(
        self,
        valid_corners: dict[str, Any],
        wfp: list[list[float]],
        is_authoritative: bool,
        sigma_mm: float,
        now: float,
    ) -> None:
        projected = self._project_corners(valid_corners, invert_rigid_4x4(wfp))
        local_centers = {tid: pair[1] for tid, pair in projected.items()}
        memory_changed = False

        if not self._is_draw_active(now) and not self._anchor_locked and self._detect_coherent_arm_move(local_centers):
            self._constellation_epoch += 1
            shift = self._limb_shift(local_centers)
            self._constellation_memory.clear()
            self._tag_samples.clear()
            memory_changed = True
            new_anchor = None
            if not is_authoritative and valid_corners:
                new_anchor, used_head = self._derive_fallback_anchor(valid_corners, now)
                if new_anchor is not None:
                    self._constellation_anchor = new_anchor
                    self._constellation_anchor_count = len(valid_corners)
                    self._constellation_anchor_site = self.site_id
                    self._constellation_anchor_has_head = used_head
                    projected = self._project_corners(valid_corners, invert_rigid_4x4(new_anchor))
                    local_centers = {tid: pair[1] for tid, pair in projected.items()}
            self._carry_unseen(set(projected), shift, wfp, new_anchor)

        seen_now: set[int] = set()
        for tid, (local_quad, center) in projected.items():
            wrist = self._wrist_fit.get(tid)
            status = wrist[0] if (wrist and now - wrist[1] < OBS_FRESH_S) else "used"
            seen = _SeenTag(tid, local_quad, center, now, sigma_mm, status)
            self._tags[tid] = seen
            if self._remember_tag(seen):
                memory_changed = True
            seen_now.add(tid)

        self._record_stability(local_centers, now)
        if self._prune_constellation_tags(seen_now, now):
            memory_changed = True
        if memory_changed and not self._use_ros_nominal():
            self.plan_version += 1

    def snapshot_overlay(self, stamp_ns: int) -> dict[str, Any] | None:
        """Match a still by camera capture time. A lost observation supersedes older outlines too."""
        with self._lock:
            if not self._pixel_history or stamp_ns <= 0:
                return None
            capture, pixels = min(self._pixel_history, key=lambda sample: abs(sample[0] - stamp_ns))
            delta = capture - stamp_ns
            if abs(delta) > 300_000_000:
                return None
            return {"pixels": pixels, "offset_ms": round(delta / 1e6)}

    def ingest_constellation(self, envelope: dict[str, Any], now_s: float | None = None) -> None:
        now = time.monotonic() if now_s is None else now_s
        payload = _message_body(envelope)
        if not isinstance(payload, dict):
            return
        raw_corners = payload.get("corners_world")
        corners_world = {} if (raw_corners is None and payload.get("source") == "lost") else raw_corners
        if not isinstance(corners_world, dict):
            return
        valid_corners = {k: q for k, q in corners_world.items() if _quad_edge_valid(q)}
        raw_sigma = payload.get("sigma_m") if payload.get("sigma_m") is not None else payload.get("translation_sigma_m")
        sigma_mm = round(float(raw_sigma if raw_sigma is not None else 0.0012) * 1000.0, 2)
        with self._lock:
            self._constellation_at = now
            capture, pixels = payload.get("capture_ns"), payload.get("pixels")
            if isinstance(capture, int) and capture > 0 and isinstance(pixels, dict):
                self._pixel_history.append((capture, pixels))
            if valid_corners:
                self._last_world_corners = dict(valid_corners)
                self._last_sigma_mm = sigma_mm
            self._fit_plan_page(valid_corners, now)
            self._check_stale_ros_plan(valid_corners, now)
            authoritative = self._authoritative_world_from_page(now)
            site_mode_changed = (self.site_id in _SCALP_ANCHOR_SITES) != (
                self._constellation_anchor_site in _SCALP_ANCHOR_SITES
            )
            locked = self._limb_locked_anchor(valid_corners, now) if authoritative is None and valid_corners else None
            if locked is not None:   # the limb as measured lays the view every frame: nothing to lay again
                if not self._anchor_locked:
                    seen = _seen_tag_ids(valid_corners)
                    self._carry_unseen(seen, [0.0, 0.0, 0.0], self._constellation_anchor, locked)
                    self._constellation_epoch += 1
                    self._constellation_memory.clear()
                    self._tag_samples.clear()
                self._constellation_anchor, self._anchor_locked = locked, True
                self._constellation_anchor_count = len(valid_corners)
                self._constellation_anchor_site = self.site_id
            elif authoritative is None and valid_corners and (
                self._constellation_anchor is None
                or self._anchor_locked
                or len(valid_corners) > self._constellation_anchor_count
                or site_mode_changed
                or self._limb_relearned(now)
            ):
                self._anchor_locked = False
                anchor, used_head = self._derive_fallback_anchor(valid_corners, now)
                seen = _seen_tag_ids(valid_corners)
                self._carry_unseen(seen, [0.0, 0.0, 0.0], self._constellation_anchor, anchor)
                self._constellation_epoch += 1   # a frame laid again: the view's trails start again, not jump
                self._constellation_anchor = anchor
                self._constellation_anchor_count = len(valid_corners)
                self._constellation_anchor_site = self.site_id
                self._constellation_anchor_has_head = used_head
                self._constellation_memory.clear()
                self._tag_samples.clear()
            wfp = authoritative or self._constellation_anchor
            if wfp is None:
                return
            self._update_constellation_tags(valid_corners, wfp, authoritative is not None, sigma_mm, now)
            self._maybe_infer_site_from_body(now)

    def ingest_wrist_markers(self, envelope: dict[str, Any], now_s: float | None = None) -> None:
        now = time.monotonic() if now_s is None else now_s
        payload = _message_body(envelope)
        if not isinstance(payload, dict):
            return
        accepted = bool(payload.get("accepted", True))
        with self._lock:
            for item in payload.get("markers") or ():
                if not isinstance(item, dict) or "id" not in item:
                    continue
                tid = int(item["id"])
                status = "used" if (accepted and item.get("fit")) else "rejected"
                self._wrist_fit[tid] = (status, now)
                if tid in self._tags:
                    self._tags[tid].status = status

    def ingest_ee(self, envelope: dict[str, Any], now_s: float | None = None) -> None:
        now = time.monotonic() if now_s is None else now_s
        payload = _message_body(envelope)
        if not isinstance(payload, dict):
            return
        est = payload.get("estimate") if isinstance(payload.get("estimate"), dict) else None
        status = payload.get("source") or (est.get("status") if est else None)
        if status != "measured":
            return
        mat = pose_to_4x4(payload.get("pose")) or (pose_to_4x4(est.get("world_from_ee")) if est else None)
        if mat is not None:
            with self._lock:
                self._ee_world = mat
                self._ee_world_at = now

    def _maybe_infer_site_from_body(self, now: float) -> None:
        if self._site_user_selected or self._is_draw_active(now):
            return
        if not (joints := self._person_joints(now)):
            return
        wfp = self._active_world_from_page(now)
        if wfp is None:
            return
        page_world = [wfp[0][3], wfp[1][3], wfp[2][3]]
        inferred = infer_site_from_body(page_world, joints)
        if inferred is None:
            self._inferred_site_candidate = None
            self._inferred_site_streak = 0
            return
        if inferred == self._inferred_site_candidate:
            self._inferred_site_streak += 1
        else:
            self._inferred_site_candidate = inferred
            self._inferred_site_streak = 1
        if self._inferred_site_streak >= SITE_INFER_MIN_STREAK and inferred != self.site_id:
            self.site_id = inferred
            self.plan_version += 1
            self._reanchor_fallback(now)
            save_site_state(self.state_path, self.site_id, True)

    def ingest_body(self, envelope: dict[str, Any], now_s: float | None = None) -> None:
        now = time.monotonic() if now_s is None else now_s
        payload = _message_body(envelope)
        if not isinstance(payload, dict):
            return
        joints = _extract_world_joints(payload)
        with self._lock:
            self._body_joints = int(payload.get("visible_count") or 0)
            self._body_at = now
            if joints:
                self._body_joint_pos = joints
                self._maybe_infer_site_from_body(now)

    def ingest_head(self, envelope: dict[str, Any], now_s: float | None = None) -> None:
        now = time.monotonic() if now_s is None else now_s
        payload = _message_body(envelope)
        if not isinstance(payload, dict):
            return
        with self._lock:
            measured = payload.get("source") == "measured" and payload.get("world_from_head") is not None
            self._head_tracked = measured
            self._head_at = now
            parsed = pose_to_4x4(payload.get("world_from_head")) if measured else None
            self._head_world = parsed if (parsed is not None and _is_rigid_4x4(parsed)) else None
            if self._head_world is not None:
                self._reanchor_fallback(now, upgrade_head=True)

    def _on_ultrasound(self, sample: Any) -> None:
        if msg := self._decode_json(sample):
            self.ultrasound.put_picture(msg)

    def _on_ultrasound_volume(self, sample: Any) -> None:
        if msg := self._decode_json(sample):
            self.ultrasound.put_volume(msg)

    def _on_ultrasound_status(self, sample: Any) -> None:
        if msg := self._decode_json(sample):
            self.ultrasound.put_status(msg)

    def clear_splats(self) -> dict[str, Any]:
        self.splats.clear()
        with self._lock:
            pub = self._splat_clear_pub
        if pub is not None:
            with contextlib.suppress(Exception):
                pub.put(b"1")
        return {"ok": True}

    def forget_scan(self) -> None:
        """Drop the last visitor's sweep and cloud, unless a run is making them now."""
        with self._lock:
            running = self._is_draw_active(time.monotonic())
        if not running:
            self.ultrasound.drop_volume()
            self.clear_splats()

    def _on_splats(self, sample: Any) -> None:
        with contextlib.suppress(Exception):
            self.splats.put_wire(sample.payload.to_bytes())

    def _on_ros_plan(self, sample: Any) -> None:
        if msg := self._decode_json(sample):
            self.ingest_ros_plan(msg)

    def _on_ros_frame(self, sample: Any) -> None:
        if msg := self._decode_json(sample):
            self.ingest_ros_frame(msg)

    def _on_constellation(self, sample: Any) -> None:
        if msg := self._decode_json(sample):
            self.ingest_constellation(msg)

    def _on_limb(self, sample: Any) -> None:
        if msg := self._decode_json(sample):
            self.ingest_limb(msg)

    def ingest_limb(self, envelope: dict[str, Any], now_s: float | None = None) -> None:
        """The limb watch's newest status (`tatbot.limb-watch/1`)."""
        payload = envelope.get("payload") if isinstance(envelope.get("payload"), dict) else None
        if payload is not None:
            with self._lock:
                self._limb, self._limb_at = payload, time.monotonic() if now_s is None else now_s

    def limb_status(self, now_s: float | None = None) -> dict[str, Any] | None:
        """What the limb watch has learned of the limb at this site, while it reports; None otherwise."""
        now = time.monotonic() if now_s is None else now_s
        limb = self._limb
        if limb is None or now - self._limb_at > LIMB_FRESH_S or limb.get("site") != self.site_id:
            return None
        return limb

    def page_from_limb(self) -> list[list[float]] | None:
        """The measured limb's frame in the page the view is drawn in now, by its stickers in view: a run lays its own
        page. None without a measured layout, two of its stickers in view, or a fit within LIMB_FIT_MAX_RMS_M."""
        with self._lock:
            layout = ((self.limb_status() or {}).get("layout")) or {}
            pairs = [(layout[str(tid)], tag.corners_local) for tid, tag in self._tags.items()
                     if len(layout.get(str(tid)) or ()) == 4]
        if len(pairs) < 2:
            return None
        fit, rms = rigid_fit([p for limb, _page in pairs for p in limb], [p for _limb, page in pairs for p in page])
        return fit if rms <= LIMB_FIT_MAX_RMS_M else None

    def _enrolled_now(self, now: float) -> dict[str, Any] | None:
        """The limb's enrolled stickers for the 3D view: the watch's, while it reports; else the constellation tool's."""
        limb = self.limb_status(now)
        if limb and limb.get("stickers") and len(limb.get("patches") or ()) == 2:
            return {"ids": list(limb["stickers"]), "ends": list(limb.get("ends") or ()),
                    "updated": float(limb.get("changed") or 0.0)}
        return self._enrolled_constellation()

    def _on_wrist_markers(self, sample: Any) -> None:
        if msg := self._decode_json(sample):
            self.ingest_wrist_markers(msg)

    def _on_ee(self, sample: Any) -> None:
        if msg := self._decode_json(sample):
            self.ingest_ee(msg)

    def _on_body(self, sample: Any) -> None:
        if msg := self._decode_json(sample):
            self.ingest_body(msg)

    def _on_head(self, sample: Any) -> None:
        if msg := self._decode_json(sample):
            self.ingest_head(msg)

    def _stated_world_from_page(self, now: float) -> list[list[float]] | None:
        if self._ros_frame and (now - self._ros_frame_at) < ROS_FRESH_S and self._ros_frame.get("world_from_page"):
            return self._ros_frame["world_from_page"]
        if self._ros_plan and self._ros_plan.get("world_from_page"):
            return self._ros_plan["world_from_page"]
        return None

    def _authoritative_world_from_page(self, now: float) -> list[list[float]] | None:
        if self._ros_plan_stale and not self._is_draw_active(now):
            return None
        return self._stated_world_from_page(now) or self._plan_page_fit

    def _active_world_from_page(self, now: float) -> list[list[float]] | None:
        return self._authoritative_world_from_page(now) or self._constellation_anchor

    @property
    def stream_interval_s(self) -> float:
        with self._lock:
            if self.sim_mode != "idle" or self._mcp_draw_active:
                return 0.066
            if self._tags or self._ee_world is not None:
                return 0.1
            return 0.35

    def _fallback_tcp(self, now: float) -> dict[str, Any] | None:
        if self._ee_world is None or (now - self._ee_world_at) > OBS_FRESH_S:
            return None
        wfp = self._active_world_from_page(now)
        if wfp is None:
            return None
        pfw = invert_rigid_4x4(wfp)
        pos = transform_point(pfw, [self._ee_world[0][3], self._ee_world[1][3], self._ee_world[2][3]])
        return {
            "pos_m": [round(v, 5) for v in pos],
            "surface_z_m": 0.0,
            "normal": [0.0, 0.0, 1.0],
            "contact": False,
            "depth_mm": round(-pos[2] * 1000.0, 2),
            "speed_mms": 0.0,
        }

    def plan_payload(self) -> dict[str, Any]:
        with self._lock:
            preset = SITE_PRESETS.get(self.site_id, SITE_PRESETS["forearm:left"])
            ros_plan = self._ros_plan
            page = ros_plan["page"] if (ros_plan and ros_plan.get("page")) else _default_page_grid(float(preset["radius_m"]))
            strokes = list(ros_plan.get("strokes") or []) if ros_plan else []
            ros_nominal = list(ros_plan.get("fiducials_nominal") or []) if self._use_ros_nominal() and ros_plan else []
            nominal = ros_nominal if ros_nominal else self._nominal_from_memory()
            run_id = str(ros_plan.get("run_id") or "live-idle") if ros_plan else "live-idle"
            design = str(ros_plan.get("design") or self._mcp_draw_design or "live") if ros_plan else (self._mcp_draw_design or "live")
            return {
                "schema": "tatbot.kiosk-scene/1",
                "version": self.plan_version,
                "source": "live",
                "run_id": run_id,
                "design": design,
                "site": preset,
                "site_auto": not self._site_user_selected,
                **places.for_plan(self.place_id),
                "page": page,
                "strokes": strokes,
                "fiducials_nominal": nominal,
            }

    def _live_fields(
        self,
        now: float,
        fiducials: list[dict[str, Any]],
        telemetry: dict[str, Any],
        limb_axis_xy: list[float] | None,
    ) -> dict[str, Any]:
        """What both scene frames carry: this bridge's stickers, the limb, and whether the bus is live."""
        return {
            "plan_version": self.plan_version,
            "source": "live",
            "fiducials": fiducials,
            "enrolled_constellation": self._enrolled_now(now),
            "limb": self.limb_status(now),
            "limb_axis_xy": limb_axis_xy,
            "telemetry": telemetry,
        }

    def step(self, now_s: float | None = None) -> dict[str, Any]:
        now = time.monotonic() if now_s is None else now_s
        with self._lock:
            ros_live = self._ros_frame is not None and (now - self._ros_frame_at) < ROS_FRESH_S
            rf = self._ros_frame if ros_live else None
            # Prune expired tags and idle nominal memory so moved/removed stickers disappear promptly.
            fiducials: list[dict[str, Any]] = []
            for tid, tag in sorted(self._tags.items()):
                age = now - tag.last_seen_s
                if age > TAG_OCCLUDED_HOLD_S:
                    del self._tags[tid]
                    continue
                status = "occluded" if age > TAG_OCCLUDED_AFTER_S else tag.status
                seen_pct, rms_mm = self._tag_stability(tid, now)
                fiducials.append({
                    "id": tid,
                    "status": status,
                    "residual_mm": None if status == "occluded" else tag.residual_mm,
                    "seen_pct": seen_pct,
                    "rms_mm": rms_mm,
                    "age_s": round(max(0.0, age), 2),
                    "center_m": tag.center_local,
                    "corners_m": tag.corners_local,
                })
            mem_changed = self._prune_memory_in_step(now)
            if not self._tags:
                self._clear_fallback_anchor(clear_corners=True)
                if self._constellation_memory:
                    self._constellation_memory.clear()
                    self._tag_samples.clear()
                    mem_changed = True
            if mem_changed and not self._use_ros_nominal():
                self.plan_version += 1
            person = self.works_on == "person"
            telemetry = {
                "bus_connected": self._bus_connected,
                "bus_error": self._bus_error,
                "ros_stream_live": ros_live,
                "constellation_live": (now - self._constellation_at) < OBS_FRESH_S if self._constellation_at else False,
                "constellation_epoch": self._constellation_epoch,
                "body_joints": self._body_joints if person and (now - self._body_at) < OBS_FRESH_S else 0,
                "head_tracked": person and self._head_tracked and (now - self._head_at) < OBS_FRESH_S,
            }
            limb_axis_xy = self._limb_axis_xy(now)
            live = self._live_fields(now, fiducials, telemetry, limb_axis_xy)
            if rf is not None:
                return {**rf, **live}
            active = self._mcp_draw_active
            keys = active and not self._mcp_latched   # a latched arm answers none, as in the arm's own frame
            depth_hold = keys and self._mcp_draw_held.startswith(DEPTH_HOLD_WORDS)   # taken with the dip key, not with Continue
            return {
                "schema": "tatbot.kiosk-scene/1",
                **live,
                "sim_mode": "drawing" if active else "idle",
                "t_s": round(now - self._started_s, 3),
                "phase": "TRAVEL" if active else "IDLE",
                "op_index": 0,
                "op_total": 0,
                "active_op_id": "",
                "active_ink": "pass",
                "arc_m": 0.0,
                "done_ops": [],
                "tcp": self._fallback_tcp(now),
                "trail": [],
                "trim": {
                    "m": 0.0,
                    "used_m": 0.0,
                    "limit_m": TRIM_LIMIT_M,
                    "held": False,
                    "hold": depth_hold,
                    "sample": None,
                    "dip_scale": 1.0,
                    "note": "",
                },
                "controls": {
                    "active": keys,
                    "can_trim": keys,
                    "can_dip": keys,
                    "can_continue": keys and bool(self._mcp_draw_held) and not (depth_hold or self.waits_for_camera()),
                    "can_reset": keys,
                },
            }
