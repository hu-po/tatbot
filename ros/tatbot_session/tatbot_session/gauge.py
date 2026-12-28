"""The wrist D405 as a gauge of the pen's height over the paper (ros/README.md 4.3).

The pen and the wrist camera both ride xarm/link7, so the pen's tip is one fixed point in the camera's frame, and a
depth frame of the paper beside the pen gives the paper's plane there. The tip's height over that plane needs
neither the arm's kinematics nor the camera's mounting: on 2026-10-03 sixteen contacts from three touch runs read
within 0.25 mm (1 sigma) of each other, while the arm's own tip heights for them spread 4 mm with the tool's turn.

The tip is fitted from touch snapshots (touches/<touch>-<trip>.npz and .png, which the executor saves at every
trip): the pen's points pooled over every frame and taken at their end along the paper's normal, then the offset
that puts the lowest cluster of trips, the contacts, at zero (`ros2 run tatbot_session gauge fit RUN... --seed GAUGE --write`).
It holds while the tool and the camera stay mounted as they are. Once fitted, the pen is found by its place
on the fitted axis rather than its colour, so any ink's cartridge serves (on 2026-10-03's frames of the teal
sky-blue cartridge the two ways' heights agreed within 0.12 mm, 1 sigma). Its end along the axis does not show
a moved pen: without the colour, the depth's mixed pixels between the tip and the paper run on along the axis.
A fit therefore starts from a previous one (`fit --seed`), whose axis finds the pen: the teal ballpoint that a
first fit found by its colour was retired on 2026-11-02, and a needle cartridge has no colour to find.
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

CALIB = Path("~/tatbot-ros/calib").expanduser()
PEN_NEAR_M = 0.17          # the pen rides 100-150 mm from the camera; anything farther is the room
# The pixel sizes and point counts below are a 1280x720 frame's (the session D405's). A smaller frame sees the same pen
# and paper in fewer pixels, so each is scaled by the frame's size (_frame_scale). Halved to 640x360, 18 holds of
# 2026-11-18 read within 0.17 mm of their full frames, where the full-size counts had read 9 of them, and D405-1's
# 640x360 previews read 9 of 9 holds, 2 before. The pen is thin, so it loses more than its share: through D405-2's
# 480x270 preview its depth shows 5-18 points (1280x720: 267-388), and that camera reads about half its holds.
FULL_FRAME_PX = 1280 * 720
PAPER_BOX_PX = 150         # the paper fitted: within this of the pen in the image, and behind its middle
PEN_MIN_POINTS = 100       # a pen the depth shows: this many points on its fitted axis (_pen_place)
PAPER_MIN_POINTS = 300     # the paper a frame reads: this many points beside the pen
CONTACT_BAND_M = 0.001     # a fit's contacts: the trips within this of the lowest decile
AXIS_M = 0.003             # a fitted pen's points: within this of its axis (the cone's narrow end) ...
CONE_M = (-0.015, 0.0025)  # ... and this far along it from the fitted cone end (a hover keeps the paper ~6 mm past it)
BODY_M = 0.008             # no paper within this of the axis short of the cone end (the cartridge and machine)
# A wide end (a gauge whose `end_radius_m` wristcam recorded: the removal wand's 9 mm chrome ring) has no point on its
# axis, which runs through its hole: its first hold over a skin read 0 of the 100 points a pen needs (2026-11-27). The
# depth shows its ring's wall instead, a shell about the axis: that hold's frames put 840 points between 3 and 12 mm of
# it by its end and none within 3. The tool is that shell, from WALL_M[0] inside the ring's radius to WALL_M[1] past it.
# Its body is pale like a skin, so no paper is read within `body_radius_m` of the axis short of its end, whatever its
# colour, and a curved page leaves out the skin within CORE_M of the ring, not of the axis.
WALL_M = (0.006, 0.003)
# Two returns on an oblong housing must follow its side along the axis. Over 8 mm the tapered
# distal mesh moves laterally by up to 2.5 mm; the 4 mm ball also allows for sparse wrist depth.
WALL_STEP_M = 0.008
WALL_MATCH_M = 0.004
NEAR_PAST_TIP_M = 0.010    # a wide end's wall lies no deeper in the camera than this past its tip
SURFACE_S_MAX = 150        # the surface drawn on is bright and not strongly coloured: white paper and pink silicone
                           # (S ~75) alike; the print's dots and the arm's shadow drop out by value. Not silicone's
                           # alone: human skin of Monk tones 1-5 is S 19-77 in neutral light, 62-115 in warm, tone 6
                           # 118-147, a violet transfer on any of them S 44-100 (surface_colour, test_gauge)
SURFACE_V_MIN = 45         # ... and not dark: Monk tones 1-9 are V 58-255, tone 10 (V 41) is not read
SATURATED_CHANNEL_MIN = 250   # skin pixel saturated when every BGR/RGB channel >= 250 (uint8)
# A small surface square to the pen (`near_m`: the probe body's top under the upright pen) is read along the pen's axis,
# as its densest band this thick past the tip, when that band holds this share of what lies near the axis. From the
# sides where the pen hides the top, that is mostly the body's wall, which runs along the pen: a plane through it read
# the top 4-13 mm low (2026-10-22: 82-94 % of such supports on the wall). The pen stands 2.9 deg off the top's normal.
SQUARE_BAND_M = 0.002
SQUARE_SHARE = 0.5


def surface_colour(hsv: np.ndarray) -> np.ndarray:
    """Which OpenCV HSV pixels (..., 3) can be the surface drawn on: not strongly coloured, not dark."""
    hsv = np.asarray(hsv)   # compared as given: a frame's uint8, with no copy of it widened
    return (hsv[..., 1] < SURFACE_S_MAX) & (hsv[..., 2] > SURFACE_V_MIN)


def surface_colour_bgr(bgr: np.ndarray) -> np.ndarray:
    """Exact BGR equivalent of `surface_colour(cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV))` without a full-frame HSV copy."""
    vmax = bgr.max(axis=-1)
    vmin = bgr.min(axis=-1)
    diff = (vmax - vmin).astype(np.uint32)
    return (vmax > SURFACE_V_MIN) & (np.uint32(510) * diff < np.uint32(299) * vmax.astype(np.uint32))


def camera_calibration(kind: str, arm: str, role: str = "") -> Path:
    """CALIB/<kind>-<arm>-<role>.json: a wrist camera's own calibration, for the camera with vision.toml role `role`,
    by default the session camera (inspect.session_role). Each camera's files are named by its role, so moving the
    session to another camera is stack.yaml's page.locate.camera alone, with no file renamed. Until 2026-11-18 the
    session camera's were <kind>-<arm>.json, whichever camera that was."""
    from tatbot_session.inspect import session_role

    if not (role := role or session_role()):
        raise ValueError("stack.yaml page.locate.camera names no wrist camera, so no calibration is the session's")
    return CALIB / f"{kind}-{arm}-{role}.json"


def calibration_path(arm: str, role: str = "") -> Path:
    """The wrist gauge calibration of the arm's camera with vision.toml role `role`, the session camera's by default."""
    return camera_calibration("wrist-gauge", arm, role)


@dataclass(frozen=True)
class _PatchGeom:
    """Exact pre-IRLS patch geometry recorded by `measure` so `skin_patch_stats` scores the identical pixel support."""
    bounds: tuple[float, float, float, float]
    behind: float
    curved: bool
    near_m: float | None = None
    s_floor: float | None = None
    plane_c: np.ndarray | None = None
    plane_n: np.ndarray | None = None
    roi_cropped: bool = False


@dataclass
class Frame:
    """One depth frame, in the colour camera's frame: the pen's points and the paper's plane (c, n toward the
    camera), with the plane's rms. Measured `curved` (a curved page), c and n are the surface's point and normal under
    the tip from a quadric over the same points (_curved), and `patch` holds the surface points it kept."""
    pen: np.ndarray
    c: np.ndarray
    n: np.ndarray
    rms: float
    patch: np.ndarray | None = None
    core_m: float = 0.008   # CORE_M, or that past a wide end's radius: the skin left out about the foot of the tip
    patch_geom: _PatchGeom | None = None


def _points(depth_raw, meta: dict, shape) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The depth frame's points in the colour camera's frame and the colour pixel (u, v) each falls on."""
    depth = np.asarray(depth_raw, np.float32) * float(meta["depth_units_m"])
    di = meta["intrinsics"]
    ok = (depth > 0.04) & (depth < 0.40)
    v, u = np.nonzero(ok)
    z = depth[ok]
    pts = np.stack([(u - di["ppx"]) / di["fx"] * z, (v - di["ppy"]) / di["fy"] * z, z], axis=1)
    ex = meta["color_from_depth"]
    pc = pts @ np.array(ex["rotation"], float).reshape(3, 3, order="F").T + np.array(ex["translation_m"], float)
    k = np.array(meta["color_intrinsics"]["k"], float)
    uc = np.round(k[0, 0] * pc[:, 0] / pc[:, 2] + k[0, 2]).astype(int)
    vc = np.round(k[1, 1] * pc[:, 1] / pc[:, 2] + k[1, 2]).astype(int)
    inside = (uc >= 0) & (uc < shape[1]) & (vc >= 0) & (vc < shape[0])
    return pc[inside], uc[inside], vc[inside]


def on_paper(depth_raw, meta: dict, frame: Frame, shape, within_m: float = 0.003, close_px: int = 9,
             trim_px: int = 7, *, curved: bool = False, above_m: float = 0.005) -> np.ndarray:
    """The colour pixels whose depth puts them on this frame's paper (within within_m of its plane), the gaps
    between the depth's samples closed and the edges trimmed: the pen, the machine and the arm, whatever their
    colour, and the depth's holes about them are not paper.

    With `curved=True` (a dome or limb where the surface curves away behind the tangent plane and pale skin can
    drop depth), only foreground occluders standing more than `above_m` above the tangent plane along `frame.n`
    are masked out so valid RGB pixels over the curved surface and depth dropouts are preserved."""
    import cv2

    pc, uc, vc = _points(depth_raw, meta, shape)
    if curved:
        occluder = ((pc - frame.c) @ frame.n) > above_m
        mask = np.zeros(shape[:2], np.uint8)
        mask[vc[occluder], uc[occluder]] = 1
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((close_px, close_px), np.uint8))
        mask = cv2.dilate(mask, np.ones((trim_px, trim_px), np.uint8))
        return ~mask.astype(bool)
    on = np.abs((pc - frame.c) @ frame.n) < within_m
    out = np.zeros(shape[:2], np.uint8)
    out[vc[on], uc[on]] = 1
    out = cv2.morphologyEx(out, cv2.MORPH_CLOSE, np.ones((close_px, close_px), np.uint8))
    return cv2.erode(out, np.ones((trim_px, trim_px), np.uint8)).astype(bool)


def _fit_plane(q: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """Iteratively reweighted plane fit (3 MADs, floor 0.8 mm) using SVD, matching `measure`."""
    keep = np.ones(len(q), bool)
    c = q.mean(axis=0)
    n = np.array([0.0, 0.0, 1.0])
    r = np.zeros(len(q))
    for _ in range(4):
        if keep.sum() < 3:
            return None
        c = q[keep].mean(axis=0)
        n = np.linalg.svd(q[keep] - c, full_matrices=False)[2][-1]
        r = (q - c) @ n
        mid = np.median(r[keep])
        keep = np.abs(r - mid) < max(0.0008, 3.0 * np.median(np.abs(r[keep] - mid)))
    if keep.sum() < 3:
        return None
    if n @ c > 0:
        n = -n
    return c, n, r, keep


def _project_sphere_box(
    centre: np.ndarray, radius_m: float, k_mat: np.ndarray, shape: tuple[int, int]
) -> tuple[int, int, int, int]:
    h, w = shape
    z = float(centre[2])
    if z <= radius_m + 1e-4:
        return 0, w, 0, h
    u = float(k_mat[0, 0] * centre[0] / z + k_mat[0, 2])
    v = float(k_mat[1, 1] * centre[1] / z + k_mat[1, 2])
    ru = float(k_mat[0, 0] * radius_m * (1.0 + abs(centre[0] / z)) / (z - radius_m))
    rv = float(k_mat[1, 1] * radius_m * (1.0 + abs(centre[1] / z)) / (z - radius_m))
    return (
        max(0, int(np.floor(u - ru))),
        min(w, int(np.ceil(u + ru)) + 1),
        max(0, int(np.floor(v - rv))),
        min(h, int(np.ceil(v + rv)) + 1),
    )


@dataclass(frozen=True)
class _CurvedROI:
    """Precomputed stride=1 pinhole rays covering the calibrated pen cone and curved skin support."""

    depth_roi: tuple[slice, slice]
    rays: np.ndarray
    aligned_identity: bool
    rot_c_d: np.ndarray
    trans_c_d: np.ndarray
    color_k: np.ndarray
    depth_units_m: float
    color_shape: tuple[int, int]
    u_grid: np.ndarray
    v_grid: np.ndarray
    tip_cam: np.ndarray
    cone_end: np.ndarray
    axis_cam: np.ndarray
    end_radius: float
    body_radius: float


_CURVED_ROI_LOCK = threading.Lock()
_CURVED_ROI_CACHE: collections.OrderedDict = collections.OrderedDict()
_CURVED_ROI_CACHE_SIZE = 8


def _curved_roi_key(depth_shape: tuple[int, int], color_shape: tuple[int, int], meta: dict, cal: dict) -> tuple:
    di, ex = meta["intrinsics"], meta["color_from_depth"]
    end, wall = end_radius_m(cal), _wall_radius_m(cal)
    return (
        depth_shape,
        color_shape,
        float(meta["depth_units_m"]),
        bool(meta.get("aligned_to_color")),
        (float(di["fx"]), float(di["fy"]), float(di["ppx"]), float(di["ppy"])),
        tuple(float(v) for row in meta["color_intrinsics"]["k"] for v in row),
        tuple(float(v) for v in ex["rotation"]),
        tuple(float(v) for v in ex["translation_m"]),
        tuple(float(v) for v in cal["tip_cam_m"]),
        tuple(float(v) for v in cal["cone_end_cam_m"]),
        tuple(float(v) for v in cal["axis_cam"]),
        (end, wall) if wall > end else end,
        float(cal.get("body_radius_m") or 0.0),
    )


def _build_curved_roi(depth_shape: tuple[int, int], color_shape: tuple[int, int], meta: dict, cal: dict) -> _CurvedROI:
    di = meta["intrinsics"]
    ck = np.asarray(meta["color_intrinsics"]["k"], dtype=np.float64)
    ex = meta["color_from_depth"]
    rot = np.asarray(ex["rotation"], dtype=np.float64).reshape(3, 3, order="F")
    trans = np.asarray(ex["translation_m"], dtype=np.float64)
    aligned_id = bool(
        bool(meta.get("aligned_to_color"))
        and depth_shape == color_shape
        and np.allclose(rot, np.eye(3), atol=1e-7)
        and np.allclose(trans, 0.0, atol=1e-7)
        and np.isclose(di["fx"], ck[0, 0])
        and np.isclose(di["fy"], ck[1, 1])
        and np.isclose(di["ppx"], ck[0, 2])
        and np.isclose(di["ppy"], ck[1, 2])
    )
    tip = np.asarray(cal["tip_cam_m"], dtype=np.float64)
    cone = np.asarray(cal["cone_end_cam_m"], dtype=np.float64)
    axis = np.asarray(cal["axis_cam"], dtype=np.float64)
    end_r = end_radius_m(cal)
    body_r = max(BODY_M, float(cal.get("body_radius_m") or 0.0))
    dk = np.array([[di["fx"], 0.0, di["ppx"]], [0.0, di["fy"], di["ppy"]], [0.0, 0.0, 1.0]])
    tip_d = rot.T @ (tip - trans)
    cone_d = rot.T @ (cone - trans)
    sup = max(SUPPORT_M, CORE_M + end_r + WIDE_BAND_M) + 0.002
    cone_r = max(0.018, float(np.hypot(-CONE_M[0], _wall_radius_m(cal) + WALL_M[1])) + 0.001)
    boxes = [
        _project_sphere_box(tip_d, sup, dk, depth_shape),
        _project_sphere_box(cone_d, cone_r, dk, depth_shape),
    ]
    if end_r > 0.0:
        # Elevated wide-end holds centre _wide_support on the skin floor past tip_cam along axis_cam.
        axis_d = rot.T @ axis
        boxes.append(_project_sphere_box(tip_d + 0.08 * axis_d, sup, dk, depth_shape))
    u0 = max(0, min(b[0] for b in boxes) - 2)
    u1 = min(depth_shape[1], max(b[1] for b in boxes) + 2)
    v0 = max(0, min(b[2] for b in boxes) - 2)
    v1 = min(depth_shape[0], max(b[3] for b in boxes) + 2)
    roi = (slice(v0, v1, 1), slice(u0, u1, 1))
    vv, uu = np.mgrid[roi]
    rays = np.stack(((uu - di["ppx"]) / di["fx"], (vv - di["ppy"]) / di["fy"], np.ones_like(uu, dtype=np.float64)),
                    axis=-1)
    return _CurvedROI(
        depth_roi=roi,
        rays=rays,
        aligned_identity=aligned_id,
        rot_c_d=rot,
        trans_c_d=trans,
        color_k=ck,
        depth_units_m=float(meta["depth_units_m"]),
        color_shape=color_shape,
        u_grid=uu.astype(np.int32),
        v_grid=vv.astype(np.int32),
        tip_cam=tip,
        cone_end=cone,
        axis_cam=axis,
        end_radius=end_r,
        body_radius=body_r,
    )


def _cached_curved_roi(depth_shape: tuple[int, int], color_shape: tuple[int, int], meta: dict, cal: dict) -> _CurvedROI:
    key = _curved_roi_key(depth_shape, color_shape, meta, cal)
    with _CURVED_ROI_LOCK:
        cached = _CURVED_ROI_CACHE.get(key)
        if cached is not None:
            _CURVED_ROI_CACHE.move_to_end(key)
            return cached
    entry = _build_curved_roi(depth_shape, color_shape, meta, cal)
    with _CURVED_ROI_LOCK:
        _CURVED_ROI_CACHE[key] = entry
        _CURVED_ROI_CACHE.move_to_end(key)
        while len(_CURVED_ROI_CACHE) > _CURVED_ROI_CACHE_SIZE:
            _CURVED_ROI_CACHE.popitem(last=False)
    return entry


def _roi_points(roi: _CurvedROI, depth_raw, color_bgr) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    z_roi = np.asarray(depth_raw[roi.depth_roi], dtype=np.float32) * float(roi.depth_units_m)
    ok = (z_roi > 0.04) & (z_roi < 0.40)
    if roi.aligned_identity:
        return (
            roi.rays[ok] * z_roi[ok, None],
            roi.u_grid[ok],
            roi.v_grid[ok],
            surface_colour_bgr(color_bgr[roi.depth_roi])[ok],
        )
    pts = roi.rays[ok] * z_roi[ok, None]
    pc = pts @ roi.rot_c_d.T + roi.trans_c_d
    k = roi.color_k
    uc = np.round(k[0, 0] * pc[:, 0] / pc[:, 2] + k[0, 2]).astype(int)
    vc = np.round(k[1, 1] * pc[:, 1] / pc[:, 2] + k[1, 2]).astype(int)
    h, w = roi.color_shape
    inside = (uc >= 0) & (uc < w) & (vc >= 0) & (vc < h)
    pc, uc, vc = pc[inside], uc[inside], vc[inside]
    if not len(uc):
        return pc, uc, vc, np.zeros(0, dtype=bool)
    cu0, cu1 = int(uc.min()), int(uc.max()) + 1
    cv0, cv1 = int(vc.min()), int(vc.max()) + 1
    mask = surface_colour_bgr(color_bgr[cv0:cv1, cu0:cu1])
    return pc, uc, vc, mask[vc - cv0, uc - cu0]


def _nozzle_mask(pc: np.ndarray, tip_cam: np.ndarray, axis_cam: np.ndarray) -> np.ndarray:
    """Exclude the tapered pen/marker nozzle behind `tip_cam` (radius AXIS_M up to the tip, and radius
    6 mm more than 3 mm behind the tip) without touching BODY_M boundaries or real skin outside CORE_M."""
    dt = pc - tip_cam
    st = dt @ axis_cam
    ot2 = np.maximum(np.einsum("ij,ij->i", dt, dt) - st * st, 0.0)
    return ((ot2 < AXIS_M * AXIS_M) & (st < 0.0)) | ((ot2 < 0.006 * 0.006) & (st < -0.003))


def _needle_body_mask(pc, roi):
    """Squared-distance needle body mask matching `_roi_masks` (including float rounding at BODY_M)."""
    d = pc - roi.cone_end
    s = d @ roi.axis_cam
    off2 = np.maximum(np.einsum("ij,ij->i", d, d) - s * s, 0.0)
    body = ((off2 < roi.body_radius * roi.body_radius) & (s < 0.001)) | _nozzle_mask(pc, roi.tip_cam, roi.axis_cam)
    return s, off2, body


def _roi_masks(pc, roi, cal):
    if roi.end_radius > 0.0:
        s, off = _along(pc, cal)
        return _on_pen(pc, s, off, cal), (off < roi.body_radius) & (s < 0.001)
    # Preserve the squared-distance cuts of the needle ROI, including their rounding.
    s, off2, body = _needle_body_mask(pc, roi)
    pen = (off2 < AXIS_M * AXIS_M) & (s > CONE_M[0]) & (s < CONE_M[1]) & (pc[:, 2] < PEN_NEAR_M)
    return pen, body


def _with_patch_geom(frame: Frame | None, geom: _PatchGeom) -> Frame | None:
    if frame is not None:
        frame.patch_geom = geom
    return frame


def _measure_curved_roi(depth_raw, color_bgr, meta: dict, cal: dict, fitted_pen: bool) -> Frame | None:
    """Stride=1 ROI-cropped curved depth gauge matching `measure(..., curved=True)`."""
    roi = _cached_curved_roi(depth_raw.shape[:2], color_bgr.shape[:2], meta, cal)
    pc, uc, vc, paper = _roi_points(roi, depth_raw, color_bgr)
    if not len(pc):
        return None
    points, pixels = _frame_scale(depth_raw, color_bgr)
    pen, body = _roi_masks(pc, roi, cal)
    paper &= ~body
    found = _pen_place(pc, uc, vc, pen, cal if fitted_pen else None, meta, PEN_MIN_POINTS * points)
    if found is None:
        return None
    pp, bounds, behind = found
    u0, u1, v0, v1 = _paper_box(bounds, cal, meta)
    margin = PAPER_BOX_PX * pixels
    box = (uc > u0 - margin) & (uc < u1 + margin) & (vc > v0 - margin) & (vc < v1 + margin)
    q, s_floor = _support(pc[paper & box & (pc[:, 2] > behind)], cal, True, None, return_floor=True)
    if len(q) < PAPER_MIN_POINTS * points:
        return None
    plane = _fit_plane(q)
    if plane is None:
        return None
    c, n, _, _ = plane
    geom = _PatchGeom(
        bounds=tuple(float(v) for v in bounds), behind=float(behind), curved=True, s_floor=s_floor,
        plane_c=np.asarray(c, dtype=np.float64), plane_n=np.asarray(n, dtype=np.float64), roi_cropped=True,
    )
    return _with_patch_geom(
        _curved(pp, q, c, n, roi.tip_cam, CURVED_MIN_POINTS * points, CORE_M + roi.end_radius, axis_cam=roi.axis_cam),
        geom,
    )


def measure(depth_raw, color_bgr, meta: dict, cal: dict | None = None, curved: bool = False,
            near_m: float | None = None, fitted_pen: bool = False) -> Frame | None:
    """The pen and the paper in one frame (WristCamera depth, unaligned, and its colour); None when either is
    missing. The pen is the points on a fitted `cal`'s axis by the cone end, whatever their colour (None without
    a fitted cone: no colour marks a cartridge); the paper (any surface drawn on) is bright and not strongly
    coloured (the arm's shadow darkens it, the print's dots drop out by value) and off the pen; with `near_m`, only
    within that of the pen's axis through the fitted tip, read as a small surface square to the pen (_square).
    With `fitted_pen` and a fitted tip, a pen the depth hardly shows stands at its fitted place (_pen_place) and the
    frame's pen is empty, so a fit never pools it: the height is the fitted tip's either way (height)."""
    if cal is None or "cone_end_cam_m" not in cal:
        return None
    if curved and near_m is None and "tip_cam_m" in cal and "axis_cam" in cal:
        return _measure_curved_roi(depth_raw, color_bgr, meta, cal, fitted_pen)
    pc, uc, vc = _points(depth_raw, meta, color_bgr.shape)
    points, pixels = _frame_scale(depth_raw, color_bgr)
    paper = surface_colour_bgr(color_bgr)[vc, uc]
    s, off = _along(pc, cal)
    pen = _on_pen(pc, s, off, cal)
    body = (off < max(BODY_M, float(cal.get("body_radius_m") or 0.0))) & (s < 0.001)
    if end_radius_m(cal) == 0.0 and "tip_cam_m" in cal and "axis_cam" in cal:
        body = body | _nozzle_mask(pc, np.asarray(cal["tip_cam_m"], float), np.asarray(cal["axis_cam"], float))
    paper &= ~body
    found = _pen_place(pc, uc, vc, pen, cal if fitted_pen else None, meta, PEN_MIN_POINTS * points)
    if found is None:
        return None
    pp, bounds, behind = found
    u0, u1, v0, v1 = _paper_box(bounds, cal, meta)
    margin = PAPER_BOX_PX * pixels
    box = (uc > u0 - margin) & (uc < u1 + margin) & (vc > v0 - margin) & (vc < v1 + margin)
    q, s_floor = _support(pc[paper & box & (pc[:, 2] > behind)], cal, curved, near_m, return_floor=True)
    if len(q) < PAPER_MIN_POINTS * points:
        return None
    bounds_f = tuple(float(v) for v in bounds)
    if near_m is not None and "axis_cam" in cal and "tip_cam_m" in cal:
        square = _square(q, cal)
        geom = _PatchGeom(bounds=bounds_f, behind=float(behind), curved=bool(curved), near_m=float(near_m),
                          s_floor=s_floor, roi_cropped=False)
        return None if square is None else Frame(pp, *square, patch_geom=geom)
    plane = _fit_plane(q)
    if plane is None:
        return None
    c, n, r, keep = plane
    if curved and "tip_cam_m" in cal:
        geom = _PatchGeom(bounds=bounds_f, behind=float(behind), curved=True, near_m=near_m, s_floor=s_floor,
                          plane_c=np.asarray(c, dtype=np.float64), plane_n=np.asarray(n, dtype=np.float64),
                          roi_cropped=False)
        axis_cam = np.asarray(cal["axis_cam"], float) if "axis_cam" in cal else None
        return _with_patch_geom(
            _curved(pp, q, c, n, np.asarray(cal["tip_cam_m"], float), CURVED_MIN_POINTS * points,
                    CORE_M + end_radius_m(cal), axis_cam=axis_cam),
            geom,
        )
    return Frame(pp, c, n, float(np.std(r[keep])), patch_geom=_PatchGeom(
        bounds=bounds_f, behind=float(behind), curved=False, near_m=near_m, roi_cropped=False,
    ))


def end_radius_m(cal: dict | None) -> float:
    """A wide end's radius about the tip (the gauge's `end_radius_m`); 0 for a pen's tip."""
    return max(float((cal or {}).get("end_radius_m") or 0.0), 0.0)


def _wall_radius_m(cal: dict) -> float:
    """Only a model of the distal housing can extend the ring's wall band."""
    end = end_radius_m(cal)
    return max(end, float(cal.get("distal_wall_radius_m") or 0.0)) if end else 0.0


def _axial_wall(points, axis):
    """Each return must have a neighbour along the tool axis in the same distal shell."""
    from scipy.spatial import cKDTree

    tree = cKDTree(points)
    step = WALL_STEP_M * np.asarray(axis)
    ahead = tree.query(points + step, distance_upper_bound=WALL_MATCH_M)[0]
    behind = tree.query(points - step, distance_upper_bound=WALL_MATCH_M)[0]
    return np.isfinite(ahead) | np.isfinite(behind)


def _on_pen(pc, s, off, cal: dict) -> np.ndarray:
    """Points on a cartridge, a wide ring, or an explicitly modelled distal housing."""
    cone = (s > CONE_M[0]) & (s < CONE_M[1])
    end = end_radius_m(cal)
    if not end:
        return cone & (off < AXIS_M) & (pc[:, 2] < PEN_NEAR_M)
    wall = _wall_radius_m(cal)
    near = max(PEN_NEAR_M, float(cal["tip_cam_m"][2]) + NEAR_PAST_TIP_M) if "tip_cam_m" in cal else PEN_NEAR_M
    pen = cone & (off > end - WALL_M[0]) & (off < wall + WALL_M[1]) & (pc[:, 2] < near)
    if wall > end:
        pen[pen] = _axial_wall(pc[pen], cal["axis_cam"])
    return pen


def pen_points(depth_raw, color_bgr, meta: dict, cal: dict) -> tuple[int, int]:
    """(the depth's points on the fitted pen's axis, how many `measure` needs) of one frame: 0 of 100 is a grip with
    no cartridge in it, or one seated far off its calibrated place."""
    pc, _, _ = _points(depth_raw, meta, color_bgr.shape)
    pen = _on_pen(pc, *_along(pc, cal), cal)
    return int(pen.sum()), int(round(PEN_MIN_POINTS * _frame_scale(depth_raw, color_bgr)[0]))


def _frame_scale(depth_raw, color_bgr) -> tuple[float, float]:
    """(points, pixels): the factor a 1280x720 frame's point count takes for this frame's depth (its share of
    FULL_FRAME_PX), and the one a pixel length takes in its colour image (the square root of that share there)."""
    colour = color_bgr.shape[0] * color_bgr.shape[1]
    return float(np.size(depth_raw)) / FULL_FRAME_PX, float(np.sqrt(colour / FULL_FRAME_PX))


def _pen_place(pc, uc, vc, pen, cal: dict | None, meta: dict, min_points: float = PEN_MIN_POINTS):
    """The pen's points, image box (u0, u1, v0, v1) and middle depth as the depth shows it, from `min_points` on;
    with a fitted tip in `cal`, a pen it hardly shows at its fitted place (its axis over CONE_M, no points): a clean
    3RL's clear nozzle read 0-63 depth points against lit skin at 1280x720, an inked one ~340-400 (2026-10-24). None
    without either."""
    if pen.sum() >= min_points:
        return pc[pen], (uc[pen].min(), uc[pen].max(), vc[pen].min(), vc[pen].max()), float(np.median(pc[pen][:, 2]))
    if cal is None or not {"cone_end_cam_m", "axis_cam", "tip_cam_m"} <= cal.keys():
        return None
    axis = np.asarray(cal["cone_end_cam_m"], float) + np.outer(np.linspace(*CONE_M, 8), np.asarray(cal["axis_cam"], float))
    k = np.array(meta["color_intrinsics"]["k"], float)
    u, v = k[0, 0] * axis[:, 0] / axis[:, 2] + k[0, 2], k[1, 1] * axis[:, 1] / axis[:, 2] + k[1, 2]
    return np.zeros((0, 3)), (u.min(), u.max(), v.min(), v.max()), float(np.median(axis[:, 2]))


def _paper_box(bounds, cal: dict, meta: dict):
    """Expand a wide end's image crop box to include the projected tip: a wide head's visible wall lies closer to
    the camera than its centre, shifting the wall's pixels off the tip."""
    u0, u1, v0, v1 = bounds
    if end_radius_m(cal) <= 0.0 or "tip_cam_m" not in cal:
        return u0, u1, v0, v1
    tip = np.asarray(cal["tip_cam_m"], float)
    k = np.array(meta["color_intrinsics"]["k"], float)
    ut, vt = float(k[0, 0] * tip[0] / tip[2] + k[0, 2]), float(k[1, 1] * tip[1] / tip[2] + k[1, 2])
    return min(u0, ut), max(u1, ut), min(v0, vt), max(v1, vt)


def _wide_support(q, cal: dict, radius: float, *, return_floor: bool = False):
    """Curved support for a wide end: a sphere of radius max(SUPPORT_M, CORE_M + radius + WIDE_BAND_M) centred on
    the near skin along the tool axis past the tip, keeping at least WIDE_BAND_M past the excluded core at both
    standard and elevated holds while still rejecting a mat standing below a raised holder."""
    qs, qoff = _along(q, {**cal, "cone_end_cam_m": cal["tip_cam_m"]})
    pos = qs > 0.0
    q, qs, qoff = q[pos], qs[pos], qoff[pos]
    if not len(q):
        return (q, None) if return_floor else q
    sup = max(SUPPORT_M, CORE_M + radius + WIDE_BAND_M)
    in_band = qoff < sup
    s_floor = float(np.percentile(qs[in_band] if in_band.any() else qs, 10))
    out = q[np.hypot(qoff, np.abs(qs - s_floor)) < sup]
    return (out, s_floor) if return_floor else out


def _support(q, cal: dict | None, curved: bool, near_m: float | None, *, return_floor: bool = False):
    """The surface points the plane is fitted to: on a curved page the skin about the tip, not the mat beside a
    raised one; with near_m only those within it of the pen's axis through the tip (a small surface)."""
    s_floor = None
    if cal is None or "tip_cam_m" not in cal:
        return (q, s_floor) if return_floor else q
    if curved:
        radius = end_radius_m(cal)
        if radius > 0.0 and "axis_cam" in cal:
            q, s_floor = _wide_support(q, cal, radius, return_floor=True)
        else:
            q = q[np.linalg.norm(q - np.asarray(cal["tip_cam_m"], float), axis=1) < SUPPORT_M]
    if near_m is not None and "axis_cam" in cal:
        q = q[_along(q, {**cal, "cone_end_cam_m": cal["tip_cam_m"]})[1] < near_m]
    return (q, s_floor) if return_floor else q


def _square(q, cal: dict) -> tuple[np.ndarray, np.ndarray, float] | None:
    """A small surface square to the pen, from the points near its axis: its densest SQUARE_BAND_M along the axis past
    the tip, when that holds SQUARE_SHARE of them. (Its point on the axis, the normal toward the camera, the band's
    spread), or None: then most of them run along the pen."""
    axis = np.asarray(cal["axis_cam"], float)
    s = _along(q, {**cal, "cone_end_cam_m": cal["tip_cam_m"]})[0]
    lo = np.sort(s)
    count = np.searchsorted(lo, lo + SQUARE_BAND_M) - np.arange(len(lo))
    i = int(np.argmax(count))
    if count[i] < SQUARE_SHARE * len(lo):
        return None
    band = lo[i:i + count[i]]
    return np.asarray(cal["tip_cam_m"], float) + float(np.median(band)) * axis, -axis, float(np.std(band))


CORE_M = 0.008            # a curved gauge leaves out the paper this near the foot of the tip ...
CURVED_MIN_POINTS = 500   # ... and needs this many points past it (at 1280x720: measure scales it)
SUPPORT_M = 0.040         # ... and reads only the surface within this of the tip: a skin pinned on a raised holder
                          # (crest ~50 mm over the mat) had the mat in the image box beside it, most of the support,
                          # and frames read 7-15 mm under one hold (2026-10-08)
WIDE_BAND_M = 0.010       # a wide end's curved support reaches at least this far past its excluded core (CORE_M + end)
RING_M = 0.012            # the skin about the tip (ring): this far out from what a curved frame leaves out
CURVED_MIN_AXIS_COS = 0.259     # fitted plane normal must lie within 75 deg of the pen axis
CURVED_MAX_QUAD_TURN_COS = 0.766  # quadric normal may turn at most 40 deg from its fitted plane normal
CURVED_MAX_K0_M = 0.010         # quadric intercept k0 stays within the +-10 mm plane slab of its own fitted points


def pool(depths, need: float = 0.6) -> np.ndarray:
    """One raw depth frame from several taken at one hold: each pixel's median over the frames that read it, kept
    where at least `need` of them did. On a pale skin under window glare (2026-10-08) most pixels by the tip read in
    only some frames, 2-5 mm apart, and single frames' curved readings spread 4 mm; medians of five spread ~1 mm.
    Sorted unread-last (none reads the dtype's top): the nanmedian's frames at 2.4x its speed (2026-10-25)."""
    stack = np.stack([np.asarray(d) for d in depths])
    n = np.count_nonzero(stack, axis=0)
    ranked = np.where(stack == 0, np.iinfo(stack.dtype).max, stack)
    ranked.sort(axis=0)
    low, high = (np.take_along_axis(ranked, k[None], axis=0)[0].astype(np.float32) for k in ((n - 1) // 2, n // 2))
    return np.round(np.where(n / len(depths) >= need, (low + high) / 2, np.float32(0))).astype(stack.dtype)


def _curved(pen, paper, c, n, tip, min_points: float = CURVED_MIN_POINTS, core_m: float = CORE_M,
            axis_cam: np.ndarray | None = None) -> Frame | None:
    """The surface under the tip as a quadric w = k0 + k1 a + k2 b + k3 a^2 + k4 ab + k5 b^2 over the plane (a, b, w
    along n), fitted to the plane's own points (the same box, the same rejection, max(0.8 mm, 3 MADs)) bar those within
    CORE_M of the foot of the tip. One plane through a frame's skin sits under a forearm's crest (2.5-3 mm under a
    40-60 mm radius at the tip, synthetic frames). Within ~8 mm of the foot the depth reads the skin 1-3 mm off, either
    way (the pen's edges smear into it); a quadric fitted there read flat skin up to 2.6 mm from the plane gauge,
    whose five points agree to ~0.1 mm (2026-10-06's holds). Over the plane's support with the core left out it read
    the same 20 holds within +-0.35 mm (0.58 at most), their curvature under 10/m (a 40 mm forearm's is 25). On
    synthetic forearms it reads 0.13-0.19 mm short (a quadric misses the cylinder's quartic over that much of it): the
    pen that much shallower. None with under `min_points` points (CURVED_MIN_POINTS at 1280x720), when the fitted
    plane normal tilts past 75 deg from `axis_cam` (edge-on wall/nozzle artifact) or the quadric normal turns
    past 40 deg off that plane normal, when the inner ring (`core_m .. core_m + RING_M`) lacks support, or when
    `|k0|` extrapolates past the plane slab. `core_m`: a wide end's is CORE_M past its radius, the skin its ring
    hides and smears."""
    if axis_cam is not None and abs(float(n @ axis_cam)) < CURVED_MIN_AXIS_COS:
        return None
    foot = tip - float((tip - c) @ n) * n
    x = np.cross(n, [0.0, 1.0, 0.0] if abs(n[1]) < 0.9 else [1.0, 0.0, 0.0])
    x /= np.linalg.norm(x)
    y = np.cross(n, x)
    d = paper - foot
    a, b, w = d @ x, d @ y, d @ n
    r_ab = np.hypot(a, b)
    use = (r_ab > core_m) & (np.abs(w) < 0.010)
    if use.sum() < min_points:
        return None
    a, b, w, r_ab, pts = a[use], b[use], w[use], r_ab[use], paper[use]
    design = np.stack([np.ones_like(a), a, b, a * a, a * b, b * b], axis=1)
    # Weight and seed IRLS on the inner RING_M annulus past core_m: a quadric's Taylor remainder grows outward, and
    # unweighted outer-annulus points (or a pale mount edge inside SUPPORT_M) otherwise inflate MAD and pull k0 low.
    inner = r_ab < core_m + RING_M
    min_inner = max(6, int(round(0.10 * min_points)))
    if inner.sum() < min_inner:
        return None
    sqrt_w = 1.0 / np.sqrt(1.0 + ((r_ab - core_m) / RING_M) ** 2)
    seed = inner if inner.sum() >= max(50, int(0.25 * min_points)) else np.ones_like(inner)
    keep = seed & (np.abs(w - np.median(w[seed])) < 0.004)
    if keep.sum() < 6:
        keep = np.abs(w - np.median(w)) < 0.004
    k = np.zeros(6)
    r = np.zeros_like(w)
    for _ in range(6):
        if keep.sum() < 6:
            return None
        sw = sqrt_w[keep]
        k = np.linalg.lstsq(design[keep] * sw[:, None], w[keep] * sw, rcond=None)[0]
        r = w - design @ k
        mad_keep = keep & inner if (keep & inner).sum() >= 30 else keep
        keep = np.abs(r) < max(0.0008, 3.0 * 1.4826 * float(np.median(np.abs(r[mad_keep]))))
    max_k0 = max(CURVED_MAX_K0_M, 0.6 * core_m)
    if keep.sum() < 2 or (keep & inner).sum() < min_inner or abs(float(k[0])) > max_k0:
        return None
    normal = n - k[1] * x - k[2] * y
    normal = normal / np.linalg.norm(normal)
    if abs(float(normal @ n)) < CURVED_MAX_QUAD_TURN_COS:
        return None
    return Frame(pen, foot + k[0] * n, normal, float(np.std(r[keep])), pts[keep], core_m)


def ring(frame: Frame, inner_m: float | None = None, outer_m: float | None = None) -> np.ndarray:
    """A curved frame's kept skin (Frame.patch, camera frame) between inner_m and outer_m of the foot of its tip,
    square to its normal: the skin about the tip the camera did see. By default from what the frame left out
    (Frame.core_m: 8 mm about a pen, a wide end's radius more) to RING_M past it."""
    if frame.patch is None or not len(frame.patch):
        return np.zeros((0, 3))
    inner_m = frame.core_m if inner_m is None else inner_m
    outer_m = frame.core_m + RING_M if outer_m is None else outer_m
    d = frame.patch - frame.c
    lateral = np.linalg.norm(d - np.outer(d @ frame.n, frame.n), axis=1)
    return frame.patch[(lateral > inner_m) & (lateral < outer_m)]


def _can_measure_skin_patch(depth_raw, color_bgr, meta: dict | None, cal: dict | None, frame: Frame | None, *,
                            curved: bool = True) -> bool:
    """Whether all real uint8 3-channel colour, 2-D depth, intrinsics, calibration, and fitted-plane fields are
    present for skin stats."""
    if color_bgr is None or depth_raw is None or frame is None or not isinstance(meta, dict) or not isinstance(cal, dict):
        return False
    color_arr, depth_arr = np.asarray(color_bgr), np.asarray(depth_raw)
    if color_arr.ndim != 3 or color_arr.shape[2] != 3 or color_arr.dtype != np.uint8 or not color_arr.size:
        return False
    if depth_arr.ndim != 2 or not depth_arr.size:
        return False
    if not hasattr(frame, "c") or not hasattr(frame, "n"):
        return False
    try:
        c = np.asarray(frame.c, dtype=np.float64)
        n = np.asarray(frame.n, dtype=np.float64)
    except (TypeError, ValueError):
        return False
    if c.shape != (3,) or n.shape != (3,) or not (np.all(np.isfinite(c)) and np.all(np.isfinite(n))):
        return False
    if float(np.linalg.norm(n)) <= 1e-6:
        return False
    cal_keys = {"cone_end_cam_m", "axis_cam", "tip_cam_m"} if curved else {"cone_end_cam_m", "axis_cam"}
    return ({"depth_units_m", "intrinsics", "color_from_depth", "color_intrinsics"} <= meta.keys()
            and cal_keys <= cal.keys())


def _build_full_depth_grid(depth_shape: tuple[int, int], color_shape: tuple[int, int], meta: dict):
    """Unclipped full-frame depth rays and camera parameters matching `measure(..., curved=False)`."""
    di = meta["intrinsics"]
    ck = np.asarray(meta["color_intrinsics"]["k"], dtype=np.float64)
    ex = meta["color_from_depth"]
    rot = np.asarray(ex["rotation"], dtype=np.float64).reshape(3, 3, order="F")
    trans = np.asarray(ex["translation_m"], dtype=np.float64)
    aligned_id = bool(
        bool(meta.get("aligned_to_color"))
        and depth_shape == color_shape
        and np.allclose(rot, np.eye(3), atol=1e-7)
        and np.allclose(trans, 0.0, atol=1e-7)
        and np.isclose(di["fx"], ck[0, 0])
        and np.isclose(di["fy"], ck[1, 1])
        and np.isclose(di["ppx"], ck[0, 2])
        and np.isclose(di["ppy"], ck[1, 2])
    )
    roi = (slice(0, depth_shape[0], 1), slice(0, depth_shape[1], 1))
    vv, uu = np.mgrid[roi]
    rays = np.stack(((uu - di["ppx"]) / di["fx"], (vv - di["ppy"]) / di["fy"], np.ones_like(uu, dtype=np.float64)),
                    axis=-1)
    return _CurvedROI(
        depth_roi=roi, rays=rays, aligned_identity=aligned_id, rot_c_d=rot, trans_c_d=trans,
        color_k=ck, depth_units_m=float(meta["depth_units_m"]), color_shape=color_shape,
        u_grid=uu.astype(np.int32), v_grid=vv.astype(np.int32),
        tip_cam=np.zeros(3), cone_end=np.zeros(3), axis_cam=np.array([0.0, 0.0, 1.0]),
        end_radius=0.0, body_radius=BODY_M,
    )


def _patch_points_with_missing(roi: _CurvedROI, depth_raw, frame: Frame):
    """Map every depth-grid ray in `roi` that either has valid gauge depth (0.04 < z < 0.40 m) or has missing/invalid
    depth (z <= 0.04 m or non-finite, intersected with `frame`'s fitted plane) into the colour frame. Far valid depth
    (z >= 0.40 m) stays excluded rather than being projected onto the skin plane."""
    z_roi = np.asarray(depth_raw[roi.depth_roi], dtype=np.float32) * float(roi.depth_units_m)
    finite = np.isfinite(z_roi)
    valid = finite & (z_roi > 0.04) & (z_roi < 0.40)
    missing = ~(finite & (z_roi > 0.04))
    n_d = roi.rot_c_d.T @ np.asarray(frame.n, dtype=np.float64)
    c_d = roi.rot_c_d.T @ (np.asarray(frame.c, dtype=np.float64) - roi.trans_c_d)
    denom = roi.rays @ n_d
    t_plane = np.divide(float(c_d @ n_d), denom, out=np.full(denom.shape, np.nan), where=np.abs(denom) > 1e-6)
    on_plane = missing & np.isfinite(t_plane) & (t_plane > 0.04) & (t_plane < 0.40)
    ok = valid | on_plane
    if not np.any(ok):
        return np.zeros((0, 3)), np.zeros(0, int), np.zeros(0, int), np.zeros(0, bool)
    pts_d = roi.rays[ok] * np.where(valid, z_roi, t_plane)[ok, None]
    pc = pts_d if roi.aligned_identity else (pts_d @ roi.rot_c_d.T + roi.trans_c_d)
    valid_ok = valid[ok]
    if roi.aligned_identity:
        uc, vc = roi.u_grid[ok], roi.v_grid[ok]
    else:
        pos_z = np.isfinite(pc[:, 2]) & (pc[:, 2] > 1e-6)
        if not np.any(pos_z):
            return np.zeros((0, 3)), np.zeros(0, int), np.zeros(0, int), np.zeros(0, bool)
        pc, valid_ok = pc[pos_z], valid_ok[pos_z]
        k = roi.color_k
        uc = np.round(k[0, 0] * pc[:, 0] / pc[:, 2] + k[0, 2]).astype(int)
        vc = np.round(k[1, 1] * pc[:, 1] / pc[:, 2] + k[1, 2]).astype(int)
    h, w = roi.color_shape
    inside = (uc >= 0) & (uc < w) & (vc >= 0) & (vc < h)
    return pc[inside], uc[inside], vc[inside], valid_ok[inside]


def _curved_patch_mask(pc: np.ndarray, cal: dict, frame: Frame, *,
                       s_floor: float | None = None,
                       plane_c: np.ndarray | None = None,
                       plane_n: np.ndarray | None = None,
                       apply_curved_cuts: bool = True) -> np.ndarray:
    """Support sphere, excluded core, and pre-IRLS height band matching `_support` + `_curved` for valid and
    missing-depth rays alike."""
    tip_cam = np.asarray(cal["tip_cam_m"], dtype=np.float64)
    end_r = end_radius_m(cal)
    if end_r > 0.0:
        qs, qoff = _along(pc, {**cal, "cone_end_cam_m": cal["tip_cam_m"]})
        sup = max(SUPPORT_M, CORE_M + end_r + WIDE_BAND_M)
        if s_floor is None:
            axis_cam = np.asarray(cal["axis_cam"], dtype=np.float64)
            s_floor = float((np.asarray(frame.c, dtype=np.float64) - tip_cam) @ axis_cam)
        support = (qs > 0.0) & (np.hypot(qoff, np.abs(qs - s_floor)) < sup)
    else:
        support = np.linalg.norm(pc - tip_cam, axis=1) < SUPPORT_M
    if not apply_curved_cuts:
        return support
    n = np.asarray(frame.n if plane_n is None else plane_n, dtype=np.float64)
    n_norm = float(np.linalg.norm(n))
    if n_norm > 1e-12:
        n = n / n_norm
    c = np.asarray(frame.c if plane_c is None else plane_c, dtype=np.float64)
    foot = tip_cam - float((tip_cam - c) @ n) * n
    x = np.cross(n, [0.0, 1.0, 0.0] if abs(n[1]) < 0.9 else [1.0, 0.0, 0.0])
    x /= np.linalg.norm(x)
    y = np.cross(n, x)
    d_foot = pc - foot
    r_ab = np.hypot(d_foot @ x, d_foot @ y)
    w = d_foot @ n
    return support & (r_ab > float(getattr(frame, "core_m", CORE_M + end_r))) & (np.abs(w) < 0.010)


def _skin_patch_bounds(pc, uc, vc, depth_ok, cal: dict, meta: dict,
                       geom: _PatchGeom | None, points: float,
                       roi: _CurvedROI | None = None) -> tuple[tuple[float, float, float, float], float] | None:
    if geom is not None:
        return geom.bounds, geom.behind
    pc_ok = pc[depth_ok]
    if isinstance(roi, _CurvedROI):
        pen_valid = _roi_masks(pc_ok, roi, cal)[0]
    else:
        s_ok, off_ok = _along(pc_ok, cal)
        pen_valid = _on_pen(pc_ok, s_ok, off_ok, cal)
    found = _pen_place(pc_ok, uc[depth_ok], vc[depth_ok], pen_valid, cal, meta, PEN_MIN_POINTS * points)
    return None if found is None else (found[1], found[2])


def _skin_patch_s_floor(pc, uc, vc, color_bgr, depth_ok, in_patch, cal: dict, geom: _PatchGeom | None) -> float | None:
    if geom is not None and geom.s_floor is not None:
        return geom.s_floor
    end_r = end_radius_m(cal)
    if end_r <= 0.0:
        return None
    valid_box = depth_ok & in_patch
    if not np.any(valid_box):
        return None
    vskin = surface_colour_bgr(color_bgr[vc[valid_box], uc[valid_box]])
    if not np.any(vskin):
        return None
    return _wide_support(pc[valid_box][vskin], cal, end_r, return_floor=True)[1]


def skin_patch_stats(depth_raw, color_bgr, meta: dict, cal: dict, frame: Frame, *,
                     curved: bool = True) -> dict | None:
    """Diagnostic shares over skin pixels (`surface_colour_bgr`) inside one gauge frame's patch:
    - `saturated_share`: fraction of patch skin pixels with every BGR/RGB channel >= `SATURATED_CHANNEL_MIN` (250);
    - `no_depth_share`: fraction of patch skin pixels with no valid depth (`depth <= 0.04 m`, non-finite, or zero),
      located inside the patch by intersecting their pinhole rays with `frame`'s fitted surface plane.
    Uses the pre-IRLS patch geometry recorded on `frame.patch_geom` when available (matching `measure` on both
    curved and flat holds) and returns pixel counts and conditional shares, or None when unavailable or empty."""
    if not _can_measure_skin_patch(depth_raw, color_bgr, meta, cal, frame, curved=curved):
        return None
    geom = getattr(frame, "patch_geom", None)
    geom = geom if isinstance(geom, _PatchGeom) and geom.curved == bool(curved) else None
    use_curved_roi = bool(curved and "tip_cam_m" in cal and (geom is None or geom.roi_cropped))
    roi = (_cached_curved_roi(depth_raw.shape[:2], color_bgr.shape[:2], meta, cal) if use_curved_roi
           else _build_full_depth_grid(depth_raw.shape[:2], color_bgr.shape[:2], meta))
    pc, uc, vc, depth_ok = _patch_points_with_missing(roi, depth_raw, frame)
    if not len(pc):
        return None
    points, pixels = _frame_scale(depth_raw, color_bgr)
    if use_curved_roi and roi.end_radius == 0.0:
        _, _, body = _needle_body_mask(pc, roi)
    else:
        s_all, off_all = _along(pc, cal)
        body = (off_all < max(BODY_M, float(cal.get("body_radius_m") or 0.0))) & (s_all < 0.001)
        if end_radius_m(cal) == 0.0 and "tip_cam_m" in cal and "axis_cam" in cal:
            body = body | _nozzle_mask(pc, np.asarray(cal["tip_cam_m"], float), np.asarray(cal["axis_cam"], float))
    located = _skin_patch_bounds(pc, uc, vc, depth_ok, cal, meta, geom, points, roi=roi if use_curved_roi else None)
    if located is None:
        return None
    u0, u1, v0, v1 = _paper_box(located[0], cal, meta)
    margin = PAPER_BOX_PX * pixels
    in_patch = (~body & (uc > u0 - margin) & (uc < u1 + margin)
                & (vc > v0 - margin) & (vc < v1 + margin) & (pc[:, 2] > located[1]))
    square_fit = bool(geom is not None and geom.near_m is not None and "axis_cam" in cal and "tip_cam_m" in cal)
    if curved:
        s_floor = _skin_patch_s_floor(pc, uc, vc, color_bgr, depth_ok, in_patch, cal, geom)
        in_patch &= _curved_patch_mask(
            pc, cal, frame, s_floor=s_floor,
            plane_c=None if geom is None else geom.plane_c,
            plane_n=None if geom is None else geom.plane_n,
            apply_curved_cuts=not square_fit,
        )
    if geom is not None and geom.near_m is not None and "tip_cam_m" in cal:
        in_patch &= _along(pc, {**cal, "cone_end_cam_m": cal["tip_cam_m"]})[1] < geom.near_m
    if not np.any(in_patch):
        return None
    pix = color_bgr[vc[in_patch], uc[in_patch]]
    skin = surface_colour_bgr(pix)
    n_skin = int(skin.sum())
    if not n_skin:
        return None
    sat = np.all(pix[skin] >= SATURATED_CHANNEL_MIN, axis=-1)
    no_depth = ~depth_ok[in_patch][skin]
    n_sat, n_nod = int(sat.sum()), int(no_depth.sum())
    n_sat_nod = int((sat & no_depth).sum())
    n_unsat = n_skin - n_sat
    n_unsat_nod = n_nod - n_sat_nod
    return {
        "skin_px": n_skin, "saturated_px": n_sat, "no_depth_px": n_nod,
        "no_depth_saturated_px": n_sat_nod, "no_depth_unsaturated_px": n_unsat_nod,
        "saturated_share": n_sat / n_skin, "no_depth_share": n_nod / n_skin,
        "no_depth_saturated_share": (n_sat_nod / n_sat) if n_sat else None,
        "no_depth_unsaturated_share": (n_unsat_nod / n_unsat) if n_unsat else None,
    }


def hold_skin_stats(shots, frames: list, cal: dict, *, curved: bool = True) -> dict | None:
    """Pool `skin_patch_stats` pixel counts across one gauge hold's measured frames; None when none can be scored."""
    if not isinstance(shots, (list, tuple)) or len(shots) < 3 or not isinstance(frames, (list, tuple)):
        return None
    colors, depths, meta = shots[0], shots[1], shots[2]
    if not isinstance(colors, (list, tuple)) or not isinstance(depths, (list, tuple)):
        return None
    if not (len(colors) == len(depths) == len(frames)):
        return None
    totals = {"skin_px": 0, "saturated_px": 0, "no_depth_px": 0,
              "no_depth_saturated_px": 0, "no_depth_unsaturated_px": 0}
    for color, depth, frame in zip(colors, depths, frames, strict=True):
        if frame is None:
            continue
        row = skin_patch_stats(depth, color, meta, cal, frame, curved=curved)
        if row is not None:
            for key in totals:
                totals[key] += row[key]
    n_skin = totals["skin_px"]
    if not n_skin:
        return None
    n_sat, n_nod = totals["saturated_px"], totals["no_depth_px"]
    n_unsat = n_skin - n_sat
    return {
        **totals,
        "saturated_share": n_sat / n_skin,
        "no_depth_share": n_nod / n_skin,
        "no_depth_saturated_share": (totals["no_depth_saturated_px"] / n_sat) if n_sat else None,
        "no_depth_unsaturated_share": (totals["no_depth_unsaturated_px"] / n_unsat) if n_unsat else None,
    }


def _parse_int_id(value) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, np.integer)):
        out = int(value)
        return out if out >= 0 else None
    if isinstance(value, (float, np.floating)):
        try:
            f = float(value)
        except (TypeError, ValueError, OverflowError):
            return None
        return int(f) if math.isfinite(f) and f.is_integer() and f >= 0.0 else None
    if isinstance(value, str):
        try:
            out = int(value.strip())
        except (TypeError, ValueError):
            return None
        return out if out >= 0 else None
    return None


def _parse_finite_share(value) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        out = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return out if math.isfinite(out) and 0.0 <= out <= 1.0 else None


def skin_stats(entries: list[dict]) -> list[dict]:
    """Per-setup roll-up of gauge holds' skin saturation and missing-depth shares, keeping each touch's last read
    and skipping malformed rows."""
    if not isinstance(entries, (list, tuple)):
        return []
    by_setup: dict[int, dict[int, dict]] = {}
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        sat = _parse_finite_share(entry.get("skin_saturated_share"))
        nod = _parse_finite_share(entry.get("skin_no_depth_share"))
        if sat is None or nod is None:
            continue
        setup = _parse_int_id(entry.get("setup_index"))
        touch = _parse_int_id(entry.get("touch"))
        if setup is None or touch is None:
            continue
        by_setup.setdefault(setup, {})[touch] = {
            "touch": touch,
            "skin_saturated_share": round(sat, 4),
            "skin_no_depth_share": round(nod, 4),
        }
    out = []
    for setup in sorted(by_setup):
        holds = [by_setup[setup][k] for k in sorted(by_setup[setup])]
        out.append({
            "setup_index": setup, "holds": holds,
            "max_saturated_share": max(h["skin_saturated_share"] for h in holds),
            "max_no_depth_share": max(h["skin_no_depth_share"] for h in holds),
        })
    return out


def skin_summary_lines(entries: list[dict]) -> list[str]:
    """One concise console line per set-up summarizing its gauge holds' saturated and missing-depth skin shares, e.g.
    `wrist gauge skin (diagnostic): setup=0 holds=4 sat=t0:47.8%,t1:56.6%,t2:18.2%,t3:48.5% (max=56.6%)
    no_depth=t0:10.3%,t1:42.9%,t2:28.2%,t3:70.3% (max=70.3%)`."""
    lines = []
    for row in skin_stats(entries):
        holds = row["holds"]
        sat_s = ",".join(f"t{h['touch']}:{100.0 * h['skin_saturated_share']:.1f}%" for h in holds)
        nod_s = ",".join(f"t{h['touch']}:{100.0 * h['skin_no_depth_share']:.1f}%" for h in holds)
        lines.append(
            f"wrist gauge skin (diagnostic): setup={row['setup_index']} holds={len(holds)} "
            f"sat={sat_s} (max={100.0 * row['max_saturated_share']:.1f}%) "
            f"no_depth={nod_s} (max={100.0 * row['max_no_depth_share']:.1f}%)"
        )
    return lines


def load_snapshot(npz: Path, cal: dict | None = None) -> Frame | None:
    import cv2

    data = np.load(npz)
    return measure(data["depth_raw"], cv2.imread(str(npz.with_suffix(".png"))), json.loads(str(data["meta"])), cal)


def _along(points, cal: dict) -> tuple[np.ndarray, np.ndarray]:
    """Each point's distance along the fitted axis past the fitted cone end (toward the paper), and from the axis."""
    end, a = np.asarray(cal["cone_end_cam_m"], float), np.asarray(cal["axis_cam"], float)
    d = np.asarray(points, float) - end
    s = d @ a
    return s, np.linalg.norm(d - np.outer(s, a), axis=1)


def height(frame: Frame, cal: dict) -> float:
    """The pen's tip over the paper (m): the fitted tip's distance along the paper's normal, less the offset."""
    return float((np.asarray(cal["tip_cam_m"], float) - frame.c) @ frame.n) - float(cal["offset_m"])


def _axis(points) -> tuple[np.ndarray, np.ndarray]:
    """A line through the pen's points (a point on it, its unit direction), refitted to those within 3 mm of it:
    by the narrow tip the depth reads the paper behind it, and those points lie well off the pen."""
    keep = np.ones(len(points), bool)
    m = points.mean(axis=0)
    d = np.array([0.0, 0.0, 1.0])
    for _ in range(6):
        if keep.sum() < 2:
            break
        m = points[keep].mean(axis=0)
        d = np.linalg.svd(points[keep] - m, full_matrices=False)[2][0]
        off = np.linalg.norm((points - m) - np.outer((points - m) @ d, d), axis=1)
        keep = off < max(0.003, 2.5 * float(np.median(off[keep])))
    return points[keep].mean(axis=0), d


def fit(frames: list[Frame]) -> tuple[dict, np.ndarray]:
    """The pen's contact point in the camera frame, and every frame's height over its paper. The pen's pooled
    points give its axis (_axis) and the cone's end on it; the contact lies on the axis past that end by the
    length that puts the contacts at zero, the contacts being the frames within CONTACT_BAND_M of the lowest
    decile (the floor a trip cannot go under). The contact is a true point on the pen (the close-up anchors the
    camera's pose on it): the lowest pooled points the first fit took were paper read through the tip, ~15 mm
    deeper along its line of sight, which kept heights right and put the camera ~10 mm off sideways."""
    pool = np.concatenate([f.pen for f in frames])
    n0 = np.mean([f.n for f in frames], axis=0)
    n0 /= np.linalg.norm(n0)
    m, a = _axis(pool)
    if a @ n0 > 0:   # toward the paper, away from the camera's side of it
        a = -a
    s = (pool - m) @ a
    near = np.linalg.norm((pool - m) - np.outer(s, a), axis=1) < 0.003
    end = m + float(np.percentile(s[near], 99.5)) * a
    # each frame's distance from the cone's end to its paper along the axis; the contacts' is the tip's length
    reach = np.array([float((f.c - end) @ f.n) / float(a @ f.n) for f in frames])
    contacts = reach[reach <= np.percentile(reach, 10) + CONTACT_BAND_M]
    length = float(np.median(contacts))
    contact = end + length * a
    heights = np.array([float((contact - f.c) @ f.n) for f in frames])
    cal = {"tip_cam_m": contact.tolist(), "offset_m": 0.0, "cone_end_cam_m": end.tolist(), "axis_cam": a.tolist(),
           "tip_length_m": length, "normal_cam": n0.tolist(), "contacts": int(len(contacts)),
           "contact_sd_m": float(np.std(heights[reach <= np.percentile(reach, 10) + CONTACT_BAND_M])),
           "frames": len(frames)}
    return cal, heights


def height_record(heights, *, curved: bool) -> dict:
    """The frame statistics a hold records. curved.disagree uses the full spread unless a curved hold keeps heights."""
    return {"height_m": float(np.median(heights)), "spread_m": float(np.ptp(heights)), "frames": len(heights),
            **({"heights_m": heights} if curved else {})}


def pen_confirmed(ex) -> bool:
    """True once this run's WristGauge or `ex.page_record['gauge']` has genuinely seen the pen on its axis."""
    if ex is None:
        return False
    for attr in ("_sensing", "_stack_sensing", "sensing"):
        try:
            sensor = getattr(ex, attr, None)
        except Exception:
            sensor = None
        if getattr(sensor, "_pen_seen_in_run", False):
            return True
    return any(
        read.get("pen_seen", True) for read in (getattr(ex, "page_record", None) or {}).get("gauge", ()))


def _rotvec_from_matrix(rot: np.ndarray) -> np.ndarray:
    """Axis-angle rotation vector (rad) for a 3x3 rotation matrix."""
    cos_a = float(np.clip((np.trace(rot) - 1.0) * 0.5, -1.0, 1.0))
    angle = float(np.arccos(cos_a))
    if angle < 1e-9:
        return np.zeros(3, float)
    axis = np.array([rot[2, 1] - rot[1, 2], rot[0, 2] - rot[2, 0], rot[1, 0] - rot[0, 1]], float)
    norm = float(np.linalg.norm(axis))
    return np.zeros(3, float) if norm < 1e-12 else axis * (angle / norm)


def pnp_camera_turn(
    bgr: np.ndarray,
    meta: dict,
    corners_base: dict[int, np.ndarray],
    fk_base_from_camera: np.ndarray,
    *,
    tip_cam_m: np.ndarray | None = None,
    tcp_base: np.ndarray | None = None,
    max_rms_px: float = 2.5,
    max_turn_rad: float | None = None,
) -> tuple[np.ndarray, dict] | None:
    """Solve depth-camera orientation turn relative to FK via constellation sticker PnP.

    When >=2 known constellation stickers are visible in a gauge hold's colour frame with clean
    reprojection (<= `max_rms_px`), returns `(turn_cam_rad, info)` where `turn_cam_rad` is the
    small camera-frame rotation aligning FK's depth camera to PnP's, bounded by `max_turn_rad`
    (default `curved.MAX_CAMERA_TILT_RAD`). Returns None if PnP fails or exceeds bounds.
    """
    from tatbot_session import closeup
    from tatbot_session import curved as surface

    ci = (meta or {}).get("color_intrinsics") or {}
    cfd = (meta or {}).get("color_from_depth") or {}
    if not ci or not cfd or not corners_base or len(corners_base) < 2:
        return None
    res = closeup.pnp_pose(
        bgr,
        np.asarray(ci["k"], float).reshape(3, 3),
        np.asarray(ci["coeffs"], float),
        corners_base,
        np.eye(4),
        dist_model=str(ci.get("model", "inverse_brown_conrady")),
        min_markers=2,
        max_rms_px=max_rms_px,
    )
    if res is None:
        return None
    base_from_color, info = res
    t_cd = np.eye(4, dtype=float)
    t_cd[:3, :3] = np.asarray(cfd["rotation"], float).reshape(3, 3).T
    t_cd[:3, 3] = np.asarray(cfd.get("translation_m", cfd.get("translation")), float)
    base_from_depth = base_from_color @ t_cd
    r_fk = np.asarray(fk_base_from_camera, float)[:3, :3]
    turn = _rotvec_from_matrix(r_fk.T @ base_from_depth[:3, :3])
    limit = surface.MAX_CAMERA_TILT_RAD if max_turn_rad is None else float(max_turn_rad)
    angle = float(np.linalg.norm(turn))
    if angle > limit:
        return None
    out_info = {
        "stickers": info["stickers"],
        "rms_px": info["rms_px"],
        "turn_deg": round(float(np.degrees(angle)), 3),
        "turn_cam_rad": [round(float(v), 6) for v in turn],
    }
    if tip_cam_m is not None and tcp_base is not None:
        tip_pnp = base_from_depth[:3, :3] @ np.asarray(tip_cam_m, float) + base_from_depth[:3, 3]
        delta = tip_pnp - np.asarray(tcp_base, float)[:3, 3]
        out_info["tip_pnp_minus_tcp_m"] = [round(float(v), 5) for v in delta]
    return turn, out_info


class WristGauge:
    """The real wrist D405 as the executor's sensing (ports.Sensing, wrist real): `count` frames of the executor's
    wrist camera at a hold (ArmExecutor._wrist_frames), their heights over the paper, the point under the tip, and on
    a curved page the skin's normal there and the skin about it (curved.hold_patch). The further cameras' frames
    (ArmExecutor._further_frames) are measured with their own calibrations; their heights join the session camera's
    when their median is within page.height.gauge_spread_m of its median and adding them does not push an agreeing
    session hold's disagreement past that limit, using the spread the executor checks for that page.
    Both cameras are grabbed and measured at once: one after the other a hold stood ~4.6 s from arrival to its
    reading, the two cameras' 25 frames ~0.83 s each of it (2026-10-24)."""
    wrist = "real"

    def __init__(self, ex):
        self.ex, self.cal, self.why, self._pen_seen_in_run = ex, None, "", False

    def _pen_confirmed(self, frames: list) -> bool:
        """True once this run or the current setup has seen the pen on its axis (persists across mid-run re-setups)."""
        if any(f is not None for f in frames):
            self._pen_seen_in_run = True
            return True
        return self._pen_seen_in_run or pen_confirmed(self.ex)

    def ready(self, arm: str) -> bool:
        """True with a gauge fitted for the fitted tool; a fit measured with another tool is refused (RuntimeError)."""
        from tatbot_session import config

        path = calibration_path(arm)
        if not path.exists():
            return False
        cal, fitted = json.loads(path.read_text()), config.fitted_tool(self.ex.repo, arm)
        if cal.get("measured_with") != fitted:   # 2026-10-13: a 3RL fit relabelled for the 11RL set every page
            with_, why = cal.get("measured_with") or "an unrecorded tool", cal.get("note") or cal.get("source") or ""
            raise RuntimeError(f"the wrist gauge ({path}) was measured with {with_} ({why}), not the fitted "
                               f"{fitted}: measure it with `tatbot ros calib wristcam`")
        self.cal = cal
        return True

    def gauge(self, q, tcp, prior, *, curved: bool, count: int, name: str = ""):
        from tatbot_session import curved as surface
        from tatbot_session import inspect as ins
        from tatbot_session.ports import GaugeRead

        ex, cal = self.ex, self.cal
        pooled = int(surface.config(ex.stack)["pool"]) if curved else 1

        def beside():   # the further cameras' frames, grabbed and measured while the session camera's are
            return [(view, other, seen, self._measured(seen, view["cal"], curved)) for view, other, seen in (
                (v, o, self._pooled(s, pooled)) for v, o, s in ex._further_frames(name, q, count, every=curved))]
        try:   # opened first: the further cameras are its previews
            if ex.wrist_on():
                ex.setup_camera()
        except RuntimeError:   # _wrist_frames says why and opens it afresh next time
            pass
        with ThreadPoolExecutor(1) as pool:
            others = pool.submit(beside)
            shots = self._pooled(ex._wrist_frames(name, q, count, every=curved), pooled)
            frames = [] if shots is None else self._measured(shots, cal, curved)
            # every frame missed the pen: read at its fitted place once this run or setup has seen it there (never a
            # run's first hold, so a pen missing or moved off its axis still reads nothing)
            confirmed = self._pen_confirmed(frames)
            unseen = shots is not None and not any(f is not None for f in frames) and confirmed
            if unseen:
                frames = self._measured(shots, cal, curved, fitted_pen=True)
            others = others.result()
        heights = [height(f, cal) for f in frames if f is not None]
        self.why = ""
        if not heights:
            self.why = self._why_none(shots, cal)
            return None
        limit = ex._gauge_limit()

        session = height_record(heights, curved=curved)
        steady, by, heights, session, others, further = self._read_by(others, heights, session, limit, curved)
        session_ok = surface.disagree(session) <= limit
        joined, observed = heights, list(heights)
        for view, other, seen, got in others:
            hs = [height(f, view["cal"]) for f in got if f is not None]
            trial = joined + hs
            median_ok = bool(hs) and abs(float(np.median(hs)) - session["height_m"]) <= limit
            if median_ok:
                observed.extend(hs)
            used = median_ok and (not session_ok or surface.disagree(height_record(trial, curved=curved)) <= limit)
            if used:
                joined = trial
            # why it stayed out, for the hold's event: its median off the session camera's, or its frames spreading an
            # agreeing hold past the limit (wrist_2 over 347 holds since 2026-11-18: no bias, median +0.04 mm, 0.26 mm
            # off at p50 and 0.98 at p90; 44% left out by the 0.5 mm limit, none of it a fixed offset to fit)
            off = float(np.median(hs)) - session["height_m"] if hs else None
            why = None if used or not hs else "median" if not median_ok else "spread"
            further.append({"view": view, "camera": other, "shots": seen, "frames": got, "heights_m": hs, "used": used,
                            "off_m": off, "left_out": why, "limit_m": limit})
        heights = joined
        normal, patch, spread, pnp_info, hand_eye_turned = (
            np.asarray(prior, float)[:3, 2], np.zeros((0, 3)), 0.0, None, False,
        )
        if curved:   # the skin's own normal under the tip, and the skin about it
            # precedence: calibrated wrist-turn, else hand-eye mount_from_camera, else sticker PnP turn, else CAD
            normal, patch, spread, pnp_info, hand_eye_turned = self._skin(q, tcp, steady, frames, cal, shots=shots)
        # the skin's point down the pen's axis, where the needle comes down and the reading follows the tip
        # (inspect.tip_on_print): the heights run along the skin's normal, so the axis meets it that over the slant
        axis = np.asarray(tcp, float)[:3, 2]
        axis = -axis if float(normal @ axis) > 0.0 else axis   # toward the skin, either way along the pen
        slant = max(-float(normal @ axis), ins.AXIS_MIN_COS)
        point = np.asarray(tcp, float)[:3, 3] + float(np.median(heights)) / slant * axis
        skin_diag = self._skin_diag(steady, shots, frames, cal, further, curved)
        return GaugeRead(heights, point, normal, patch, (shots, frames, cal), tuple(further), pen_seen=not unseen,
                         motion_heights_m=observed if len(observed) != len(heights) else None, normal_spread_rad=spread,
                         by=by,
                         skin_saturated_share=None if skin_diag is None else skin_diag["saturated_share"],
                         skin_no_depth_share=None if skin_diag is None else skin_diag["no_depth_share"],
                         pnp_turn=pnp_info, hand_eye_turned=hand_eye_turned)

    @staticmethod
    def _skin_diag(steady, shots, frames: list, cal: dict, further: list, curved: bool) -> dict | None:
        """Diagnostic skin saturation and missing-depth shares over the frames that read this hold."""
        if steady is not None and further:
            return hold_skin_stats(further[0]["shots"], further[0]["frames"], further[0]["view"]["cal"], curved=curved)
        return hold_skin_stats(shots, frames, cal, curved=curved)

    @staticmethod
    def _steady(others, session: dict, limit: float):
        """(view, its frames, their heights) of the first further camera whose frames agree where the session camera's
        do not, and whose median stands past `limit` from the session's (one within it joins the hold, as before); else
        None. A camera that looks along a steep skin reads its own frames apart on a still sheet: at a hold 17 mm down
        a 33 mm bottle's flank the session camera saw the tip against the skin's edge and its frames stood 3.7-14.1 mm
        apart at nine holds, the camera across the pen reading 12.5-13.5 mm at every one (2026-11-23). A sheet that
        moves spreads every camera's frames, grabbed over the same time, so the hold is read by the steady one: its
        heights, normal and skin."""
        from tatbot_session import curved as surface

        for view, _, _, got in others:
            hs = [height(f, view["cal"]) for f in got if f is not None]
            if (len(hs) >= 2 and surface.disagree(height_record(hs, curved=True)) <= limit
                    and abs(float(np.median(hs)) - session["height_m"]) > limit):
                return view, got, hs
        return None

    def _read_by(self, others, heights, session: dict, limit: float, curved: bool):
        """A curved hold whose session frames disagree, read by the steady further camera (_steady): (it, (its role,
        how far the session's frames disagreed), its heights and their record, the other further cameras, its entry
        for GaugeRead.further). Any other hold as it came: (None, None, heights, session, others, [])."""
        from tatbot_session import curved as surface

        apart = surface.disagree(session)
        steady = self._steady(others, session, limit) if curved and apart > limit else None
        if steady is None:
            return None, None, heights, session, others, []
        view, got, hs = steady
        other, seen = next((o, s) for v, o, s, _ in others if v is view)
        entry = {"view": view, "camera": other, "shots": seen, "frames": got, "heights_m": hs, "used": True,
                 "off_m": 0.0, "left_out": None, "limit_m": limit}
        return (steady, (view["role"], apart), hs, height_record(hs, curved=True),
                [o for o in others if o[0] is not view], [entry])

    def _skin(self, q, tcp, steady, frames, cal: dict, *, shots=None):
        """(the skin's normal under the tip, the skin about it, the frames' normals' largest angle from it, pnp_info,
        hand_eye_turned) of a curved hold.

        Orientation precedence (highest first):
        1. Explicit calibrated `wrist-turn` applied to the session camera's CAD pose.
        2. Calibrated hand-eye `cal['mount_from_camera']` via `<arm>/tool_mount` FK (session or steady camera),
           applied uniformly regardless of sticker visibility (`hand_eye_turned=True`).
        3. Sticker-anchored `pnp_camera_turn` on the session camera's CAD pose when >=2 stickers decode.
        4. Uncalibrated URDF CAD pose (surface fit's `camera_tilt` compensates across holds).
        """
        from tatbot_session import curved as surface
        from tatbot_session import inspect as ins

        seen, cal, turn, frame = ((frames, cal, surface.load_turn(self.ex.arm), ins.camera_frame(self.ex.arm))
                                  if steady is None else (steady[1], steady[0]["cal"], None, steady[0]["frame"]))
        pnp_info, hand_eye_turned = None, False
        he_pose = (None if turn is not None
                   else surface.hand_eye_camera_pose(self.ex.kin, getattr(self.ex, "arm", ""), q, cal, tcp=tcp))
        if he_pose is not None:
            base_from_camera, hand_eye_turned = he_pose, True
        else:
            base_from_camera = self.ex.kin.frame(q, frame)
            if steady is None and turn is None and shots is not None and shots[0]:
                corners_fn = getattr(self.ex, "_constellation_corners_base", None)
                corners = corners_fn() if callable(corners_fn) else None
                if corners:
                    anchored = pnp_camera_turn(shots[0][0], shots[2], corners, base_from_camera,
                                               tip_cam_m=cal.get("tip_cam_m"), tcp_base=tcp)
                    if anchored is not None:
                        turn, pnp_info = anchored
        normals = np.array([surface.surface_normal_base(f, base_from_camera, turn) for f in seen if f is not None])
        normal = normals.mean(axis=0) / np.linalg.norm(normals.mean(axis=0))   # every frame's, not the first's
        patch = np.concatenate([surface.hold_patch(f, cal, base_from_camera, tcp, turn) for f in seen if f is not None])
        return normal, patch, float(np.arccos(np.clip(normals @ normal, -1.0, 1.0)).max()), pnp_info, hand_eye_turned

    @staticmethod
    def _why_none(shots, cal: dict) -> str:
        """What an unread hold's session frames show (pen_points), for its event and the refusal; "" when the pen is
        there (then the skin beside it did not read) or no frame was taken."""
        if shots is None or not shots[0] or "cone_end_cam_m" not in cal:
            return ""
        seen = [pen_points(d, c, shots[2], cal) for c, d in zip(shots[0], shots[1], strict=True)]
        most, need = max(seen)
        return (f"the depth shows {most} of the {need} points the pen needs on its axis: is a cartridge in the machine?"
                if most < need else "")

    @staticmethod
    def _pooled(shots, pooled: int):
        """Each reading from the pooled depth of `pooled` frames (pool) and the first colour frame of them, and every
        colour frame taken, which the print's markers are read in (inspect.hold_tip `every`)."""
        if shots is None or pooled <= 1:
            return shots
        groups = range(0, len(shots[1]) - pooled + 1, pooled)
        return [shots[0][k] for k in groups], [pool(shots[1][k:k + pooled]) for k in groups], shots[2], shots[0]

    @staticmethod
    def _measured(shots, cal: dict, curved: bool, fitted_pen: bool = False) -> list:
        """Each of `shots`' (colours, raw depths, meta) frames measured with `cal` (measure; None where no pen)."""
        return [measure(d, c, shots[2], cal, **({"curved": True} if curved else {}),
                        **({"fitted_pen": True} if fitted_pen else {}))
                for c, d in zip(shots[0], shots[1], strict=True)]


def wrist(stack: dict, arm: str | None = None) -> str:
    """stack.yaml `sensing.wrist`: auto is the real wrist on real hardware, else none. Real hardware takes auto or
    real only (ValueError): a simulator's truth would set its page up unmeasured, and none draw a curved one flat.
    Given the arm, auto is none on an arm that carries no wrist camera (rust/visiond vision.toml assigns each D405 to
    one, in the checkout the stack runs): an arm without them sets its fixed page up without them."""
    kind, real = (stack.get("sensing") or {}).get("wrist", "auto"), stack.get("hardware") == "real"
    if kind not in (("auto", "real") if real else ("auto", "real", "sim", "none")):
        allowed = "auto or real on real hardware" if real else "auto, real, sim or none"
        raise ValueError(f"stack.yaml sensing.wrist is {allowed}, not {kind!r}")
    if real and kind == "auto" and arm is not None and not _carries_wrist_cameras(arm):
        return "none"
    return "real" if real else ("none" if kind == "auto" else kind)


def _carries_wrist_cameras(arm: str) -> bool:
    """The rig's camera mounting is its checkout's (vision.toml, config/arms.json), not a run's own repo copy."""
    import wrist_cameras  # scripts/lib, which tatbot_description puts on the path
    from tatbot_description import repo_root

    return bool(wrist_cameras.mounted_for_arm(repo_root(None), arm))


def sensing(stack: dict, ex):
    """The executor's sensing from stack.yaml `sensing.wrist` (wrist()): real, sim (tatbot_session.sim.TruthGauge
    over sensing.truth, a simulator's surface) or none."""
    from tatbot_session.ports import NoSensing

    wrist_ = wrist(stack, getattr(ex, "arm", None))
    if wrist_ == "real":
        return WristGauge(ex)
    if wrist_ == "sim":
        from tatbot_session.sim import TruthGauge  # private: the simulator's

        return TruthGauge.from_stack(stack)
    return NoSensing()


def _trip_snapshots(run: Path) -> list[Path]:
    """Touch trip snapshots in `run/touches/` (`<touch>-<trip>.npz`), sorted numerically; ignores gauge holds."""
    return sorted(
        (p for p in run.glob("touches/*.npz") if re.fullmatch(r"\d+-\d+", p.stem)),
        key=lambda p: tuple(int(x) for x in p.stem.split("-")),
    )


def main(argv=None) -> int:

    doc = __doc__ or ""
    parser = argparse.ArgumentParser(prog="tatbot_session gauge", description=doc.split("\n\n")[0])
    sub = parser.add_subparsers(dest="action", required=True)
    f = sub.add_parser("fit", help="fit the pen's tip in the wrist camera's frame from touch runs' snapshots")
    f.add_argument("runs", nargs="+", help="ros-touch run directories whose touches/ hold trip snapshots")
    f.set_defaults(arm="xarm")
    f.add_argument("--tool", default="", help="the fitted tool, recorded with the fit")
    f.add_argument("--seed", required=True, help="a previous fit (a wrist-gauge json) whose axis finds the pen "
                   "whatever its colour: the same mount, any cartridge")
    f.add_argument("--write", action="store_true", help=f"adopt: write {CALIB}/wrist-gauge-<arm>-<role>.json, the "
                   "session camera's (stack.yaml page.locate.camera)")
    t = sub.add_parser("turn", help="fit the wrist camera's turn from curved setups' gauge holds (curved.fit_turn)")
    t.add_argument("runs", nargs="+", help="ros-touch or ros-draw run directories of curved setups (page.json with "
                   "gauge holds, touches/gauge-<n>.npz)")
    t.set_defaults(arm="xarm")
    t.add_argument("--write", action="store_true", help=f"adopt: write the turn to {CALIB}/wrist-turn-<arm>-<role>.json, the "
                   "session camera's")
    args = parser.parse_args(argv)
    if args.action == "turn":
        return _turn(args)
    names, frames = [], []
    seed = json.loads(Path(args.seed).expanduser().read_text())
    for run in map(Path, args.runs):
        for npz in _trip_snapshots(run):
            frame = load_snapshot(npz, seed)
            if frame is not None:
                names.append(f"{run.name} {npz.stem}")
                frames.append(frame)
    if len(frames) < 4:
        print(json.dumps({"ok": False, "message": f"{len(frames)} usable snapshots; a fit needs 4"}))
        return 1
    cal, heights = fit(frames)
    for name, frame, h in zip(names, frames, heights, strict=True):
        print(f"  {name}: {h * 1e3:+6.2f} mm over the paper (plane rms {frame.rms * 1e3:.2f} mm)")
    cal.update(arm=args.arm, tool=args.tool, measured_with=args.tool, runs=[Path(r).name for r in args.runs],
               utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    print(json.dumps({"ok": True, **cal}))
    if args.write:
        CALIB.mkdir(parents=True, exist_ok=True)
        calibration_path(args.arm).write_text(json.dumps(cal, indent=1) + "\n")
    return 0


def _setup(run: Path, cal: dict, kin, frame_name: str):
    """A curved setup's holds and check holds rebuilt from its saved frames (one per hold, its last try): page.json's
    used page and each hold's record, touches/gauge-<n>.npz's depth and joints."""
    import cv2

    from tatbot_session import curved

    page = json.loads((run / "page.json").read_text())
    last = {r["touch"]: r for r in page.get("gauge", [])}
    holds, checks = [], []
    for k, record in sorted(last.items()):
        npz = run / "touches" / f"gauge-{k}.npz"
        if not npz.exists():
            continue
        data = np.load(npz)
        frame = measure(data["depth_raw"], cv2.imread(str(npz.with_suffix(".png"))), json.loads(str(data["meta"])),
                        cal, curved=True)
        if frame is None:
            continue
        q = np.asarray(data["q"], float)
        entry = {"touch": k, "xy": record["xy"], "frame": frame, "patch_cam": curved.sample_patch(frame),
                 "tip_cam": np.asarray(cal["tip_cam_m"], float), "base_from_camera": kin.frame(q, frame_name),
                 "tcp": kin.fk(q), "height_m": float(record["height_m"]),
                 "agrees": curved.disagree(record) <= 0.0005}
        (checks if k >= 100 else holds).append(entry)
    return {"name": run.name, "page": np.asarray(page["used"], float), "size_m": page.get("size_m"), "holds": holds,
            "checks": checks}


def _point(entry: dict, turn) -> np.ndarray:
    from tatbot_session import curved

    return entry["tcp"][:3, 3] - entry["height_m"] * curved.surface_normal_base(entry["frame"], entry["base_from_camera"],
                                                                                 turn)


def _misses(setup: dict, cal: dict, turn) -> list[float]:
    """The setup's check holds against its field fitted with `turn` (None: the turn fitted per setup, and taken out of
    the checks' skin too), each as a curved page's check reads it (curved.check_miss)."""
    from tatbot_session import curved

    holds = [{"xy": h["xy"], "point": _point(h, turn) if h["agrees"] else None, "tip": h["tcp"][:3, 3],
              "patch": curved.hold_patch(h["frame"], cal, h["base_from_camera"], h["tcp"], turn)} for h in setup["holds"]]
    size = setup.get("size_m") or (0.083, 0.127)
    field, report = curved.fit(setup["page"], holds, bounds=(size[0] / 2 - 0.002, size[1] / 2 - 0.002),
                               turned=turn is not None)
    tilt = None if turn is not None else report["camera_tilt_rad"]
    return [curved.check_miss(setup["page"], field, curved.hold_patch(c["frame"], cal, c["base_from_camera"], c["tcp"],
                                                                      turn), _point(c, turn), c["tcp"][:3, 3], tilt)[0]
            for c in setup["checks"] if c["agrees"]]


def _turn(args) -> int:
    """gauge turn: the camera's turn fitted run by run and over all of them, each run's check holds against fields
    without it (fitted per setup) and with the pooled one; --write adopts the pooled one."""
    from tatbot_description import robot_description
    from tatbot_motion import Kinematics

    from tatbot_session import curved
    from tatbot_session import inspect as ins

    cal = json.loads(calibration_path(args.arm).read_text())
    kin = Kinematics(robot_description(None, arms=(args.arm,)), args.arm)
    setups = [s for s in (_setup(Path(r), cal, kin, ins.camera_frame(args.arm)) for r in args.runs) if len(s["holds"]) >= 3]
    if not setups:
        print(json.dumps({"ok": False, "message": "no run with three holds rebuilt"}))
        return 1

    def runs_of(chosen):
        return [{"page": s["page"], "holds": [{**h, "point": _point(h, None) if h["agrees"] else None}
                                              for h in s["holds"]]} for s in chosen]
    pooled = curved.fit_turn(runs_of(setups))
    per_run = {}
    for s in setups:
        alone = curved.fit_turn(runs_of([s]))
        rows = {"turn_mrad": [round(v * 1e3, 1) for v in alone], "holds": len(s["holds"]),
                "checks_fitted_mm": [round(v * 1e3, 2) for v in _misses(s, cal, None)],
                "checks_turn_mm": [round(v * 1e3, 2) for v in _misses(s, cal, pooled)]}
        per_run[s["name"]] = rows
        print(f"  {s['name']}: {rows}")
    record = {"turn_cam_rad": [float(v) for v in pooled], "turn_deg": float(np.degrees(np.linalg.norm(pooled))),
              "arm": args.arm, "runs": [s["name"] for s in setups], "per_run": per_run,
              "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    print(json.dumps({"ok": True, **{k: v for k, v in record.items() if k != "per_run"}}))
    if args.write:
        CALIB.mkdir(parents=True, exist_ok=True)
        curved.turn_path(args.arm).write_text(json.dumps(record, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
