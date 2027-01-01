"""The wrist D405 as a gauge of the pen's height over the paper (ros/README.md 4.3).

The pen and the wrist camera both ride xarm/link7, so the pen's tip is one fixed point in the camera's frame, and a
depth frame of the paper beside the pen gives the paper's plane there. The tip's height over that plane needs
neither the arm's kinematics nor the camera's mounting: on 2026-10-03 sixteen contacts from three touch runs read
within 0.25 mm (1 sigma) of each other, while the arm's own tip heights for them spread 4 mm with the tool's turn.

The tip and the pen's axis in the camera's frame (wrist-gauge-<arm>-<role>.json) are measured by `tatbot ros calib
wristcam` and `tatbot ros calib gauge`. They hold while the tool and the camera stay mounted as they are. The pen is found by its place on that axis rather than its colour, so any ink's cartridge serves
(on 2026-10-03's frames of the teal sky-blue cartridge the two ways' heights agreed within 0.12 mm, 1 sigma). Its end
along the axis does not show a moved pen: without the colour, the depth's mixed pixels between the tip and the paper
run on along the axis.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from tatbot_session import _native  # the plane, the skin and the disc as the drawing session reads them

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
# A small surface square to the pen (`near_m`: the probe body's top under the upright pen) is read along the pen's axis,
# as its densest band this thick past the tip, when that band holds this share of what lies near the axis. From the
# sides where the pen hides the top, that is mostly the body's wall, which runs along the pen: a plane through it read
# the top 4-13 mm low (2026-10-22: 82-94 % of such supports on the wall). The pen stands 2.9 deg off the top's normal.
SQUARE_BAND_M = 0.002
SQUARE_SHARE = 0.5


def surface_colour(bgr: np.ndarray) -> np.ndarray:
    """Which pixels of a BGR picture can be the surface drawn on: not dark, not strongly coloured. `session` takes the
    same (native/skin_view.cpp). White paper and pink silicone (S ~75) alike; the print's dots and the arm's shadow drop
    out by value. Human skin of Monk tones 1-5 is S 19-77 in neutral light, 62-115 in warm, tone 6 118-147, a violet
    transfer on any of them S 44-100. Tones 1-9 are V 58-255; tone 10 (V 41) is not read."""
    import cv2

    return cv2.inRange(cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV), (0, 0, 46), (255, 149, 255)) > 0


def camera_calibration(kind: str, arm: str, role: str = "") -> Path:
    """CALIB/<kind>-<arm>-<role>.json: a wrist camera's own calibration, for the camera with vision.toml role `role`,
    by default the session camera (inspect.session_role). Each camera's files are named by its role, so moving the
    session to another camera is stack.yaml's page.locate.camera alone, with no file renamed. Until 2026-11-18 the
    session camera's were <kind>-<arm>.json, whichever camera that was."""
    from tatbot_calib.inspect import session_role

    if not (role := role or session_role()):
        raise ValueError("stack.yaml page.locate.camera names no wrist camera, so no calibration is the session's")
    return CALIB / f"{kind}-{arm}-{role}.json"


def calibration_path(arm: str, role: str = "") -> Path:
    """The wrist gauge calibration of the arm's camera with vision.toml role `role`, the session camera's by default."""
    return camera_calibration("wrist-gauge", arm, role)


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


def _project_pixels(pc, k, shape, *, min_z=1e-9):
    """(which points fall on the colour picture, their column, their row)."""
    z = pc[:, 2]
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        u = np.round(k[0, 0] * pc[:, 0] / z + k[0, 2])
        v = np.round(k[1, 1] * pc[:, 1] / z + k[1, 2])
    inside = np.isfinite(z) & (z > min_z) & (u >= 0) & (u < shape[1]) & (v >= 0) & (v < shape[0])
    return inside, u[inside].astype(int), v[inside].astype(int)


def colour_points(meta: dict, u, v, z) -> np.ndarray:
    """(N, 3) points in the colour camera's frame of depth pixels (u, v) reading `z` metres. Depth laid onto the
    colour's pixels lies on their rays, but its values are still along the depth camera's axis, half a degree off:
    taken as the colour camera's they miss by 0.25 mm in the middle of the picture and over 1 mm at its corners."""
    import cv2

    rot = np.asarray(meta["color_from_depth"]["rotation"], float).reshape(3, 3, order="F")
    t, z = np.asarray(meta["color_from_depth"]["translation_m"], float), np.asarray(z, float)
    if not len(z):
        return np.zeros((0, 3))
    if meta.get("aligned_to_color"):
        colour = meta["color_intrinsics"]
        pixels = np.stack([u, v], axis=1).astype(np.float64).reshape(-1, 1, 2)
        rays = cv2.undistortPoints(pixels, np.asarray(colour["k"], float), np.asarray(colour["coeffs"], float))
        rays = np.c_[rays.reshape(-1, 2), np.ones(len(z))]
        return rays * ((z + rot[:, 2] @ t) / (rays @ rot[:, 2]))[:, None]
    di = meta["intrinsics"]
    return np.stack([(u - di["ppx"]) / di["fx"] * z, (v - di["ppy"]) / di["fy"] * z, z], axis=1) @ rot.T + t


def _points(depth_raw, meta: dict, shape) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The depth frame's points in the colour camera's frame and the colour pixel (u, v) each falls on."""
    depth = np.asarray(depth_raw, np.float32) * float(meta["depth_units_m"])
    ok = (depth > 0.04) & (depth < 0.40)
    v, u = np.nonzero(ok)
    pc = colour_points(meta, u, v, depth[ok])
    if meta.get("aligned_to_color"):
        return pc, u, v
    inside, uc, vc = _project_pixels(pc, np.array(meta["color_intrinsics"]["k"], float), shape)
    return pc[inside], uc, vc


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
    """The plane through the points, the far ones left out (3 MADs, 0.8 mm at least): (point, normal toward the
    camera, each point's distance, which it kept)."""
    got = _native.fit_plane_irls(np.asarray(q, float).reshape(-1, 3))
    return None if got is None else (got[0], got[1], got[2], np.asarray(got[3], bool))


def _nozzle_mask(pc: np.ndarray, tip_cam: np.ndarray, axis_cam: np.ndarray) -> np.ndarray:
    """Exclude the tapered pen/marker nozzle behind `tip_cam` (radius AXIS_M up to the tip, and radius
    6 mm more than 3 mm behind the tip) without touching BODY_M boundaries or real skin outside CORE_M."""
    dt = pc - tip_cam
    st = dt @ axis_cam
    ot2 = np.maximum(np.einsum("ij,ij->i", dt, dt) - st * st, 0.0)
    return ((ot2 < AXIS_M * AXIS_M) & (st < 0.0)) | ((ot2 < 0.006 * 0.006) & (st < -0.003))


def measure(depth_raw, color_bgr, meta: dict, cal: dict | None = None, curved: bool = False,
            near_m: float | None = None, fitted_pen: bool = False) -> Frame | None:
    """The pen and the paper in one frame (a camera's raw depth and its colour); None when either is
    missing. The pen is the points on a fitted `cal`'s axis by the cone end, whatever their colour (None without
    a fitted cone: no colour marks a cartridge); the paper (any surface drawn on) is bright and not strongly
    coloured (the arm's shadow darkens it, the print's dots drop out by value) and off the pen; with `near_m`, only
    within that of the pen's axis through the fitted tip, read as a small surface square to the pen (_square).
    With `fitted_pen` and a fitted tip, a pen the depth hardly shows stands at its fitted place (_pen_place) and the
    frame's pen is empty, so a fit never pools it: the height is the fitted tip's either way (height)."""
    if cal is None or "cone_end_cam_m" not in cal:
        return None
    tip = np.asarray(cal["tip_cam_m"], float) if "tip_cam_m" in cal else None
    axis = np.asarray(cal["axis_cam"], float)
    pc, uc, vc = _points(depth_raw, meta, color_bgr.shape)
    points, pixels = _frame_scale(depth_raw, color_bgr)
    s, off = _along(pc, cal)
    pen = _on_pen(pc, s, off, cal)
    body = (off < max(BODY_M, float(cal.get("body_radius_m") or 0.0))) & (s < 0.001)
    if end_radius_m(cal) == 0.0 and tip is not None:
        body |= _nozzle_mask(pc, tip, axis)
    found = _pen_place(pc, uc, vc, pen, cal if fitted_pen else None, meta, PEN_MIN_POINTS * points)
    if found is None:
        return None
    pp, bounds, behind = found
    u0, u1, v0, v1 = _paper_box(bounds, cal, meta)
    margin = PAPER_BOX_PX * pixels
    box = (uc > u0 - margin) & (uc < u1 + margin) & (vc > v0 - margin) & (vc < v1 + margin)
    q = _support(pc[surface_colour(color_bgr)[vc, uc] & ~body & box & (pc[:, 2] > behind)], cal, curved, near_m)
    if len(q) < PAPER_MIN_POINTS * points:
        return None
    if near_m is not None and tip is not None:
        square = _square(q, cal)
        return None if square is None else Frame(pp, *square)
    plane = _fit_plane(q)
    if plane is None:
        return None
    c, n, r, keep = plane
    if curved and tip is not None:
        return _curved(pp, q, c, n, tip, CURVED_MIN_POINTS * points, CORE_M + end_radius_m(cal), axis_cam=axis)
    return Frame(pp, c, n, float(np.std(r[keep])))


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

    tree, step = cKDTree(points), WALL_STEP_M * np.asarray(axis, float)
    ahead, behind = (tree.query(points + d, distance_upper_bound=WALL_MATCH_M)[0] for d in (step, -step))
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
    if wall > end and pen.any():
        pen[pen] = _axial_wall(pc[pen], cal["axis_cam"])
    return pen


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


def _wide_support(q, cal: dict, radius: float):
    """Curved support for a wide end: a sphere of radius max(SUPPORT_M, CORE_M + radius + WIDE_BAND_M) centred on
    the near skin along the tool axis past the tip, keeping at least WIDE_BAND_M past the excluded core at both
    standard and elevated holds while still rejecting a mat standing below a raised holder."""
    qs, qoff = _along(q, {**cal, "cone_end_cam_m": cal["tip_cam_m"]})
    q, qs, qoff = q[qs > 0.0], qs[qs > 0.0], qoff[qs > 0.0]
    if not len(q):
        return q
    sup = max(SUPPORT_M, CORE_M + radius + WIDE_BAND_M)
    in_band = qoff < sup
    return q[np.hypot(qoff, np.abs(qs - np.percentile(qs[in_band] if in_band.any() else qs, 10))) < sup]


def _support(q, cal: dict, curved: bool, near_m: float | None):
    """The surface points the plane is fitted to: on a curved page the skin about the tip, not the mat beside a
    raised one; with near_m only those within it of the pen's axis through the tip (a small surface)."""
    if "tip_cam_m" not in cal:
        return q
    if curved:
        radius = end_radius_m(cal)
        q = (_wide_support(q, cal, radius) if radius > 0.0 else
             q[np.linalg.norm(q - np.asarray(cal["tip_cam_m"], float), axis=1) < SUPPORT_M])
    if near_m is not None:
        q = q[_along(q, {**cal, "cone_end_cam_m": cal["tip_cam_m"]})[1] < near_m]
    return q


def _square(q, cal: dict) -> tuple[np.ndarray, np.ndarray, float] | None:
    """A small surface square to the pen, from the points near its axis: its densest SQUARE_BAND_M along the axis past
    the tip, when that holds SQUARE_SHARE of them. (Its point on the axis, the normal toward the camera, the band's
    spread), or None: then most of them run along the pen."""
    tip, axis = np.asarray(cal["tip_cam_m"], float), np.asarray(cal["axis_cam"], float)
    heights = np.sort((q - tip) @ axis)
    counts = np.searchsorted(heights, heights + SQUARE_BAND_M) - np.arange(len(heights))
    first = int(np.argmax(counts))
    band = heights[first:first + counts[first]]
    if len(band) < SQUARE_SHARE * len(heights):
        return None
    return tip + np.median(band) * axis, -axis, float(np.std(band))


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
    Sorted unread-last (none reads the dtype's top)."""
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
    axis_arg = None if axis_cam is None else np.asarray(axis_cam, float).reshape(3)
    got = _native.fit_quadric_curved(
        np.asarray(paper, float).reshape(-1, 3), np.asarray(c, float).reshape(3),
        np.asarray(n, float).reshape(3), np.asarray(tip, float).reshape(3),
        float(min_points), float(core_m), axis_arg, float(RING_M),
        float(CURVED_MIN_AXIS_COS), float(CURVED_MAX_QUAD_TURN_COS), float(CURVED_MAX_K0_M))
    if got is None:
        return None
    return Frame(pen, np.asarray(got[0], float), np.asarray(got[1], float), float(got[2]),
                 np.asarray(got[3], float), core_m)


def ring(frame: Frame, inner_m: float | None = None, outer_m: float | None = None) -> np.ndarray:
    """A curved frame's kept skin (Frame.patch, camera frame) between inner_m and outer_m of the foot of its tip,
    square to its normal: the skin about the tip the camera did see. By default from what the frame left out
    (Frame.core_m: 8 mm about a pen, a wide end's radius more) to RING_M past it."""
    if frame.patch is None or not len(frame.patch):
        return np.zeros((0, 3))
    inner_m = frame.core_m if inner_m is None else inner_m
    outer_m = frame.core_m + RING_M if outer_m is None else outer_m
    d = np.asarray(frame.patch, float) - frame.c
    out = np.linalg.norm(d - np.outer(d @ frame.n, frame.n), axis=1)
    return np.asarray(frame.patch, float)[(out > inner_m) & (out < outer_m)]


def _along(points, cal: dict) -> tuple[np.ndarray, np.ndarray]:
    """Each point's distance along the fitted axis past the fitted cone end (toward the paper), and from the axis."""
    end, a = np.asarray(cal["cone_end_cam_m"], float), np.asarray(cal["axis_cam"], float)
    d = np.asarray(points, float) - end
    s = d @ a
    return s, np.linalg.norm(d - np.outer(s, a), axis=1)


def height(frame: Frame, cal: dict) -> float:
    """The pen's tip over the paper (m): the fitted tip's distance along the paper's normal, less the offset."""
    return float((np.asarray(cal["tip_cam_m"], float) - frame.c) @ frame.n) - float(cal["offset_m"])
