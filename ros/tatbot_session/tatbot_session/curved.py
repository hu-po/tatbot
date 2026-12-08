"""A curved page from the page setup's own measurements (page.surface.mode fitted; ros/README.md 4.3).

A stroke that lowers the pen gets a start hold unless it can share one within 20 mm. On an unplaced page, ArmExecutor._far_hold scans the
XY vertices of the current and subsequent stroke ops. If the farthest lies more than 8 mm from the start being held,
the executor holds that point first.
Each hold reads the skin under the tip (gauge.measure with curved=True) and keeps the fitted patch (Frame.patch).
Those patches, carried
into the arm's base by the hold's pose and pinned at the tip (the camera's mounting moves them, the tip's place does
not), are the surface's samples; the gauge's own points under the tips weigh most. tatbot_motion.surface fits the
height field over the page set up through them. A flat page gives a flat field, which plans as the plane did.

The wrist camera's mounting is turned a few degrees from its CAD pose, which turns every patch about its tip: it is
calibrated once from curved setups (`ros2 run tatbot_session gauge turn RUN... --write`, fit_turn) into
wrist-turn-<arm>-<role>.json (the session camera's) and taken out of every hold's skin in the camera's frame (hold_patch); without that file each
setup fits it again (camera_tilt).

Nothing here moves the arm.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

# The overhead's watch of a curved page (page.track's follow_* in its stead): the overhead's match of a print on a
# raised surface scatters +-3-4 mm and +-5 deg pose to pose (the forearm, 2026-10-07; a flat sheet's, ~1 mm and whole
# degrees), and the flat page's 5.7 deg set one page up again after a single stroke on a still forearm. It follows
# nothing it would not set up again for: a 4 deg limit followed a still forearm's noise by 4.8 deg, a 4 mm one by
# 4.4 mm, and the swallow's last strokes went down that far off its first (2026-10-07); past 12 mm or 12 deg the
# forearm moved, and is set up again.
WATCH = {"follow_m": 0.012, "follow_rad": 0.21, "follow_max_m": 0.024, "follow_max_rad": 0.42}   # 2026-10-20: x2
# Hover skin-depth guards and ride profile settings on a fitted surface (page.surface.rigid, ArmExecutor._skin_watch).
RIGID = {"skin_m": 0.002,         # the hover's skin about the tip this far off the field (net of the pen's trim and
         "skin_stop_m": 0.0025,   # rise): a warning; its skin's part this far over it (deeper) or skin_stop_under_m
         "skin_stop_under_m": 0.005,   # under it: set up again (ArmExecutor._skin_watch: keys its way never count)
         "hover_frames": 5,       # depth frames at a curved hover stop, pooled (gauge.pool)
         # A stroke rides the skin its hover reads along its own path (skin_along, ride_profile), not one number: the
         # tiny heart's skin sank 1.2-1.3 mm on one lobe against the other under one field (2026-10-21)
         "profile_lower_m": 0.001,   # it goes at most this much under its plan where the skin reads under
         "profile_setup_m": 0.004,   # the skin along it this far off the field: a move, set the page up again (
                                     # 2 mm until 2026-10-23, when a 2.35 mm read re-fit the page 4.5 deg off and
                                     # the stroke's plan met joint_3's limit on a snake the ride was following)
         "profile_near_m": 0.002,    # a path point's skin: the skin points within this of it on the page plane
         "profile_smooth_m": 0.003,  # ... their medians smoothed by a robust line over this much arc either side
         "profile_slope": 0.5,       # ... and its change along the path no steeper (raised to it): no step into skin
         "profile_keep_s": 60.0,     # where its own views read none, earlier strokes' frames this young: the heart's
                                     # skin drifted ~0.8 mm a minute (0.4 to 1.2 mm off level, 15:44:31-15:45:35)
         "profile_agree_m": 0.001}   # ... and only one whose skin agrees within this with the own views' where both
                                     # read (lent_off): that minute's drift plus its 0.03-0.10 mm scatter; past it
                                     # the skin moved more than it drifts, and those points ride the fallback
PATCH_POINTS = 1500       # each hold's surface points kept for the fit (a random subset, fixed seed)
POINT_WEIGHT = 50.0       # a gauge point's weight against one patch point's
TILT_SPREAD_M = 0.004     # hold-tip span along a principal axis below which its conjugate camera_tilt axis is
                          # rank-deficient and ridge-regularized toward zero (at or above it: zero penalty)


def config(stack: dict) -> dict:
    """page.surface with its defaults; all wrist-sensed pages use mode 'fitted'."""
    cfg = dict((stack.get("page") or {}).get("surface") or {})
    mode = cfg.setdefault("mode", "fitted")
    if mode != "fitted":
        raise ValueError(f"page.surface.mode {mode!r} is not supported; all wrist-sensed pages use 'fitted'")
    cfg.setdefault("frames", 15)
    cfg.setdefault("pool", 1)
    if "turn_pen" in cfg:   # renamed 2026-11-17: a stack still carrying it would be quietly ignored
        raise ValueError("page.surface.turn_pen is page.surface.pen_lean_deg now: 0 turns the pen to every "
                         "normal (turn_pen true), 90 holds it square to the page (turn_pen false)")
    cfg.setdefault("pen_lean_deg", 90.0)
    cfg.setdefault("pen_lean_smooth_m", 0.0)
    cfg.setdefault("source_replan_m", 0.0003)
    cfg.setdefault("source_follow", "goal")
    for key, value in WATCH.items():
        cfg.setdefault(key, value)
    cfg["rigid"] = {**RIGID, **(cfg.get("rigid") or {})}
    return cfg


def pen_lean(stack: dict):
    """page.surface's PenLean: how far the strokes lean the pen off the page's square toward the skin's normal."""
    from tatbot_motion import PenLean

    cfg = config(stack)
    return PenLean(float(cfg["pen_lean_deg"]), float(cfg["pen_lean_smooth_m"]))


def in_plane(m) -> np.ndarray:
    """A 3 x 3 in-plane rigid move (page x, y) as the 4 x 4 in the page frame (z untouched)."""
    out = np.eye(4)
    out[:2, :2], out[:2, 3] = np.asarray(m, float)[:2, :2], np.asarray(m, float)[:2, 2]
    return out


def rigid_fit(src, dst, spread_m: float) -> np.ndarray:
    """The in-plane rigid move M (3 x 3) taking points src to dst (N, 2): a turn and a slide (Kabsch) when the points
    spread spread_m apart; closer together their turn is noise, and the move is their mean slide."""
    src, dst = np.asarray(src, float).reshape(-1, 2), np.asarray(dst, float).reshape(-1, 2)
    m = np.eye(3)
    a, b = src.mean(axis=0), dst.mean(axis=0)
    if len(src) >= 2 and np.max(np.linalg.norm(src - a, axis=1)) * 2 >= spread_m:
        u, _, vt = np.linalg.svd((src - a).T @ (dst - b))
        d = np.sign(np.linalg.det(vt.T @ u.T)) or 1.0
        m[:2, :2] = vt.T @ np.diag([1.0, d]) @ u.T
    m[:2, 2] = b - m[:2, :2] @ a
    return m


def moved_by(m, xy) -> np.ndarray:
    return np.asarray(xy, float).reshape(-1, 2) @ np.asarray(m, float)[:2, :2].T + np.asarray(m, float)[:2, 2]


def disagree(read: dict) -> float:
    """How far a gauge reading's frames disagree: all of them; on a curved page (its record keeps each frame's
    height) the middle ones, the median's, a quarter of them (one at least) either end left out. On the forearm's
    silicone each frame scattered 0.2-0.5 mm (1 sigma) about the hold, so five frames' full spread passed 0.5 mm at 9
    of 14 holds whose middle three agreed within it (2026-10-07)."""
    heights = sorted(read.get("heights_m") or [])
    if len(heights) < 5:
        return float(read.get("spread_m", 0.0))
    cut = max(1, len(heights) // 4)
    return float(heights[-1 - cut] - heights[cut])


def rotation(vector) -> np.ndarray:
    """The rotation matrix of a rotation vector (axis times angle, rad)."""
    w = np.asarray(vector, float)
    angle = float(np.linalg.norm(w))
    if angle == 0.0:
        return np.eye(3)
    k = w / angle
    skew = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
    return np.eye(3) + np.sin(angle) * skew + (1.0 - np.cos(angle)) * skew @ skew


def turn_path(arm: str) -> Path:
    """The session camera's calibrated turn, named by its role as its gauge file is (gauge.calibration_path)."""
    from tatbot_session import gauge

    return gauge.camera_calibration("wrist-turn", arm)


def load_turn(arm: str) -> np.ndarray | None:
    """The wrist camera's calibrated turn (a rotation vector in its frame, rad), or None before one is adopted."""
    path = turn_path(arm)
    return np.asarray(json.loads(path.read_text())["turn_cam_rad"], float) if path.exists() else None


def camera_pose(base_from_camera: np.ndarray, tip_cam, turn) -> np.ndarray:
    """The wrist camera's pose with its calibrated `turn` (about the tip, in its frame), from its CAD pose: what
    hold_patch does to a hold's skin, as a pose for rectifying its frames. The CAD pose with no turn."""
    if turn is None:
        return np.asarray(base_from_camera, float)
    tip, rot = np.asarray(tip_cam, float), rotation(turn)
    turned = np.eye(4)
    turned[:3, :3], turned[:3, 3] = rot, tip - rot @ tip
    return np.asarray(base_from_camera, float) @ turned


def sample_patch(frame, most: int = 0) -> np.ndarray:
    """A hold frame's surface points kept for the fit (camera frame): PATCH_POINTS of them, a fixed-seed subset."""
    if frame is None or frame.patch is None or not len(frame.patch):
        return np.zeros((0, 3))
    rng = np.random.default_rng(0)
    most = most or PATCH_POINTS
    return frame.patch if len(frame.patch) <= most else frame.patch[rng.choice(len(frame.patch), most,
                                                                                         replace=False)]


def hold_patch(frame, cal: dict, base_from_camera: np.ndarray, tcp: np.ndarray, turn=None,
               most: int = 0) -> np.ndarray:
    """A hold's surface points in the arm's base: the camera's frame carried by the hold's pose (FK and the camera's
    mounting), then moved so that the gauge's tip lands on the arm's tip, where the gauge's points are pinned. With
    the camera's calibrated `turn` (load_turn) the points are first turned by it about the tip, in the camera's frame."""
    pts = sample_patch(frame, most)
    if not len(pts):
        return np.zeros((0, 3))
    tip = np.asarray(cal["tip_cam_m"], float)
    if turn is not None:
        pts = (pts - tip) @ rotation(turn).T + tip
    rot, origin = base_from_camera[:3, :3], base_from_camera[:3, 3]
    shift = np.asarray(tcp, float)[:3, 3] - (rot @ tip + origin)
    return pts @ rot.T + origin + shift


def surface_normal_base(frame, base_from_camera: np.ndarray, turn=None) -> np.ndarray:
    """The gauge's surface normal under the tip, out of the skin, in the base (turned by the camera's `turn`)."""
    n = np.asarray(frame.n, float)
    return base_from_camera[:3, :3] @ (n if turn is None else rotation(turn) @ n)


def fit_turn(runs, reject_m: float = 0.0008, rounds: int = 4) -> np.ndarray:
    """The wrist camera's turn (a rotation vector in its frame, rad) that brings the skins of every run's holds
    together: camera_tilt's model in the camera's frame, one height field per run and one turn for all. A hold's
    point d (camera frame, from its tip) turned by w moves along the page normal by n_page . (w x d) = w . (d x m),
    m the page normal in the camera's frame at that hold. runs: [{"page": base_from_page, "holds": [{"patch_cam" (N,
    3), "tip_cam" (3,), "base_from_camera", "tcp" (4 x 4), "point" (base, or None)}]}]. A turn about the page normal
    moves no height, so the turn is fitted about the two axes square to the holds' mean normal (in the camera's
    frame) and is 0 about it."""
    from tatbot_motion.surface import fit_fields

    normals = [np.asarray(h["base_from_camera"], float)[:3, :3].T @ np.asarray(run["page"], float)[:3, 2]
               for run in runs for h in run["holds"]]
    mean = np.mean(normals, axis=0)
    mean /= np.linalg.norm(mean)
    axes = np.linalg.svd(np.eye(3) - np.outer(mean, mean))[0][:, :2]   # the two axes square to the mean normal
    fields, heights, weights, turns, groups, count = [], [], [], [], [], 0
    for run in runs:
        page = np.asarray(run["page"], float)
        rows = []
        for k, hold in enumerate(run["holds"]):
            rot, origin = np.asarray(hold["base_from_camera"], float)[:3, :3], np.asarray(hold["base_from_camera"])[:3, 3]
            tip = np.asarray(hold["tip_cam"], float)
            shift = np.asarray(hold["tcp"], float)[:3, 3] - (rot @ tip + origin)
            local = _local(page, hold["patch_cam"] @ rot.T + origin + shift)
            point = _local(page, [hold["point"]]) if hold.get("point") is not None else np.zeros((0, 3))
            rows += [local, point]
            weights += [np.ones(len(local)), np.full(len(point), POINT_WEIGHT)]
            turns += [np.cross(np.asarray(hold["patch_cam"], float) - tip, rot.T @ page[:3, 2]), np.zeros((len(point), 3))]
            groups.append(np.full(len(local) + len(point), k))
        local = np.concatenate(rows)
        fields.append((count + np.arange(len(local)), local[:, :2], (*local[:, :2].min(axis=0), *local[:, :2].max(axis=0))))
        heights.append(local[:, 2])
        count += len(local)
    # z + w . (d x m) = h  ->  z = h - w . (d x m)
    _, turn = fit_fields(np.concatenate(heights), np.concatenate(weights), fields, -np.concatenate(turns) @ axes,
                         groups=np.concatenate(groups), reject_m=reject_m, rounds=rounds)
    return axes @ turn


def _local(page: np.ndarray, pts_base: np.ndarray) -> np.ndarray:
    pts = np.asarray(pts_base, float).reshape(-1, 3)
    return (np.c_[pts, np.ones(len(pts))] @ np.linalg.inv(page).T)[:, :3]


def _turned(points: np.ndarray, tip: np.ndarray, tilt) -> np.ndarray:
    """Page-frame points turned about `tip` by the small rotation (tilt x, tilt y, 0) rad."""
    if not np.any(tilt):
        return points
    return (points - tip) @ rotation([tilt[0], tilt[1], 0.0]).T + tip


def untilt(page: np.ndarray, points_base, tip_base, tilt) -> np.ndarray:
    """Base points turned about the tip by a setup's fitted camera tilt (fit's camera_tilt_rad, `page`'s frame) as fit
    turns its holds' skin: a check's or a hover's skin, seen through the same camera, carries the same turn (a live
    forearm's check read 0.16 mm higher unturned, 2026-10-20). As they are without a tilt or a tip."""
    pts = np.asarray(points_base, float).reshape(-1, 3)
    if tilt is None or tip_base is None or not len(pts):
        return pts
    page = np.asarray(page, float)
    return _turned(_local(page, pts), _local(page, [tip_base])[0], tilt) @ page[:3, :3].T + page[:3, 3]


def _gathered(points, patches) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Every hold's gauge point and patch (page frame) as one set: the points (N, 3), their weights (the gauge's
    own point under the tip against one patch point) and the hold each came from."""
    pts = np.concatenate([np.r_[p, patch] for p, patch in zip(points, patches, strict=True)])
    weights = np.concatenate([np.r_[np.full(len(p), POINT_WEIGHT), np.ones(len(patch))]
                              for p, patch in zip(points, patches, strict=True)])
    hold = np.concatenate([np.full(len(p) + len(patch), k) for k, (p, patch) in enumerate(zip(points, patches, strict=True))])
    return pts, weights, hold


def _tilt_penalty(tips, hold, weights, spread_m: float = TILT_SPREAD_M) -> np.ndarray | None:
    """Quadratic ridge (2, 2) on camera_tilt along any rank-deficient hold-tip direction, or None when well-spread.

    A tilt component along unit vector u shifts hold k's heights by (t_k - t_mean) . (J u) where J u is orthogonal to
    u, so the hold-tip span along principal axis v_1 identifies tilt along v_0 (and v_0 identifies tilt along v_1).
    When both principal spans reach `spread_m`, returns None for bit-exact unregularized solving; below `spread_m`,
    adds a C^1-continuous ridge sum(weights) * (spread_m - span)^2 along the conjugate tilt axis."""
    if spread_m <= 0.0:
        return None
    used = np.unique(hold)
    w_sum = float(np.sum(weights))
    if len(used) < 2 or w_sum <= 0.0:
        return np.eye(2) * (max(w_sum, 1.0) * spread_m ** 2)
    xy = np.asarray(tips, float)[used, :2]
    centered = xy - xy.mean(axis=0)
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    spans = (float(np.ptp(centered @ vt[0])), float(np.ptp(centered @ vt[1])))
    if spans[0] >= spread_m and spans[1] >= spread_m:
        return None
    penalty = np.zeros((2, 2))
    for k in (0, 1):
        span = spans[1 - k]
        if span < spread_m:
            penalty += (w_sum * (spread_m - span) ** 2) * np.outer(vt[k], vt[k])
    return penalty


def camera_tilt(points, patches, tips, extent=None, reject_m: float = 0.0008, rounds: int = 4,
                spread_m: float = TILT_SPREAD_M):
    """The wrist camera's tilt (x, y rad, page frame) that brings the holds' skins together: each hold's patch is
    carried into the base by the camera's mounting and pinned at the tip, so a mounting turned by w turns every patch
    by w about its own tip, and two holds' skins then disagree where they overlap by w across their tips. Fitted with
    the height field, robustly (as fit_height): z + w_x dy - w_y dx = h(x, y), d from each point's tip. On the forearm
    (2026-10-07) the patches agreed on the skin's shape (radius 49-54 mm) and put its crest 3 mm off where the gauge
    points under the tips put it: a 3.4-3.7 deg turn about page y. When holds lack 2D spread (< spread_m along a
    principal axis, e.g. 2 or N collinear holds on a 1D program), the conjugate tilt axis is unidentifiable against
    the spline's plane nullspace and is ridge-regularized toward zero (_tilt_penalty)."""
    from tatbot_motion.surface import fit_fields

    pts, weights, hold = _gathered(points, patches)
    if len(np.unique(hold)) < 2:
        return np.zeros(2)
    d = pts[:, :2] - np.asarray(tips)[hold, :2]
    if extent is None:
        extent = (*pts[:, :2].min(axis=0), *pts[:, :2].max(axis=0))
    penalty = _tilt_penalty(tips, hold, weights, spread_m)
    return fit_fields(pts[:, 2], weights, [(np.arange(len(pts)), pts[:, :2], extent)], np.c_[-d[:, 1], d[:, 0]],
                      groups=hold, reject_m=reject_m, rounds=rounds, extra_penalty=penalty)[1]


def fit(page: np.ndarray, holds: list[dict], extent=None, bounds=None, turned: bool = False, drawing=None):
    """(HeightField over `page`, report) from holds [{"xy", "point" (base, or None), "patch" (N, 3 base), "tip" (base,
    or None)}]. A hold whose gauge point is None (its frames disagreed under the tip) gives its skin alone: the patch
    is the depth carried by the hold's pose, the point a quadric carried across the tip, and on the forearm's far
    flank the patches of the holds there were the field's only long baseline across the arm (2026-10-07).
    The wrist camera's turn: with `turned` the patches were turned by its calibration (hold_patch), and the turn left
    in them is fitted and reported, never applied; else (no calibration) it is fitted and taken out of each hold's
    point and patch about its tip (camera_tilt). The report holds the turn, the field's stiffness (the bending
    penalty the holds chose, tatbot_motion.surface: each hold held out in turn), each hold's skin's rms off the field
    and its leave-one-out residual (the field fitted without that hold, held_out, at its point: at a corner an
    extrapolation, so it is reported, never refused on).
    `bounds` (half width, half height): skin points past the print are left out, the mat beyond a skin's edge among
    them. Its relief is along `drawing` ((N, 2) page points, the strokes'), else over the extent (relief_extent_m)."""
    from tatbot_motion.surface import fit_height, held_out

    points = [_local(page, [h["point"]]) if h.get("point") is not None else np.zeros((0, 3)) for h in holds]
    patches = [_local(page, h["patch"]) if len(h["patch"]) else np.zeros((0, 3)) for h in holds]
    if bounds is not None:
        patches = [patch[(np.abs(patch[:, 0]) <= bounds[0]) & (np.abs(patch[:, 1]) <= bounds[1])] for patch in patches]
    tilt = np.zeros(2)
    if len(holds) > 1 and all(h.get("tip") is not None for h in holds):   # one hold's skin turns with no other's
        tips = [_local(page, [h["tip"]])[0] for h in holds]
        tilt = camera_tilt(points, patches, tips, extent)
        if not turned:
            points = [_turned(p, t, tilt) for p, t in zip(points, tips, strict=True)]
            patches = [_turned(patch, t, tilt) for patch, t in zip(patches, tips, strict=True)]
    gathered = _gathered(points, patches)
    field = fit_height(gathered[0], gathered[1], extent=extent,   # one hold's skin: its stiffness by points held out
                       groups=gathered[2] if len(holds) > 1 else None)
    alone = held_out(*gathered, field) if len(holds) > 1 else {}   # each hold's point as the rest of them put it
    loo = [float(p[0, 2] - alone[k](p[0, :2])[0]) if len(p) and k in alone else float("nan")
           for k, p in enumerate(points)]
    residual = [float(p[0, 2] - field(p[0, :2])[0]) if len(p) else float("nan") for p in points]
    patch_rms = [float(np.sqrt(np.mean((patch[:, 2] - field(patch[:, :2])) ** 2))) if len(patch) else float("nan")
                 for patch in patches]
    grid = np.stack(np.meshgrid(np.linspace(field.extent[0], field.extent[2], 9),
                                np.linspace(field.extent[1], field.extent[3], 9)), -1).reshape(-1, 2)
    heights = field(grid)
    along, gauged = None if drawing is None else field(drawing), [float(p[0, 2]) for p in points if len(p)]
    report = {"stiffness": field.stiffness, "points": int(sum(len(p) + len(q) for p, q in zip(points, patches, strict=True))),
              "holds": len(holds), "gauged": int(sum(len(p) for p in points)), "residual_m": _read(residual),
              "loo_m": _read(loo), "patch_rms_m": _read(patch_rms), "relief_extent_m": float(np.ptp(heights)),
              "relief_m": float(np.ptp(heights if along is None else along)), "extent": list(field.extent),
              "drawing_m": None if along is None else [float(along.min()), float(along.max())],
              "gauged_m": gauged and [min(gauged), max(gauged)], "camera_tilt_rad": [float(v) for v in tilt],
              "turn": "calibrated" if turned else "fitted"}
    return field, report


def _read(values) -> list:
    """A report's per-hold numbers, None where a hold read none (no point, no leave-one-out with one hold, no skin
    under the print): a page record is JSON a run's record contract takes, and NaN is no JSON number."""
    return [float(v) if np.isfinite(v) else None for v in values]


RING_M = (0.008, 0.020)   # a hold's own skin about the tip's foot that it reads the field by (ring_miss)


def ring_miss(page: np.ndarray, field, patch_base: np.ndarray, point_base) -> float | None:
    """The median height of a hold's skin over `field` (page frame) in RING_M about its point: its raw depth carried
    into the base, never the point itself, which the gauge carries across the 8 mm under the pen. Seen at a grazing
    view (the forearm's far side, 45-56 deg) those points read 0.8-1.6 mm deep while the skin about them sat within
    0.5 mm of the field (2026-10-07). None with under 100 skin points there."""
    if patch_base is None or not len(patch_base):
        return None
    local = _local(page, patch_base)
    foot = _local(page, [point_base])[0]
    r = np.hypot(local[:, 0] - foot[0], local[:, 1] - foot[1])
    near = (r > RING_M[0]) & (r < RING_M[1])
    if near.sum() < 100:
        return None
    return float(np.median(local[near, 2] - field(local[near, :2])))


def check_miss(page: np.ndarray, field, patch_base, point_base, tip_base=None, tilt=None) -> tuple[float, float]:
    """(how far a check hold reads the skin off `field`: by the skin about its tip (ring_miss), else by its point; its
    point's own miss), its skin and point first turned by the setup's fitted camera tilt about its tip (untilt)."""
    patch, point = untilt(page, patch_base, tip_base, tilt), untilt(page, [point_base], tip_base, tilt)[0]
    local = _local(page, [point])[0]
    off = float(local[2] - field(local[:2])[0])
    ring = ring_miss(page, field, patch, point)
    return (off if ring is None else ring), off


PROFILE_POINTS = 8   # a path point is read with this many skin points near it at least (skin_along)


def skin_along(surface, skin_base, uv, near_m: float) -> np.ndarray:
    """(N,) how far the skin stands off `surface` along its normal at print points uv: the median over the skin points
    (base, as the hover's frame saw them, carried as a hold's patch) within near_m of each point on the page's plane;
    NaN where under PROFILE_POINTS read. No surface is fitted to the skin: each point's own skin against the field."""
    return _skin_at(surface, skin_base, surface.chart.to_plane(uv) if len(uv) else np.zeros((0, 2)), near_m)


def _over(surface, skin_base) -> tuple[np.ndarray, np.ndarray]:
    """(skin points' page-plane xy, each one's height off `surface` along its normal)."""
    local = _local(surface.base, np.asarray(skin_base, float).reshape(-1, 3))
    if isinstance(surface, WarpedSurface) or not hasattr(surface, "height"):
        return local[:, :2], surface.heights_over(skin_base)
    grad = surface.height.gradient(local[:, :2])
    return local[:, :2], (local[:, 2] - surface.height(local[:, :2])) / np.sqrt(1.0 + np.sum(grad ** 2, axis=1))


def _skin_at(surface, skin_base, xy, near_m: float) -> np.ndarray:
    out = np.full(len(xy), np.nan)
    if not len(np.reshape(skin_base, (-1, 3))) or not len(xy):
        return out
    at, over = _over(surface, skin_base)
    for k, p in enumerate(xy):
        near = np.sum((at - p) ** 2, axis=1) < near_m ** 2
        if near.sum() >= PROFILE_POINTS:
            out[k] = float(np.median(over[near]))
    return out


def lent_off(surface, own_base, lent_base, near_m: float) -> float | None:
    """How far a borrowed frame's skin stands off the stroke's own hover's skin where both read it (the median, over
    up to 300 of the own skin's points, of the borrowed skin within near_m less the own point's); None with under 20
    compared. The own views always read the 8-20 mm ring about the tip the skin watch reads."""
    own = np.asarray(own_base, float).reshape(-1, 3)
    own = own[np.linspace(0, len(own) - 1, min(300, len(own))).astype(int)] if len(own) else own
    xy, mine = _over(surface, own)
    diff = _skin_at(surface, lent_base, xy, near_m) - mine
    return float(np.nanmedian(diff)) if np.isfinite(diff).sum() >= 20 else None


def ride_profile(read, arc, fallback: float, rigid: dict) -> tuple[np.ndarray, np.ndarray]:
    """(the skin's part over the field along a stroke's path, NaN unread: `read` (skin_along) at each point, a robust
    line through the readings within profile_smooth_m of arc
    (a median there read a ramp's ends short, the needle that much deeper); the offset the stroke rides at each point:
    that part, never more than profile_lower_m under its plan, and where unread `fallback`, the ride by the hovers'
    readings about the tip (never under the plan); then raised wherever it would change faster than profile_slope
    along the path, so no step goes into the skin)."""
    read, arc = np.asarray(read, float), np.asarray(arc, float)
    seen, part = np.isfinite(read), np.full(len(read), np.nan)
    for k in np.flatnonzero(seen):   # a line through the readings about it, refitted without those 3 MADs off it
        w = seen & (np.abs(arc - arc[k]) <= float(rigid["profile_smooth_m"]))
        a, keep = np.c_[np.ones(w.sum()), arc[w] - arc[k]], np.ones(w.sum(), bool)
        for _ in range(2):
            fit = np.linalg.lstsq(a[keep], read[w][keep], rcond=None)[0] if keep.sum() >= 3 else [np.median(read[w]), 0]
            r = read[w] - a @ fit
            keep = np.abs(r) <= max(3.0 * 1.4826 * float(np.median(np.abs(r))), 1e-4)
        part[k] = float(fit[0])
    ride = np.where(seen, np.maximum(np.nan_to_num(part), -float(rigid["profile_lower_m"])), max(fallback, 0.0))
    slope = float(rigid["profile_slope"])
    for order in (range(1, len(ride)), range(len(ride) - 2, -1, -1)):
        for k in order:
            j = k - 1 if order.step == 1 else k + 1
            ride[k] = max(ride[k], ride[j] - slope * abs(arc[k] - arc[j]))
    return part, ride


class Ridden:
    """A page surface whose strokes ride `extra` (m, along the normal) over it at the print points `path` (the nearest
    one's): a stroke's ride along its own skin (ride_profile), on top of the pen's height. Everything else is the
    surface's own, so only the strokes it is planned for lift by it (ArmExecutor._ridden)."""

    def __init__(self, surface, path, extra):
        self.surface, self.path, self.extra = surface, np.asarray(path, float), np.asarray(extra, float)

    def __getattr__(self, name: str):
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        surface = self.__dict__.get("surface")
        if surface is None:
            raise AttributeError(name)
        return getattr(surface, name)

    @property
    def flat(self) -> bool:   # a flat field ridden is planned as a surface, or the planners would take the plane
        return self.surface.flat and not np.any(self.extra)

    def at(self, uv) -> np.ndarray:
        uv = np.atleast_2d(np.asarray(uv, float))
        return self.extra[np.argmin(np.sum((uv[:, None, :] - self.path[None, :, :]) ** 2, axis=2), axis=1)]

    def lift(self, uv, offset_m: float = 0.0):
        points, normals = self.surface.lift(uv, offset_m)
        return points + self.at(uv)[:, None] * normals, normals

    def moved(self, base_from_page):
        return Ridden(self.surface.moved(base_from_page), self.path, self.extra)


# The depth hold's samples (ArmExecutor.depth_hold, ros/README.md 4.4). The gauge reads the skin where the camera sees
# it; how deep a running needle should go past that is the operator's to see, and it differs over a forearm (its
# crest over the bone, its softer flank) and with the arm's own error at each pose, which no hover reads. So a person's
# depth is taken at several places on the drawing's own lines (the dry needle's marks are inked over), and the strokes
# between them ride the depths taken there. The camera's field stays the camera's: a depth folded into it would be read
# back by every hover, check and ride as skin off the field.
DEPTH_EDGE_M = 0.001   # a sample stands this far inside its stroke's end at least, so a plan from it draws on
DEPTH_STEP_M = 0.001   # the places weighed along each stroke, this far apart
DEPTH_NEAR_M = 0.0001  # a lift between samples weighs each by its distance squared, this much added (depth_lift)
DEPTH_APART_M = 0.008  # a sample stands this far from every one before it: the 50 mm triskele's seven (hold.samples,
                       # set for it 2026-11-17) stood 15.6-21.9 mm apart; on one 21 mm arm of a 14 mm triskele seven
                       # stood 2-3 mm apart, seven dry needle marks a cartridge in a 9 mm spiral (2026-11-20)


def depth_points(program: dict | None, resource_id: str, count: int) -> list[tuple[int, float, np.ndarray]]:
    """Where a depth hold takes its samples, at most `count`: (op index, arc along the stroke, page xy) on the
    resource's own strokes (none that continue another pen-down). The place nearest the centre of the resource's
    drawing first, then each the farthest from every one chosen (the drawing's outer limits come first, then the places
    between them) while it stands DEPTH_APART_M from them, and visited from the centre, nearest next. A drawing smaller
    than that is held once. The same program gives the same places, so a resume takes those left."""
    from tatbot_session import geometry

    places, drawn = [], []
    for index, op in enumerate((program or {}).get("ops", [])):
        if op.get("op") != "stroke" or op.get("resource_id") != resource_id:
            continue
        pts = geometry.stroke_points(op)
        drawn.append(pts)
        if op.get("continues"):
            continue
        arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
        for s in np.arange(0.0, arc[-1] - DEPTH_EDGE_M, DEPTH_STEP_M):
            k = min(int(np.searchsorted(arc, s, side="right")) - 1, len(pts) - 2)
            u = (s - arc[k]) / max(arc[k + 1] - arc[k], 1e-12)
            places.append((index, float(s), pts[k] + u * (pts[k + 1] - pts[k])))
    if not places or count < 1:
        return []
    xy, drawn = np.array([p[2] for p in places]), np.concatenate(drawn)
    chosen = [int(np.argmin(np.linalg.norm(xy - (drawn.min(axis=0) + drawn.max(axis=0)) / 2, axis=1)))]
    far = np.linalg.norm(xy - xy[chosen[0]], axis=1)
    while len(chosen) < min(count, len(places)) and far.max() >= DEPTH_APART_M:
        chosen.append(int(np.argmax(far)))
        far = np.minimum(far, np.linalg.norm(xy - xy[chosen[-1]], axis=1))
    tour, left = chosen[:1], chosen[1:]
    while left:
        left.sort(key=lambda j: float(np.linalg.norm(xy[j] - xy[tour[-1]])))
        tour.append(left.pop(0))
    return [places[j] for j in tour]


def depth_lift(at, lift, uv) -> np.ndarray:
    """(N,) how far the strokes ride over the cartridge's trim at print points uv by the depth samples' lifts `lift` (m,
    over the deepest sample's) at `at` (K, 2): each sample weighed by its inverse distance squared, so the lift between
    samples is between theirs and never under the deepest's (never deeper)."""
    at, lift, uv = np.asarray(at, float).reshape(-1, 2), np.asarray(lift, float), np.atleast_2d(np.asarray(uv, float))
    if not len(at):
        return np.zeros(len(uv))
    w = 1.0 / (np.sum((uv[:, None, :] - at[None, :, :]) ** 2, axis=2) + DEPTH_NEAR_M ** 2)
    return np.maximum(0.0, (w @ lift) / w.sum(axis=1))


class Sampled:
    """A page surface the strokes ride depth_lift over (along its normal), on top of the pen's height: the depths the
    operator took at the depth hold's samples, past the deepest of them (the cartridge's trim). Everything else is the
    surface's own, so only what the planners draw on lifts by it (ArmExecutor._on_surface)."""

    def __init__(self, surface, at, lift):
        self.surface, self.at_xy, self.lifts = surface, np.asarray(at, float), np.asarray(lift, float)

    def __getattr__(self, name: str):
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        surface = self.__dict__.get("surface")
        if surface is None:
            raise AttributeError(name)
        return getattr(surface, name)

    @property
    def flat(self) -> bool:
        return self.surface.flat and not np.any(self.lifts > 0.0)

    def at(self, uv) -> np.ndarray:
        return depth_lift(self.at_xy, self.lifts, uv)

    def lift(self, uv, offset_m: float = 0.0):
        points, normals = self.surface.lift(uv, offset_m)
        return points + self.at(uv)[:, None] * normals, normals

    def moved(self, base_from_page):
        return Sampled(self.surface.moved(base_from_page), self.at_xy, self.lifts)


class WarpedSurface:
    """PageSurface adapter applying WarpField's non-rigid GP residual + Jacobian normal transform
    on top of a rigid-corrected PageSurface without double-applying `(rot, trans)`."""

    def __init__(self, surface, warp, *, page_base=None):
        self.surface = surface
        self.warp = warp
        self._page_base = None if page_base is None else np.asarray(page_base, float)

    def __getattr__(self, name: str):
        if name == "height":
            raise AttributeError(f"{type(self).__name__} does not expose unwarped 'height'")
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        surface = self.__dict__.get("surface")
        if surface is None:
            raise AttributeError(name)
        return getattr(surface, name)

    @property
    def extent(self):
        return self.surface.height.extent

    @property
    def flat(self) -> bool:
        out_of_plane = self._page_base is not None and not np.allclose(self.surface.base, self._page_base, atol=1e-5)
        return bool(self.surface.flat and self.warp._alpha is None and not out_of_plane)

    def moved(self, base_from_page):
        return WarpedSurface(self.surface.moved(base_from_page), self.warp)

    def lift(self, uv, offset_m=0.0) -> tuple[np.ndarray, np.ndarray]:
        pts_rigid, nrms_rigid = self.surface.lift(uv, 0.0)
        pts_live, nrms_live = self.warp.apply_nonrigid_over_rigid(pts_rigid, nrms_rigid)
        if not (isinstance(offset_m, (int, float)) and offset_m == 0.0):
            pts_live = pts_live + np.asarray(offset_m, float).reshape(-1, 1) * nrms_live
        return pts_live, nrms_live

    def foot(self, point_base) -> tuple[np.ndarray, float, np.ndarray]:
        p = np.asarray(point_base, float).reshape(3)
        p_rigid = self.warp.unapply_nonrigid_over_rigid(p)
        uv, gap, n_rigid = self.surface.foot(p_rigid)
        if self.warp._alpha is None:
            return uv, float(gap), n_rigid
        pt_s, n_s = self.lift(uv[None, :], 0.0)
        n_live = n_s[0]
        return uv, float((p - pt_s[0]) @ n_live), n_live

    def height_over(self, point_base) -> tuple[float, np.ndarray]:
        if self.warp._alpha is None:
            return self.surface.height_over(self.warp.unapply_nonrigid_over_rigid(point_base))
        _, gap, n_live = self.foot(point_base)
        return gap, n_live

    def heights_over(self, points_base) -> np.ndarray:
        pts = np.atleast_2d(np.asarray(points_base, float))
        p_rigid = self.warp.unapply_nonrigid_over_rigid(pts)
        if self.warp._alpha is None:
            return self.surface.heights_over(p_rigid)
        local = self.surface._local(p_rigid)
        x0, y0, x1, y1 = self.surface.height.extent
        on = self.surface.flat | ((x0 <= local[:, 0]) & (local[:, 0] <= x1)
                                  & (y0 <= local[:, 1]) & (local[:, 1] <= y1))
        gaps = local[:, 2].copy()
        if np.any(on):
            xy, _, _ = self.surface._feet(local[on])
            pt_s, n_s = self.lift(self.surface.chart.to_chart(xy), 0.0)
            gaps[on] = np.einsum("ij,ij->i", pts[on] - pt_s, n_s)
        return gaps

    def along(self, point_base, direction_base) -> tuple[np.ndarray, float]:
        from tatbot_motion.surface import ALONG_MIN_COS, FOOT_ITERATIONS, FOOT_TOL_M

        p = np.asarray(point_base, float).reshape(3)
        d = np.asarray(direction_base, float).reshape(3)
        d = d / max(float(np.linalg.norm(d)), 1e-12)
        if float(self.height_over(p)[1] @ d) > 0.0:
            d = -d
        s = 0.0
        for _ in range(FOOT_ITERATIONS):
            gap, normal = self.height_over(p + s * d)
            step = gap / max(-float(normal @ d), ALONG_MIN_COS)
            s += step
            if abs(step) < FOOT_TOL_M:
                break
        return self.foot(p + s * d)[0], s


def over_field(surface, frame: np.ndarray, xy, above: float) -> float:
    """How far over `frame` (a page frame, its z the normal) at page point xy the tip stands `above` over `surface`
    (a PageSurface) along the skin's normal there."""
    stand = above
    for _ in range(3):
        gap, normal = surface.height_over(frame[:3, :3] @ [*xy, stand] + frame[:3, 3])
        stand += (above - gap) / max(float(normal @ frame[:3, 2]), 0.5)
    return stand


def page_skin(page: dict, used: np.ndarray):
    """A run's curved page as a PageSurface over the page in use (`used`): its gauge holds' field, recorded in its
    page.json; None for a flat page."""
    field = (page.get("surface") or {}).get("field")
    if not field:
        return None
    from tatbot_motion.surface import HeightField, PageSurface

    return PageSurface(np.asarray(used, float), HeightField.from_dict(field))


def _fitted_skin(surface, points):
    """Base points and page-plane coordinates supported by the fitted height field."""
    pts = np.asarray(points, float).reshape(-1, 3)
    xy = _local(surface.base, pts)[:, :2]
    extent = getattr(surface, "extent", None)
    if extent is None:
        extent = surface.height.extent
    inside = np.all((xy >= extent[:2]) & (xy <= extent[2:]), axis=1)
    return pts[inside], xy[inside]


def _ring_gap(surface, pts) -> float | None:
    if len(pts) < 50:
        return None
    pts = pts[np.linspace(0, len(pts) - 1, min(200, len(pts))).astype(int)]
    return float(np.median(surface.heights_over(pts)))


def skin_gap(surface, points) -> float | None:
    """Median normal gap over the fitted part of a wrist ring, with at least 50 in-extent points."""
    pts, _ = _fitted_skin(surface, points)
    return _ring_gap(surface, pts)


def stopped_gaps(surface, points) -> tuple[float | None, float | None]:
    """Fitted gap and an independent whole-ring stop check on the same exposure.
    When the entire ring is in extent, the fitted median already covers every point.
    """
    if surface is None or points is None:
        return None, None
    ring = np.asarray(points, float).reshape(-1, 3)
    inside, _ = _fitted_skin(surface, ring)
    fitted = _ring_gap(surface, inside)
    whole = None if len(inside) == len(ring) else _ring_gap(surface, ring)
    return fitted, whole


def _fit_skin_plane(xy: np.ndarray, h: np.ndarray, min_points: int = 50) -> tuple[float, float] | None:
    """Fit a robust plane ``h ≈ c0 + c1*x + c2*y`` over skin residuals ``(xy, h)``.

    Starts with OLS, then trims depth-edge / glossy-sticker outliers beyond ``max(3 * MAD_sigma, 0.5 mm)``
    and refits when enough well-spread inliers remain. Clean planar patches keep all points identically to OLS.
    """
    from tatbot_session import geometry

    if len(xy) < min_points or float(np.min(np.ptp(xy, axis=0))) < geometry.TILT_SPAN_M:
        return None
    design = np.column_stack((np.ones(len(xy)), xy))
    coef = np.linalg.lstsq(design, h, rcond=None)[0]
    resid = h - design @ coef
    med = float(np.median(resid))
    mad = float(np.median(np.abs(resid - med)))
    thresh = max(3.0 * 1.4826 * mad, 0.0005)
    keep = np.abs(resid - med) <= thresh
    n_keep = int(np.count_nonzero(keep))
    if min_points <= n_keep < len(xy) and float(np.min(np.ptp(xy[keep], axis=0))) >= geometry.TILT_SPAN_M:
        coef = np.linalg.lstsq(design[keep], h[keep], rcond=None)[0]
    return float(coef[1]), float(coef[2])


def skin_tilt(surface, points) -> float | None:
    """Out-of-plane tilt (rad) of skin `points` against `surface`, from a plane fitted to their heights over
    `surface` inside the field's fitted extent; None without a field, under 50 points inside the extent, or a span
    under geometry.TILT_SPAN_M. Staying inside the extent keeps points past a curved mount's edge from reading as
    tilt."""
    if getattr(surface, "base", None) is None or (getattr(surface, "extent", None) is None
                                                and getattr(surface, "height", None) is None):
        return None
    pts, xy = _fitted_skin(surface, points)
    if len(pts) < 50:
        return None
    h = surface.heights_over(pts)
    slope = _fit_skin_plane(xy, h)
    if slope is None:
        return None
    return float(np.arctan(np.hypot(slope[0], slope[1])))
