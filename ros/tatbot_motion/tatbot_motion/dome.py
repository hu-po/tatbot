"""Analytic ellipsoid scalp dome prior, regional tangent-plane patches, and obstacle descriptors.

Each regional patch is represented as a standard `tatbot_motion.surface.PageSurface`
anchored to its local tangent plane (`base_from_page`), keeping local surface tilt
below ~30–35 deg so `HeightField`, `unfold()`, `PenLean`, `check_depth_bound`, and
convex-safe travel all operate without distortion across a full 60 deg scalp dome.
Pure numpy; no ROS import.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from tatbot_motion import surface


@dataclass(frozen=True)
class DomePatch:
    """One regional tangent-plane patch on a 3D scalp dome."""
    patch_id: str
    polar_rad: float
    azimuth_rad: float
    radius_m: float


@dataclass(frozen=True)
class DomePrior:
    """Ellipsoid dome geometry anchored to a head frame (`base_from_head`).

    Defaults match `config/sim2/fixtures/smp-silicone-head.yaml`:
    rx=75 mm (ear-to-ear), ry=95 mm (forehead-to-occiput), rz=75 mm, height=260 mm.
    `center_in_head_m` is the ellipsoid center expressed in the `head` frame.
    """
    rx_m: float = 0.075
    ry_m: float = 0.095
    rz_m: float = 0.075
    height_m: float = 0.260
    neck_radius_m: float = 0.058
    center_in_head_m: tuple[float, float, float] = (0.0, 0.0, 0.0)

    def _dome_frame(self, base_from_head: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        tf = np.asarray(base_from_head, dtype=float)
        rot = tf[:3, :3]
        center = tf[:3, 3] + rot @ np.asarray(self.center_in_head_m, dtype=float)
        return center, rot

    def point_and_normal(self, base_from_head: np.ndarray, polar_rad: float,
                         azimuth_rad: float) -> tuple[np.ndarray, np.ndarray]:
        """Surface point and outward unit normal in the arm base frame."""
        center, rot = self._dome_frame(base_from_head)
        st, ct = math.sin(polar_rad), math.cos(polar_rad)
        cp, sp = math.cos(azimuth_rad), math.sin(azimuth_rad)
        local = np.array([self.rx_m * st * cp, self.ry_m * st * sp, self.rz_m * ct], dtype=float)
        grad = np.array([
            local[0] / (self.rx_m * self.rx_m),
            local[1] / (self.ry_m * self.ry_m),
            local[2] / (self.rz_m * self.rz_m),
        ], dtype=float)
        normal_local = grad / np.linalg.norm(grad)
        return center + rot @ local, rot @ normal_local

    def tangent_frame(self, base_from_head: np.ndarray, polar_rad: float, azimuth_rad: float) -> np.ndarray:
        """4x4 `base_from_page` tangent plane at `(polar_rad, azimuth_rad)` with +z outward normal."""
        point, normal = self.point_and_normal(base_from_head, polar_rad, azimuth_rad)
        _, rot = self._dome_frame(base_from_head)
        # Align local +x with head +x projected onto tangent plane (fallback to head +y near poles)
        ref = rot[:, 0] if abs(float(np.dot(rot[:, 0], normal))) < 0.9 else rot[:, 1]
        x_axis = ref - float(np.dot(ref, normal)) * normal
        x_axis /= np.linalg.norm(x_axis)
        y_axis = np.cross(normal, x_axis)
        frame = np.eye(4, dtype=float)
        frame[:3, 0], frame[:3, 1], frame[:3, 2], frame[:3, 3] = x_axis, y_axis, normal, point
        return frame

    def patch_surface(self, base_from_head: np.ndarray, patch: DomePatch, *,
                      grid_n: int = 19) -> surface.PageSurface:
        """Fit a standard `PageSurface` B-spline heightfield over one regional dome patch."""
        base_from_page = self.tangent_frame(base_from_head, patch.polar_rad, patch.azimuth_rad)
        page_from_base = np.linalg.inv(base_from_page)
        center, rot = self._dome_frame(base_from_head)
        # Sample ellipsoid densely around the patch and project into the local tangent plane
        thetas = np.linspace(0.0, math.pi * 0.48, grid_n)
        phis = np.linspace(0.0, 2.0 * math.pi, grid_n * 2, endpoint=False)
        tg, pg = np.meshgrid(thetas, phis)
        local = np.column_stack([
            self.rx_m * np.sin(tg).ravel() * np.cos(pg).ravel(),
            self.ry_m * np.sin(tg).ravel() * np.sin(pg).ravel(),
            self.rz_m * np.cos(tg).ravel(),
        ])
        pts_base = local @ rot.T + center
        pts_page = pts_base @ page_from_base[:3, :3].T + page_from_base[:3, 3]
        margin = patch.radius_m * 1.15
        keep = (
            (np.abs(pts_page[:, 0]) <= margin)
            & (np.abs(pts_page[:, 1]) <= margin)
            & (pts_page[:, 2] >= -patch.radius_m * 1.2)
        )
        sample = pts_page[keep]
        if len(sample) < 16:
            raise ValueError(f"dome patch {patch.patch_id!r} has too few surface samples ({len(sample)})")
        ext = patch.radius_m * 1.05
        hf = surface.fit_height(sample, extent=(-ext, -ext, ext, ext))
        return surface.PageSurface(base_from_page, hf, surface.unfold(hf))

    def obstacles(self, base_from_head: np.ndarray) -> list[tuple]:
        """Scene obstacle descriptors for `tatbot_motion.collision.Guard.set_obstacles()`."""
        center, rot = self._dome_frame(base_from_head)
        neck_h = max(0.02, self.height_m - self.rz_m)
        return [
            ("head_dome", "ellipsoid", center, (self.rx_m, self.ry_m, self.rz_m), rot),
            ("head_neck", "post", center, self.neck_radius_m, neck_h, rot[:, 2]),
        ]

    def partition_patches(self, max_polar_deg: float = 60.0, max_patch_tilt_deg: float = 30.0) -> list[DomePatch]:
        """Partition scalp coverage up to `max_polar_deg` into overlapping regional patches."""
        if max_polar_deg <= 0 or max_patch_tilt_deg <= 0:
            raise ValueError("max_polar_deg and max_patch_tilt_deg must be positive")
        r_min = min(self.rx_m, self.ry_m, self.rz_m)
        crown_tilt = min(max_polar_deg, max_patch_tilt_deg)
        crown_radius = r_min * math.sin(math.radians(crown_tilt))
        patches = [DomePatch("crown", 0.0, 0.0, max(0.025, crown_radius))]
        if max_polar_deg <= max_patch_tilt_deg:
            return patches
        ring_polar = math.radians(min(max_polar_deg - 0.5 * max_patch_tilt_deg, max_patch_tilt_deg * 1.35))
        ring_polar = max(ring_polar, math.radians(max_patch_tilt_deg))
        ring_radius = max(0.025, r_min * math.sin(math.radians(max_patch_tilt_deg * 0.85)))
        # 6 overlapping azimuthal patches (every 60 deg) cover the full 360 deg ring cleanly
        names = ("front", "front_left", "back_left", "back", "back_right", "front_right")
        for idx, name in enumerate(names):
            patches.append(DomePatch(name, ring_polar, math.radians(idx * 60.0), ring_radius))
        return patches


def _joint_transit(q0: np.ndarray, q1: np.ndarray, kin, motion: dict):
    """Smooth quintic joint-space transit respecting pen-up joint speed limits."""
    from tatbot_motion import plan

    dt = 1.0 / float(motion["control_rate_hz"])
    v_max = float(motion["joint_speed"]["pen_up_rad_s"]) * 0.6
    dq = np.asarray(q1, float) - np.asarray(q0, float)
    peak = float(np.max(np.abs(dq)))
    duration = max(0.4, 1.875 * peak / max(v_max, 1e-3))
    n = max(2, int(math.ceil(duration / dt)) + 1)
    s = np.linspace(0.0, 1.0, n)
    blend = s**3 * (10.0 - 15.0 * s + 6.0 * s**2)
    q = q0[None, :] + blend[:, None] * dq[None, :]
    qd = np.gradient(q, dt, axis=0)
    qd[0] = 0.0
    qd[-1] = 0.0
    t = np.arange(n, dtype=float) * dt
    tip = np.array([kin.fk(row)[:3, 3] for row in q], dtype=float)
    return plan.Trajectory(
        joint_names=tuple(kin.joint_names),
        t=t,
        q=q,
        qd=qd,
        tip=tip,
        arc_m=np.full(n, np.nan, dtype=float),
        phase=np.full(n, plan.PHASE_TRAVEL, dtype=np.uint8),
        info={"joint_transit": True, "duration_s": float(t[-1])},
    )


def overhead_pole_obstacle(overhead_camera_m, *, radius_m: float = 0.11, height_m: float = 0.80) -> tuple:
    """Vertical post obstacle enclosing the overhead camera mast, boom clamp, and light bracket in `<arm>/base_link`."""
    top = np.asarray(overhead_camera_m, float)
    return ("overhead_pole", "post", top, float(radius_m), float(height_m), [0.0, 0.0, 1.0])


def _concat_transits(first, second):
    """Concatenate two joint-space Trajectory segments (zero velocity at join)."""
    from tatbot_motion import plan

    t_offset = float(first.t[-1])
    t2 = second.t[1:] + t_offset
    return plan.Trajectory(
        joint_names=first.joint_names,
        t=np.concatenate([first.t, t2]),
        q=np.concatenate([first.q, second.q[1:]], axis=0),
        qd=np.concatenate([first.qd, second.qd[1:]], axis=0),
        tip=np.concatenate([first.tip, second.tip[1:]], axis=0),
        arc_m=np.concatenate([first.arc_m, second.arc_m[1:]]),
        phase=np.concatenate([first.phase, second.phase[1:]]),
        info={"joint_transit": True, "via_apex": True, "duration_s": float(t2[-1]) if len(t2) else t_offset},
    )


def plan_apex_transit(q_from, q_goal, q_apex, kin, motion: dict, *, guard=None, arm: str = "xarm"):
    """Plan a guarded joint-space transit routed via `q_apex` (e.g. high above the crown) to clear dome and pole."""
    from tatbot_motion import plan

    q0, q1 = np.asarray(q_from, float), np.asarray(q_goal, float)
    if q_apex is not None and float(np.max(np.abs(q0 - q_apex))) > 0.05 and float(np.max(np.abs(q1 - q_apex))) > 0.05:
        qa = np.asarray(q_apex, float)
        traj = _concat_transits(_joint_transit(q0, qa, kin, motion), _joint_transit(qa, q1, kin, motion))
    else:
        traj = _joint_transit(q0, q1, kin, motion)
    if guard is not None and (why := guard.refusal(arm, traj.q, check_tool=True)) is not None:
        raise plan.PlanError(why)
    return traj


def wrist_cable_cost(q: np.ndarray) -> float:
    """Scalar wrist-cable strain proxy (peak + settled `|q7|` and `|q5|`, rad) over trajectory `q`."""
    arr = np.asarray(q, float)
    if arr.ndim == 1:
        arr = arr[None, :]
    if arr.shape[1] < 7:
        return 0.0
    peak = float(np.max(np.abs(arr[:, 6])) + 0.5 * np.max(np.abs(arr[:, 4])))
    end = float(abs(arr[-1, 6]) + 0.5 * abs(arr[-1, 4]))
    return peak + 0.5 * end


def wrist_cable_ok(q: np.ndarray, *, max_q7_deg: float = 85.0, max_q5_deg: float = 95.0) -> bool:
    """True when wrist roll/twist stays inside conservative camera-cable slack bounds."""
    arr = np.asarray(q, float)
    if arr.ndim == 1:
        arr = arr[None, :]
    if arr.shape[1] < 7:
        return True
    return (
        float(np.max(np.abs(arr[:, 6]))) <= math.radians(max_q7_deg)
        and float(np.max(np.abs(arr[:, 4]))) <= math.radians(max_q5_deg)
    )


def _best_cartesian_hover(surf, op, q_seed, kin, motion, pen, guard, arm, look_m, headings, max_q7_deg, max_q5_deg):
    from tatbot_motion import clik, plan

    best, last_err = None, "no heading tried"
    for heading in headings:
        try:
            traj = plan.plan_hover(
                op=op, base_from_page=surf.base, q_seed=q_seed, kin=kin, motion=motion,
                pen=pen, surface=surf, look_m=look_m, heading_rad=heading,
            )
        except (clik.JointLimitError, plan.PlanError, ValueError) as exc:
            last_err = str(exc)
            continue
        if guard is not None and (why := guard.refusal(arm, traj.q, check_tool=True)) is not None:
            last_err = why
            continue
        if not wrist_cable_ok(traj.q, max_q7_deg=max_q7_deg, max_q5_deg=max_q5_deg):
            last_err = f"wrist cable twist exceeds ({max_q5_deg:.0f}d/{max_q7_deg:.0f}d)"
            continue
        cost = wrist_cable_cost(traj.q)
        if best is None or cost < best[0]:
            best = (cost, traj, heading)
        if cost < 0.85:
            break
    return best, last_err


def _best_joint_hover(surf, op, q_seed, kin, motion, pen, guard, arm, look_m, headings, max_q7_deg, max_q5_deg,
                      q_apex=None):
    from tatbot_motion import plan

    p_start, n_start = surf.lift(np.asarray(op["points_m"][:1], float))
    standoff = float(motion["approach"]["standoff_m"]) + look_m + float(getattr(pen, "height_m", 0.0) or 0.0)
    target = np.eye(4, dtype=float)
    target[:3, 3] = p_start[0] + standoff * n_start[0]
    best, last_err = None, "no joint heading tried"
    seeds = [np.asarray(q_seed, float), np.array([0.0, -0.2, 0.0, 0.6, 0.0, 0.8, 0.0], float)]
    for heading in headings:
        target[:3, :3] = plan._page_rotation(surf.base, heading)
        for seed in seeds:
            try:
                q_goal = kin.solve(target, seed)
                traj = plan_apex_transit(q_seed, q_goal, q_apex, kin, motion, guard=guard, arm=arm)
            except Exception as exc:  # noqa: BLE001
                last_err = str(exc)
                continue
            if not wrist_cable_ok(traj.q, max_q7_deg=max_q7_deg, max_q5_deg=max_q5_deg):
                last_err = f"wrist cable twist exceeds ({max_q5_deg:.0f}d/{max_q7_deg:.0f}d)"
                continue
            cost = wrist_cable_cost(traj.q)
            if best is None or cost < best[0]:
                best = (cost, traj, heading)
            if cost < 0.85:
                return best, last_err
    return best, last_err


def plan_patch_hover(
    *,
    surf: surface.PageSurface,
    op: dict,
    q_seed: np.ndarray,
    kin,
    motion: dict,
    pen,
    guard=None,
    arm: str = "xarm",
    look_m: float = 0.010,
    max_q7_deg: float = 85.0,
    max_q5_deg: float = 95.0,
    q_apex: np.ndarray | None = None,
):
    """Plan a guarded hover entry onto a dome patch, picking the lowest wrist-cable-strain heading."""
    from tatbot_motion import plan

    yaw_grid = [math.radians(deg) for deg in (0, 45, -45, 90, -90, 135, -135, 180)]
    best, err = _best_cartesian_hover(surf, op, q_seed, kin, motion, pen, guard, arm, look_m,
                                      [None, *yaw_grid], max_q7_deg, max_q5_deg)
    if best is not None:
        return best[1], best[2]
    best, err_j = _best_joint_hover(surf, op, q_seed, kin, motion, pen, guard, arm, look_m,
                                    yaw_grid, max_q7_deg, max_q5_deg, q_apex=q_apex)
    if best is not None:
        return best[1], best[2]
    raise plan.PlanError(f"no cable-safe hover heading for dome patch: {err_j or err}")


def _irls_quadric(xy: np.ndarray, z: np.ndarray, *, reject_m: float = 0.0025,
                  rounds: int = 4) -> tuple[np.ndarray, np.ndarray, float]:
    """Fit z = c0 + c1*x + c2*y + c3*x^2 + c4*x*y + c5*y^2 via IRLS; returns (coef, inlier_mask, rms_m)."""
    x, y = xy[:, 0], xy[:, 1]
    design = np.column_stack([np.ones(len(x)), x, y, x * x, x * y, y * y])
    keep = np.ones(len(x), dtype=bool)
    coef = np.zeros(6, dtype=float)
    for _ in range(rounds):
        if int(keep.sum()) < 12:
            raise ValueError(f"too few inlier surface points for quadric fit ({int(keep.sum())})")
        coef, *_ = np.linalg.lstsq(design[keep], z[keep], rcond=None)
        resid = np.abs(z - design @ coef)
        mad = float(np.median(resid[keep]))
        thresh = max(reject_m, 3.0 * 1.4826 * mad)
        keep = resid <= thresh
    if int(keep.sum()) < 12:
        raise ValueError(f"too few inlier surface points after rejection ({int(keep.sum())})")
    coef, *_ = np.linalg.lstsq(design[keep], z[keep], rcond=None)
    rms_m = float(np.sqrt(np.mean((z[keep] - design[keep] @ coef) ** 2)))
    return coef, keep, rms_m


def _frame_from_point_normal(point: np.ndarray, normal: np.ndarray,
                             ref_x: np.ndarray | None = None) -> np.ndarray:
    """Build a right-handed 4x4 tangent frame at `point` with +z along outward `normal`."""
    n = np.asarray(normal, float)
    n = n / np.linalg.norm(n)
    ref = np.array([1.0, 0.0, 0.0]) if ref_x is None else np.asarray(ref_x, float)
    if abs(float(np.dot(ref, n))) > 0.9:
        ref = np.array([0.0, 1.0, 0.0])
    x_axis = ref - float(np.dot(ref, n)) * n
    x_axis /= np.linalg.norm(x_axis)
    y_axis = np.cross(n, x_axis)
    frame = np.eye(4, dtype=float)
    frame[:3, 0], frame[:3, 1], frame[:3, 2], frame[:3, 3] = x_axis, y_axis, n, point
    return frame


def fit_crown_frame(
    points_base: np.ndarray,
    *,
    patch_radius_m: float = 0.045,
    reject_m: float = 0.0025,
    ref_x: np.ndarray | None = None,
) -> tuple[np.ndarray, dict]:
    """Fit a local crown tangent frame directly from measured 3D scalp points in the arm base frame.

    Finds the convex dome peak via IRLS quadric fitting instead of assuming hardcoded ellipsoid radii
    or an upright head pose. Returns `(base_from_crown, stats)`.
    """
    pts = np.asarray(points_base, dtype=float).reshape(-1, 3)
    if len(pts) < 20:
        raise ValueError(f"need at least 20 scalp points to fit crown frame (got {len(pts)})")
    z95 = float(np.percentile(pts[:, 2], 95))
    top = pts[pts[:, 2] >= z95 - 0.025]
    cxy = np.median(top[:, :2], axis=0)
    near = pts[np.linalg.norm(pts[:, :2] - cxy, axis=1) <= patch_radius_m]
    if len(near) < 20:
        raise ValueError(f"too few points within {patch_radius_m * 1e3:.0f} mm of crown ({len(near)})")
    dxy = near[:, :2] - cxy
    coef, keep, rms_m = _irls_quadric(dxy, near[:, 2], reject_m=reject_m)
    hess = np.array([[2.0 * coef[3], coef[4]], [coef[4], 2.0 * coef[5]]], dtype=float)
    eigs = np.linalg.eigvalsh(hess)
    dx, dy = 0.0, 0.0
    if eigs[1] < -1.0:  # strictly concave downward (convex dome peak)
        step = -np.linalg.solve(hess, np.array([coef[1], coef[2]], dtype=float))
        norm = float(np.linalg.norm(step))
        cap = patch_radius_m * 0.6
        if norm > cap:
            step = step * (cap / norm)
        dx, dy = float(step[0]), float(step[1])
    apex_z = float(coef[0] + coef[1] * dx + coef[2] * dy + coef[3] * dx * dx + coef[4] * dx * dy + coef[5] * dy * dy)
    gx = float(coef[1] + 2.0 * coef[3] * dx + coef[4] * dy)
    gy = float(coef[2] + coef[4] * dx + 2.0 * coef[5] * dy)
    normal = np.array([-gx, -gy, 1.0], dtype=float)
    normal /= np.linalg.norm(normal)
    apex = np.array([cxy[0] + dx, cxy[1] + dy, apex_z], dtype=float)
    radii_m = tuple(round(1.0 / max(abs(float(e)), 1e-3), 4) for e in sorted(eigs))
    stats = {
        "n_inliers": int(keep.sum()),
        "n_total": int(len(near)),
        "rms_mm": round(rms_m * 1e3, 3),
        "apex_mm": [round(float(v) * 1e3, 2) for v in apex],
        "normal": [round(float(v), 4) for v in normal],
        "tilt_deg": round(math.degrees(math.acos(float(np.clip(normal[2], -1.0, 1.0)))), 2),
        "radii_mm": [round(r * 1e3, 1) for r in radii_m],
    }
    return _frame_from_point_normal(apex, normal, ref_x=ref_x), stats


def measured_patch_surface(
    points_base: np.ndarray,
    base_from_page: np.ndarray,
    *,
    radius_m: float = 0.030,
    reject_m: float = 0.0025,
    max_points: int = 3000,
) -> tuple[surface.PageSurface, dict]:
    """Fit a real `PageSurface` B-spline (with analytical normals) from measured 3D scalp points."""
    pts = np.asarray(points_base, dtype=float).reshape(-1, 3)
    page = np.asarray(base_from_page, dtype=float)
    page_from_base = np.linalg.inv(page)
    local = pts @ page_from_base[:3, :3].T + page_from_base[:3, 3]
    margin = radius_m * 1.35
    near = local[(np.linalg.norm(local[:, :2], axis=1) <= margin) & (np.abs(local[:, 2]) <= 0.035)]
    if len(near) < 20:
        raise ValueError(f"too few measured points in patch ({len(near)})")
    if len(near) > max_points:
        rng = np.random.default_rng(0)
        near = near[rng.choice(len(near), max_points, replace=False)]
    _, keep, quad_rms_m = _irls_quadric(near[:, :2], near[:, 2], reject_m=reject_m)
    inliers = near[keep]
    ext = radius_m * 1.05
    hf = surface.fit_height(inliers, extent=(-ext, -ext, ext, ext))
    surf = surface.PageSurface(page, hf, surface.unfold(hf))
    pred_z = hf(inliers[:, :2])
    spline_rms_m = float(np.sqrt(np.mean((inliers[:, 2] - pred_z) ** 2)))
    _, center_ns = surf.lift(np.zeros((1, 2)))
    center_n = center_ns[0]
    stats = {
        "n_inliers": int(len(inliers)),
        "n_rejected": int(len(near) - len(inliers)),
        "quadric_rms_mm": round(quad_rms_m * 1e3, 3),
        "spline_rms_mm": round(spline_rms_m * 1e3, 3),
        "center_z_mm": round(float(hf(np.zeros((1, 2)))[0]) * 1e3, 3),
        "center_normal": [round(float(v), 4) for v in center_n],
    }
    return surf, stats


def measured_flank_frame(
    points_base: np.ndarray,
    crown_frame: np.ndarray,
    offset_xy_m: tuple[float, float],
    *,
    patch_radius_m: float = 0.035,
    reject_m: float = 0.0025,
) -> tuple[np.ndarray, dict]:
    """Fit a real tilted flank tangent frame at `offset_xy_m` in `crown_frame` from measured 3D scalp points."""
    pts = np.asarray(points_base, dtype=float).reshape(-1, 3)
    crown = np.asarray(crown_frame, dtype=float)
    crown_from_base = np.linalg.inv(crown)
    local = pts @ crown_from_base[:3, :3].T + crown_from_base[:3, 3]
    ox, oy = float(offset_xy_m[0]), float(offset_xy_m[1])
    dxy = local[:, :2] - np.array([ox, oy], dtype=float)
    near = local[(np.linalg.norm(dxy, axis=1) <= patch_radius_m) & (local[:, 2] >= -0.12) & (local[:, 2] <= 0.04)]
    if len(near) < 20:
        raise ValueError(f"too few flank points near ({ox * 1e3:.1f}, {oy * 1e3:.1f}) mm ({len(near)})")
    coef, keep, rms_m = _irls_quadric(near[:, :2] - np.array([ox, oy]), near[:, 2], reject_m=reject_m)
    pt_local = np.array([ox, oy, float(coef[0])], dtype=float)
    n_local = np.array([-float(coef[1]), -float(coef[2]), 1.0], dtype=float)
    n_local /= np.linalg.norm(n_local)
    pt_base = crown[:3, :3] @ pt_local + crown[:3, 3]
    n_base = crown[:3, :3] @ n_local
    tilt_deg = math.degrees(math.acos(float(np.clip(np.dot(n_base, crown[:3, 2]), -1.0, 1.0))))
    stats = {
        "n_inliers": int(keep.sum()),
        "n_total": int(len(near)),
        "rms_mm": round(rms_m * 1e3, 3),
        "point_mm": [round(float(v) * 1e3, 2) for v in pt_base],
        "normal": [round(float(v), 4) for v in n_base],
        "tilt_deg": round(tilt_deg, 2),
    }
    return _frame_from_point_normal(pt_base, n_base, ref_x=crown[:3, 0]), stats


def _small_tilt_matrix(rx: float, ry: float) -> np.ndarray:
    """Rodrigues rotation for a small tilt vector (rx, ry, 0) rad in the page frame."""
    ang = math.hypot(rx, ry)
    if ang < 1e-9:
        return np.eye(3, dtype=float)
    kx, ky = rx / ang, ry / ang
    skew = np.array([[0.0, 0.0, ky], [0.0, 0.0, -kx], [-ky, kx, 0.0]], dtype=float)
    return np.eye(3, dtype=float) + math.sin(ang) * skew + (1.0 - math.cos(ang)) * (skew @ skew)


def refine_surface_ztilt(
    surf: surface.PageSurface,
    probe_points_base: np.ndarray,
    measured_dz_m: np.ndarray,
    *,
    max_offset_m: float = 0.006,
    max_tilt_deg: float = 4.0,
) -> tuple[surface.PageSurface, dict]:
    """Apply a clamped Z-offset (1-2 probes) or linear Z+tilt (3+ probes) correction to a measured PageSurface.

    `measured_dz_m[i]` is `(surface_z_measured - surface_z_predicted)` along `surf.base[:3, 2]` at
    `probe_points_base[i]` (positive raises the surface toward the probe). Preserves the B-spline's smooth
    curvature while removing overhead depth Z bias and linear tilt warp via close-range wrist readings.
    """
    pts = np.asarray(probe_points_base, dtype=float).reshape(-1, 3)
    dz = np.asarray(measured_dz_m, dtype=float).reshape(-1)
    if len(pts) == 0 or len(pts) != len(dz):
        raise ValueError("probe_points_base and measured_dz_m must be non-empty and match in length")
    page = np.asarray(surf.base, dtype=float)
    page_from_base = np.linalg.inv(page)
    uv = (pts @ page_from_base[:3, :3].T + page_from_base[:3, 3])[:, :2]
    cu = cv = 0.0
    if len(pts) >= 3:
        spread = float(np.linalg.svd(uv - uv.mean(axis=0), compute_uv=False)[-1])
        if spread >= 0.005:
            coef, *_ = np.linalg.lstsq(np.column_stack([np.ones(len(uv)), uv[:, 0], uv[:, 1]]), dz, rcond=None)
            c0, cu, cv = float(coef[0]), float(coef[1]), float(coef[2])
        else:
            c0 = float(np.median(dz))
    else:
        c0 = float(np.median(dz))
    c0 = float(np.clip(c0, -max_offset_m, max_offset_m))
    slope = math.hypot(cu, cv)
    max_slope = math.tan(math.radians(max_tilt_deg))
    if slope > max_slope > 0.0:
        cu *= max_slope / slope
        cv *= max_slope / slope
    # Plane dz = c0 + cu*u + cv*v turns +z normal to (-cu, -cv, 1) -> rotation vector (-cv, +cu, 0)
    rot_local = _small_tilt_matrix(-cv, cu)
    delta = np.eye(4, dtype=float)
    delta[:3, :3] = rot_local
    delta[:3, 3] = [0.0, 0.0, c0]
    refined = surf.moved(page @ delta)
    resid_before_mm = float(np.sqrt(np.mean(dz ** 2))) * 1e3
    pred = c0 + cu * uv[:, 0] + cv * uv[:, 1]
    resid_after_mm = float(np.sqrt(np.mean((dz - pred) ** 2))) * 1e3
    stats = {
        "n_probes": int(len(pts)),
        "dz_mm": round(c0 * 1e3, 3),
        "tilt_deg": round(math.degrees(math.atan(math.hypot(cu, cv))), 2),
        "rms_before_mm": round(resid_before_mm, 3),
        "rms_after_mm": round(resid_after_mm, 3),
    }
    return refined, stats
