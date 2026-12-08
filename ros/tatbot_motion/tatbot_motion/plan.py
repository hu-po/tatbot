"""Program operations through control-rate time laws and CLIK to JTC trajectories; ros/README.md §4.4."""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field, replace

import numpy as np

from tatbot_motion import timelaw as tl
from tatbot_motion.clik import Kinematics, PlanError, clik, depth_sensitivity

# Draw feedback PHASE_* (tatbot_interfaces/action/Draw.action); no ROS import here.
PHASE_TRAVEL, PHASE_DESCEND, PHASE_SETTLE, PHASE_DRAW, PHASE_LIFT, PHASE_TOUCH = 2, 3, 4, 5, 6, 7
_GROUP_TRAVEL, _GROUP_DRAW, _GROUP_LIFT = "travel", "draw", "lift"


@dataclass
class Trajectory:
    """One FollowJointTrajectory goal's worth of motion."""

    joint_names: tuple[str, ...]
    t: np.ndarray       # (M,) s from the goal start, strictly increasing from zero
    q: np.ndarray       # (M, n) joints in controller order: radians
    qd: np.ndarray      # (M, n) rad/s (the velocity feed-forward); qd[-1] = 0
    tip: np.ndarray     # (M, 3) planned TCP position in <arm>/base_link, m
    arc_m: np.ndarray   # (M,) arc along the design page polyline, m from its start; NaN when not drawing
    phase: np.ndarray   # (M,) uint8 Draw feedback PHASE_*
    info: dict = field(default_factory=dict)  # duration, model error, peak joint speed, slow-downs, trim
    axis: np.ndarray | None = None    # (M, 3) unit depth axis in the base: the pen's height over the surface grows along it
    dq_dh: np.ndarray | None = None   # (M, n) joints per metre along axis (clik.depth_sensitivity); trim.compose adds a trim

    @property
    def duration_s(self) -> float:
        return float(self.t[-1])


@dataclass
class _Leg:
    p: np.ndarray
    rot: np.ndarray
    pen: bool
    phase: np.ndarray | int
    group: str
    arc: np.ndarray | None = None
    axis: np.ndarray | None = None   # (3,) or (n, 3): the depth axis a trim moves the pen along


def _cfg(motion: dict, *, lift: bool = False):
    """(the control period, the legs' budgets). The gentle stretch is a descent's last approach.final_m, or with
    `lift` a lift's first approach.lift_first_m."""
    dt = 1.0 / float(motion["control_rate_hz"])
    corners, approach = motion["corners"], motion["approach"]
    retime = tl.Retime(corner_accel_m_s2=corners["velocity_change_m_s2"], pen_up_accel_m_s2=corners["pen_up_m_s2"],
                       touchdown_accel_m_s2=corners["touchdown_m_s2"], window_s=tl.FEEDFORWARD_WINDOW_TICKS * dt,
                       ramp_s=corners["s_curve_s"], final_m=approach["lift_first_m" if lift else "final_m"],
                       angular_accel_rad_s2=float(approach["angular_accel_rad_s2"]))
    return dt, retime


def _rows(leg_p, n):
    return np.full(n, leg_p) if np.isscalar(leg_p) else np.asarray(leg_p)


MIN_PEN_UP_ERROR_SCALE = 0.05      # lowest pen-up scale when slowing CLIK tracking lag (20x slower)
MIN_PEN_DOWN_LAG_FACTOR = 0.25     # lowest extra pen-down slowdown factor for tracking lag past joint-speed scaling


def _speed_scales(scales: dict[str, float], speed_scales: dict[str, float],
                  prev_speed: dict[str, tuple[float, int]], group: np.ndarray, over: dict[str, float]) -> bool:
    """Scale down leg groups over their joint-speed cap; halve when on an accel-limited plateau."""
    for g in list(prev_speed):
        if g not in over:
            del prev_speed[g]
    updated = False
    for g in sorted(over):
        r = over[g]
        ticks = int((group == g).sum())
        cur = scales.get(g, 1.0)
        floor = cur * ticks / (0.9 * tl.MAX_TICKS)
        if cur <= floor + 1e-12:
            continue
        prev = prev_speed.get(g)
        plateau = prev is not None and (ticks <= prev[1] or r >= prev[0] * 0.99)
        nxt = max(floor, min(cur * 0.95 / r, cur * 0.5) if plateau else cur * 0.95 / r)
        if nxt < cur - 1e-12:
            scales[g] = nxt
            speed_scales[g] = speed_scales.get(g, 1.0) * (nxt / cur)
            prev_speed[g] = (r, ticks)
            updated = True
    return updated


def _lag_scales(scales: dict[str, float], speed_scales: dict[str, float], prev_lag: dict[str, tuple[float, int]],
                group: np.ndarray, pen: np.ndarray, lag_ratio: np.ndarray) -> bool:
    """Scale down leg groups whose CLIK tracking error exceeds its cap; return True when any group slows."""
    updated = False
    for g in sorted(set(group.tolist())):
        mask = group == g
        ratio = float(lag_ratio[mask].max())
        if ratio <= 1.0:
            continue
        ticks = int(mask.sum())
        cur = scales.get(g, 1.0)
        base_floor = (max(MIN_PEN_UP_ERROR_SCALE, speed_scales.get(g, 1.0) * MIN_PEN_DOWN_LAG_FACTOR)
                      if pen[mask].any() else MIN_PEN_UP_ERROR_SCALE)
        floor = max(base_floor, cur * ticks / (0.9 * tl.MAX_TICKS))
        if cur <= floor + 1e-12:
            continue
        prev = prev_lag.get(g)
        if prev is not None and ticks > prev[1] and ratio >= prev[0] * 0.99:
            continue  # lengthening this group did not lower its tracking lag
        nxt = max(floor, cur * 0.5 if prev is not None and ticks <= prev[1] else cur * 0.90 / ratio)
        if nxt < cur - 1e-12:
            scales[g] = nxt
            prev_lag[g] = (ratio, ticks)
            updated = True
    return updated


def _assemble_legs(seed: np.ndarray, legs: list[_Leg]):
    first = legs[0]
    p = np.concatenate([seed[None, :3, 3]] + [leg.p for leg in legs])
    rot = np.concatenate([seed[None, :3, :3]] + [leg.rot for leg in legs])
    pen = np.concatenate([[False]] + [np.full(len(leg.p), leg.pen) for leg in legs])
    phase = np.concatenate([[_rows(first.phase, 1)[0]]] + [_rows(leg.phase, len(leg.p)) for leg in legs])
    arc = np.concatenate([[first.arc[0] if first.arc is not None else math.nan]]
                         + [leg.arc if leg.arc is not None else np.full(len(leg.p), math.nan) for leg in legs])
    group = np.concatenate([[first.group]] + [np.full(len(leg.p), leg.group) for leg in legs])
    axis = None if any(leg.axis is None for leg in legs) else np.concatenate(
        [np.broadcast_to(first.axis, (len(first.p), 3))[:1]] + [np.broadcast_to(leg.axis, (len(leg.p), 3))
                                                                 for leg in legs])
    return p, rot, pen, phase, arc, group, axis


def _validate_free_yaw_after(free_yaw_after_m: float) -> float:
    after_m = float(free_yaw_after_m)
    if not (math.isfinite(after_m) and after_m >= 0.0):
        raise ValueError(f"free_yaw_after_m must be non-negative and finite, got {free_yaw_after_m!r}")
    return after_m


def _free_yaw_clik_kw(p: np.ndarray, free_yaw: bool, after_m: float) -> dict:
    if not free_yaw:
        return {}
    if after_m <= 0.0:
        return {"free_yaw": True}
    return {"free_yaw": True, "free_yaw_from": int(np.searchsorted(tl.arc_lengths(p), after_m, side="right"))}


def _free_yaw_info(free_yaw: bool, after_m: float) -> dict:
    if not free_yaw:
        return {}
    return {"free_yaw": True, **({"free_yaw_after_m": after_m} if after_m > 0.0 else {})}


def _solve(build, q_seed, kin: Kinematics, motion: dict, *, check=lambda rows: None,
           free_yaw: bool = False, free_yaw_after_m: float = 0.0) -> Trajectory:
    """Solve control-rate legs, slowing groups to their joint and CLIK tracking caps; check before knot resampling."""
    dt, _ = _cfg(motion)
    q_seed = np.asarray(q_seed, float)
    seed = kin.fk(q_seed)
    caps = motion["joint_speed"]
    clik_cfg = motion["clik"]
    max_err = float(clik_cfg["max_model_error_m"])
    max_rot = float(clik_cfg["max_orientation_error_rad"])
    if not (math.isfinite(max_err) and max_err > 0.0 and math.isfinite(max_rot) and max_rot > 0.0):
        raise ValueError("clik max_model_error_m and max_orientation_error_rad must be positive")
    after_m = _validate_free_yaw_after(free_yaw_after_m)
    tries = int(clik_cfg["slowdown_tries"])
    scales: dict[str, float] = {}
    speed_scales: dict[str, float] = {}
    prev_speed: dict[str, tuple[float, int]] = {}
    prev_lag: dict[str, tuple[float, int]] = {}
    speed_tries = lag_tries = 0
    while True:
        p, rot, pen, phase, arc, group, axis = _assemble_legs(seed, build(scales))
        result = clik(kin, q_seed, p, tl.feedforward(p, dt), rot, dt, clik_cfg,
                      **_free_yaw_clik_kw(p, free_yaw, after_m))
        speed = np.abs(result.qd[:, kin.revolute]).max(axis=1)
        ratio = speed / np.where(pen, caps["pen_down_rad_s"], caps["pen_up_rad_s"])
        over = {g: float(ratio[group == g].max()) for g in set(group.tolist()) if ratio[group == g].max() > 1.0}
        if over:
            if speed_tries >= tries or not _speed_scales(scales, speed_scales, prev_speed, group, over):
                raise PlanError(f"joint speed stays over its cap after {speed_tries} slow-downs: {over}")
            speed_tries += 1
            prev_lag.clear()
            continue
        prev_speed.clear()
        worst = float(result.model_error_m.max())
        worst_rot = float(result.orientation_error_rad.max())
        if (worst <= max_err and worst_rot <= max_rot) or lag_tries >= tries:
            break
        lag_ratio = np.maximum(result.model_error_m / max_err, result.orientation_error_rad / max_rot)
        if not _lag_scales(scales, speed_scales, prev_lag, group, pen, lag_ratio):
            break
        lag_tries += 1
    if worst > max_err:
        row = int(np.argmax(result.model_error_m))
        raise PlanError(f"the tip trails its reference by {worst * 1e3:.2f} mm at t={row * dt:.2f} s")
    if worst_rot > max_rot:
        row = int(np.argmax(result.orientation_error_rad))
        raise PlanError(f"the tool axis lags its reference by {worst_rot:.4f} rad at t={row * dt:.2f} s")
    qd = result.qd.copy()
    qd[:-1] = 0.5 * (result.qd[:-1] + result.qd[1:])  # the knot's velocity, not the tick's
    qd[-1] = 0.0
    traj = Trajectory(tuple(kin.joint_names), np.arange(len(p)) * dt, result.q, qd, result.tip, arc,
                      phase.astype(np.uint8), axis=axis)
    traj.info = {"duration_s": traj.duration_s, "samples": len(p), "max_model_error_m": worst,
                 "max_orientation_error_rad": worst_rot,
                 "max_joint_speed_rad_s": float(speed.max()), "slowdowns": dict(scales),
                 "speed_tries": speed_tries, "lag_tries": lag_tries, **_free_yaw_info(free_yaw, after_m)}
    check(result.q)  # specialized envelopes check every control tick before knot resampling
    knots = to_knots(traj, float(motion["knot_rate_hz"]))
    if knots.axis is not None:
        knots.dq_dh = depth_sensitivity(kin, knots.q, knots.axis)
    return knots


# --- legs ----------------------------------------------------------------------------------------

def _travel_legs(p_from, r_from, points, r_to, caps, scale, motion, *, gentle_end, phases):
    """A pen-up leg along `points` (chords scaled), turning in place first when the first chord
    has no length."""
    dt, retime = _cfg(motion)
    approach = motion["approach"]
    omega = float(approach["omega_max_rad_s"]) * scale
    legs = []
    p_from = np.asarray(p_from, float)
    points = [np.asarray(x, float) for x in points]
    caps = [c * scale for c in caps]
    if np.linalg.norm(points[0] - p_from) <= 1e-9 and tl.rotation_angle(r_to @ np.asarray(r_from).T) > 1e-9:
        p, r = tl.line_segment(p_from, p_from, r_from, r_to, caps[0], dt, omega_max=omega)
        legs.append(_Leg(p, r, False, phases[0], _GROUP_TRAVEL))
        r_from = r_to
    polyline = np.stack([p_from, *points])
    if np.linalg.norm(np.diff(polyline, axis=0), axis=1).max() > 1e-9:
        p, r, chord = tl.pen_up_leg(polyline, r_from, r_to, caps, retime, dt, gentle_end=gentle_end, omega_max=omega)
        legs.append(_Leg(p, r, False, np.asarray(phases)[chord], _GROUP_TRAVEL))
    elif not legs:
        p, r = tl.hold_rows(p_from, r_to, 0.1, dt)
        legs.append(_Leg(p, r, False, phases[0], _GROUP_TRAVEL))
    return legs


def _lift_leg(p_from, rot, to, motion, scale, phase=PHASE_LIFT, *, speed_m_s=None, clearance_m=0.0) -> _Leg:
    dt, retime = _cfg(motion, lift=True)
    speed = motion["approach"]["lift_m_s"] if speed_m_s is None else speed_m_s
    retime = replace(retime, final_m=max(0.0, retime.final_m - clearance_m))
    p, r, _ = tl.pen_up_leg(np.stack([p_from, to]), rot, rot, [speed * scale], retime, dt,
                            gentle_start=retime.final_m > 0.0)
    return _Leg(p, r, False, phase, _GROUP_LIFT)


def _pen_rotation(axis, r0) -> np.ndarray:
    """The pen's rotation along `axis` (out of the surface), turned the least from r0; an axis that is the page's
    normal is the flat planner's pen_rotation. The arm's own error moves with the pen's tilt: a tool 8.6 deg over
    read the forearm's skin ~1.1 mm higher, and holds turned 5-23 deg disagreed by 1-3 mm (2026-10-07); held square,
    the pen is in the pose the gauge holds measured the skin in, and up to 14 deg off the skin's normal it reaches
    cos 14 = 97% as deep."""
    r0 = np.asarray(r0)
    return tl.align_rotation(r0[:, 2], -np.asarray(axis, float)) @ r0


def _page_rotation(base_from_page, yaw: float) -> np.ndarray:
    """TCP square to the page with its x axis along the selected direction."""
    c, s = np.cos(yaw), np.sin(yaw)
    return np.asarray(base_from_page)[:3, :3] @ [[c, s, 0.0], [s, -c, 0.0], [0.0, 0.0, -1.0]]


def pen_rotation(base_from_page: np.ndarray, r_ref: np.ndarray) -> np.ndarray:
    """The drawing rotation: tcp +z along -page z (into the paper), spun as little as possible from r_ref
    (pen_path's R = align(n_c -> n) @ R_c on a flat page)."""
    return _pen_rotation(np.asarray(base_from_page)[:3, 2], r_ref)


@dataclass(frozen=True)
class PenLean:
    """How far a curved page's strokes lean the pen off the page's square (page.surface.pen_lean_deg, ros/README.md).

    The pen stands square to the page, the pose the gauge holds measured the skin in, wherever the skin's normal is
    within max_deg of the page's; past that it leans toward the normal only as far as keeps it max_deg off it. So on a
    gently curved skin it never turns, and round a forearm it turns only as much as the skin goes past max_deg. The
    normals it follows are smoothed along the stroke over smooth_m of arc either side first: the fitted field's bumps
    turned the pen back and forth 1-7 deg about the skin's own curve (a silicone half-skin, 2026-11-17).
    max_deg 0 turns the pen to every normal; 90 or more holds it square."""

    max_deg: float = 0.0
    smooth_m: float = 0.0

    def axes(self, normals, square, arc=None) -> np.ndarray:
        """(N, 3) unit pen axes, out of the skin as `normals` (N, 3) are, about the page's normal `square`; `arc`
        (N,), non-decreasing, is the stroke's arc length at each normal, for the smoothing."""
        n = np.atleast_2d(np.asarray(normals, float))
        if self.smooth_m > 0.0 and arc is not None and len(n) > 2:
            n = _smooth_along(n, np.asarray(arc, float), float(self.smooth_m))
        n = n / np.linalg.norm(n, axis=1, keepdims=True)
        square = np.asarray(square, float) / np.linalg.norm(square)
        lean = np.maximum(0.0, np.arccos(np.clip(n @ square, -1.0, 1.0)) - math.radians(float(self.max_deg)))
        out = np.repeat(square[None], len(n), axis=0)
        leaning = lean > 1e-12
        if leaning.any():   # from the square toward each normal by `lean`, in the plane the two span
            toward = n[leaning] - np.outer(n[leaning] @ square, square)
            toward /= np.linalg.norm(toward, axis=1, keepdims=True)
            out[leaning] = np.cos(lean[leaning])[:, None] * square + np.sin(lean[leaning])[:, None] * toward
        return out


TURN_TO_NORMALS = PenLean()   # the planners' default: the pen turned to every normal, as before page.surface.pen_lean_deg


def _smooth_along(v: np.ndarray, arc: np.ndarray, half_m: float) -> np.ndarray:
    """Each row of v as the straight line fitted through the rows within half_m of its arc length gives it there (window
    sums by cumulative sums). A line, not a mean: a skin that keeps curving one way is followed exactly, at a stroke's
    ends too, where a one-sided mean pulled the normal back toward the middle (17 deg of skin read as 14)."""
    def window(x):
        c = np.cumsum(x, axis=0)
        return np.concatenate([np.zeros((1, *c.shape[1:])), c])

    s = arc - arc[0]
    lo = np.searchsorted(arc, arc - half_m, side="left")
    hi = np.searchsorted(arc, arc + half_m, side="right")
    sums = [window(x) for x in (np.ones_like(s), s, s * s)]
    n, s1, s2 = ((c[hi] - c[lo]) for c in sums)
    sv, ssv = ((c[hi] - c[lo]) for c in (window(v), window(s[:, None] * v)))
    t1, t2 = s1 - n * s, s2 - 2.0 * s * s1 + n * s * s   # sums of t and t^2, t the arc from each row's own
    tv = ssv - s[:, None] * sv
    det = n * t2 - t1 * t1
    flat = det <= 1e-18 * np.maximum(n * n, 1.0)
    out = (sv * t2[:, None] - t1[:, None] * tv) / np.where(flat, 1.0, det)[:, None]
    return np.where(flat[:, None], sv / n[:, None], out)


PRESS, RIDE, HOVER = "press", "ride", "hover"


@dataclass(frozen=True)
class PenDown:
    """How the pen-down path meets the touched page (motion.yaml `pen`, ros/README.md 4.4)."""

    mode: str                       # PRESS, RIDE or HOVER
    height_m: float                 # the path over the touched page along its normal; negative presses into it
    settle_s: float                 # the dwell at touchdown before drawing
    stroke_m: float | None = None   # ride: the fitted tool's stroke
    reach_m: float | None = None    # ride, a needle cartridge: how far its needles pass its tube's end at the bottom
    fade_m: float | None = None     # the resource's tool's fade_lift_mm: deposition 0 rides this much higher
    run_machine: bool | None = None # explicit machine override (e.g. hover rehearsal with a powered cartridge)

    @property
    def machine(self) -> bool:
        """The tattoo machine runs while this pen draws."""
        return self.mode == RIDE if self.run_machine is None else bool(self.run_machine)

    def describe(self) -> str:
        where = f"{abs(self.height_m) * 1e3:.2f} mm {'into' if self.height_m < 0 else 'over'} the touched page"
        if self.machine:
            if self.mode == RIDE and self.stroke_m is not None:
                needles = ("" if self.reach_m is None else
                           f", nominal needle depth {(self.reach_m - self.height_m) * 1e3:+.2f} mm at full extension")
                return (f"{self.mode}: the path {where}, {self.height_m / self.stroke_m:.2f} of the "
                        f"{self.stroke_m * 1e3:.1f} mm stroke{needles}, the tattoo machine running")
            return f"{self.mode}: the path {where}, the tattoo machine running"
        return f"{self.mode}: the path {where}, the tattoo machine off"


def pen_down(motion: dict, tool=None, *, run_machine: bool | None = None) -> PenDown:
    """The pen of motion.yaml pen.mode for the fitted `tool` (a tool_spec.ToolSpec; only ride reads it).

    hover: the machine stays off and the path holds pen.hover.height_m over the page, touching nothing: the
    whole drawing pipeline (page, tracking, dips, tool changes) rehearsed without a mark.

    A page touch trips only once the tip is pushed up to the top of its stroke, where it stops, so the
    touched page is where the tip meets the paper there. press: the machine stays off, and the path
    presses pen.press.lift_m into the page while the arm's and mount's give holds the stopped tip on the
    paper. ride: the machine runs, and the path rides pen.ride.fraction of the tool's stroke over the
    page, so the tip meets the paper that far down each stroke. A tip inside its tube at the top of its
    stroke would have the touch meet the tube instead: that tool cannot ride, unless the tube's end is its contact
    reference (a needle cartridge): the gauge then measures the tube's end, the path is that end's height, and the
    needles reach the datasheet's needle_reach_mm past it at the bottom of each stroke. The fraction in use comes from
    motion.yaml pen.ride: tune it on ink."""
    mode = motion["pen"]["mode"]
    cfg = motion["pen"][mode]
    if mode == PRESS:
        return PenDown(PRESS, float(cfg["lift_m"]), float(cfg["settle_s"]))
    if mode == HOVER:
        return PenDown(HOVER, float(cfg["height_m"]), float(cfg["settle_s"]), run_machine=run_machine)
    name = getattr(tool, "tool_id", "the fitted tool")
    raw = getattr(tool, "raw", None) or {}
    tube = (raw.get("calibration") or {}).get("contact_reference") == "tube_end"
    stroke, out = getattr(tool, "stroke_m", None), getattr(tool, "tip_out_at_top_m", None)
    if stroke is None or (out is None and not tube):
        need = "stroke_mm" if tube else "stroke_mm and tip_out_at_top_mm"
        lack = "it" if tube else "one"
        raise ValueError(f"pen.mode ride needs {name}'s {need}, and its datasheet lacks {lack}")
    if not tube and out <= 0.0:
        raise ValueError(f"{name}'s tip sits inside its tube at the top of its stroke: a touch meets the tube, so "
                         "the ride height over the touched page is unknown")
    reach = raw.get("needle_reach_mm") if tube else None
    reach_m = None if reach is None else float(reach) / 1000.0
    lift_m = float(cfg["fraction"]) * stroke
    if tube and raw.get("_measured_needle_reach_mm") is not None and reach_m is not None:
        lift_m = min(lift_m, max(0.0002, reach_m - 0.0015))
    return PenDown(RIDE, lift_m, float(cfg["settle_s"]), stroke, reach_m)


def deposition_lift(op: dict, fade_m: float | None) -> np.ndarray | float:
    """How much higher than the pen's path each of a stroke's points rides: (1 - its deposition) of its tool's fade lift
    (its resource's fade_lift_mm), so a whip's ramp to 0 lifts its mark out; 0 without deposition. Only ever up: a fade
    adds no depth the plan, the trim and its cap did not already allow."""
    if "deposition" not in op:
        return 0.0
    if fade_m is None:
        raise ValueError(f"stroke {op.get('id', '?')} fades, and its tool records no fade_lift_mm")
    return float(fade_m) * (1.0 - np.clip(np.asarray(op["deposition"], float), 0.0, 1.0))


def _interp_vertices(target, source, values):
    """Interpolate along arc. Both grids retain the same repeated input vertices in their original order."""
    out = np.interp(target, source, values)
    repeats = np.flatnonzero(np.diff(target) == 0.0)
    if len(repeats):
        # np.interp selects the last vertex at a tied address. Restore each preceding occurrence.
        offset = repeats - np.searchsorted(target, target[repeats])
        out[repeats] = values[np.searchsorted(source, target[repeats]) + offset]
    return out


def _subdivide_curved(pts: np.ndarray, lift: np.ndarray, at: np.ndarray):
    """Keep all input vertices and insert grid samples strictly between them."""
    arc = tl.arc_lengths(pts)
    grid = np.arange(0.0, arc[-1], SURFACE_STEP_M)
    fine = np.sort(np.r_[arc, np.setdiff1d(grid, arc)])
    return (np.column_stack([_interp_vertices(fine, arc, column) for column in pts.T]),
            _interp_vertices(fine, arc, lift), _interp_vertices(fine, arc, at))


def _design_addresses(points, closed):
    """One original address per corrected input vertex, including the return on a closed design."""
    points = np.asarray(points, float)
    arc = tl.arc_lengths(points)
    if not closed:
        return arc
    closing = np.linalg.norm(points[0] - points[-1])
    return np.r_[arc, arc[-1] + (closing if closing > 1e-9 else 0.)]


def _stroke_samples(op: dict, fade_m: float | None, blend_m: float, *, curved: bool = False, design_arc=None):
    """Return print points, deposition lifts and source-path addresses after closure, blending and subdivision."""
    pts = np.asarray(op["points_m"], float).reshape(-1, 2)
    lift = np.broadcast_to(deposition_lift(op, fade_m), (len(pts),))
    if op.get("closed") and len(pts) > 1 and np.linalg.norm(pts[0] - pts[-1]) > 1e-9:
        pts, lift = np.vstack([pts, pts[:1]]), np.r_[lift, lift[:1]]
    corrected = tl.arc_lengths(pts)
    at = corrected
    if design_arc is not None:
        # Tracking may move each vertex differently. Keep its original address through the same
        # corner cuts and subdivisions as its corrected XY, including an implicit closing chord.
        at = design_arc[:len(pts)]
    if blend_m > 0.0 and len(pts) > 2:
        pts, source = blend_corners(pts, blend_m)
        lift = _interp_vertices(source, corrected, lift)
        at = source if design_arc is None else _interp_vertices(source, corrected, at)
    if curved and len(pts) > 1:
        pts, lift, at = _subdivide_curved(pts, lift, at)
    return pts, lift, at


def _stroke_xy(op: dict, fade_m: float | None, blend_m: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    return _stroke_samples(op, fade_m, blend_m)[:2]


BLEND_TURN_RAD = math.radians(5.0)   # blend_corners leaves a gentler turn alone, and steps its arcs this finely


def blend_corners(points: np.ndarray, radius_m: float) -> tuple[np.ndarray, np.ndarray]:
    """A polyline with each corner cut by an arc of `radius_m` tangent to its two chords, and the arc length along
    the original polyline each returned point stands for (its ends keep theirs). The arc leaves each chord no
    farther than a third of it from the corner, so neighbouring corners keep a straight piece between them, and
    it never passes farther than `radius_m` from the corner it cuts: on short chords and sharp turns the arc is
    smaller. A turn under BLEND_TURN_RAD is left as it is: a curve sampled finely is already round."""
    points = np.asarray(points, float)
    arc = tl.arc_lengths(points)
    _, turn = tl.polyline_turn_angles(points)
    out, at = [points[0]], [0.0]
    for k in range(1, len(points) - 1):
        a, b = points[k] - points[k - 1], points[k + 1] - points[k]
        la, lb, theta = float(np.linalg.norm(a)), float(np.linalg.norm(b)), float(turn[k])
        if theta < BLEND_TURN_RAD or la <= 0.0 or lb <= 0.0:
            out.append(points[k])
            at.append(arc[k])
            continue
        half = 0.5 * theta
        # the tangent length: the radius's, within a third of each chord, the arc's bulge within the radius
        reach = min(radius_m * math.tan(half), la / 3.0, lb / 3.0,
                    radius_m * math.sin(half) / max(1.0 - math.cos(half), 1e-12))
        radius = reach / math.tan(half)
        ua, ub = a / la, b / lb
        start = points[k] - reach * ua
        side = 1.0 if ua[0] * ub[1] - ua[1] * ub[0] > 0.0 else -1.0
        centre = start + side * radius * np.array([-ua[1], ua[0]])
        steps = max(2, int(math.ceil(theta / BLEND_TURN_RAD)))
        angle0 = math.atan2(start[1] - centre[1], start[0] - centre[0])
        for i in range(steps + 1):
            angle = angle0 + side * theta * i / steps
            out.append(centre + radius * np.array([math.cos(angle), math.sin(angle)]))
            at.append(arc[k] - reach + 2.0 * reach * i / steps)
    out.append(points[-1])
    at.append(arc[-1])
    return np.array(out), np.array(at)


def corner_blend_m(op: dict, motion: dict) -> float:
    """The radius a stroke's corners are rounded by: motion.yaml corners.blend_radius_m, no larger than half the
    width the stroke was generated at (its mark); 0, today's sharp corner, without either."""
    radius = float(motion["corners"].get("blend_radius_m", 0.0))
    width = op.get("generation_width_m")
    return min(radius, 0.5 * float(width)) if radius > 0.0 and width else 0.0


def page_points(op: dict, base_from_page: np.ndarray, height_m: float, fade_m: float | None = None,
                blend_m: float = 0.0) -> np.ndarray:
    """(N, 3) stroke polyline in the base: page (x, y) at height_m above z = 0, each point higher by its deposition
    lift (deposition_lift), its corners rounded by `blend_m` (blend_corners)."""
    pts, lift = _stroke_xy(op, fade_m, blend_m)
    return _plane_poly(pts, lift, base_from_page, height_m)


def _plane_poly(pts, lift, base_from_page, height_m):
    local = np.column_stack([pts, float(height_m) + lift, np.ones(len(pts))])
    return (np.asarray(base_from_page, float) @ local.T).T[:, :3]


def _height(tip, base_from_page) -> float:
    return float(base_from_page[:3, 2] @ (np.asarray(tip) - base_from_page[:3, 3]))


def _liftoff(tip, rot, base_from_page, motion, scale) -> list[_Leg]:
    """A straight lift to the standoff when the tip is below it (never drag the pen across the page)."""
    standoff = float(motion["approach"]["standoff_m"])
    height = _height(tip, base_from_page)
    if height >= standoff - 1e-3:
        return []
    return [_lift_leg(tip, rot, tip + (standoff - height) * base_from_page[:3, 2], motion, scale)]


def _page_liftoff(tip, rot, base_from_page, surface, motion, scale) -> list[_Leg]:
    return (_surface_liftoff(tip, rot, surface, motion, scale) if surface is not None
            else _liftoff(tip, rot, base_from_page, motion, scale))


def _surface_clear_waypoints(p_from, p_to, surface, clearance_m: float, step_m: float = 0.005) -> list[np.ndarray]:
    """Waypoints from `p_from` to `p_to` that stay at least `clearance_m` above a convex `surface`.

    Returns `[p_to]` unchanged when `surface` is absent, flat, or already cleared by the straight chord.
    """
    p_from, p_to = np.asarray(p_from, float), np.asarray(p_to, float)
    if surface is None or surface.flat:
        return [p_to]
    length = float(np.linalg.norm(p_to - p_from))
    steps = int(length / step_m)
    if steps < 2:
        return [p_to]
    waypoints = []
    lifted = False
    for k in range(1, steps):
        pt = p_from + (k / steps) * (p_to - p_from)
        height, normal = surface.height_over(pt)
        if height < clearance_m:
            pt = pt + (clearance_m - height) * normal
            lifted = True
        waypoints.append(pt)
    return [*waypoints, p_to] if lifted else [p_to]


def _approach_legs(tip0, r0, start, r_pen, normal, liftoff, motion, scales, settle_s, *, surface=None) -> list[_Leg]:
    """Lift off if low (`liftoff`), travel to the standoff above `start`, descend (the last final_m gently), settle."""
    dt, _ = _cfg(motion)
    approach = motion["approach"]
    p_from = liftoff[-1].p[-1] if liftoff else tip0
    standoff = float(approach["standoff_m"])
    travel_pts = _surface_clear_waypoints(p_from, start + standoff * normal, surface, standoff)
    points = [*travel_pts, start + approach["final_m"] * normal, start]
    caps = [*([motion["tip_speed"]["pen_up_max_m_s"]] * len(travel_pts)),
            approach["descend_m_s"], approach["final_m_s"]]
    phases = [*([PHASE_TRAVEL] * len(travel_pts)), PHASE_DESCEND, PHASE_DESCEND]
    legs = liftoff + _travel_legs(p_from, r0, points, r_pen, caps,
                                  scales.get(_GROUP_TRAVEL, 1.0), motion, gentle_end=True,
                                  phases=phases)
    p, r = tl.hold_rows(start, r_pen, settle_s, dt)
    return legs + [_Leg(p, r, False, PHASE_SETTLE, _GROUP_TRAVEL)]


def _stop_ease_s(length: float, cruise: float, motion: dict) -> float:
    """The quintic ease of a stroke end that stops on the skin: draw.ease_s, a short stroke's shrunk."""
    draw = motion["draw"]
    return max(float(draw["min_ease_s"]),
               min(float(draw["ease_s"]), float(draw["short_ease_fraction"]) * length / cruise))


def drawing_time_law(poly, cruise, motion, *, rotations=None, omega_max=None):
    """Shared drawing profile for the planner and offline duration estimates (no IK)."""
    dt, retime = _cfg(motion)
    ease = _stop_ease_s(tl.polyline_length(poly), cruise, motion)
    return tl.corner_time_law(poly, cruise, ease, dt, retime, rotations=rotations, omega_max=omega_max)


# --- stroke ends (motion.yaml draw.ends) ---------------------------------------------------------
STOP, FLY = "stop", "fly"


@dataclass(frozen=True)
class Fly:
    """motion.yaml draw.fly: how a stroke end is drawn moving (draw.ends: fly)."""

    band_m: float     # the needle can mark while the pen is within this of its pen-down path
    clear_m: float    # the pen starts and stops moving sideways this far over that band
    glide_m: float    # along the stroke's line, the distance over which the pen comes down from there (and goes up)
    inset_m: float    # how far inside the stroke's end the pen reaches (and leaves) its pen-down path
    ease_s: float     # the quintic ease from rest to the draw speed, in the air

    @property
    def height_m(self) -> float:
        """How far over its pen-down path the pen starts and stops moving sideways."""
        return self.band_m + self.clear_m


def stroke_ends(motion: dict) -> Fly | None:
    """The moving stroke ends of motion.yaml draw.ends: fly, or None for stop (a stroke without the key stops)."""
    draw = motion["draw"]
    mode = draw.get("ends", STOP)
    if mode == STOP:
        return None
    if mode != FLY:
        raise ValueError(f"draw.ends must be {STOP} or {FLY}, got {mode!r}")
    return Fly(**{key: float(draw["fly"][key]) for key in ("band_m", "clear_m", "glide_m", "inset_m", "ease_s")})


def _end_tangent(poly: np.ndarray, *, first: bool) -> np.ndarray:
    """The unit direction of a polyline's first (or last) chord that has a length."""
    seg = np.diff(np.asarray(poly, float), axis=0)
    length = np.linalg.norm(seg, axis=1)
    k = np.flatnonzero(length > 0.0)[0 if first else -1]
    return seg[k] / length[k]


def fly_run_m(fly: Fly, cruise: float) -> float:
    """How far outside a flying stroke end the pen starts or stops moving sideways: the ease's distance and the
    glide, less the inset."""
    return 0.5 * cruise * fly.ease_s + fly.glide_m - fly.inset_m


def flying_law(poly, cruise: float, motion: dict, fly: Fly, start: bool, end: bool):
    """The drawing law of a stroke whose `start` and/or `end` is drawn moving: (path, s, lift, s0).

    `path` is the stroke's polyline extended straight along its end tangents by each flying end's run (fly_run_m);
    `s` the arc length along it at each control tick; `lift` the pen's height over its pen-down path there; `s0`
    where the stroke's first point lies on the path. A flying end eases from rest to `cruise` over fly.ease_s
    while the pen is fly.height_m up, then comes down over fly.glide_m (a quintic of distance, level at both
    ends), reaching the path fly.inset_m inside the stroke; the end mirrors it (the stroke is at least as long as
    its flying ends' insets: _fly_ends). An end that stops keeps today's
    ease on the skin (_stop_ease_s) and no lift. Corners slow it as they slow any stroke. No IK."""
    dt, retime = _cfg(motion)
    poly = np.asarray(poly, float)
    length = tl.polyline_length(poly)
    run, inset = fly_run_m(fly, cruise), fly.inset_m
    stop_ease = _stop_ease_s(length, cruise, motion)
    path, s0 = poly, 0.0
    if start:
        path, s0 = np.vstack([poly[0] - run * _end_tangent(poly, first=True), path]), run
    if end:
        path = np.vstack([path, poly[-1] + run * _end_tangent(poly, first=False)])
    _, s, _, _ = tl.corner_time_law(path, cruise, fly.ease_s if start else stop_ease, dt, retime,
                                    fly.ease_s if end else stop_ease)
    lift = np.zeros(len(s))
    if start:
        lift = np.maximum(lift, fly.height_m * (1.0 - tl._quintic(
            np.clip((s - (s0 + inset - fly.glide_m)) / fly.glide_m, 0.0, 1.0))))
    if end:
        lift = np.maximum(lift, fly.height_m * tl._quintic(np.clip((s - (s0 + length - inset)) / fly.glide_m, 0.0, 1.0)))
    return path, s, lift, s0


def _flying_legs(poly, normals, from_arc_m, r_start, cruise, motion, fly: Fly, start: bool, end: bool,
                 axes=None) -> list[_Leg]:
    """The legs of a stroke with flying ends (flying_law): the run in (pen up, PHASE_DESCEND), the stroke's own
    extent (pen down, PHASE_DRAW, its arc) and the run out (PHASE_LIFT), one group so a slow-down slows them
    together. `normals` is the page's normal, or one per point of `poly` on a curved page: the lift is along the
    normal at the nearest point of the stroke. `axes`, one per point on a curved page (PenLean.axes), turn the pen
    to the nearest point's; without them it holds r_start."""
    path, s, lift, s0 = flying_law(poly, cruise, motion, fly, start, end)
    length = tl.polyline_length(poly)
    p, _ = tl.resample_polyline_by_arclength(path, s)
    on = np.clip(s - s0, 0.0, length)
    normals = np.asarray(normals, float)
    n = np.broadcast_to(normals, (len(s), 3)) if normals.ndim == 1 else _along(poly, normals, on)
    p = p + lift[:, None] * n
    rot = (np.stack([tl.align_rotation(r_start[:, 2], -a) @ r_start for a in _along(poly, axes, on)])
           if axes is not None else np.repeat(r_start[None], len(p), axis=0))
    before, after = s < s0 - 1e-9, s > s0 + length + 1e-9
    legs = []
    for rows, pen, phase in ((before, False, PHASE_DESCEND), (~before & ~after, True, PHASE_DRAW),
                             (after, False, PHASE_LIFT)):
        if rows.any():
            leg = _Leg(p[rows], rot[rows], pen, phase, _GROUP_DRAW, arc=float(from_arc_m) + on[rows] if pen else None)
            leg.axis = n[rows]
            legs.append(leg)
    return legs


def _vertical_end(xy, lift):
    """Whether the first moving chord changes only the lift, skipping identical vertices."""
    moving = np.flatnonzero(np.any(xy != xy[0], axis=1) | (lift != lift[0]))
    return bool(len(moving) and np.array_equal(xy[moving[0]], xy[0]))


def _fly_ends(fly: Fly | None, poly, xy, clear_m, cruise: float, *, joined: bool, from_arc_m: float,
              lift_at_end: bool, lift=None) -> tuple[bool, bool, list[str]]:
    """(whether the start flies, whether the end flies, why an end that would fly stops instead).

    A start flies when the pen comes down for it at the stroke's first point: never joined pen-down to the op
    before, nor resumed part-way. An end flies when the pen lifts there: never where the next op continues the
    path. Either stops instead when its run would leave the page's clear area (`clear_m`, its size about the
    page's centre; None: not checked). A dot stops at both ends, including one whose fade only changes its height.
    Both stop on a stroke shorter than the insets of its flying ends: its pen
    would never reach its pen-down path, and would be inside the marking band for longer than the stroke is."""
    if fly is None:
        return False, False, []
    start, end, why = not joined and from_arc_m <= 0.0, bool(lift_at_end), []
    length = tl.polyline_length(poly)
    if (start or end) and (length <= 1e-6 or tl.polyline_length(xy) <= 1e-6):
        return False, False, ["both ends stop: a dot has no line to fly along"]
    if lift is not None:
        if start and _vertical_end(xy, lift):
            start = False
            why.append("the start stops: its first chord changes only the lift")
        if end and _vertical_end(xy[::-1], lift[::-1]):
            end = False
            why.append("the end stops: its last chord changes only the lift")
    if (start or end) and length < fly.inset_m * (start + end):
        return False, False, [f"both ends stop: the stroke is {length * 1e3:.1f} mm, shorter than the "
                              f"{fly.inset_m * (start + end) * 1e3:.1f} mm its flying ends come down and leave over"]
    if clear_m is not None:
        xy = np.asarray(xy, float)
        run = fly_run_m(fly, cruise)
        half = np.asarray(clear_m, float) / 2.0
        if start and np.any(np.abs(xy[0] - run * _end_tangent(xy, first=True)) > half):
            start = False
            why.append(f"the start stops: its {run * 1e3:.1f} mm run-in would leave the page's clear area")
        if end and np.any(np.abs(xy[-1] + run * _end_tangent(xy, first=False)) > half):
            end = False
            why.append(f"the end stops: its {run * 1e3:.1f} mm run-out would leave the page's clear area")
    return start, end, why


def _draw_leg(poly, from_arc_m, r_pen, cruise, motion, *, normals=None, axes=None, omega_max=None) -> _Leg:
    """The stroke at `cruise` with quintic end eases (short strokes shrink theirs) and corner slow-downs; a
    stroke without length is a dot, a pen-down dwell. On a curved page (`normals` and `axes` per vertex), the pen
    turns at every knot to its axis there (PenLean.axes; the least turn from `r_pen`) and each knot's depth axis is
    its normal."""
    dt, _ = _cfg(motion)
    draw = motion["draw"]
    if tl.polyline_length(poly) <= 1e-6:
        p, r = tl.hold_rows(poly[0], r_pen, 2.0 * float(draw["min_ease_s"]), dt)
        leg = _Leg(p, r, True, PHASE_DRAW, _GROUP_DRAW, arc=np.full(len(p), float(from_arc_m)))
        leg.axis = normals if normals is None or normals.ndim == 1 else normals[0]
        return leg

    def rotations_at(directions):
        return np.stack([tl.align_rotation(r_pen[:, 2], -a) @ r_pen for a in directions])

    vertices = rotations_at(axes) if axes is not None else None
    _, s, _, _ = drawing_time_law(poly, cruise, motion, rotations=vertices, omega_max=omega_max)
    p, _ = tl.resample_polyline_by_arclength(poly, s)
    rot = rotations_at(_along(poly, axes, s)) if axes is not None else np.repeat(r_pen[None], len(p), axis=0)
    leg = _Leg(p, rot, True, PHASE_DRAW, _GROUP_DRAW, arc=float(from_arc_m) + s)
    leg.axis = normals if normals is None or normals.ndim == 1 else _along(poly, normals, s)
    return leg


@dataclass(frozen=True)
class _StrokeArc:
    """Corresponding vertices of the complete design and lifted TCP path, before the resume cut."""
    page: np.ndarray
    lifted: np.ndarray | None   # None for an isometry of the unblended design

    @classmethod
    def on_path(cls, page, path, design):
        lifted = tl.arc_lengths(path)
        if design is not None and design[-1] > page[-1]:
            # Tracking already closed the path. Its original return chord maps to the final TCP.
            return cls(np.r_[page, design[-1]], np.r_[lifted, lifted[-1]])
        return cls(page, lifted)

    @staticmethod
    def _map(at, source, target):
        # At a repeated address choose its first vertex: restart a vertical fade at its beginning.
        # Just beyond it the left bracket is its last vertex. Never interpolate across the jump.
        at = np.clip(at, source[0], source[-1])
        right = np.searchsorted(source, at, side="left")
        left = np.maximum(right - 1, 0)
        span = source[right] - source[left]
        fraction = (at - source[left]) / np.where(span > 0, span, 1.0)
        return np.where(at == source[right], target[right], target[left] + fraction * (target[right] - target[left]))

    def lifted_at(self, page_m):
        return page_m if self.lifted is None else self._map(page_m, self.page, self.lifted)

    def page_at(self, lifted_m):
        return lifted_m if self.lifted is None else self._map(lifted_m, self.lifted, self.page)


def trim_page_path(points, page_m, *, design=None):
    """Trim a page polyline at its design address, also when tracking corrected its vertices."""
    if design is not None and page_m > 0.:
        source = _design_addresses(design["points_m"], design.get("closed"))
        page_m = _StrokeArc.on_path(source[:len(points)], points, source).lifted_at(page_m)
    return tl.trim_polyline(points, float(page_m))


def _stroke_path(op, base, surface, pen, blend_m, from_arc_m, lean, design_points_m=None):
    design = None if design_points_m is None else _design_addresses(design_points_m, op.get("closed"))
    uv, lift, source = _stroke_samples(op, pen.fade_m, blend_m, curved=surface is not None, design_arc=design)
    if surface is None:
        full = _plane_poly(uv, lift, base, pen.height_m)
        # A rigid transform preserves length. Keep its rounding out of flat resume cuts and time laws.
        isometry = design is None and blend_m == 0 and np.all(lift == lift[0])
        arc = _StrokeArc(source, None) if isometry else _StrokeArc.on_path(source, full, design)
        return tl.trim_polyline(full, float(arc.lifted_at(from_arc_m))), base[:3, 2], None, arc
    full, normals, axes = _lifted_poly(uv, lift, surface, pen, lean)
    arc = _StrokeArc.on_path(source, full, design)
    return (*_trim_surface(full, normals, axes, float(arc.lifted_at(from_arc_m))), arc)


def _stroke_geometry(op: dict, base_from_page, surface, pen: PenDown, blend_m: float, from_arc_m: float,
                     lean: PenLean, r0: np.ndarray, design_points_m=None):
    """The trimmed path and its orientations, with design and lifted addresses on the untrimmed path."""
    poly, normals, axes, arc = _stroke_path(op, base_from_page, surface, pen, blend_m, from_arc_m, lean, design_points_m)
    if axes is None:
        n0 = n1 = axis = normals
    else:
        n0, n1, axis = normals[0], normals[-1], axes[0]
    return poly, normals, axes, n0, n1, _pen_rotation(axis, r0), arc


def _stroke_legs(tip0, r0, poly, normals, axes, n0, n1, r_pen, *, base, surface, from_arc_m: float,
                 joined: bool, lift_at_end: bool, pen: PenDown, cruise0: float, motion: dict,
                 fly: Fly | None, fly_start: bool, fly_end: bool, scales: dict) -> list[_Leg]:
    """Assemble approach or join, drawing (flying or stopping), and ending lift legs for one stroke."""
    dt, _ = _cfg(motion)
    draw_scale = scales.get(_GROUP_DRAW, 1.0)
    cruise = cruise0 * draw_scale
    start = poly[0]
    down = start - fly_run_m(fly, cruise) * _end_tangent(poly, first=True) + fly.height_m * n0 if fly_start else start
    if not joined:
        liftoff = _page_liftoff(tip0, r0, base, surface, motion, scales.get(_GROUP_LIFT, 1.0))
        legs = _approach_legs(tip0, r0, down, r_pen, n0, liftoff, motion, scales, pen.settle_s, surface=surface)
    elif float(np.linalg.norm(tip0 - start)) > 1e-9:
        p, r = tl.line_segment(tip0, start, r0, r_pen, cruise, dt)
        legs = [_Leg(p, r, True, PHASE_DRAW, _GROUP_DRAW, arc=np.full(len(p), float(from_arc_m)))]
    else:
        legs = []
    for leg in legs:
        if leg.axis is None:
            leg.axis = n0
    if fly_start or fly_end:
        legs += _flying_legs(poly, normals, from_arc_m, r_pen, cruise, motion, fly, fly_start, fly_end, axes)
    else:
        omega = motion["joint_speed"]["pen_down_rad_s"] * draw_scale
        legs.append(_draw_leg(poly, from_arc_m, r_pen, cruise, motion, normals=normals, axes=axes, omega_max=omega))
    if lift_at_end:
        end, r_end = legs[-1].p[-1], legs[-1].rot[-1]
        up = motion["approach"]["standoff_m"] - (fly.height_m if fly_end else 0.0)
        lift = _lift_leg(end, r_end, end + up * n1, motion, scales.get(_GROUP_LIFT, 1.0))
        lift.axis = n1
        legs.append(lift)
    return legs


def check_depth_bound(tip: np.ndarray, *, base_from_page: np.ndarray, surface=None,
                      max_depth_m: float) -> float:
    """Plan-time depth backstop: refuse before motion any planned TCP trajectory whose tip goes
    deeper than ``max_depth_m`` below the page plane or curved ``PageSurface``. Returns the minimum
    planned height (m) over the surface."""
    if max_depth_m < 0.0:
        raise ValueError(f"max_depth_m must be non-negative, got {max_depth_m}")
    pts = np.atleast_2d(np.asarray(tip, float))
    page = np.asarray(base_from_page, float)
    if surface is not None and not surface.flat:
        p_page = (pts - page[:3, 3]) @ page[:3, :3]
        if hasattr(surface, "height"):
            z_surf = np.asarray(surface.height(p_page[:, :2]), float)
            h = np.where(np.isfinite(z_surf), p_page[:, 2] - z_surf, p_page[:, 2])
        else:
            surf_pts, surf_n = surface.lift(p_page[:, :2])
            h = np.einsum("ij,ij->i", pts - np.asarray(surf_pts, float), np.asarray(surf_n, float))
    else:
        h = (pts - page[:3, 3]) @ page[:3, 2]
    min_h = float(np.nanmin(h))
    if min_h < -float(max_depth_m) - 1e-9:
        raise PlanError(f"plan-time depth bound: tip reaches {-min_h * 1e3:.2f} mm below the surface "
                        f"(limit {max_depth_m * 1e3:.2f} mm)")
    return min_h


def _stipple_points(points_m, base_from_page, active_surface, pen, lean, reference):
    """Lift 2D stipple coordinates onto `active_surface` (or flat `base_from_page`) with normals and rotations."""
    uv = np.asarray(points_m, float).reshape(-1, 2)
    if active_surface is not None:
        lifted, normals, axes = _lifted_poly(uv, np.zeros(len(uv), float), active_surface, pen, lean)
    else:
        base = np.asarray(base_from_page, float)
        normal = base[:3, 2]
        normals = np.tile(normal, (len(uv), 1))
        axes = normals
        local = np.column_stack([uv, np.full(len(uv), pen.height_m)])
        lifted = local @ base[:3, :3].T + base[:3, 3]
    rotations = [_pen_rotation(ax, reference) for ax in axes]
    return lifted, normals, rotations


def plan_stipple(
    op: dict,
    *,
    base_from_page: np.ndarray,
    q_seed: np.ndarray,
    kin: Kinematics,
    motion: dict,
    pen: PenDown | None = None,
    surface=None,
    lean: PenLean = TURN_TO_NORMALS,
    lift_at_end: bool = True,
    max_depth_m: float | None = None,
    heading_rad: float | None = None,
) -> Trajectory:
    """Plan a batched `stipple` op: approach first dot, dwell, fast short-hop between dots, lift."""
    curved = surface is not None and not surface.flat
    active_surface = surface if curved else None
    base = None if curved else np.asarray(base_from_page, float)
    pen = pen or pen_down(motion)
    dwell_s = float(op.get("dwell_s", 0.06))
    hop_m = float(op.get("hop_m", 0.003))
    dt, _ = _cfg(motion)
    seed = kin.fk(q_seed)
    tip0, r0 = seed[:3, 3], seed[:3, :3]
    reference = r0 if heading_rad is None else _page_rotation(base_from_page, heading_rad)
    dots, normals, rots = _stipple_points(op["points_m"], base_from_page, active_surface, pen, lean, reference)
    approach = motion["approach"]
    hop_speed = float(approach["descend_m_s"])
    travel_speed = float(motion["tip_speed"]["pen_up_max_m_s"])

    def build(scales):
        liftoff = _page_liftoff(tip0, r0, base, active_surface, motion, scales.get(_GROUP_LIFT, 1.0))
        legs = _approach_legs(tip0, r0, dots[0], rots[0], normals[0], liftoff, motion, scales,
                              pen.settle_s, surface=active_surface)
        t_scale = scales.get(_GROUP_TRAVEL, 1.0)
        for i, (dot, nrm, rot) in enumerate(zip(dots, normals, rots, strict=True)):
            p_hold, r_hold = tl.hold_rows(dot, rot, dwell_s, dt)
            legs.append(_Leg(p_hold, r_hold, True, PHASE_DRAW, _GROUP_DRAW, arc=np.full(len(p_hold), float(i))))
            if i + 1 < len(dots):
                nxt_dot, nxt_nrm, nxt_rot = dots[i + 1], normals[i + 1], rots[i + 1]
                p_up = dot + hop_m * nrm
                p_over = nxt_dot + hop_m * nxt_nrm
                mid_pts = _surface_clear_waypoints(p_up, p_over, active_surface, hop_m)
                # 1) Pure normal pull-out at constant `rot` (zero twist while needle exits scalp)
                legs.append(_lift_leg(dot, rot, p_up, motion, t_scale, PHASE_LIFT, speed_m_s=hop_speed))
                # 2) In-air lateral hop + re-orientation strictly above `hop_m` clearance
                air_pts = [*mid_pts, p_over]
                legs.extend(_travel_legs(p_up, rot, air_pts, nxt_rot, [travel_speed] * len(air_pts), t_scale, motion,
                                         gentle_end=False, phases=[PHASE_TRAVEL] * len(air_pts)))
                # 3) Pure normal plunge at constant `nxt_rot` (zero twist while needle enters next dot)
                legs.append(_lift_leg(p_over, nxt_rot, nxt_dot, motion, t_scale, PHASE_DESCEND, speed_m_s=hop_speed))
        if lift_at_end:
            end_to = dots[-1] + float(approach["standoff_m"]) * normals[-1]
            legs.append(_lift_leg(dots[-1], rots[-1], end_to, motion, scales.get(_GROUP_LIFT, 1.0)))
        return legs

    traj = _solve(build, q_seed, kin, motion)
    limit = (motion.get("safety") or {}).get("max_depth_below_surface_m") if max_depth_m is None else max_depth_m
    if limit is not None:
        traj.info["min_height_m"] = check_depth_bound(
            traj.tip, base_from_page=base_from_page, surface=active_surface, max_depth_m=float(limit))
    traj.info.update(op=op.get("id"), stipple=True, dots=len(dots), dwell_s=dwell_s, hop_m=hop_m,
                     **({"surface": True} if curved else {}))
    return traj


def plan_op(op: dict, *, base_from_page: np.ndarray, q_seed: np.ndarray, kin: Kinematics, motion: dict,
            speed_m_s: float, from_arc_m: float = 0.0, pen_down_at_start: bool = False,
            lift_at_end: bool = True, pen: PenDown | None = None, surface=None, lean: PenLean = TURN_TO_NORMALS,
            clear_m=None, check=None, design_points_m=None, max_depth_m: float | None = None,
            heading_rad: float | None = None) -> Trajectory:
    """A program op from the seed joints (measured joints).

    When tracking corrects the op's vertices, `design_points_m` gives their original page positions.
    Stroke progress is measured along that design. Speeds and end tolerances use the lifted path.

    stroke: travel to the standoff above the start (from `from_arc_m`), descend, settle, draw, lift; a
    caller sets lift_at_end=False only when the following op continues this path. The pen-down path
    rides `pen` (pen_down; None: pen_down(motion), which needs pen.mode press or hover since ride requires a tool). The program `continues` field
    describes the incoming join, never the ending lift. With pen_down_at_start: within dispatch_drift.start_tolerance_m of the start
    (resume_reapproach_m when resuming mid-stroke) it joins the path pen-down and draws; farther, it lifts
    and re-approaches. A tip below the standoff
    lifts straight off the page before any travel.
    `base_from_page` is the touched, trimmed page pose. A curved `surface` (tatbot_motion.surface.PageSurface over
    that page) plans on it instead (`lean`: how far the pen leans off the page's square toward each point's normal,
    PenLean: by default it turns to every normal; its end stands pen.height_m over the skin with its axis through
    the print point, approach and lift follow each end's normal, and each knot's depth axis is its own normal); a
    flat one or None plans on the plane exactly as before.

    With motion.yaml draw.ends: fly the ends where the pen comes down or lifts are drawn moving (flying_law): the
    pen eases to the draw speed in the air behind the stroke's first point, comes down through the marking band
    at that speed, and leaves the same way. An end joined pen-down to its neighbour, resumed part-way, or whose
    run would leave the page's clear area (`clear_m`, the page's clear size) stops as it does today; and when
    the flying plan cannot be made at all (PlanError: reach, a joint cap, or `check`, which is given the flying
    plan's joints at every control tick and raises PlanError for a way it refuses, the collision guard's) the
    stroke is planned with stopping ends, exactly today's plan. info["ends"] says what each end does and why."""
    kind = op.get("op", "stroke")
    if kind == "stipple":
        return plan_stipple(op, base_from_page=base_from_page, q_seed=q_seed, kin=kin, motion=motion,
                            pen=pen, surface=surface, lean=lean, lift_at_end=lift_at_end,
                            max_depth_m=max_depth_m, heading_rad=heading_rad)
    if kind != "stroke":
        raise NotImplementedError(f"op {kind!r}: plan_op plans strokes and stipple ops; tatbot_motion.dip plans a dip")
    curved = surface is not None and not surface.flat
    active_surface = surface if curved else None
    base = None if curved else np.asarray(base_from_page, float)
    pen = pen or pen_down(motion)
    seed = kin.fk(q_seed)
    tip0, r0 = seed[:3, 3], seed[:3, :3]
    reference = r0 if heading_rad is None else _page_rotation(base_from_page, heading_rad)
    blend = corner_blend_m(op, motion)
    poly, normals, axes, n0, n1, r_pen, arc = _stroke_geometry(
        op, base, active_surface, pen, blend, from_arc_m, lean, reference, design_points_m)
    joined = pen_down_at_start and _joined(tip0, poly[0], motion, from_arc_m)
    cruise0 = min(float(speed_m_s), float(motion["tip_speed"]["pen_down_max_m_s"]))
    fly = stroke_ends(motion)
    xy, lift = _stroke_xy(op, pen.fade_m, blend)
    fly_start, fly_end, why = _fly_ends(fly, poly, xy, clear_m, cruise0, joined=joined, from_arc_m=from_arc_m,
                                        lift_at_end=lift_at_end, lift=lift)

    lifted_start = float(arc.lifted_at(from_arc_m))

    def build(scales, fly_start=fly_start, fly_end=fly_end):
        return _stroke_legs(tip0, r0, poly, normals, axes, n0, n1, r_pen, base=base, surface=active_surface,
                            from_arc_m=lifted_start, joined=joined, lift_at_end=lift_at_end, pen=pen, cruise0=cruise0,
                            motion=motion, fly=fly, fly_start=fly_start, fly_end=fly_end, scales=scales)

    traj, ends = _solve_ends(build, q_seed, kin, motion, fly, fly_start, fly_end, why, check)
    limit = (motion.get("safety") or {}).get("max_depth_below_surface_m") if max_depth_m is None else max_depth_m
    if limit is not None:
        traj.info["min_height_m"] = check_depth_bound(
            traj.tip, base_from_page=base_from_page, surface=active_surface, max_depth_m=float(limit))
    if arc.lifted is not None:
        drawn = np.isfinite(traj.arc_m)
        near_end = np.flatnonzero(drawn & (traj.arc_m >= arc.lifted[-1] - motion["resume_reapproach_m"]))
        # The physical tolerance may begin part-way through a vertical fade at one page address.
        traj.info["finish_knot"] = int(near_end[0]) if len(near_end) else len(traj.t)
        traj.arc_m[drawn] = arc.page_at(traj.arc_m[drawn])
    traj.info.update(op=op.get("id"), from_arc_m=float(from_arc_m), stroke_m=tl.polyline_length(poly), joined=joined,
                     point_arc_m=tl.arc_lengths(op["points_m"] if design_points_m is None else design_points_m).tolist(),
                     **({"surface": True} if curved else {}), **ends)
    return traj


def _solve_ends(build, q_seed, kin, motion, fly, fly_start: bool, fly_end: bool, why: list[str], check):
    """_solve a stroke whose `build` takes (scales, fly_start, fly_end): with flying ends when it can be planned and
    `check` lets it by, else with stopping ones (today's plan, which `check` is not asked about), and info's `ends`
    entry ({} without draw.ends: fly, so today's plans keep their info)."""
    if fly_start or fly_end:
        try:
            traj = _solve(lambda scales: build(scales, fly_start, fly_end), q_seed, kin, motion,
                          check=check or (lambda rows: None))
            return traj, {"ends": {"start": FLY if fly_start else STOP, "end": FLY if fly_end else STOP, "why": why}}
        except PlanError as error:
            why = [*why, f"both ends stop: the flying plan was refused ({error})"]
    traj = _solve(lambda scales: build(scales, False, False), q_seed, kin, motion)
    return traj, ({} if fly is None else {"ends": {"start": STOP, "end": STOP, "why": why}})


def _joined(tip, start, motion: dict, from_arc_m: float) -> bool:
    tol = motion["resume_reapproach_m"] if from_arc_m > 0.0 else motion["dispatch_drift"]["start_tolerance_m"]
    return float(np.linalg.norm(np.asarray(tip, float) - start)) <= float(tol)


# Whether plan_op, pen down at the start, joins the stroke's path where `tip` (base) stands: its start from from_arc_m
# within dispatch_drift.start_tolerance_m (resume_reapproach_m resuming mid-stroke). Else it lifts and re-approaches: a
# descent, which a caller measuring the skin first must measure before.
def joins(op: dict, tip, *, base_from_page, motion: dict, from_arc_m: float = 0.0, pen=None, surface=None,
          lean: PenLean = TURN_TO_NORMALS, design_points_m=None) -> bool:
    pen = pen or pen_down(motion)
    blend = corner_blend_m(op, motion)
    active = surface if surface is not None and not surface.flat else None
    start = _stroke_path(op, np.asarray(base_from_page), active, pen, blend, from_arc_m, lean, design_points_m)[0][0]
    return _joined(tip, start, motion, from_arc_m)


def plan_travel(*, q_seed: np.ndarray, base_from_tcp: np.ndarray, kin: Kinematics, motion: dict,
                via: list | None = None) -> Trajectory:
    """Pen-up travel to a TCP pose (through the `via` positions when given): one accelerate/cruise/decelerate
    profile under the tip and joint caps, the rotation slerped over the first chord at no more than
    approach.omega_max_rad_s."""
    target = np.asarray(base_from_tcp, float)
    seed = kin.fk(q_seed)
    route = [np.asarray(v, float) for v in (via or [])] + [target[:3, 3]]

    def build(scales):
        return _travel_legs(seed[:3, 3], seed[:3, :3], route, target[:3, :3],
                            [motion["tip_speed"]["pen_up_max_m_s"]] * len(route), scales.get(_GROUP_TRAVEL, 1.0),
                            motion, gentle_end=False, phases=[PHASE_TRAVEL] * len(route))
    return _solve(build, q_seed, kin, motion)


HOP_STEP_M = 0.0005   # a hop's curve is sampled this finely: the corner budget then reads its curvature (at 1 mm the
                      # chords' kinks held a 43 mm hop 6% longer, at 2 mm 60%)


def hop_via(p_from, up_from, p_to, up_to, rise_m: float, step_m: float = HOP_STEP_M) -> list[np.ndarray]:
    """plan_travel's via points for one pen-up move from `p_from` up and over onto `p_to`: a cubic Bezier leaving
    along `up_from` and coming down `up_to` (unit, base), its inner control points `rise_m` out along them, sampled
    every `step_m` or closer, its ends left out. It stays in their hull: never under the chord between the ends, and
    0.75 rise_m over it midway when both point the same way. A lift, a stop at its top and a travel down are three
    goals and two more of the arm's starts and stops; this is one."""
    p0, p3 = np.asarray(p_from, float), np.asarray(p_to, float)
    p1 = p0 + float(rise_m) * np.asarray(up_from, float) / np.linalg.norm(up_from)
    p2 = p3 + float(rise_m) * np.asarray(up_to, float) / np.linalg.norm(up_to)
    longest = max(np.linalg.norm(p1 - p0), np.linalg.norm(p2 - p1), np.linalg.norm(p3 - p2))   # |B'| <= 3 longest
    # A short hop's longest leg is the rise itself, a whole number of steps (touch.lift_m 20 mm: 120): the unit
    # normal's last bit made it 120 or 120.00000000000004, 120 samples or 121, and the simulator's two drivers
    # planned one setup hop a tick apart on it (the parity gate's P1 to P3, 2026-11-08 to 11-12).
    u = np.linspace(0.0, 1.0, max(4, int(math.ceil(3.0 * longest / float(step_m) - 1e-9))) + 1)[1:-1, None]
    w = 1.0 - u
    return list(w ** 3 * p0 + 3.0 * u * w * w * p1 + 3.0 * u * u * w * p2 + u ** 3 * p3)


def plan_hover(op: dict, *, base_from_page: np.ndarray, q_seed: np.ndarray, kin: Kinematics, motion: dict,
               from_arc_m: float = 0.0, pen: PenDown | None = None, surface=None,
               lean: PenLean = TURN_TO_NORMALS, look_m: float = 0.0, design_points_m=None,
               heading_rad: float | None = None) -> Trajectory:
    """Pen-up travel to `look_m` over the standoff above a stroke's start (from `from_arc_m`) with the drawing
    rotation, at rest: where plan_op's approach would turn down to the page, raised by look_m so that a skin risen
    since it was measured is read before the pen goes near it. Constellation tracking stops there to measure, then plans the
    stroke from it. A tip below the standoff lifts straight off the page first. A curved `surface`: on it, along the
    start's normal and PenLean axis."""
    curved = surface is not None and not surface.flat
    active_surface = surface if curved else None
    base = None if curved else np.asarray(base_from_page, float)
    seed = kin.fk(q_seed)
    tip0, r0 = seed[:3, 3], seed[:3, :3]
    reference = r0 if heading_rad is None else _page_rotation(base_from_page, heading_rad)
    pen = pen or pen_down(motion)
    poly, _, _, n0, _, r_pen, _ = _stroke_geometry(op, base, active_surface, pen, corner_blend_m(op, motion),
                                                from_arc_m, lean, reference, design_points_m)
    hover = poly[0] + (float(motion["approach"]["standoff_m"]) + look_m) * n0

    def build(scales):
        legs = _page_liftoff(tip0, r0, base, active_surface, motion, scales.get(_GROUP_LIFT, 1.0))
        p_from = legs[-1].p[-1] if legs else tip0
        hover_clear = float(motion["approach"]["standoff_m"]) + look_m
        travel_pts = _surface_clear_waypoints(p_from, hover, active_surface, hover_clear)
        travel = _travel_legs(p_from, r0, travel_pts, r_pen,
                              [motion["tip_speed"]["pen_up_max_m_s"]] * len(travel_pts),
                              scales.get(_GROUP_TRAVEL, 1.0), motion, gentle_end=False,
                              phases=[PHASE_TRAVEL] * len(travel_pts))
        if curved:
            for leg in travel:
                leg.axis = n0
        return legs + travel

    traj = _solve(build, q_seed, kin, motion)
    traj.info.update(op=op.get("id"), hover=True, **({"surface": True} if curved else {}))
    return traj


def plan_lift(*, q_seed: np.ndarray, direction: np.ndarray, distance_m: float, kin: Kinematics,
              motion: dict, speed_m_s: float | None = None, clearance_m: float = 0.0,
              free_yaw: bool = False, free_yaw_after_m: float = 0.0) -> Trajectory:
    """Straight lift along `direction` (unit, base). Use approach.lift_m_s by default and keep the touchdown
    budget through approach.lift_first_m of withdrawal, including any clearance already measured. With
    `free_yaw=True`, CLIK frees tool-axis yaw (5-DOF task) after `free_yaw_after_m` of lift (keeping the first
    `free_yaw_after_m` strictly 6-DOF so the tip clears the skin without turning)."""
    seed = kin.fk(q_seed)
    d = np.asarray(direction, float) / np.linalg.norm(direction)
    return _solve(lambda scales: [_lift_leg(seed[:3, 3], seed[:3, :3], seed[:3, 3] + distance_m * d, motion,
                                            scales.get(_GROUP_LIFT, 1.0), speed_m_s=speed_m_s,
                                            clearance_m=clearance_m)], q_seed, kin, motion,
                  free_yaw=free_yaw, free_yaw_after_m=free_yaw_after_m)


def plan_touch(*, q_seed: np.ndarray, start_base_from_tcp: np.ndarray, direction: np.ndarray, max_travel_m: float,
               kin: Kinematics, motion: dict, prior_distance_m: float | None = None,
               speed_m_s: float | None = None, via: list | None = None, keep_contact_feed: bool = False) -> Trajectory:
    """Plan a guarded descent along `direction` (unit vector in the base frame).

    Travel to the start through any `via` positions when position differs by more than the start tolerance
    or orientation differs by more than 0.001 rad. Settle, then descend at touch.fast_m_s to touch.slow_above_m
    short of the prior (phase DESCEND). The slow leg uses touch.slow_m_s (or speed_m_s) with the lateral wiggle
    (phase TOUCH), up to max_travel_m in all. Without a prior the slow leg is capped at touch.search_m.

    When keep_contact_feed is set for a station probe, a retry preserves the requested slow-leg feed cap.
    For a tip-lag touch, the session requests guard mode 1 at the first TOUCH knot. The driver waits the
    configured 1.5 s after arming before evaluating the guard. A trip can end the descent early. Reaching the
    travel limit without a trip is a failed touch. For a probe touch the session arms the probe guard before motion."""
    touch = motion["touch"]
    dt, retime = _cfg(motion)
    start = np.asarray(start_base_from_tcp, float)
    d = np.asarray(direction, float) / np.linalg.norm(direction)
    total = float(max_travel_m or touch["max_travel_m"])
    slow = float(speed_m_s or touch["slow_m_s"])
    fast_len = 0.0 if prior_distance_m is None else min(max(0.0, prior_distance_m - touch["slow_above_m"]), total)
    if prior_distance_m is None:
        total = min(total, float(touch["search_m"]))
    lateral = np.array([1.0, 0.0, 0.0]) - d[0] * d
    if np.linalg.norm(lateral) < 0.1:
        lateral = np.array([0.0, 1.0, 0.0]) - d[1] * d
    lateral /= np.linalg.norm(lateral)
    seed = kin.fk(q_seed)
    far = (np.linalg.norm(seed[:3, 3] - start[:3, 3]) > motion["dispatch_drift"]["start_tolerance_m"]
           or tl.rotation_angle(start[:3, :3] @ seed[:3, :3].T) > 1e-3)

    route = [np.asarray(v, float) for v in (via or [])] + [start[:3, 3]]

    def build(scales):
        scale = scales.get(_GROUP_TRAVEL, 1.0)
        legs = []
        if far:
            legs += _travel_legs(seed[:3, 3], seed[:3, :3], route, start[:3, :3],
                                 [motion["tip_speed"]["pen_up_max_m_s"]] * len(route), scale,
                                 motion, gentle_end=False, phases=[PHASE_TRAVEL] * len(route))
        p, r = tl.hold_rows(start[:3, 3], start[:3, :3], touch["settle_s"], dt)
        legs.append(_Leg(p, r, False, PHASE_SETTLE, _GROUP_TRAVEL))
        points = [start[:3, 3]] + ([start[:3, 3] + fast_len * d] if fast_len > 1e-6 else []) + [start[:3, 3] + total * d]
        caps = [touch["fast_m_s"] * scale] if fast_len > 1e-6 else []
        caps.append(slow if keep_contact_feed else slow * scale)
        p, r, chord = tl.pen_up_leg(np.stack(points), start[:3, :3], start[:3, :3], caps, retime, dt)
        phase = np.where(chord == len(caps) - 1, PHASE_TOUCH, PHASE_DESCEND)
        slow_rows = np.flatnonzero(phase == PHASE_TOUCH)
        if len(slow_rows):
            t_rel = (slow_rows - slow_rows[0]) * dt
            span = t_rel[-1]
            fade = 0.25 / float(touch["wiggle_hz"])
            envelope = tl._quintic(np.clip(np.minimum(t_rel, span - t_rel) / fade, 0.0, 1.0))
            p = p.copy()
            p[slow_rows] += (float(touch["wiggle_amplitude_m"]) * envelope
                             * np.sin(2.0 * math.pi * float(touch["wiggle_hz"]) * t_rel))[:, None] * lateral[None, :]
        legs.append(_Leg(p, r, False, phase, _GROUP_TRAVEL))
        return legs

    traj = _solve(build, q_seed, kin, motion)
    traj.info.update(fast_m=fast_len, travel_m=total, lateral=lateral.tolist())
    return traj


def probe_travel_m(direction: np.ndarray, prior_distance_m: float, motion: dict) -> float:
    """A probe touch's whole guarded travel: to the expected contact `prior_distance_m` along `direction` (unit,
    base), then past it no farther than motion.yaml probe.axial_cap_m along the stylus and probe.lateral_cap_m
    across it. The stylus stands along base z: the station sits on the arm's table, a few degrees at most off it."""
    probe = motion["probe"]
    d = np.asarray(direction, float) / np.linalg.norm(direction)
    axial = abs(float(d[2]))
    lateral = math.sqrt(max(0.0, 1.0 - axial * axial))
    caps = [float(probe["axial_cap_m"]) / axial if axial > 1e-9 else math.inf,
            float(probe["lateral_cap_m"]) / lateral if lateral > 1e-9 else math.inf]
    return float(prior_distance_m) + min(caps)


def guard_arm_time_s(traj: Trajectory) -> float | None:
    """When to arm the touch guard: the first PHASE_TOUCH knot's time, or None."""
    rows = np.flatnonzero(traj.phase == PHASE_TOUCH)
    return float(traj.t[rows[0]]) if len(rows) else None


def to_knots(traj: Trajectory, rate_hz: float) -> Trajectory:
    """Resample to FollowJointTrajectory knots at rate_hz (50-100 Hz; JTC interpolates at 400 Hz). The last
    sample is always a knot, at rest."""
    step = 1.0 / float(rate_hz)
    t = np.arange(0.0, traj.t[-1], step)
    if traj.t[-1] - t[-1] > 1e-9:
        t = np.append(t, traj.t[-1])
    else:
        t[-1] = traj.t[-1]
    dt = float(traj.t[1] - traj.t[0]) if len(traj.t) > 1 else 1.0
    nearest = np.clip(np.rint(t / dt).astype(int), 0, len(traj.t) - 1)

    def interp(values):
        return np.stack([np.interp(t, traj.t, values[:, k]) for k in range(values.shape[1])], axis=1)

    qd = interp(traj.qd)
    qd[-1] = 0.0
    axis = None
    if traj.axis is not None:
        axis = interp(traj.axis)
        axis /= np.linalg.norm(axis, axis=1, keepdims=True)
    info = dict(traj.info, knot_rate_hz=float(rate_hz))
    if "finish_knot" in info:
        finish = info["finish_knot"]
        # Keep the first knot at or after the physical finish, including a short final interval.
        info["finish_knot"] = int(np.searchsorted(t, traj.t[finish])) if finish < len(traj.t) else len(t)
    return Trajectory(traj.joint_names, t, interp(traj.q), qd, interp(traj.tip), traj.arc_m[nearest],
                      traj.phase[nearest], info, axis, None if traj.dq_dh is None else interp(traj.dq_dh))


START_BLEND_S = 0.5   # blend_start fades a goal's start offset out over this (a quintic): 2 mm at 7.5 mm/s, 20 mrad at 75 mrad/s


def blend_start(traj: Trajectory, q_from: np.ndarray, kin: Kinematics, blend_s: float = START_BLEND_S) -> Trajectory:
    """`traj` begun from `q_from` rather than its first knot: the offset fades out over its first `blend_s` (no later than
    its end) as a quintic, the knots' velocities with it, and its tip follows. JTC starts a goal from the measured joints
    and closes any gap to the first knot sent, 10 ms in: pen-up goals pre-planned from a stroke's untrimmed end and
    let through by dispatch_drift (pen_up_*: 2 mm, 20 mrad) started up to 2.0 mm off the arm, the reference sweeping it
    at up to 1.6 rad/s (2026-10-20)."""
    delta = np.asarray(q_from, float) - np.asarray(traj.q[0], float)
    t = np.asarray(traj.t, float)
    span = min(float(blend_s), float(t[-1]))
    if span <= 0.0 or not np.any(delta):
        return traj
    u = np.clip(t / span, 0.0, 1.0)
    fade, rate = 1.0 - tl._quintic(u), np.where(u < 1.0, -30.0 * u * u * (1.0 - u) ** 2 / span, 0.0)
    out = copy.copy(traj)
    out.q, out.qd = traj.q + fade[:, None] * delta, traj.qd + rate[:, None] * delta
    out.tip = np.array(traj.tip, float)
    out.tip[fade > 0.0] = [kin.fk(row)[:3, 3] for row in out.q[fade > 0.0]]
    out.info = {**getattr(traj, "info", {}), "start_blend_rad": float(np.abs(delta[kin.revolute]).max())}
    return out


def dispatch_drift(traj: Trajectory, q_measured: np.ndarray, kin: Kinematics, motion: dict,
                   pen_down: bool | None = None) -> dict:
    """How far the measured pose drifted from the plan's first knot: joints (revolute, rad) and tip (m),
    against dispatch_drift pen_down_* / pen_up_* (pen down when the plan starts drawing). ok False = re-plan from q_measured."""
    q = np.asarray(q_measured, float).copy()
    joint = float(np.abs(q[kin.revolute] - traj.q[0, kin.revolute]).max())
    tip = float(np.linalg.norm(kin.fk(q)[:3, 3] - traj.tip[0]))
    if pen_down is None:
        pen_down = int(traj.phase[0]) == PHASE_DRAW
    limits = motion["dispatch_drift"]
    key = "pen_down" if pen_down else "pen_up"
    ok = joint <= float(limits[f"{key}_rad"]) and tip <= float(limits[f"{key}_m"])
    return {"ok": ok, "joint_rad": joint, "tip_m": tip, "pen_down": bool(pen_down)}


# --- a curved page (tatbot_motion.surface): every point its own normal ------------------------------------------
SURFACE_STEP_M = 0.0005   # stroke points are spaced this finely in print mm before they are lifted onto a curve: a
                          # chord across a 20 mm segment on a 40 mm radius sags 1.3 mm under the skin


def surface_points(op: dict, surface, height_m: float, fade_m: float | None = None,
                   blend_m: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """((N, 3) stroke polyline in the base, height_m (and each point's deposition lift) along the surface's normal over
    the print points, (N, 3) unit normals): page_points on a curve, the print's (u, v) through the surface's chart."""
    pts, lift = _surface_uv(op, fade_m, blend_m)
    return surface.lift(pts, float(height_m) + lift)


def _surface_uv(op: dict, fade_m: float | None, blend_m: float) -> tuple[np.ndarray, np.ndarray]:
    """(a stroke's print points every SURFACE_STEP_M of its arc at most, each one's deposition lift)."""
    return _stroke_samples(op, fade_m, blend_m, curved=True)[:2]


def _trim_with(poly: np.ndarray, normals: np.ndarray, from_arc_m: float) -> tuple[np.ndarray, np.ndarray]:
    """tl.trim_polyline with each kept point's normal (the cut point's interpolated)."""
    out = tl.trim_polyline(poly, float(from_arc_m))
    if from_arc_m <= 0.0 or len(poly) <= 1:
        return out, normals
    arc = tl.arc_lengths(poly)
    first = np.array([np.interp(float(from_arc_m), arc, normals[:, k]) for k in range(3)])
    first /= np.linalg.norm(first)
    return out, np.vstack([first, normals[len(poly) - len(out) + 1:]])


def _surface_stroke(op: dict, surface, pen: PenDown, blend_m: float, from_arc_m: float,
                    lean: PenLean) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(polyline, normals, pen axes) of a stroke on a curved page from from_arc_m, trimmed: the pen's axes (lean.axes)
    leaned over the whole stroke first, so a resumed stroke stands the pen as the whole one, and each point pen.height_m
    (and its deposition lift) over the skin along the normal, back up the pen's own axis from its print point."""
    return _stroke_path(op, None, surface, pen, blend_m, from_arc_m, lean)[:3]


def _lifted_poly(uv, lift, surface, pen, lean):
    height = float(pen.height_m) + lift
    skin, normals = surface.lift(uv)
    axes = lean.axes(normals, np.asarray(surface.base, float)[:3, 2], tl.arc_lengths(skin + height[:, None] * normals))
    poly = skin + (height / np.einsum("ij,ij->i", axes, normals))[:, None] * axes
    return poly, normals, axes


def _trim_surface(poly, normals, axes, from_arc_m):
    trimmed, normals = _trim_with(poly, normals, float(from_arc_m))
    return trimmed, normals, _trim_with(poly, axes, float(from_arc_m))[1]


# A pen held square to the page (PenLean) is not along the skin's normal where the skin slopes, and a point lifted along
# the normal then stands beside the pen's axis through its print point: the needle, which travels the pen's axis, meets
# the skin the height times the tangent of that slope from the line. Two hover drawings of one triskele on a curved
# mini mount (2026-11-21) read the tip 0.56 mm (median) off the line at the print's edges from ~8 mm up and 0.90 mm
# from ~14 mm, the same way stroke by stroke (correlation 0.94), 0.2-0.3 mm at its middle, with the camera's reading
# and the arm's own place agreeing to 0.24 mm throughout; at the ride's 1.7 mm and the 15 deg the pen may stand off
# the normal that is 0.46 mm of ink off the line. Up its own axis the pen stands as high over the skin and its axis
# meets the skin on the line; where the pen is along the normal the two are the same point.


def _along(poly: np.ndarray, vectors: np.ndarray, s: np.ndarray) -> np.ndarray:
    """(len(s), 3) unit vectors interpolated at arc lengths s from one per point of poly."""
    arc = tl.arc_lengths(poly)
    v = np.stack([np.interp(s, arc, vectors[:, k]) for k in range(3)], axis=1)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def _surface_liftoff(tip, rot, surface, motion, scale) -> list[_Leg]:
    """_liftoff over a curve: straight along the normal under the tip to the standoff over the surface."""
    standoff = float(motion["approach"]["standoff_m"])
    gap, normal = surface.height_over(tip)
    normal = np.asarray(normal, float)
    if not (np.isfinite(gap) and np.isfinite(normal).all() and np.linalg.norm(normal) > 0.5):
        # no foot under the tip (a steep field's normal search ran off it; the pen back from a dip, 2026-10-21):
        # the whole standoff up the page's normal, away from any skin under it
        gap, normal = 0.0, np.asarray(surface.base[:3, 2], float)
    if gap >= standoff - 1e-3:
        return []
    leg = _lift_leg(tip, rot, np.asarray(tip) + (standoff - gap) * normal, motion, scale)
    leg.axis = normal
    return [leg]
