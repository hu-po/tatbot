"""A tool whose tip is a tube's end, on the station probe's ball: where each touch starts, and what a contact says.

A tool the station can probe ends in a halo (its datasheet's `calibration.face_kind: halo`).
On a needle cartridge, the halo is the tube's end around the needles' exit.
The probe contacts the wall:

- **side**: the tool moves across its own axis until the wall's side meets the ball. The ball's centre is then
  `side_radius` from the axis (the wall's radius + the ball's, less the trigger's bias). Opposed pairs cancel
  the bias; together the sides fix the axis.
- **search**: a side touch low enough that the stylus stands in the tool's way whatever the ball's height,
  from starts far enough out that no ball within the prior's error lies under them. It meets the ball, the
  shaft or the cone with the wall or whatever stands above it, so it centres the stylus and goes to no fit.
- **edge pass**: a side pass at a given end height either meets the stylus (the ball's top is above the end)
  or passes over it. A few passes bracket the ball's top without ever lowering the tool onto anything.

The hazard is a hole wider than the ball. A side pass whose end plane stands just under the ball's top meets it
on the ring's edge, pushing the stylus down its axis where the trigger force is highest, and may ride over it into
the hole: edge passes stop with the ball still under the ring, and a side touch is only planned where the ball's
equator is on the wall. A cartridge's bore is narrower than the ball, which cannot enter it (`Halo.hole_takes_ball`).

The rest of the tool, its envelope (the datasheet's profile, never inside the wall), is what must stay clear of the
station's other parts (`meets`). Poses are 4x4 <arm>/base_link <- tcp (the tcp is the halo end plane's centre; +z
along the tool). Pure numpy.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation
from tatbot_contracts.convex_calibration import BALL_RADIUS_M as BALL_RADIUS_M
from tatbot_description.transforms import rpy_matrix

KEEP_OUT_CAP_M = 0.0025   # the original lateral overtravel checked on every touch route
ENVELOPE_CHECKED_M = 0.120   # axial length sampled from the tool end when checking station clearance. On merged
                             # palette v9 the highest modelled palette keep-out is the camera-mount post, 23 mm above
                             # the probe-ball centre in the palette frame


class Enveloped:
    """A tool's outside: its `envelope` ((h, r), ...), or `wall_radius_m` all the way where it has none."""

    def radius_at(self, h):
        """The outside radius h up the axis from the tool's end (a number or an array)."""
        return np.interp(h, *zip(*(self.envelope or ((0.0, self.wall_radius_m),)), strict=True))

    def widest_m(self, up_to_m: float) -> float:
        """The widest outside radius from the tool's end up to up_to_m."""
        return float(np.max(self.radius_at(np.linspace(0.0, up_to_m, int(up_to_m / 0.0005) + 2))))


@dataclass(frozen=True)
class Halo(Enveloped):
    """A rigid tube's end: its sides, with the axial reference on its ring. Metres."""
    wall_radius_m: float    # calibration.wall_radius_m: the ring's outside, where side touches meet the ball
    hole_radius_m: float    # calibration.face_radius_m: the hole inside the ring
    rim_radius_m: float     # calibration.rim_touch_radius_m: an edge pass over a bore stops with the ball under it
    side_height_m: float    # calibration.side_touch_height_m: a side touch meets the ball this far up the wall
    envelope: tuple = ()    # ((h, r), ...): the tool's outside radius r, h up the axis from the end plane
    # An edge pass over the ball can trip the probe. A needle cartridge's (accuracy_profile needle-tube) never has:
    # 0 of 41 passes over 9 runs of the 3RL and 11RL, 2026-10-05..12; its floating needles graze the ball without
    # the force the probe trips at (seen by the operator, 2026-10-12).
    edges_trip: bool = True

    @classmethod
    def from_datasheet(cls, calibration: dict, profile=()) -> Halo:
        """The halo a datasheet's `calibration:` block declares, with its body `profile` ((z, r), ..., the tip
        last) as the envelope; ValueError when it declares none, or a dimension is missing or out of order (the
        hole inside the ring's middle, inside its outside)."""
        if calibration.get("face_kind") != "halo":
            raise ValueError(f"calibration.face_kind is {calibration.get('face_kind')!r}, not halo")
        fields = ("wall_radius_m", "face_radius_m", "rim_touch_radius_m", "side_touch_height_m")
        missing = [name for name in fields if calibration.get(name) is None]
        if missing:
            raise ValueError("the halo lacks " + ", ".join(f"calibration.{name}" for name in missing))
        end = float(profile[-1][0]) if profile else 0.0
        envelope = tuple(sorted((end - float(z), float(r)) for z, r in profile))
        halo = cls(*(float(calibration[name]) for name in fields), envelope,
                   calibration.get("accuracy_profile") != "needle-tube")
        ring = 0.0 <= halo.hole_radius_m < halo.rim_radius_m < halo.wall_radius_m
        if not (ring and halo.side_height_m > 0.0):
            raise ValueError(f"the halo's dimensions are out of order: hole {halo.hole_radius_m}, rim "
                             f"{halo.rim_radius_m}, wall {halo.wall_radius_m}, side height {halo.side_height_m} m")
        return halo

    @property
    def hole_takes_ball(self) -> bool:
        """A hole wider than the ball lets it rise inside, clear of the ring."""
        return self.hole_radius_m > BALL_RADIUS_M

    def radius_at(self, h):
        """The tool's outside radius h up the axis from the end plane: its envelope, never inside the wall."""
        return np.maximum(super().radius_at(h), self.wall_radius_m)


@dataclass(frozen=True)
class TouchPlan:
    kind: str                 # side | search | edge
    label: str                # e.g. "+d", "edge 74.0"
    start: np.ndarray         # tcp start pose (4x4, base)
    direction: np.ndarray     # unit, base
    prior_m: float            # the expected contact this far along the direction

    def travel_m(self, motion: dict, extra_m: float = 0.) -> float:
        """Actual guarded distance, including the retry, as in Executor.touch_single."""
        from tatbot_motion import probe_travel_m

        return min(float(motion["touch"]["max_travel_m"]),
                   probe_travel_m(self.direction, self.prior_m + extra_m, motion))

    def envelope_m(self, motion: dict, extra_m: float = 0.) -> float:
        """Screen at least the historic keep-out margin even when the executor stops sooner."""
        return max(self.travel_m(motion, extra_m), self.prior_m + extra_m + KEEP_OUT_CAP_M)


def tool_pose(position, yaw_rad: float, tilt_rad: float = 0.0, tilt_axis_rad: float = 0.0) -> np.ndarray:
    """A tcp pose pointing down (+z toward the table), turned yaw_rad about the vertical and then tilted tilt_rad
    about the horizontal axis at tilt_axis_rad."""
    out = rpy_matrix(position, [np.pi, 0.0, yaw_rad])
    axis = np.array([np.cos(tilt_axis_rad), np.sin(tilt_axis_rad), 0.0])
    out[:3, :3] = Rotation.from_rotvec(tilt_rad * axis).as_matrix() @ out[:3, :3]
    return out


def _across(axis: np.ndarray, heading: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Two unit directions across the tool axis: `heading` made perpendicular to it, and their cross."""
    d = heading - (heading @ axis) * axis
    d /= np.linalg.norm(d)
    return d, np.cross(axis, d)


UPRIGHT = (0.0, 0.0, 1.0)
LIFT_MARGIN_M = 0.002


def drift_m(direction: np.ndarray, height_m: float, up=UPRIGHT) -> float:
    """How far along a side touch's direction, toward the stylus, the tool drifts as it rises along `up` (the real
    vertical, where the station leans from it) until its end, `height_m` under the ball's centre, is over the ball."""
    return max(0.0, float(np.asarray(up) @ direction)) / float(up[2]) * (height_m + BALL_RADIUS_M + LIFT_MARGIN_M)


def side_touches(ball: np.ndarray, rotation: np.ndarray, heading: np.ndarray, halo: Halo, side_radius_m: float,
                 standoff_m: float = 0.010, height_m: float | None = None, kind: str = "side",
                 up=UPRIGHT) -> list[TouchPlan]:
    """Four side touches (+-d, +-p across the axis) with the ball `height_m` up the wall from its end: each starts
    standoff_m short of the expected contact, and farther by what the tool drifts toward the stylus as the executor
    lowers it there along the real vertical `up` (drift_m). A "search" touch finds the stylus and goes to no fit."""
    axis = rotation[:, 2]
    h = halo.side_height_m if height_m is None else height_m
    d, p = _across(axis, np.asarray(heading, float))
    plans = []
    for label, u in (("+d", d), ("-d", -d), ("+p", p), ("-p", -p)):
        short = standoff_m + drift_m(u, h, up)
        end = ball + h * axis - (side_radius_m + short) * u   # the end plane's centre at the start
        start = np.eye(4)
        start[:3, :3], start[:3, 3] = rotation, end
        plans.append(TouchPlan(kind, label, start, u, short))
    return plans


def edge_pass(ball_xy_side: TouchPlan, end_height_m: float, prior_m: float | None = None) -> TouchPlan:
    """A side pass with the end plane at a given base height: it meets the stylus when the ball's top is above
    the end, and passes over it otherwise. A shorter `prior_m` stops it where a ball whose top the ring's edge
    rides over (a contact too shallow to trip) is still under the ring, short of the hole."""
    start = ball_xy_side.start.copy()
    start[2, 3] = end_height_m
    return TouchPlan("edge", f"edge {end_height_m * 1000:.1f}", start, ball_xy_side.direction,
                     ball_xy_side.prior_m if prior_m is None else prior_m)


def route(here: np.ndarray, plan: TouchPlan, clearance_m: float, extra_m: float = KEEP_OUT_CAP_M) -> list[np.ndarray]:
    """The end-plane centre's way for a goal: up to the clearance plane (motion.yaml probe.clearance_m) over the
    start, across, down to the start, then the touch's travel to its cap (the executor's station_via and
    plan_touch)."""
    start = plan.start[:3, 3]
    top = max(here[2], start[2] + clearance_m)
    return [here, np.array([here[0], here[1], top]), np.array([start[0], start[1], top]), start,
            start + (plan.prior_m + extra_m) * plan.direction]


def meets(points, axis, zones, halo: Halo, floor_m: float = 0.0, margin_m: float = 0.003):
    """The first station part (station.parts) the tool would meet along the polyline of end-plane centres, or
    None. `axis` is the tool's all the way, or one per leg: a joint move's hundreds of knots are one call. The tool is
    its envelope from the end up ENVELOPE_CHECKED_M along -axis, never narrower than floor_m (a wall the side touches
    measured wider). A post is met by any of the tool over it lower than its top."""
    points = np.asarray(points, float)
    legs = np.diff(points, axis=0)
    axes = np.broadcast_to(np.asarray(axis, float), legs.shape)
    places = np.array([[*centre, r] for _, centre, r, _ in zones], float)
    if not all(np.isfinite(part).all() for part in (points, axes, places, floor_m, margin_m)):
        raise ValueError("the tool's way or a station part has no place")   # every comparison below would pass it
    heights = np.arange(0.0, ENVELOPE_CHECKED_M + 1e-9, 0.0025)
    reach = np.maximum(halo.radius_at(heights), floor_m) + margin_m
    counts = np.maximum(1, (np.linalg.norm(legs, axis=1) / 0.001).astype(int)) + 1   # each leg's samples, both ends in
    leg = np.repeat(np.arange(len(legs)), counts)
    along = (np.arange(len(leg)) - (np.cumsum(counts) - counts)[leg]) / (counts[leg] - 1)
    tool = (points[leg] + along[:, None] * legs[leg])[:, None] - heights[:, None] * axes[leg][:, None]   # (samples, heights, xyz)
    met = []
    for n, (name, centre, r, post) in enumerate(zones):
        off = tool - centre
        near = np.sum(off[..., :2 if post else 3] ** 2, axis=2) < (r + reach) ** 2
        if post:
            near &= off[..., 2] < margin_m
        if near.any():
            met.append((leg[near.any(axis=1).argmax()], n, name))
    return min(met)[2] if met else None
