"""What calibration, the art pipeline and the dose count ask of the planner: pen-up travel, a stroke's time law, its corners."""
from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np

from tatbot_motion import _kernels
from tatbot_motion.clik import Kinematics

STOP, FLY = "stop", "fly"      # motion.yaml draw.ends: how a stroke's ends are drawn
FEEDFORWARD_WINDOW_TICKS = 21  # the planner's velocity average, in control ticks (52 ms at 400 Hz)


@dataclass
class Trajectory:
    """One FollowJointTrajectory goal's worth of motion."""

    joint_names: tuple[str, ...]
    t: np.ndarray       # (M,) s from the goal start, strictly increasing from zero
    q: np.ndarray       # (M, n) joints in controller order: radians
    qd: np.ndarray      # (M, n) rad/s (the velocity feed-forward); qd[-1] = 0
    tip: np.ndarray     # (M, 3) planned TCP position in <arm>/base_link, m
    arc_m: np.ndarray   # (M,) arc along the design page polyline, m from its start; NaN when not drawing
    phase: np.ndarray   # (M,) uint8: the PHASE_* of each knot

    @property
    def duration_s(self) -> float:
        return float(self.t[-1])


def _cfg(motion: dict, *, lift: bool = False):
    """(the control period, the legs' budgets). The gentle stretch is a descent's last approach.final_m, or with
    `lift` a lift's first approach.lift_first_m."""
    dt = 1.0 / float(motion["control_rate_hz"])
    corners, approach = motion["corners"], motion["approach"]
    return dt, _kernels.native.RetimeConfig(
        float(corners["velocity_change_m_s2"]), float(corners["pen_up_m_s2"]), float(corners["touchdown_m_s2"]),
        FEEDFORWARD_WINDOW_TICKS * dt, float(corners["s_curve_s"]),
        float(approach["lift_first_m" if lift else "final_m"]), float(approach["angular_accel_rad_s2"]))


def polyline_length(poly) -> float:
    return float(np.linalg.norm(np.diff(poly, axis=0), axis=1).sum())


def blend_corners(points: np.ndarray, radius_m: float) -> tuple[np.ndarray, np.ndarray]:
    """A polyline with each corner cut by an arc of `radius_m` tangent to its two chords, and the arc length along
    the original polyline each returned point stands for (its ends keep theirs). The arc leaves each chord no
    farther than a third of it from the corner, so neighbouring corners keep a straight piece between them, and
    it never passes farther than `radius_m` from the corner it cuts: on short chords and sharp turns the arc is
    smaller. A turn under five degrees is left as it is: a curve sampled finely is already round."""
    points = np.asarray(points, float)
    out, at = _kernels.native.blend_corners(np.ascontiguousarray(points), float(radius_m))
    return np.asarray(out, float), np.asarray(at, float)


def corner_blend_m(op: dict, motion: dict) -> float:
    """The radius a stroke's corners are rounded by: motion.yaml corners.blend_radius_m, no larger than half the
    width the stroke was generated at (its mark); 0, today's sharp corner, without either."""
    radius = float(motion["corners"].get("blend_radius_m", 0.0))
    return _kernels.native.corner_blend_m(radius, op.get("generation_width_m"))


def _stop_ease_s(length: float, cruise: float, motion: dict) -> float:
    """The quintic ease of a stroke end that stops on the skin: draw.ease_s, a short stroke's shrunk."""
    draw = motion["draw"]
    return max(float(draw["min_ease_s"]),
               min(float(draw["ease_s"]), float(draw["short_ease_fraction"]) * length / cruise))


def drawing_time_law(poly, cruise: float, motion: dict) -> tuple[np.ndarray, int]:
    """The planner's drawing law of a stroke that stops at both ends (no IK): (the arc length along it at each control
    tick from the first after its start, the vertices a corner slows it at)."""
    dt, retime = _cfg(motion)
    return _kernels.native.corner_time_law(poly, cruise, _stop_ease_s(polyline_length(poly), cruise, motion), dt, retime)


def stroke_ends(motion: dict):
    """The moving stroke ends of motion.yaml draw.ends: fly (the library's FlyConfig), or None for stop (a stroke
    without the key stops)."""
    draw = motion["draw"]
    if draw.get("ends", STOP) != FLY:
        return None
    return _kernels.native.FlyConfig(*(float(draw["fly"][key]) for key in ("band_m", "clear_m", "glide_m", "inset_m", "ease_s")))


def flying_law(poly, cruise: float, motion: dict, fly, start: bool, end: bool):
    """The drawing law of a stroke whose `start` and/or `end` is drawn moving: (s, lift, s0, slowed).

    The stroke is extended straight along its end tangents by each flying end's run; `s` is the arc length along that at
    each control tick; `lift` the pen's height over its pen-down path there; `s0` where the stroke's first point lies;
    `slowed` the vertices a corner slows it at. A flying end eases from rest to `cruise` over draw.fly.ease_s while the
    pen is band_m + clear_m up, then comes down over glide_m (a quintic of distance, level at both ends), reaching the
    path inset_m inside the stroke; the end mirrors it. An end that stops keeps its ease on the skin (_stop_ease_s) and
    no lift. Corners slow it as they slow any stroke. No IK."""
    dt, retime = _cfg(motion)
    return _kernels.native.flying_law(poly, cruise, dt, retime, _stop_ease_s(polyline_length(poly), cruise, motion), fly,
                                      start, end)


def fly_ends(fly, poly, clear_m, cruise: float, *, joined: bool, lift_at_end: bool) -> tuple[bool, bool]:
    """(whether the start flies, whether the end flies), as the planner chooses.

    A start flies when the pen comes down for it: never joined pen-down to the op before. An end flies when the pen lifts
    there: never where the next op continues the path. Either stops instead when its run would leave the page's clear area
    (`clear_m`, its size about the page's centre; None: not checked). Both stop on a dot, and on a stroke shorter than the
    insets of its flying ends: its pen would never reach its pen-down path, and would be inside the marking band for longer
    than the stroke is."""
    if fly is None:
        return False, False
    clear = None if clear_m is None else np.broadcast_to(np.asarray(clear_m, float), 2)
    return _kernels.native.stroke_ends(fly, poly, clear, cruise, not joined, lift_at_end)


def plan_travel(*, q_seed: np.ndarray, base_from_tcp: np.ndarray, kin: Kinematics, motion: dict,
                via: list | None = None) -> Trajectory:
    """Pen-up travel to a TCP pose (through the `via` positions when given): one accelerate/cruise/decelerate
    profile under the tip and joint caps, the rotation slerped over the first chord at no more than
    approach.omega_max_rad_s."""
    return Trajectory(kin.joint_names, *_kernels.models().plan_travel(kin._native, q_seed, json.dumps(motion), base_from_tcp,
                                                                      [] if via is None else via))


def probe_travel_m(direction: np.ndarray, prior_distance_m: float, motion: dict) -> float:
    """A probe touch's whole guarded travel: to the expected contact `prior_distance_m` along `direction` (unit,
    base), then past it no farther than motion.yaml probe.axial_cap_m along the stylus and probe.lateral_cap_m
    across it. The stylus stands along base z: the station sits on the arm's table, a few degrees at most off it."""
    probe = motion["probe"]
    return float(_kernels.native.probe_travel_m(
        np.asarray(direction, float), float(prior_distance_m),
        float(probe["axial_cap_m"]), float(probe["lateral_cap_m"]),
    ))
