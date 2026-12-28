"""Plan matched returns over the station. Only Cartesian MODE_VIEW targets go to the driver."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from tatbot_session import ready

from tatbot_calib import program, reach, register, wristcam

MIN_SEPARATION = math.radians(8)
CONFIG_TOL = math.radians(0.5)
MIN_TRAVEL = math.radians(1.5)
MAX_VIEW_STEP_RAD = 1.3


@dataclass
class Step:
    pose: np.ndarray
    q: np.ndarray
    config: int
    joint: int = 0  # one-based, zero for transit
    sign: int = 0
    heading_deg: int | None = None
    sample: dict | None = None

    def record(self):
        return {
            "config": self.config,
            "joint": self.joint,
            "sign": self.sign,
            "heading_deg": self.heading_deg,
            "sample": self.sample,
            "pose": self.pose.tolist(),
            "q": self.q.tolist(),
        }


def sequence(config):
    """Reverse both the joint order and the polarity of ABBA for the second configuration."""
    for joint in (3, 4) if config == 0 else (4, 3):
        for direction in (-1, 1, 1, -1):
            yield joint, direction if config == 0 else -direction


def check_pose(kin, q, pose):
    actual = kin.fk(q)
    if (
        not np.isfinite(actual).all()
        or np.linalg.norm(actual[:3, 3] - pose[:3, 3]) > 0.0005
        or register._angle_deg(actual, pose) > 0.1
    ):
        raise ValueError("return missed the matched pose (0.5 mm, 0.1 degree)")


def local_solution(kin, q, pose):
    """Reject branch changes between the caller's seed and the executor's next joint read."""
    end = ready.solve_ik(kin, pose, q)  # a midpoint restart can silently switch elbows
    if not np.isfinite(end).all() or np.max(abs(end - q)) > MAX_VIEW_STEP_RAD:
        raise ValueError("view needs a large joint step")
    for d in np.eye(len(q)) * register.STILL_RAD:
        for seed in (q - d, q + d):
            other = ready.solve_ik(kin, pose, seed)
            if not np.isfinite(other).all() or np.max(abs(other - end)) > CONFIG_TOL:
                raise ValueError("view changes branch within joint read tolerance")
    return end


def checked(cal, q, pose):
    expected = local_solution(cal.kin, q, pose)
    end = cal.checked_view("approach", pose, q)
    if not np.allclose(end, expected, atol=1e-6):
        raise ValueError("view departed from the local solution")
    program.clear_way(cal, program.landing_line(end, reach.rest(cal.kin)))
    return end


def _block(cal, seed, pose, config):
    ref = q = checked(cal, seed, pose)
    steps = [Step(pose, q, config)]
    for joint, sign in sequence(config):
        # A small single-axis perturbation supplies a Cartesian target. Seeded IK
        # can redistribute it, so check both the realized travel and the return.
        displaced = q.copy()
        displaced[joint - 1] -= sign * math.radians(3)
        stage = cal.kin.fk(displaced)
        before = checked(cal, q, stage)
        q = checked(cal, before, pose)
        check_pose(cal.kin, q, pose)
        if sign * (q - before)[joint - 1] < MIN_TRAVEL or np.max(abs(q - ref)) > CONFIG_TOL:
            raise ValueError("IK cannot reproduce the approach in this configuration")
        steps.extend([Step(stage, before, config), Step(pose, q, config, joint, sign)])
    return steps


def _alternatives(kin, pose, q, yaw):
    """Look for a short raised detour that changes the IK seed without changing the final TCP."""
    choices = []
    for turn in (0, -45, 45):
        for tilt in (-25, 0, 25):
            for dx, dy in ((-0.1, 0), (0.1, 0), (0, -0.1), (0, 0.1)):
                via = register._hold_pose(pose[:3, 3] + [dx, dy, 0.075], yaw + turn, "x", tilt)
                try:
                    seed = ready.solve_ik(kin, via, q)
                    end = ready.solve_ik(kin, pose, seed)
                except ValueError:
                    continue
                span = max(np.max(abs(q - seed)), np.max(abs(seed - end)))
                change = abs(q[2] - end[2])
                if span < MAX_VIEW_STEP_RAD and MIN_SEPARATION + CONFIG_TOL < change < math.radians(25):
                    choices.append((span + abs(change - math.radians(14)), via))
    return [via for _, via in sorted(choices, key=lambda item: item[0])]


def _route(cal, start, pose, yaw):
    q = ready.solve_ik_seeded(cal.kin, pose, start)
    options = _alternatives(cal.kin, pose, q, yaw)
    if not options:
        raise ValueError("insufficient joint 3 separation")
    first = _block(cal, start, pose, 0)
    for via in options[:5]:
        try:
            seed = checked(cal, first[-1].q, via)
            second = _block(cal, seed, pose, 1)
            if abs(second[0].q[2] - first[0].q[2]) >= MIN_SEPARATION:
                return first + [Step(via, seed, 1)] + second
        except (RuntimeError, ValueError) as error:
            cal.say(f"skip detour: {error}")
    raise ValueError("no checked way between configurations")


def _extent(pose, cameras, corners):
    """Worst normalized edge displacement of the white tag border in either wrist image."""
    from tatbot_session.inspect import WRIST_PROFILES

    width, height, _ = WRIST_PROFILES["precision"]
    extent = 0.
    for tcp_from_camera in cameras:
        rays = (np.linalg.inv(pose @ tcp_from_camera) @ corners.T).T
        if np.any(rays[:, 2] <= 0):
            return math.inf
        # Rank by angular margin without requiring open camera streams at plan time.
        xy = rays[:, :2] / rays[:, 2:3]
        extent = max(extent, float(np.max(np.abs(xy * [height / width, 1.]))))
    return extent


def viewpoints(exp, mode, *, height_m=0.10):
    from fiducials import tag_model_corners

    cal = exp.cal
    zero = np.zeros(cal.kin.n)
    tcp_from_mount = np.linalg.inv(cal.kin.fk(zero)) @ cal.kin.frame(zero, f"{cal.arm}/tool_mount")
    cameras = [tcp_from_mount @ mount for _, _, mount in exp.mounts.values()]
    border = tag_model_corners(exp.identity["edge_m"] * wristcam.BORDER)
    corners = np.c_[border, np.ones(len(border))] @ exp.tag.T
    home = register.rest_heading_deg(cal.kin)
    # The wrist baseline turns with the tool. A tilt that keeps both eyes on the
    # tag at one heading can clip it at another. Rank all axes before checking IK.
    tilts = (("y", 10), ("y", -10), ("x", 10), ("x", -10)) if mode == "tilted" else (("y", 0),)
    candidates = []
    for yaw in wristcam.HEADINGS_DEG:
        for axis, angle in tilts:
            pose = register._hold_pose(exp.tag[:3, 3] + [0, 0, height_m], yaw, axis, angle)
            extent = _extent(pose, cameras, corners)
            if np.isfinite(extent):
                # Equivalent quarter turns of a square can differ by roundoff.
                candidates.append((round(extent, 12), abs(math.remainder(yaw - home, 360.)), yaw, pose))
    return [(yaw, pose) for _, _, yaw, pose in sorted(candidates, key=lambda item: item[:3])]


def plan(exp, start, mode):
    cal = exp.cal
    if not cal.world_parts():
        raise ValueError("approach test requires a registered station collision scene")
    if mode == "paired-wrist":
        from tatbot_calib import paired_route
        return paired_route.plan(exp, start)
    for yaw, pose in viewpoints(exp, mode):
        try:
            return _route(cal, start, pose, yaw)
        except (RuntimeError, ValueError) as error:
            cal.say(f"skip heading {yaw}: {error}")
    raise ValueError("no complete matched route at this palette position")


def palette_route(exp, start, headings, heights_mm=None, offsets_mm=None):
    """Use the exact same headings at each placement. No dropped views or alternate headings."""
    if not exp.cal.world_parts():
        raise ValueError("palette comparison requires a registered station collision scene")
    q = start
    steps = []
    heights = [100] * len(headings) if heights_mm is None else heights_mm
    xy = [0, 0] * len(headings) if offsets_mm is None else offsets_mm
    for heading, height, x, y in zip(headings, heights, xy[::2], xy[1::2], strict=True):
        pose = register._hold_pose(exp.tag[:3, 3] + [0, 0, height / 1000], heading, "y", 0)
        # Shift the TCP along its horizontal axes before checking the entire route.
        pose[:3, 3] += pose[:3, :2] @ np.array([x, y]) / 1000
        q = checked(exp.cal, q, pose)
        check_pose(exp.cal.kin, q, pose)
        sample = {"height_mm": height, "offset_mm": [x, y]}
        steps.append(Step(pose, q, 0, heading_deg=heading, sample=sample))
    return steps
