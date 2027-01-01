"""The ways the drawing session moves for a calibration goal, planned here first: calibration checks each one clear of
the arm, the bench and the cameras before it asks for it."""
from __future__ import annotations

import numpy as np
from tatbot_session import _native  # the session's own joint move

MARGIN_RAD = 0.0667  # twice motion.yaml clik.joint_limit_margin_rad: the seed sits well inside the guard


def solve_ik(kin, target: np.ndarray, q_seed: np.ndarray, *, iterations: int = 400, damping: float = 0.02,
             tolerance_m: float = 1e-5, tolerance_rad: float = 1e-4) -> np.ndarray:
    """Solve for a base_from_tcp pose by damped least squares. Start from q_seed with its revolute joints
    clipped MARGIN_RAD inside their limits. Raise ValueError if the solve does not converge."""
    res = kin._native.solve_ik(np.ascontiguousarray(target, float), np.ascontiguousarray(q_seed, float),
                               int(iterations), float(damping), float(tolerance_m), float(tolerance_rad), MARGIN_RAD)
    if res.ok:
        return np.array(res.q, dtype=float, copy=True)
    raise ValueError(f"no IK solution for the ready pose (residual {res.err_m * 1000:.2f} mm)")


def solve_ik_seeded(kin, target: np.ndarray, q_seed: np.ndarray) -> np.ndarray:
    """solve_ik from q_seed, else from the middle of the revolute limits. From rest near joint
    limits the damped solve can stall short of a pose it reaches from an interior seed."""
    try:
        return solve_ik(kin, target, q_seed)
    except ValueError:
        mid = np.asarray(q_seed, dtype=float).copy()
        mid[kin.revolute] = (np.asarray(kin.lower)[kin.revolute] + np.asarray(kin.upper)[kin.revolute]) / 2.0
        return solve_ik(kin, target, mid)


def station_way(kin, motion: dict, q: np.ndarray, start: np.ndarray) -> tuple[np.ndarray | None, list]:
    """A goal's way to its start under the probe guard: up to the clearance plane (motion.yaml probe.clearance_m
    over the start, or where the tip already is when higher), across it and down, never a straight line past the
    ball. From within the CLIK margin of any revolute limit, a joint-space move to the joints
    over the start comes first (pen_up_joint_move). Returns (those joints, else None; the via points for the
    Cartesian planner). The session moves by it, and the station calibration plans the same way to keep its
    wrist clear of the overhead camera's post."""
    q = np.asarray(q, dtype=float)
    here, goal = kin.fk(q)[:3, 3], np.asarray(start, float)[:3, 3]
    if np.linalg.norm(here - goal) <= float(motion["dispatch_drift"]["start_tolerance_m"]):
        return None, []
    z = max(float(here[2]), float(goal[2]) + float(motion["probe"]["clearance_m"]))
    margin = float(motion["clik"]["joint_limit_margin_rad"])
    r = kin.revolute
    lower, upper = np.asarray(kin.lower)[r], np.asarray(kin.upper)[r]
    if np.min(np.minimum(q[r] - lower, upper - q[r])) < margin:
        over = np.array(start, float)
        over[2, 3] = z
        return solve_ik_seeded(kin, over, q), []   # straight over the start: the planner's travel goes down onto it
    via = [np.array([here[0], here[1], z]), np.array([goal[0], goal[1], z])]
    return None, [v for i, v in enumerate(via) if np.linalg.norm(v - ([here] + via)[i]) > 1e-4]


STATION_DIP_M = 0.010   # a joint move over the start may not take the tip this far under its lower end


def station_dip(kin, traj, q_from: np.ndarray, q_to: np.ndarray) -> float | None:
    """The lowest tip z of station_way's joint move `traj` when it dips more than STATION_DIP_M under the lower of
    its ends, which the session refuses; else None. The station calibration checks its goals by the same rule."""
    low = float(np.min(np.asarray(traj.tip)[:, 2]))
    ends = min(float(kin.fk(np.asarray(q_from, float))[2, 3]), float(kin.fk(np.asarray(q_to, float))[2, 3]))
    return low if low < ends - STATION_DIP_M else None


def view_move(kin, motion: dict, q_from: np.ndarray, target: np.ndarray, rate_hz: float, phase: int = 2):
    """A calibration view's way (Touch MODE_VIEW): one pen_up_joint_move to the joints solve_ik_seeded finds for the
    tcp pose `target` from q_from. The session moves by it and the calibration checks the same way. Over the
    station's way (up, across, down) a view of the roof tag took 11-23 s, its whole turn pivoting the tool about
    its tip on the rise: joints 1-4 slid at 0.15-0.18 rad/s and joint 3 rang 8 mrad at 4.5 Hz (2026-10-22)."""
    return pen_up_joint_move(kin, motion, q_from, solve_ik_seeded(kin, target, q_from), rate_hz, phase)


def pen_up_joint_move(kin, motion: dict, q_from: np.ndarray, q_to: np.ndarray, rate_hz: float, phase: int = 2):
    """The session's joint move from q_from to q_to, as a tatbot_motion.Trajectory (arc NaN, the given phase)."""
    from tatbot_motion import Trajectory

    t, q, qd, tip = _native.pen_up_joint_move(
        kin._native, list(kin.arm_model.of_roles("shoulder", "elbow")), np.asarray(q_from, float),
        np.asarray(q_to, float), float(motion["joint_speed"]["pen_up_rad_s"]), float(rate_hz))
    return Trajectory(tuple(kin.joint_names), t, q, qd, tip, np.full(len(t), np.nan), np.full(len(t), phase, np.uint8))
