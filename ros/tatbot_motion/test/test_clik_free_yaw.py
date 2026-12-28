"""Deterministic tests for 5-DOF free tool-axis yaw in CLIK and plan_lift."""
from __future__ import annotations

import math

import numpy as np
import pytest
import tatbot_motion as tm
from tatbot_description import arm_model, repo_root
from tatbot_motion.clik import JointLimitError, clik
from tatbot_motion.keepout_replay import DEFAULT_KEEPOUTS, build_guard
from tatbot_session import geometry, ready

PERIOD = 0.0025
J7_LIMIT_DEG = 108.0

# Calibrated curved-mount poses (same frames as test_transit / test_ready_seed_posture).
DROPPED_ELBOW = np.array([2.557846, -1.667713, -1.897979, 1.319231, 1.391374, -1.259567, -0.976047])
TIGHTLY_FOLDED = np.array([2.600000, -1.580000, -1.980000, 1.320000, 1.450000, -1.220000, -1.100000])
CURVED_MOUNT_PAGE = np.array([
    [-0.17216046, -0.98483021, -0.02168507, 0.42659368],
    [0.98480637, -0.17258109, 0.01929222, 0.09521890],
    [-0.02274199, -0.01803424, 0.99957870, -0.17147423],
    [0.0, 0.0, 0.0, 1.0],
])
RESTING_HALF_V4 = np.array([
    [0.0, 0.99996215, 0.00870019, 0.4],
    [-0.99760372, -0.00060208, 0.06918412, 0.0],
    [0.06918674, -0.00867934, 0.99756596, -0.0161],
    [0.0, 0.0, 0.0, 1.0],
])
TILTED_HALF_V4 = np.array([
    [-0.005783885039842934, 0.992444857566969, -0.12255509521323137, 0.4000687869257266],
    [-0.9924203128338318, 0.009347725204395805, 0.12253384311406426, 5.31759862898995e-05],
    [0.1227536938289223, 0.12233488759295702, 0.9848683698489731, -0.01637472260661299],
    [0.0, 0.0, 0.0, 1.0],
])


@pytest.fixture(scope="module")
def xarm():
    return tm.Kinematics.from_repo(repo_root(), arm="xarm")


@pytest.fixture(scope="module")
def motion():
    return tm.load_motion()


@pytest.fixture(scope="module")
def guard():
    g, _ = build_guard(keepouts_path=DEFAULT_KEEPOUTS, inflate=False)
    return g


def _tool_yaw_drift_deg(r0: np.ndarray, r_cur: np.ndarray) -> float:
    """Angle (deg) by which tool +x has rotated about tool +z from `r0` to `r_cur`."""
    return abs(math.degrees(math.atan2(float(r_cur[:, 1] @ r0[:, 0]), float(r_cur[:, 0] @ r0[:, 0]))))


def test_5dof_clik_held_tip_unwinds_yaw_and_elbow_without_tip_or_tilt_leak(xarm, motion):
    """Holding TCP position and tool +z axis with free_yaw=True unwinds j7 toward 0 in the 2-DOF nullspace
    while compensating for the TCP-to-j7 eccentricity so tip error and tool-axis tilt stay near zero."""
    posture = np.array(arm_model.for_arm("xarm").posture.target, float)
    q0 = posture.copy()
    q0[6] = math.radians(100.0)   # near +108 deg cable limit
    pose = xarm.fk(q0)
    n = int(round(3.0 / PERIOD))
    p = np.repeat(pose[None, :3, 3], n, axis=0)
    v = np.zeros((n, 3))
    rot = np.repeat(pose[None, :3, :3], n, axis=0)

    out = clik(xarm, q0, p, v, rot, PERIOD, motion["clik"], free_yaw=True)
    # j7 unwinds substantially toward 0 while staying strictly inside +-108 deg cable limits
    assert abs(float(out.q[-1, 6])) < abs(float(q0[6])) - 0.5
    assert np.all(np.abs(np.degrees(out.q[:, 6])) <= J7_LIMIT_DEG - 1.0)
    # Exact 5-DOF nullspace: zero leak into TCP position or tool +z tilt despite ~3.9 mm TCP eccentricity
    assert out.model_error_m.max() < 5e-5
    assert out.orientation_error_rad.max() < 5e-4


def test_5dof_retract_lift_escapes_j7_cable_limit_and_clears_calibrated_rig_keepouts(xarm, motion, guard):
    """On tilted curved-mount poses where j7 sits at +106.1 deg (cable limit +-108 deg), 6-DOF plan_lift
    crashes with JointLimitError on xarm/joint7, whereas free_yaw=True succeeds on the first pass (both
    immediately and with the first lift_first_m held 6-DOF), moves j7 away from the limit within +-108 deg,
    tracks tip and tool +z axis within caps, and clears the calibrated rig's keep-outs."""
    posture = np.array(arm_model.for_arm("xarm").posture.target, float)
    direction = TILTED_HALF_V4[:3, 2]
    max_err = float(motion["clik"]["max_model_error_m"])
    max_rot = float(motion["clik"]["max_orientation_error_rad"])
    lift_first_m = float(motion["approach"]["lift_first_m"])

    for yaw_deg in (0.0, 345.0):
        heading = ready._heading(TILTED_HALF_V4, math.radians(yaw_deg))
        q0 = ready.solve_ik_seeded(
            xarm, geometry.tool_down_pose(TILTED_HALF_V4, [0.03, -0.03], 0.010, heading), posture
        )
        assert abs(math.degrees(float(q0[6]))) > 104.0

        with pytest.raises(JointLimitError, match="joint7"):
            tm.plan_lift(q_seed=q0, direction=direction, distance_m=0.060, kin=xarm, motion=motion, speed_m_s=0.120)

        traj_full = tm.plan_lift(
            q_seed=q0, direction=direction, distance_m=0.060, kin=xarm, motion=motion, speed_m_s=0.120, free_yaw=True,
        )
        assert traj_full.info["slowdowns"] == {}
        assert abs(math.degrees(float(traj_full.q[-1, 6]))) < abs(math.degrees(float(q0[6]))) - 35.0
        assert guard.refusal("xarm", traj_full.q) is None

        traj = tm.plan_lift(
            q_seed=q0, direction=direction, distance_m=0.060, kin=xarm, motion=motion,
            speed_m_s=0.120, free_yaw=True, free_yaw_after_m=lift_first_m,
        )
        assert traj.info["free_yaw"] is True
        assert traj.info["free_yaw_after_m"] == pytest.approx(lift_first_m)
        assert traj.info["max_model_error_m"] <= max_err
        assert traj.info["max_orientation_error_rad"] <= max_rot
        assert abs(math.degrees(float(traj.q[-1, 6]))) < abs(math.degrees(float(q0[6]))) - 15.0
        assert np.all(np.abs(np.degrees(traj.q[:, 6])) <= J7_LIMIT_DEG)
        assert np.linalg.norm((traj.tip[-1] - traj.tip[0]) - 0.060 * direction) < max_err
        assert guard.refusal("xarm", traj.q) is None


def test_5dof_plan_lift_keeps_first_leg_6dof_with_zero_yaw_drift_then_unwinds_above(xarm, motion, guard):
    """plan_lift(..., free_yaw=True, free_yaw_after_m=lift_first_m) holds 0 deg tool-yaw drift across
    the entire first `lift_first_m` of withdrawal so needles clear the skin without twisting, then unwinds
    j7 smoothly in 5-DOF above `lift_first_m`."""
    posture = np.array(arm_model.for_arm("xarm").posture.target, float)
    lift_first_m = float(motion["approach"]["lift_first_m"])
    heading = ready._heading(RESTING_HALF_V4, math.radians(60.0))
    q0 = ready.solve_ik_seeded(
        xarm, geometry.tool_down_pose(RESTING_HALF_V4, [0.0, 0.0], 0.002, heading), posture
    )
    r0 = xarm.fk(q0)[:3, :3]
    up = RESTING_HALF_V4[:3, 2]

    traj = tm.plan_lift(
        q_seed=q0, direction=up, distance_m=0.060, kin=xarm, motion=motion,
        speed_m_s=0.120, free_yaw=True, free_yaw_after_m=lift_first_m,
    )
    travel = (traj.tip - traj.tip[0]) @ up
    first_leg = np.flatnonzero(travel <= lift_first_m + 1e-6)
    assert len(first_leg) >= 2
    first_drifts = [_tool_yaw_drift_deg(r0, xarm.fk(traj.q[i])[:3, :3]) for i in first_leg]
    assert max(first_drifts) < 0.05

    end_drift = _tool_yaw_drift_deg(r0, xarm.fk(traj.q[-1])[:3, :3])
    assert end_drift > 5.0
    assert abs(float(traj.q[-1, 6])) < abs(float(q0[6])) - 0.1
    assert np.all(np.abs(np.degrees(traj.q[:, 6])) <= J7_LIMIT_DEG)
    assert guard.refusal("xarm", traj.q) is None


def test_6_to_5dof_handoff_eases_the_freed_yaw_in_without_a_velocity_step(xarm, motion):
    """N-B: a mid-motion handoff to 5-DOF eases from the 6-DOF solve's velocity to the 5-DOF one's over
    FREE_YAW_RAMP_S instead of stepping j7 by the posture's max_rad_s in one tick, and still unwinds j7 with no
    leak into the tip or the tool axis."""
    from tatbot_motion.clik import FREE_YAW_RAMP_S

    posture = np.array(arm_model.for_arm("xarm").posture.target, float)
    q0 = posture.copy()
    q0[6] = math.radians(100.0)
    pose = xarm.fk(q0)
    n, k0 = int(round(3.0 / PERIOD)), int(round(1.0 / PERIOD))
    p = np.repeat(pose[None, :3, 3], n, axis=0)
    rot = np.repeat(pose[None, :3, :3], n, axis=0)
    out = clik(xarm, q0, p, np.zeros((n, 3)), rot, PERIOD, motion["clik"], free_yaw=True, free_yaw_from=k0)
    step = np.abs(np.diff(out.qd[k0 - 5:, xarm.revolute], axis=0)).max()
    max_rad_s = float(arm_model.for_arm("xarm").posture.max_rad_s)
    assert FREE_YAW_RAMP_S >= 0.2
    assert step <= 0.05 * max_rad_s, step   # a one-tick handoff stepped j7 by max_rad_s
    assert abs(float(out.q[-1, 6])) < abs(float(q0[6])) - 0.2
    assert out.model_error_m.max() < 5e-5
    assert out.orientation_error_rad[k0:].max() < 5e-4

    # The retract's own handoff, 3 mm over a resting page: knot-level joint acceleration stays near a 6-DOF lift's.
    heading = ready._heading(RESTING_HALF_V4, 0.0)
    q_low = ready.solve_ik_seeded(xarm, geometry.tool_down_pose(RESTING_HALF_V4, [0.0, 0.0], 0.002, heading), posture)
    traj = tm.plan_lift(q_seed=q_low, direction=RESTING_HALF_V4[:3, 2], distance_m=0.060, kin=xarm, motion=motion,
                        speed_m_s=float(motion["tip_speed"]["pen_up_max_m_s"]), free_yaw=True,
                        free_yaw_after_m=float(motion["approach"]["lift_first_m"]))
    qd = np.gradient(traj.q, traj.t, axis=0)
    knot_acc = np.abs(np.diff(qd, axis=0) / np.diff(traj.t)[:, None]).max()
    assert knot_acc < 2.0, knot_acc   # a one-tick handoff reached ~11 rad/s^2 here
    assert abs(math.degrees(float(traj.q[-1, 6] - traj.q[0, 6]))) > 20.0


def test_5dof_curved_mount_retract_audit_on_silicone_ring_dropped_elbow_and_tightly_folded_poses(xarm, motion, guard):
    """60 mm 5-DOF retract lifts from silicone-ring and dropped-elbow poses keep j7 within +-108 deg,
    unwind j7 toward 0, track tip/axis within caps, and pass Coal collision Guard against calibrated keep-outs.
    From the tightly folded pose every lift passes as well: unwinding j7 swung the R7 cube's box, gone from the
    wrist, to 6 mm from link4, which Guard refused; the hub's parts keep 115 mm off it."""
    posture = np.array(arm_model.for_arm("xarm").posture.target, float)
    lift_first_m = float(motion["approach"]["lift_first_m"])
    heading_sr = ready.pen_heading(xarm, CURVED_MOUNT_PAGE, [0.09, 0.134], 0.010, posture, lean_rad=ready.LEAN_RAD)
    q_sr = ready.solve_ik_seeded(
        xarm, geometry.tool_down_pose(CURVED_MOUNT_PAGE, [0.0, 0.0], 0.010, heading_sr), posture
    )
    for label, q0, up in (
        ("dropped_elbow", DROPPED_ELBOW, np.array([0.0, 0.0, 1.0])),
        ("silicone_ring", q_sr, CURVED_MOUNT_PAGE[:3, 2]),
    ):
        traj = tm.plan_lift(
            q_seed=q0, direction=up, distance_m=0.060, kin=xarm, motion=motion,
            speed_m_s=0.120, free_yaw=True, free_yaw_after_m=lift_first_m,
        )
        assert traj.info["max_model_error_m"] <= float(motion["clik"]["max_model_error_m"]), label
        assert traj.info["max_orientation_error_rad"] <= float(motion["clik"]["max_orientation_error_rad"]), label
        assert np.all(np.abs(np.degrees(traj.q[:, 6])) <= J7_LIMIT_DEG), label
        assert abs(float(traj.q[-1, 6])) < abs(float(q0[6])), label
        assert guard.refusal("xarm", traj.q) is None, label

    # Tightly folded pose: a slower immediate 5-DOF lift unwinds j7 from -63 to -12 deg with the arm 105 mm or more
    # off itself (link7 nearest link4); holding the first lift_first_m 6-DOF unwinds less. Guard passes all three.
    t5_all = tm.plan_lift(q_seed=TIGHTLY_FOLDED, direction=np.array([0.0, 0.0, 1.0]), distance_m=0.060,
                          kin=xarm, motion=motion, speed_m_s=0.030, free_yaw=True)
    t5_leg = tm.plan_lift(q_seed=TIGHTLY_FOLDED, direction=np.array([0.0, 0.0, 1.0]), distance_m=0.060,
                          kin=xarm, motion=motion, speed_m_s=0.030, free_yaw=True, free_yaw_after_m=lift_first_m)
    t6 = tm.plan_lift(q_seed=TIGHTLY_FOLDED, direction=np.array([0.0, 0.0, 1.0]), distance_m=0.060,
                      kin=xarm, motion=motion, speed_m_s=0.030, free_yaw=False)
    assert np.all(np.abs(np.degrees(t5_all.q[:, 6])) <= J7_LIMIT_DEG)
    with guard._lock:
        folded = guard.scene.path_self_clearance("xarm", t5_all.q)
    assert folded.distance_m > 0.100, folded
    assert guard.refusal("xarm", t5_all.q) is None
    assert guard.refusal("xarm", t5_leg.q) is None
    assert guard.refusal("xarm", t6.q) is None


def test_clik_and_plan_lift_yaw_option_validation(xarm, motion):
    q0 = np.array(arm_model.for_arm("xarm").posture.target, float)
    pose = xarm.fk(q0)
    p, v, rot = pose[None, :3, 3], np.zeros((1, 3)), pose[None, :3, :3]
    with pytest.raises(ValueError, match="non-negative"):
        clik(xarm, q0, p, v, rot, PERIOD, motion["clik"], free_yaw=True, free_yaw_from=-1)
    for bad in (-0.001, math.nan, math.inf):
        with pytest.raises(ValueError, match="non-negative"):
            tm.plan_lift(q_seed=q0, direction=np.array([0.0, 0.0, 1.0]), distance_m=0.020,
                         kin=xarm, motion=motion, free_yaw=True, free_yaw_after_m=bad)
