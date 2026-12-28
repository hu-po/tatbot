"""plan_lift's gentle start (approach.lift_first_m at the touchdown budget) and the `gentle=False` lift that skips it:
the buried-tube retract with the machine confirmed off (ros/README.md section 4.4)."""
from __future__ import annotations

import math

import numpy as np
import pytest
import tatbot_motion as tm
from tatbot_description import arm_model, repo_root
from tatbot_session import geometry, ready

# a resting half-v4 forearm's page (test_clik_free_yaw's), the pen 2 mm over it turned 60 deg off its heading
RESTING_HALF_V4 = np.array([
    [0.0, 0.99996215, 0.00870019, 0.4],
    [-0.99760372, -0.00060208, 0.06918412, 0.0],
    [0.06918674, -0.00867934, 0.99756596, -0.0161],
    [0.0, 0.0, 0.0, 1.0],
])
BURIED_M = 0.00328   # the phase B record's deepest tube: the withdrawal a buried retract must make to clear the skin


@pytest.fixture(scope="module")
def xarm():
    return tm.Kinematics.from_repo(repo_root(), arm="xarm")


@pytest.fixture(scope="module")
def motion():
    return tm.load_motion()


@pytest.fixture(scope="module")
def retract(xarm, motion):
    """_retract's lift: READY_HIGH_M along the page's normal at pen_up_max_m_s, yaw freed after lift_first_m."""
    posture = np.array(arm_model.for_arm("xarm").posture.target, float)
    heading = ready._heading(RESTING_HALF_V4, math.radians(60.0))
    q0 = ready.solve_ik_seeded(xarm, geometry.tool_down_pose(RESTING_HALF_V4, [0.0, 0.0], 0.002, heading), posture)
    return {"q_seed": q0, "direction": RESTING_HALF_V4[:3, 2], "distance_m": ready.READY_HIGH_M, "kin": xarm,
            "motion": motion, "speed_m_s": float(motion["tip_speed"]["pen_up_max_m_s"]), "free_yaw": True,
            "free_yaw_after_m": float(motion["approach"]["lift_first_m"])}


def _clear_s(traj, direction, depth_m=BURIED_M) -> float:
    """When the tip has withdrawn `depth_m` along `direction`."""
    travel = (traj.tip - traj.tip[0]) @ np.asarray(direction, float)
    return float(np.interp(depth_m, np.maximum.accumulate(travel), traj.t))


def _yaw_drift_deg(r0, r) -> float:
    return abs(math.degrees(math.atan2(float(r[:, 1] @ r0[:, 0]), float(r[:, 0] @ r0[:, 0]))))


def test_a_gentle_lift_is_the_default_lift_to_the_bit(retract):
    default = tm.plan_lift(**retract)
    gentle = tm.plan_lift(**retract, gentle=True)
    np.testing.assert_array_equal(gentle.t, default.t)
    np.testing.assert_array_equal(gentle.q, default.q)


def test_a_lift_without_its_gentle_start_clears_a_buried_tube_three_times_sooner(retract):
    """The phase B record's tube, 3.28 mm under the risen skin, took 1.5 s to come out under the 3 mm gentle start;
    as a plain pen-up leg (pen_up_m_s2, s_curve_s) it is out in about 0.45 s."""
    gentle, fast = tm.plan_lift(**retract), tm.plan_lift(**retract, gentle=False)
    up = retract["direction"]
    gentle_s, fast_s = _clear_s(gentle, up), _clear_s(fast, up)
    assert gentle_s > 1.2, gentle_s
    assert fast_s < 0.6, fast_s
    assert fast.duration_s < gentle.duration_s
    np.testing.assert_allclose(fast.tip[-1] - fast.tip[0], ready.READY_HIGH_M * up, atol=1e-4)


def test_a_lift_without_its_gentle_start_still_holds_yaw_through_lift_first_m(retract, xarm):
    """free_yaw_after_m counts withdrawal, not the gentle stretch: skipping the gentle start keeps the pen's yaw fixed
    while the tube and needles leave the skin (the first lift_first_m), and frees it above."""
    fast = tm.plan_lift(**retract, gentle=False)
    assert fast.info["free_yaw_after_m"] == retract["free_yaw_after_m"]
    r0 = xarm.fk(retract["q_seed"])[:3, :3]
    travel = (fast.tip - fast.tip[0]) @ retract["direction"]
    first = np.flatnonzero(travel <= retract["free_yaw_after_m"] + 1e-6)
    assert len(first) >= 2
    assert max(_yaw_drift_deg(r0, xarm.fk(fast.q[i])[:3, :3]) for i in first) < 0.05
    assert _yaw_drift_deg(r0, xarm.fk(fast.q[-1])[:3, :3]) > 5.0
