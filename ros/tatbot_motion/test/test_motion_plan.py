"""What calibration plans in Python: pen-up travel, and how far a probe touch may go."""
import numpy as np
import pytest
import tatbot_motion as tm


@pytest.fixture(scope="module")
def motion():
    return tm.load_motion()


def test_a_travel_starts_at_the_joints_and_ends_at_rest_on_the_pose(motion):
    kin = tm.Kinematics.from_repo()
    q = np.array(kin.arm_model.rest)
    goal = kin.fk(q)
    goal[:3, 3] += [0.03, 0.02, 0.04]
    way = tm.plan_travel(q_seed=q, base_from_tcp=goal, kin=kin, motion=motion, via=[goal[:3, 3] - [0.03, 0.02, 0.0]])
    assert way.joint_names == kin.joint_names and way.t[0] == 0.0 and (np.diff(way.t) > 0).all()
    np.testing.assert_allclose(way.q[0], q, atol=1e-3)   # the first tick already turns the elbow to its posture
    np.testing.assert_allclose(way.qd[-1], 0.0, atol=1e-3)
    np.testing.assert_allclose(kin.fk(way.q[-1]), goal, atol=1e-3)
    far = goal.copy()
    far[0, 3] += 2.0
    with pytest.raises(tm.PlanError):
        tm.plan_travel(q_seed=q, base_from_tcp=far, kin=kin, motion=motion)


def test_a_probe_touch_goes_no_farther_past_the_expected_contact_than_the_stylus_allows(motion):
    probe = motion["probe"]
    assert tm.probe_travel_m(np.array([0.0, 0.0, -1.0]), 0.004, motion) == pytest.approx(0.004 + probe["axial_cap_m"])
    assert tm.probe_travel_m(np.array([0.0, 2.0, 0.0]), 0.004, motion) == pytest.approx(0.004 + probe["lateral_cap_m"])
    # a normal at 40 deg elevation: the stylus's axial budget binds first
    slant = np.array([np.cos(np.radians(40.0)), 0.0, -np.sin(np.radians(40.0))])
    past = tm.probe_travel_m(slant, 0.004, motion) - 0.004
    assert past * np.sin(np.radians(40.0)) == pytest.approx(probe["axial_cap_m"])
    assert past * np.cos(np.radians(40.0)) < probe["lateral_cap_m"]
