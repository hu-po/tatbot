"""Test xArm wrist clearance and calibration paths with synthetic station geometry."""
from __future__ import annotations

from types import SimpleNamespace

import pytest
from tatbot_calib import halo, program, reach

tatbot_motion = pytest.importorskip("tatbot_motion")


@pytest.fixture(scope="module")
def kin():
    from tatbot_description import robot_description

    return tatbot_motion.Kinematics(robot_description(None, arms=("xarm",)), "xarm")


def _post_at_camera(kin, q, offset_y=0.0):
    camera = kin.frame(q, "xarm/realsense2_link")[:3, 3]
    return reach.overhead_post([camera[0], camera[1] + offset_y, 0.75])


def test_a_goal_into_the_post_or_without_a_plan_is_not_sent(kin):
    from tatbot_description import repo_root
    from tatbot_motion import load_motion

    q = reach.rest(kin)
    rig = SimpleNamespace(joints=lambda: q)
    cal = program.Calibration(rig, SimpleNamespace(dir=None), repo_root(None), "xarm",
                              halo.Halo(0.00135, 0.0004, 0.0007, 0.002), 0.0, kin)
    view = halo.tool_pose([0.40, 0.12, 0.18], 0.0)
    cal.way_check("view", [view])
    cal.bodies, cal.motion = reach.wrist_bodies(kin, "xarm"), load_motion()
    last = reach.planned_path(kin, cal.motion, q, view)[-1]
    cal.posts = [_post_at_camera(kin, last, 0.50)]
    cal.way_check("view", [view])
    cal.posts = [_post_at_camera(kin, last)]
    with pytest.raises(RuntimeError, match="view: the wrist would pass"):
        cal.way_check("view", [view])
    with pytest.raises(RuntimeError, match="view: no plan to it"):
        cal.way_check("view", [halo.tool_pose([1.4, 0.0, 0.2], 0.0)])
