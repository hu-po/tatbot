"""Test xArm wrist clearance and calibration paths with synthetic station geometry."""
from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest
from tatbot_calib import halo, program, reach
from tatbot_description import arm_model

tatbot_motion = pytest.importorskip("tatbot_motion")

BALL = np.array([0.0951, 0.3117, 0.0760])
MOVED_BALL = np.array([0.1333, 0.3356, 0.0706])
# 2026-11-21, the palettes and the overhead camera moved: the probe ball and the camera's optical centre in the base
REARRANGED_BALL = np.array([0.6170, 0.0276, 0.0261])
REARRANGED_CAMERA = [0.7732, 0.1899, 0.6115]


@pytest.fixture(scope="module")
def kin():
    from tatbot_description import robot_description

    return tatbot_motion.Kinematics(robot_description(None, arms=("xarm",)), "xarm")


@pytest.fixture(scope="module")
def motion():
    return tatbot_motion.load_motion()


def _post_at_camera(kin, q, offset_y=0.0):
    camera = kin.frame(q, "xarm/realsense2_link")[:3, 3]
    return reach.overhead_post([camera[0], camera[1] + offset_y, 0.75])


def test_the_wrist_detects_a_post_at_the_second_camera(kin):
    q = reach.rest(kin)
    bodies = reach.wrist_bodies(kin, "xarm")
    assert reach.wrist_clearance(kin, q, bodies, [_post_at_camera(kin, q)]) < 0.0
    assert reach.wrist_clearance(kin, q, bodies, [_post_at_camera(kin, q, 0.50)]) >= reach.CLEARANCE_M
    assert reach.wrist_clearance(kin, q, bodies, []) == math.inf


def test_the_xarms_wrist_bodies_are_its_cube_its_cameras_and_its_models_links():
    from tatbot_description import robot_description

    xarm = tatbot_motion.Kinematics(robot_description(None, arms=("xarm",)), "xarm")
    bodies = dict(reach.wrist_bodies(xarm, "xarm"))
    assert {"xarm/wrist_tag5", "xarm/wrist_tag30", "xarm/wrist_tag4", "xarm/realsense1_link", "xarm/realsense2_link",
            "xarm/link7", "xarm/link6", "xarm/link5", "xarm/link4"} == set(bodies)
    for name in bodies:   # every one is a frame of its description
        xarm.frame(reach.rest(xarm), name)


def test_the_wrist_is_checked_along_the_way_the_executor_plans(kin):
    from tatbot_motion import load_motion

    over = np.array([0.40, 0.12, 0.18])
    rows = reach.planned_path(kin, load_motion(), reach.rest(kin), halo.tool_pose(over, 0.0))
    assert np.allclose(rows[0], reach.rest(kin))
    assert np.linalg.norm(kin.fk(rows[-1])[:3, 3] - over) < 1e-3
    bodies = reach.wrist_bodies(kin, "xarm")
    assert reach.path_clearance(kin, rows, bodies, [_post_at_camera(kin, rows[-1])])[0] < reach.CLEARANCE_M
    assert reach.path_clearance(kin, rows, bodies, [_post_at_camera(kin, rows[-1], 0.50)])[0] >= reach.CLEARANCE_M
    assert reach.path_clearance(kin, rows, bodies, [])[0] == math.inf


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


def test_the_base_heading_reaches_the_attitudes_and_keeps_the_wrist_off_the_post(kin, motion):
    from tatbot_session import ready

    ball = np.array([0.40, 0.12, 0.15])
    attitudes = program._attitudes(program.DEFAULT_ATTITUDES)
    post, bodies = reach.overhead_post([0.40, 0.60, 0.74]), reach.wrist_bodies(kin, "xarm")
    heading, unreached = reach.choose_heading(kin, "xarm", motion, ball, attitudes, 0.0333, [post])[:2]
    kept = [a for a in attitudes if a not in unreached]
    assert len(kept) >= 2 and all(a in attitudes for a in unreached)
    for yaw, tilt in kept:
        q = ready.solve_ik_seeded(kin, halo.tool_pose(ball, math.radians(heading + yaw), math.radians(tilt)),
                                  reach.rest(kin))
        assert reach.wrist_clearance(kin, q, bodies, [post]) >= reach.CLEARANCE_M, (heading, yaw, tilt)
    with pytest.raises(RuntimeError, match="no heading"):
        reach.choose_heading(kin, "xarm", motion, np.array([0.90, 0.50, 0.05]), attitudes, 0.0333)


def test_the_heading_keeps_the_arms_bodies_clear_of_the_station(kin, motion):
    """A heading whose poses the station check refuses is not chosen: 2026-09-30, from heading 0 the blue gripper's
    pads cleared the roof tag's box by -5 mm, from +90 by 48."""
    attitudes = program._attitudes("0/15")
    free = reach.choose_heading(kin, "xarm", motion, BALL, attitudes, 0.0333).deg

    def station(rows):   # the bodies foul the station with the tool turned near the free choice
        return 0.0 if turn(heading_of(kin, rows[-1]), free) < 20.0 else 1.0

    chosen = reach.choose_heading(kin, "xarm", motion, BALL, attitudes, 0.0333, station=station).deg
    assert turn(chosen, free) >= 20.0


def turn(a: float, b: float) -> float:
    """The angle (degrees, 0..180) between two headings."""
    return abs((a - b + 180.0) % 360.0 - 180.0)


def heading_of(kin, q) -> float:
    """The tool's heading (degrees) at joints q, as halo.tool_pose turns it."""
    pose = kin.fk(np.asarray(q, float))
    return math.degrees(math.atan2(pose[1, 0], pose[0, 0]))


def test_holds_are_visited_nearest_first_among_those_still_wanted_and_the_pools_first_are_kept(monkeypatch):
    """reach.nearest_first: the arm goes to the nearest of the holds it still wants, by its largest joint's turn,
    and a hold that fails gives way to the pool's next. On 2026-10-22 the 12 roof-tag holds of calib overhead cf32,
    visited most varied first, turned the largest joint 7.8 rad between them; nearest first, 4.3."""
    from tatbot_session import ready

    monkeypatch.setattr(ready, "solve_ik_seeded", lambda kin, pose, q: np.asarray(pose, float))
    pool = [np.full(7, x) for x in (0.9, 0.1, 0.5, 0.2, 0.3)]
    at, kept, visits = {"q": np.zeros(7)}, [], []
    model = SimpleNamespace(revolute=arm_model.load("ufactory-xarm7").arm_index)   # the turn is the revolute chain's
    for i, pose in reach.nearest_first(model, lambda: at["q"], pool, lambda: 3 - len(kept)):
        at["q"] = pose
        visits.append(i)
        if i != 1:   # the nearest fails
            kept.append(i)
    assert visits == [1, 3, 2, 0] and sorted(kept) == [0, 2, 3]   # the pool's first three that succeed
    in_order = [i for i, _ in reach.nearest_first(None, None, pool, lambda: 5)]
    assert in_order[:1] == [0]   # without kinematics, the pool's own order


def test_a_hold_clear_of_the_stylus_goes_by_one_joint_move_and_one_near_it_by_the_stations_way(kin):
    """Calibration.go_to on the xArm at a synthetic station: a view 0.12 m over the ball sends Touch MODE_VIEW,
    one joint move; a view whose move brings the tool within clearance_m of the stylus (a column about the ball to
    that far over its top) goes by the station's way, up, across and down, through way_check."""
    from types import SimpleNamespace

    from tatbot_calib import station
    from tatbot_description import repo_root
    from tatbot_motion import load_motion
    from tatbot_session import ready

    sent, checked = [], []
    joints = {"q": None}

    def goal(pose, *, move=False, view=False):
        sent.append("view" if view else "move")
        joints["q"] = ready.solve_ik_seeded(kin, pose, joints["q"])

    rig = SimpleNamespace(joints=lambda: np.asarray(joints["q"], float), goal=goal)
    cal = program.Calibration(rig, SimpleNamespace(dir=None), repo_root(None), "xarm",
                              halo.Halo(0.00135, 0.0004, 0.0007, 0.002), 0.0, kin)
    cal.motion, cal.bodies, cal.say = load_motion(), reach.wrist_bodies(kin, "xarm"), lambda text: None
    cal.clearance_m = float(cal.motion["probe"]["clearance_m"])
    cal.ball_in_palette = station.ball_in_palette(repo_root(None) / "urdf" / "palette.urdf")
    cal.station_pose = np.eye(4)
    cal.station_pose[:3, 3] = MOVED_BALL - cal.ball_in_palette
    cal.ball, cal.floor_z = MOVED_BALL.copy(), float(MOVED_BALL[2]) - 0.007
    cal.way_check = lambda label, poses: checked.append(label)
    high = [halo.tool_pose(MOVED_BALL + offset, math.radians(turn)) for offset, turn in
            (([0.0, -0.05, 0.12], 0.0), ([0.05, -0.05, 0.12], 30.0))]
    joints["q"] = ready.solve_ik_seeded(kin, high[0], reach.rest(kin))
    assert cal.view_way("high", high[1]) is None
    cal.go_to("high", high[1])
    assert sent == ["view"] and checked == []
    near = halo.tool_pose(MOVED_BALL + [0.0, 0.0, 0.016], 0.0)
    assert "probe's stylus" in cal.view_way("near", near)
    cal.go_to("near", near)
    assert sent == ["view", "move"] and checked == ["near"]
    cal.ball = None   # nothing places the stylus: always the station's way
    assert cal.view_way("high", high[0]) == "nothing places the station"


def test_the_heading_is_one_a_dip_into_every_cap_clears_the_station_at(kin, motion):
    """A dip goes only at the touch's heading, so the touch takes a heading whose dips clear the station: at
    heading 0 the xArm's session camera stood 2 mm into the palette camera's mount over eight caps (2026-11-13),
    and a heading 30 to 45 degrees off cleared all seventeen."""
    from tatbot_motion import dip as cap_motion

    free = reach.choose_heading(kin, "xarm", motion, BALL, [], 0.0333).deg
    seat = np.eye(4)
    seat[:3, 3] = BALL + [0.04, 0.0, -0.02]
    caps = [cap_motion.Cap("inkcap_small_1", seat, 0.001, 0.012, 0.004)]

    def station(rows):   # a body that fouls the station over the cap, at the heading the reach alone would take
        q = rows[-1]
        over_cap = np.linalg.norm(kin.fk(q)[:2, 3] - seat[:2, 3]) < 0.005
        return 0.0 if over_cap and abs(heading_of(kin, q) - free) < 20.0 else 1.0

    chosen = reach.choose_heading(kin, "xarm", motion, BALL, [], 0.0333, station=station, caps=caps)
    assert reach.dips_cleared(kin, BALL, free, caps, station) == []
    assert chosen.deg != free and chosen.dips == ["inkcap_small_1"]


def test_a_heading_whose_way_from_rest_does_not_plan_is_not_chosen(kin, motion, monkeypatch):
    """The touch's pose is not enough: on 2026-11-21 the arm stood over the ball at -90 deg inside the joint margin,
    and every way there from rest drove joint 7 into its guarded limit. Here a planner that refuses the way at the
    heading the poses alone pick stands in for that limit."""
    from tatbot_motion.clik import PlanError

    free = reach.choose_heading(kin, "xarm", motion, BALL, [], 0.0333).deg
    planned, refused = reach.planned_path, []

    def planner(kin, motion, q, target, rate_hz=100.0):
        if turn(math.degrees(math.atan2(target[1, 0], target[0, 0])), free) < 1.0:
            refused.append(target)
            raise PlanError("joint xarm/joint7 reaches its guarded limit")
        return planned(kin, motion, q, target, rate_hz)

    monkeypatch.setattr(reach, "planned_path", planner)
    assert reach._margin(kin, halo.tool_pose(BALL, math.radians(free)), [], []) >= 0.0333   # its pose stands
    assert reach.approach_clearance(kin, motion, BALL, free, [], []) is None
    chosen = reach.choose_heading(kin, "xarm", motion, BALL, [], 0.0333)
    assert refused and turn(chosen.deg, free) >= reach.HEADING_STEP_DEG
    assert reach.approach_clearance(kin, motion, BALL, chosen.deg, [], []) is not None


def test_the_heading_keeps_the_widest_clearance_to_the_post_before_the_widest_joint_margin(kin, motion):
    """2026-11-21, the rearranged rig: heading 0 kept the widest joint margin and cleared the overhead post, 23 mm
    from the wrist, so it was chosen; -45 kept 103 mm. The clearance on the way and over the ball comes first."""
    post, bodies = reach.overhead_post(REARRANGED_CAMERA), reach.wrist_bodies(kin, "xarm")
    free = reach.choose_heading(kin, "xarm", motion, REARRANGED_BALL, [], 0.0333)
    upright = reach._standing(kin, halo.tool_pose(REARRANGED_BALL, 0.0), bodies, [post])
    way = reach.approach_clearance(kin, motion, REARRANGED_BALL, 0.0, bodies, [post])
    assert upright is not None and upright[0] > 1.0 and way is not None   # 0 deg still qualifies, as near as it is
    at_zero = min(upright[1], way)
    assert at_zero < 0.040
    chosen = reach.choose_heading(kin, "xarm", motion, REARRANGED_BALL, [], 0.0333, [post])
    assert -75.0 <= chosen.deg <= -30.0 and chosen.clearance_m > at_zero + 0.050
    assert chosen.margin_rad < free.margin_rad
    # The best joint margin depends on the URDF. Compare both ways past the same post.
    upright_free = reach._standing(kin, halo.tool_pose(REARRANGED_BALL, math.radians(free.deg)), bodies, [post])
    way_free = reach.approach_clearance(kin, motion, REARRANGED_BALL, free.deg, bodies, [post])
    assert upright_free is not None and way_free is not None
    assert chosen.clearance_m > min(upright_free[1], way_free) + 0.050
