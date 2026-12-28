"""The op choreography of ros/README.md section 4.4 on the generated xArm description."""
from types import SimpleNamespace

import numpy as np
import pytest
import tatbot_motion as tm
from tatbot_motion import timelaw as tl

SPEED = 0.0035
# The rest of the rig the page below is from, which is also where CLIK's self-motion pulls: the pen straight down
# 400 mm out along base x, the arm model's rest until 2026-12-04. The tucked rest since then stands 0.5-1 rad off this
# page's poses, and its pull moves the joints where these checks expect them still: 2e-4 rad/s at a stroke's first
# pen-down knot, 5e-3 rad/s at a hop's start.
OLD_RIG_REST = (0.0, -0.246998996, 0.0, 0.909002381, 0.0, 1.156437709, 0.0)


@pytest.fixture(scope="module")
def kin():
    """The xArm's description, parked and pulled toward OLD_RIG_REST."""
    import dataclasses

    kin = tm.Kinematics.from_repo(arm="xarm")
    model = kin.arm_model
    kin.arm_model = dataclasses.replace(model, rest=OLD_RIG_REST,
                                        posture=dataclasses.replace(model.posture, target=OLD_RIG_REST))
    return kin


@pytest.fixture(scope="module")
def motion():
    """motion.yaml with knots at the control rate, so the checks below see every planned tick, and the
    pen-down path on the page (pen.press.lift_m is a bench pressure knob, not choreography)."""
    motion = tm.load_motion()
    pen = {**motion["pen"], "mode": tm.PRESS, tm.PRESS: {**motion["pen"][tm.PRESS], "lift_m": 0.0}}
    return {**motion, "knot_rate_hz": motion["control_rate_hz"], "pen": pen,
            "draw": {**motion["draw"], "ends": tm.STOP}}


@pytest.fixture(scope="module")
def page():
    """A fixed page in xarm/base_link, z up out of the paper: the old rig's, not stack.yaml's configured
    page. The checks below are tuned to it: _pose_over's seed reaches it on a well-conditioned IK branch,
    page x runs along base x, and the touch's tracking lag decays within 0.1 s of the slow leg."""
    base_from_page = np.eye(4)
    base_from_page[:3, 3] = [0.400, 0.0, 0.150]
    return base_from_page


def _pose_over(kin, page, xy, height, q=None):
    q = np.array(kin.arm_model.rest) if q is None else q
    start = kin.fk(q)
    target = np.eye(4)
    target[:3, :3] = tm.plan.pen_rotation(page, start[:3, :3])
    target[:3, 3] = (page @ [xy[0], xy[1], height, 1.0])[:3]
    return kin.solve(target, q)


def _height(page, tip):
    return (tip - page[:3, 3]) @ page[:3, 2]


def _stroke(points, **extra):
    return {"op": "stroke", "id": "s0001", "ink": "black", "closed": False, "continues": False,
            "points_m": points, **extra}


SQUARE = [[-0.01, -0.01], [0.01, -0.01], [0.01, 0.01], [-0.01, 0.01], [-0.01, -0.01]]


def _segments(phase):
    """The phases in order, runs collapsed."""
    return [int(p) for i, p in enumerate(phase) if i == 0 or p != phase[i - 1]]


def test_kinematics_jacobian_matches_finite_differences(kin):
    q = np.array([0.2, 0.9, 1.1, -0.3, 0.4, 0.2, 0.003])
    jac = kin.jacobian(q)
    base = kin.fk(q)
    step = 1e-7
    for j in range(7):
        dq = np.zeros(7)
        dq[j] = step
        moved = kin.fk(q + dq)
        np.testing.assert_allclose((moved[:3, 3] - base[:3, 3]) / step, jac[:3, j], atol=1e-5)
        omega = tl.rotation_log(moved[:3, :3] @ base[:3, :3].T)
        np.testing.assert_allclose(omega[0] * omega[1] / step, jac[3:, j], atol=1e-5)


def test_kinematics_reads_joint_seven_limits_from_the_description(kin):
    import xml.etree.ElementTree as ET

    from tatbot_description import robot_description

    limit = ET.fromstring(robot_description(arms=("xarm",))).find("joint[@name='xarm/joint7']/limit")
    assert kin.joint_names[-1] == "xarm/joint7"
    assert (kin.lower[-1], kin.upper[-1]) == pytest.approx([float(limit.attrib[k]) for k in ("lower", "upper")])


def test_kinematics_names_a_missing_frame():
    from tatbot_description import robot_description

    urdf = robot_description(arms=("xarm",)).replace('"xarm/tcp"', '"xarm/pen"')
    with pytest.raises(ValueError, match="xarm/tcp"):
        tm.Kinematics(urdf, "xarm")


def test_a_lagging_tool_axis_is_a_plan_error(kin, motion, page):
    strict = {**motion, "clik": {**motion["clik"], "max_orientation_error_rad": 1e-9}}
    q = _pose_over(kin, page, (-0.01, -0.01), 0.02)
    with pytest.raises(tm.PlanError, match="tool axis"):
        tm.plan_op(_stroke(SQUARE), base_from_page=page, q_seed=q, kin=kin, motion=strict, speed_m_s=SPEED)
    traj = tm.plan_op(_stroke(SQUARE), base_from_page=page, q_seed=q, kin=kin, motion=motion, speed_m_s=SPEED)
    assert traj.info["max_orientation_error_rad"] <= motion["clik"]["max_orientation_error_rad"]


def test_the_pen_presses_or_rides_its_stroke_over_the_touched_page(kin, motion, page):
    """A touch finds the paper with the tip at the top of its stroke. press: the path presses pen.press.lift_m into
    the page and dwells pen.press.settle_s at touchdown; ride: it rides pen.ride.fraction of the fitted tool's
    stroke over it and dwells pen.ride.settle_s. A tool without the stroke facts, or whose tip sits inside its tube
    at the top of the stroke, cannot ride."""
    tool = SimpleNamespace(tool_id="pen", stroke_m=0.0035, tip_out_at_top_m=0.002)
    assert tm.pen_down(motion) == tm.PenDown(tm.PRESS, 0.0, motion["pen"]["press"]["settle_s"])
    riding = {**motion, "pen": {**motion["pen"], "mode": tm.RIDE}}
    riding["pen"][tm.RIDE] = dict(riding["pen"][tm.RIDE], fraction=0.5)
    ride = tm.pen_down(riding, tool)
    assert ride.machine and ride.height_m == pytest.approx(0.00175) and ride.settle_s == 0.0
    assert ride.describe().startswith("ride: the path 1.75 mm over the touched page, 0.50 of the 3.5 mm stroke")
    for bad in (None, SimpleNamespace(tool_id="old", stroke_m=0.0035, tip_out_at_top_m=None),
                SimpleNamespace(tool_id="needles", stroke_m=0.0035, tip_out_at_top_m=-0.0015)):
        with pytest.raises(ValueError):
            tm.pen_down(riding, bad)
    # a needle cartridge's touches and gauge meet its tube's end: the path is that end's height, and the needles
    # pass it by their reach, once recorded
    tube = {"calibration": {"contact_reference": "tube_end"}}
    needles = SimpleNamespace(tool_id="3rl", stroke_m=0.004, tip_out_at_top_m=None, raw=dict(tube, needle_reach_mm=3.0))
    needled = tm.pen_down(riding, needles)
    assert needled.machine and needled.height_m == pytest.approx(0.002) and needled.reach_m == pytest.approx(0.003)
    assert "nominal needle depth +1.00 mm at full extension" in needled.describe()
    unknown = tm.pen_down(riding, SimpleNamespace(tool_id="3rl", stroke_m=0.004, tip_out_at_top_m=None, raw=tube))
    assert unknown.reach_m is None and "needles" not in unknown.describe()
    q0 = _pose_over(kin, page, (0.0, 0.0), 0.03)
    pressed = tm.plan_op(_stroke(SQUARE), base_from_page=page, q_seed=q0, kin=kin, motion=motion, speed_m_s=SPEED)
    traj = tm.plan_op(_stroke(SQUARE), base_from_page=page, q_seed=q0, kin=kin, motion=motion, speed_m_s=SPEED,
                      pen=ride)
    assert np.abs(_height(page, traj.tip[traj.phase == tm.PHASE_DRAW]) - 0.00175).max() < 1e-4

    def settled(t):
        return np.count_nonzero(t.phase == tm.PHASE_SETTLE) / motion["knot_rate_hz"]

    assert settled(pressed) == pytest.approx(motion["pen"]["press"]["settle_s"], abs=0.02)
    assert settled(traj) <= 0.01   # no dwell at touchdown


def test_a_fading_stroke_rises_out_by_its_tools_fade_lift(kin, motion, page):
    """A whip's deposition 1 -> 0 over its second half rides (1 - deposition) of the fitted tool's fade lift higher:
    level, then rising 2 mm off the page by its end; only ever up. With no fade lift recorded it does not plan."""
    whip = _stroke([[-0.01, 0.0], [0.0, 0.0], [0.01, 0.0]], deposition=[1.0, 1.0, 0.0])
    with pytest.raises(ValueError, match="fade_lift_mm"):
        tm.plan.page_points(whip, page, 0.0)
    pen = tm.PenDown(tm.PRESS, 0.0, 0.0, fade_m=0.002)
    q0 = _pose_over(kin, page, (-0.01, 0.0), 0.03)
    traj = tm.plan_op(whip, base_from_page=page, q_seed=q0, kin=kin, motion=motion, speed_m_s=SPEED, pen=pen)
    tip = traj.tip[traj.phase == tm.PHASE_DRAW]
    x, height = (tip - page[:3, 3]) @ page[:3, 0], _height(page, tip)
    assert np.abs(height[x < -0.001]).max() < 1e-4                        # full ink: on the page
    assert height[-1] == pytest.approx(0.002, abs=1e-4)                   # lifted out at its end
    np.testing.assert_allclose(height[x > 0.001], 0.002 * x[x > 0.001] / 0.01, atol=1.5e-4)   # the ramp between
    assert np.all(np.diff(height[x > 0]) > -1e-5)                         # rising, never pressing back in


def test_the_hover_pen_draws_the_path_over_the_page_with_the_machine_off(kin, motion, page, tmp_path):
    """hover rehearses a drawing without a mark: the path pen.hover.height_m over the page, no tool facts needed,
    the machine off; motion.yaml refuses a hover under the page or above the stroke's standoff."""
    hovering = {**motion, "pen": {**motion["pen"], "mode": tm.HOVER}}
    hovering["pen"][tm.HOVER] = {"height_m": 0.006, "settle_s": 0.0}
    hover = tm.pen_down(hovering)
    assert not hover.machine and hover.height_m == 0.006
    assert hover.describe() == "hover: the path 6.00 mm over the touched page, the tattoo machine off"
    q0 = _pose_over(kin, page, (0.0, 0.0), 0.03)
    traj = tm.plan_op(_stroke(SQUARE), base_from_page=page, q_seed=q0, kin=kin, motion=hovering, speed_m_s=SPEED,
                      pen=hover)
    assert np.abs(_height(page, traj.tip[traj.phase == tm.PHASE_DRAW]) - 0.006).max() < 1e-4
    text = tm.motion_path().read_text()
    for bad in ("height_m: 0.0\n", "height_m: 0.012\n"):
        path = tmp_path / "motion.yaml"
        path.write_text(text.replace("height_m: 0.006", bad.strip(), 1))
        with pytest.raises(ValueError, match="pen.hover.height_m"):
            tm.load_motion(path)


def test_stroke_choreography(kin, motion, page):
    q0 = _pose_over(kin, page, (0.0, 0.0), 0.03)
    traj = tm.plan_op(_stroke(SQUARE), base_from_page=page, q_seed=q0, kin=kin, motion=motion, speed_m_s=SPEED)
    assert _segments(traj.phase) == [tm.PHASE_TRAVEL, tm.PHASE_DESCEND, tm.PHASE_SETTLE, tm.PHASE_DRAW, tm.PHASE_LIFT]
    dt = 1.0 / motion["control_rate_hz"]
    np.testing.assert_allclose(np.diff(traj.t), dt)
    assert traj.t[0] == 0.0
    np.testing.assert_allclose(traj.q[0], q0, atol=5e-6)  # the first tick tracks the seed
    assert np.all(traj.qd[-1] == 0.0)
    speed = np.linalg.norm(np.gradient(traj.tip, dt, axis=0), axis=1)
    height = np.array([_height(page, tip) for tip in traj.tip])
    draw = traj.phase == tm.PHASE_DRAW
    # pen down: on the page (the CLIK model error), at no more than the program speed, tcp z into the paper
    assert np.abs(height[draw]).max() < 1e-4
    assert speed[draw].max() <= SPEED * 1.02
    for q in traj.q[draw][::200]:
        np.testing.assert_allclose(kin.fk(q)[:3, 2], -page[:3, 2], atol=1e-3)
    # arc runs 0 .. the square's length while drawing and is NaN otherwise
    assert np.all(np.isnan(traj.arc_m[~draw]))
    assert traj.arc_m[draw][0] < 1e-6 and traj.arc_m[draw][-1] == pytest.approx(0.08, abs=1e-9)
    assert np.all(np.diff(traj.arc_m[draw]) >= 0.0)
    # descent: the last 7.5 mm (approach.final_m) at 3 mm/s; settle holds 1 s at the start; the lift ends 10 mm up
    final = (traj.phase == tm.PHASE_DESCEND) & (height < motion["approach"]["final_m"] - 2e-4)
    assert speed[final].max() <= motion["approach"]["final_m_s"] * 1.05
    settle = traj.phase == tm.PHASE_SETTLE
    assert np.count_nonzero(settle) * dt == pytest.approx(motion["pen"]["press"]["settle_s"], abs=2 * dt)
    assert height[-1] == pytest.approx(motion["approach"]["standoff_m"], abs=1e-4)
    assert speed[traj.phase == tm.PHASE_TRAVEL].max() <= motion["tip_speed"]["pen_up_max_m_s"]
    # joints within their caps
    pen_down = np.abs(traj.qd[draw, :6]).max()
    assert pen_down <= motion["joint_speed"]["pen_down_rad_s"]
    assert np.abs(traj.qd[:, :6]).max() <= motion["joint_speed"]["pen_up_rad_s"]
    assert traj.info["max_model_error_m"] < 1e-4


def test_explicit_ending_lift_and_incoming_continuation_are_independent(kin, motion, page):
    q0 = _pose_over(kin, page, (0.0, 0.0), 0.02)
    first = tm.plan_op(_stroke([[-0.01, 0.0], [0.0, 0.0]]), base_from_page=page, q_seed=q0, kin=kin,
                       motion=motion, speed_m_s=SPEED, lift_at_end=False)
    assert tm.PHASE_LIFT not in set(first.phase.tolist())
    assert _segments(first.phase)[-1] == tm.PHASE_DRAW
    second = tm.plan_op(_stroke([[0.0, 0.0], [0.0, 0.01]], continues=True), base_from_page=page, q_seed=first.q[-1], kin=kin,
                        motion=motion, speed_m_s=SPEED, pen_down_at_start=True)
    assert _segments(second.phase) == [tm.PHASE_DRAW, tm.PHASE_LIFT]
    assert second.info["joined"]
    heights = [_height(page, tip) for tip in second.tip[second.phase == tm.PHASE_DRAW]]
    assert np.abs(heights).max() < 1e-4


def test_resume_from_an_arc_position(kin, motion, page):
    op = _stroke(SQUARE)
    # the tip is on the path 30 mm in (after a latch): join pen down and draw the remaining 50 mm
    q_at = _pose_over(kin, page, (0.01, 0.0), 0.0)
    traj = tm.plan_op(op, base_from_page=page, q_seed=q_at, kin=kin, motion=motion, speed_m_s=SPEED,
                      from_arc_m=0.03, pen_down_at_start=True)
    assert traj.info["joined"] and _segments(traj.phase) == [tm.PHASE_DRAW, tm.PHASE_LIFT]
    assert tm.joins(op, kin.fk(q_at)[:3, 3], base_from_page=page, motion=motion, from_arc_m=0.03)   # plan_op's test
    draw = traj.arc_m[traj.phase == tm.PHASE_DRAW]
    assert draw[0] == pytest.approx(0.03) and draw[-1] == pytest.approx(0.08)
    # the tip 2 mm off its path: lift off the page, then travel, descend and settle at the arc point
    q_off = _pose_over(kin, page, (0.01, 0.002), 0.0)
    traj = tm.plan_op(op, base_from_page=page, q_seed=q_off, kin=kin, motion=motion, speed_m_s=SPEED,
                      from_arc_m=0.03, pen_down_at_start=True)
    assert _segments(traj.phase) == [tm.PHASE_LIFT, tm.PHASE_TRAVEL, tm.PHASE_DESCEND, tm.PHASE_SETTLE,
                                     tm.PHASE_DRAW, tm.PHASE_LIFT]
    assert not tm.joins(op, kin.fk(q_off)[:3, 3], base_from_page=page, motion=motion, from_arc_m=0.03)
    settle = traj.tip[traj.phase == tm.PHASE_SETTLE][-1]
    np.testing.assert_allclose(settle, (page @ [0.01, 0.0, 0.0, 1.0])[:3], atol=1e-4)
    # never dragged: every pen-up row before the descent stays above the page
    heights = np.array([_height(page, tip) for tip in traj.tip])
    travel = traj.phase == tm.PHASE_TRAVEL
    assert heights[travel].min() >= motion["approach"]["standoff_m"] - 1.5e-3


def test_a_lift_planned_beside_another_thread_is_the_lift_alone(kin, motion, page, monkeypatch):
    """One Kinematics in two threads (the stroke pre-planner beside the arm's own): with one pinocchio data between
    them each read the other's placements, and a lift planned beside a stroke's plan trailed its reference 19 mm
    (2026-10-21). Each thread now has its own data, so the plan is the one planned alone, to the bit. The other
    thread runs where it did harm, between a Jacobian's computation and the read of its placement, every time."""
    import threading

    import pinocchio

    q, other = _pose_over(kin, page, (0.0, 0.0), 0.0), _pose_over(kin, page, (0.03, 0.02), 0.03)
    alone = tm.plan_lift(q_seed=q, direction=page[:3, 2], distance_m=0.02, kin=kin, motion=motion)
    jacobian, mine = pinocchio.computeFrameJacobian, threading.get_ident()

    def beside(*args):   # the other thread's FK and Jacobian, run to their end after each of this thread's Jacobians
        out = jacobian(*args)
        if threading.get_ident() == mine:
            thread = threading.Thread(target=lambda: (kin.evaluate(other), kin.fk(other)))
            thread.start()
            thread.join()
        return out

    monkeypatch.setattr(pinocchio, "computeFrameJacobian", beside)
    planned = tm.plan_lift(q_seed=q, direction=page[:3, 2], distance_m=0.02, kin=kin, motion=motion)
    np.testing.assert_array_equal(planned.q, alone.q)


def test_a_travel_to_where_the_pen_stands_plans(kin, motion, page):
    """A gauge hold at the pose the ready move just reached: the travel is IK round-off long, never a stall."""
    q0 = _pose_over(kin, page, (0.0, 0.0), 0.03)
    for offset_m in (0.0, 1e-8, 5e-6):
        target = kin.fk(q0)
        target[0, 3] += offset_m
        traj = tm.plan_travel(q_seed=q0, base_from_tcp=target, kin=kin, motion=motion)
        np.testing.assert_allclose(traj.tip[-1], target[:3, 3], atol=1e-6)
        assert set(traj.phase.tolist()) == {tm.PHASE_TRAVEL}

def test_a_short_hop_takes_the_same_samples_whatever_the_last_bit_of_its_normals():
    """The simulator's two drivers planned a setup hop one tick apart (2026-11-08): a short hop's longest leg is
    its rise, 120 sampling steps exactly, and a unit normal one bit over made it 121."""
    here, there, rise = np.array([0.30, 0.00, 0.10]), np.array([0.31, 0.00, 0.10]), 0.020
    counts = set()
    for turn in np.linspace(0.0, 1.2, 200):   # normals of unit length to the last bit or two
        up = np.array([np.sin(turn) * 0.3, np.sin(turn) * 0.4, np.cos(turn)])
        up[:2] *= np.sqrt(max(0.0, 1.0 - up[2] ** 2)) / max(float(np.linalg.norm(up[:2])), 1e-300)
        counts.add(len(tm.hop_via(here, up, there, up, rise)))
    assert counts == {round(3.0 * rise / tm.plan.HOP_STEP_M) - 1}


def test_a_hop_rises_off_one_hold_and_comes_down_onto_the_next_in_one_move(kin, motion, page):
    """Two gauge holds 35 mm apart 10 mm over the page: one pen-up move from rest to rest that leaves along the
    normal, stays over the chord between them, 0.75 of the rise over it midway, and comes down the normal onto the
    next; it takes less time than the lift, and the travel from its top, it stands for (2026-10-20: 4.1 s and 3.5-4.2 s,
    with a ~1 s stop between)."""
    q0 = _pose_over(kin, page, (-0.0175, 0.0), 0.010)
    here, there = kin.fk(q0), kin.fk(_pose_over(kin, page, (0.0175, 0.0), 0.010))
    up, rise = page[:3, 2], motion["touch"]["lift_m"]
    via = tm.hop_via(here[:3, 3], up, there[:3, 3], up, rise)
    way = np.vstack([here[:3, 3], *via, there[:3, 3]])
    assert np.linalg.norm(np.diff(way, axis=0), axis=1).max() <= tm.plan.HOP_STEP_M
    for step in (way[1] - way[0], way[-2] - way[-1]):   # off the one and onto the other along the normal
        assert step @ up / np.linalg.norm(step) > 0.99
    hop = tm.plan_travel(q_seed=q0, base_from_tcp=there, kin=kin, motion=motion, via=via)
    np.testing.assert_allclose(hop.tip[-1], there[:3, 3], atol=2e-4)
    assert np.allclose(hop.qd[[0, -1]], 0.0, atol=2e-3) and set(hop.phase.tolist()) == {tm.PHASE_TRAVEL}
    over = (hop.tip - here[:3, 3]) @ up                  # the ends stand alike over the page: over the chord
    assert over.min() >= -2e-4 and over.max() == pytest.approx(0.75 * rise, abs=0.001)
    assert hop.info["max_joint_speed_rad_s"] <= motion["joint_speed"]["pen_up_rad_s"]
    lift = tm.plan_lift(q_seed=q0, direction=up, distance_m=rise, kin=kin, motion=motion)
    travel = tm.plan_travel(q_seed=lift.q[-1], base_from_tcp=there, kin=kin, motion=motion)
    assert hop.duration_s < 0.7 * (lift.duration_s + travel.duration_s)


def test_a_pre_planned_travel_begins_where_the_arm_stands(kin, motion, page):
    """A hover travel pre-planned from a stroke's untrimmed end, the arm 1.5 mm under it on the pen trim: sent as it is,
    the controller would close the gap within its first knot (up to 1.6 rad/s, 2026-10-20). Blended, it starts at the
    measured joints and is the plan again after START_BLEND_S, its extra joint speed within 15/8 of the offset over
    that, its knots' velocities their positions' derivative."""
    q0 = _pose_over(kin, page, (0.0, 0.0), 0.010)
    travel = tm.plan_travel(q_seed=q0, base_from_tcp=kin.fk(_pose_over(kin, page, (0.02, 0.01), 0.010)), kin=kin,
                            motion=motion)
    arm = _pose_over(kin, page, (0.0, 0.0), 0.0085, q=q0)
    out = tm.blend_start(travel, arm, kin)
    np.testing.assert_allclose(out.q[0], arm, atol=1e-12)
    np.testing.assert_allclose(out.tip[0], kin.fk(arm)[:3, 3], atol=1e-9)
    late = travel.t >= tm.plan.START_BLEND_S
    np.testing.assert_allclose(out.q[late], travel.q[late])
    np.testing.assert_allclose(out.tip[late], travel.tip[late])
    np.testing.assert_allclose(out.qd[[0, -1]], travel.qd[[0, -1]])
    extra = out.qd - travel.qd
    assert np.abs(extra).max() <= 15.0 / 8.0 * np.abs(arm - q0).max() / tm.plan.START_BLEND_S * 1.001
    np.testing.assert_allclose(np.gradient(out.q - travel.q, out.t, axis=0)[1:-1], extra[1:-1], atol=2e-5)
    assert out.info["start_blend_rad"] > 0.0 and tm.blend_start(travel, travel.q[0], kin) is travel


def test_a_slow_joint_cap_slows_the_travel_until_it_fits(kin, motion, page):
    slow = {**motion, "joint_speed": {**motion["joint_speed"], "pen_up_rad_s": 0.02}}
    q0 = _pose_over(kin, page, (0.0, 0.0), 0.03)
    target = kin.fk(_pose_over(kin, page, (0.03, -0.04), 0.05))
    fast = tm.plan_travel(q_seed=q0, base_from_tcp=target, kin=kin, motion=motion)
    slowed = tm.plan_travel(q_seed=q0, base_from_tcp=target, kin=kin, motion=slow)
    assert slowed.info["slowdowns"] and slowed.duration_s > fast.duration_s
    assert np.abs(slowed.qd[:, :6]).max() <= 0.02 * 1.001


def test_touch_descends_fast_then_slow_with_the_wiggle(kin, motion, page):
    q0 = _pose_over(kin, page, (0.0, 0.0), 0.012)
    start = kin.fk(q0)
    down = -page[:3, 2]
    traj = tm.plan_touch(q_seed=q0, start_base_from_tcp=start, direction=down, max_travel_m=0.02, kin=kin,
                         motion=motion, prior_distance_m=0.012)
    assert _segments(traj.phase) == [tm.PHASE_SETTLE, tm.PHASE_DESCEND, tm.PHASE_TOUCH]
    dt = 1.0 / motion["control_rate_hz"]
    along = (traj.tip - start[:3, 3]) @ down
    touch = traj.phase == tm.PHASE_TOUCH
    fast = traj.phase == tm.PHASE_DESCEND
    assert along[fast].max() <= 0.012 - motion["touch"]["slow_above_m"] + 1e-4
    assert along[-1] == pytest.approx(0.02, abs=1e-4)
    axial = np.gradient(along, dt)
    assert axial[touch][40:].max() <= motion["touch"]["slow_m_s"] * 1.05  # the FK tip trails the switch by ~0.1 s
    assert axial[fast].max() <= motion["touch"]["fast_m_s"] * 1.01
    lateral = traj.tip - start[:3, 3] - np.outer(along, down)
    assert np.linalg.norm(lateral[touch], axis=1).max() == pytest.approx(motion["touch"]["wiggle_amplitude_m"], rel=0.05, abs=1e-5)
    assert np.linalg.norm(lateral[~touch], axis=1).max() < 1e-4
    assert tm.guard_arm_time_s(traj) == pytest.approx(traj.t[np.argmax(touch)])
    # without a prior the whole search is slow
    blind = tm.plan_touch(q_seed=q0, start_base_from_tcp=start, direction=down, max_travel_m=0.04, kin=kin,
                          motion=motion)
    assert tm.PHASE_DESCEND not in set(blind.phase.tolist())
    assert ((blind.tip[-1] - start[:3, 3]) @ down) == pytest.approx(motion["touch"]["search_m"], abs=1e-4)


def test_touch_travels_to_a_distant_start_first(kin, motion, page):
    q0 = _pose_over(kin, page, (0.0, 0.0), 0.03)
    start = kin.fk(_pose_over(kin, page, (0.02, 0.0), 0.012))
    traj = tm.plan_touch(q_seed=q0, start_base_from_tcp=start, direction=-page[:3, 2], max_travel_m=0.02, kin=kin,
                         motion=motion, prior_distance_m=0.012)
    assert _segments(traj.phase)[:2] == [tm.PHASE_TRAVEL, tm.PHASE_SETTLE]


def test_touch_travels_through_its_via_points(kin, motion, page):
    q0 = _pose_over(kin, page, (0.0, 0.0), 0.012)
    here = kin.fk(q0)[:3, 3]
    start = kin.fk(_pose_over(kin, page, (0.02, 0.0), 0.012))
    up = np.array([here[0], here[1], here[2] + 0.02])
    over = np.array([start[0, 3], start[1, 3], up[2]])
    traj = tm.plan_touch(q_seed=q0, start_base_from_tcp=start, direction=-page[:3, 2], max_travel_m=0.02, kin=kin,
                         motion=motion, prior_distance_m=0.012, via=[up, over])
    travel = traj.tip[traj.phase == tm.PHASE_TRAVEL]
    for point in (up, over, start[:3, 3]):
        assert np.linalg.norm(travel - point, axis=1).min() < 2e-4
    across = travel[(travel[:, 2] > up[2] - 1e-4)]
    assert len(across) and np.ptp(across[:, 0]) > 0.015   # the move across stays up on the clearance plane


def test_a_probe_touch_goes_no_farther_past_the_expected_contact_than_the_stylus_allows(motion):
    probe = motion["probe"]
    assert tm.probe_travel_m(np.array([0.0, 0.0, -1.0]), 0.004, motion) == pytest.approx(0.004 + probe["axial_cap_m"])
    assert tm.probe_travel_m(np.array([0.0, 2.0, 0.0]), 0.004, motion) == pytest.approx(0.004 + probe["lateral_cap_m"])
    # a normal at 40 deg elevation: the stylus's axial budget binds first
    slant = np.array([np.cos(np.radians(40.0)), 0.0, -np.sin(np.radians(40.0))])
    past = tm.probe_travel_m(slant, 0.004, motion) - 0.004
    assert past * np.sin(np.radians(40.0)) == pytest.approx(probe["axial_cap_m"])
    assert past * np.cos(np.radians(40.0)) < probe["lateral_cap_m"]


def test_to_knots_resamples_the_plan(kin, motion, page):
    q0 = _pose_over(kin, page, (0.0, 0.0), 0.03)
    traj = tm.plan_op(_stroke(SQUARE), base_from_page=page, q_seed=q0, kin=kin, motion=motion, speed_m_s=SPEED)
    knots = tm.to_knots(traj, 100.0)
    assert np.all(np.diff(knots.t) > 0.0) and np.diff(knots.t).max() <= 0.01 + 1e-12
    assert knots.t[0] == 0.0 and knots.t[-1] == traj.t[-1]
    np.testing.assert_allclose(knots.q[::1][:-1], traj.q[::4][:len(knots.t) - 1], atol=1e-12)
    np.testing.assert_allclose(knots.q[-1], traj.q[-1])
    assert np.all(knots.qd[-1] == 0.0)
    assert set(knots.phase.tolist()) == set(traj.phase.tolist())
    # JTC's cubic between knots stays within 5 um of the 400 Hz plan
    for k in range(0, len(knots.t) - 1, 50):
        h = knots.t[k + 1] - knots.t[k]
        u = 0.5
        mid = ((2 * u**3 - 3 * u**2 + 1) * knots.q[k] + (u**3 - 2 * u**2 + u) * h * knots.qd[k]
               + (-2 * u**3 + 3 * u**2) * knots.q[k + 1] + (u**3 - u**2) * h * knots.qd[k + 1])
        exact = traj.q[int(round((knots.t[k] + 0.5 * h) * motion["control_rate_hz"]))]
        assert np.abs(mid - exact)[:6].max() * 0.45 < 5e-6


@pytest.mark.parametrize("lift_at_end", [False, True])
def test_resampling_preserves_the_physical_finish_or_its_absence(kin, motion, page, lift_at_end):
    # A tight end window may contain just the final knot, or fall between
    # two samples when the stroke lifts. The second resampling must distinguish them.
    motion = {**motion, "resume_reapproach_m": 0., "knot_rate_hz": 100.,
              "draw": {**motion["draw"], "ends": tm.STOP}}
    op = _stroke([[0., 0.], [.01001, 0.]])
    seed = _pose_over(kin, page, (0., 0.), 0.)
    traj = tm.plan_op(op, base_from_page=page, q_seed=seed, kin=kin, motion=motion, speed_m_s=.01,
                      pen_down_at_start=True, lift_at_end=lift_at_end, pen=tm.PenDown(tm.HOVER, 0., 0.),
                      design_points_m=[[0., 0.], [.012, 0.]])
    if not lift_at_end:
        assert np.diff(traj.t[-2:])[0] < .005
    assert traj.info["finish_knot"] == (len(traj.t) if lift_at_end else len(traj.t) - 1)
    for rate in (100., 50.):
        sent = tm.to_knots(traj, rate)
        assert sent.info["finish_knot"] == (len(sent.t) if lift_at_end else len(sent.t) - 1)


def test_planners_return_knots_at_the_configured_rate(kin, page, motion):
    motion = {**motion, "knot_rate_hz": tm.load_motion()["knot_rate_hz"]}
    q0 = _pose_over(kin, page, (0.0, 0.0), 0.03)
    traj = tm.plan_op(_stroke(SQUARE), base_from_page=page, q_seed=q0, kin=kin, motion=motion, speed_m_s=SPEED)
    assert np.diff(traj.t).max() == pytest.approx(1.0 / motion["knot_rate_hz"])
    assert traj.info["knot_rate_hz"] == motion["knot_rate_hz"] and np.all(traj.qd[-1] == 0.0)


def test_dispatch_drift(kin, motion, page):
    q0 = _pose_over(kin, page, (0.0, 0.0), 0.03)
    traj = tm.plan_op(_stroke(SQUARE), base_from_page=page, q_seed=q0, kin=kin, motion=motion, speed_m_s=SPEED)
    assert tm.dispatch_drift(traj, q0, kin, motion)["ok"]
    moved = q0.copy()
    moved[0] += 0.015
    pen_up = tm.dispatch_drift(traj, moved, kin, motion)
    assert not pen_up["pen_down"] and pen_up["joint_rad"] == pytest.approx(0.015, abs=2e-6) and not pen_up["ok"]
    moved[0] = q0[0] + 0.004  # ~1.4 mm at the tip over a 0.35 m lever
    drift = tm.dispatch_drift(traj, moved, kin, motion)
    assert drift["ok"] and not tm.dispatch_drift(traj, moved, kin, motion, pen_down=True)["ok"]


def test_closed_stroke_and_dot(kin, motion, page):
    q0 = _pose_over(kin, page, (0.0, 0.0), 0.03)
    ring = tm.plan_op(_stroke(SQUARE[:-1], closed=True), base_from_page=page, q_seed=q0, kin=kin, motion=motion,
                      speed_m_s=SPEED)
    assert ring.info["stroke_m"] == pytest.approx(0.08)
    dot = tm.plan_op(_stroke([[0.005, 0.005]]), base_from_page=page, q_seed=q0, kin=kin, motion=motion,
                     speed_m_s=SPEED)
    assert _segments(dot.phase)[-2:] == [tm.PHASE_DRAW, tm.PHASE_LIFT]


def test_a_trim_moves_the_pen_along_the_page_normal(kin, motion, page):
    """A stroke plan carries its depth axis (the page normal) and dq_dh, so composing a trim moves every knot's
    tip that far along the normal on the plan's own joints: within 0.1 um at a 0.1 mm step and 35 um at the 4 mm trim limit in motion.yaml, with the tool's rotation held."""
    q0 = _pose_over(kin, page, (-0.01, -0.01), 0.01)
    traj = tm.plan_op(_stroke(SQUARE), base_from_page=page, q_seed=q0, kin=kin, motion=motion, speed_m_s=SPEED)
    np.testing.assert_allclose(traj.axis, np.broadcast_to(page[:3, 2], traj.axis.shape), atol=1e-12)
    rows = slice(None, None, 37)
    limit = motion["pen"]["trim"]["limit_m"]
    for h, tol in ((0.0001, 1e-7), (-limit, 3.5e-5), (limit, 3.5e-5)):
        moved = tm.compose(traj, tm.Trim(h))
        for qa, qb in zip(traj.q[rows], moved.q[rows], strict=True):
            a, b = kin.fk(qa), kin.fk(qb)
            np.testing.assert_allclose(b[:3, 3] - a[:3, 3], h * page[:3, 2], atol=tol)
            assert tl.rotation_angle(a[:3, :3].T @ b[:3, :3]) < 1e-5
        np.testing.assert_allclose(moved.tip - traj.tip, h * traj.axis)
        assert moved.info["trim"] == tm.Trim(h)


def test_a_dwell_holds_a_stroke_plan_at_its_first_pen_down_knot_for_the_keys(kin, motion, page):
    """The depth hold's goal: a stroke's own approach to its first pen-down knot, where a stopping stroke stands still,
    then that knot held for the window; a trim there moves the tip along the page normal and nowhere else. A later
    window is the held knot alone."""
    q0 = _pose_over(kin, page, (-0.01, -0.01), 0.01)
    traj = tm.plan_op(_stroke(SQUARE), base_from_page=page, q_seed=q0, kin=kin, motion=motion, speed_m_s=SPEED,
                      design_points_m=SQUARE)
    down = int(np.flatnonzero(traj.phase == tm.PHASE_DRAW)[0])
    assert np.abs(traj.qd[down]).max() < 4e-5
    dt = float(traj.t[1] - traj.t[0])
    hold = tm.dwell(traj, 0, down, 4.0, dt)
    assert "finish_knot" not in hold.info and "finish_knot" in traj.info
    assert hold.t[-1] == pytest.approx(traj.t[down] + 4.0) and np.all(np.diff(hold.t) > 0)
    np.testing.assert_array_equal(hold.q[:down + 1], traj.q[:down + 1])
    assert np.all(hold.q[down:] == traj.q[down]) and not hold.qd[down:].any()
    cfg = motion["pen"]["trim"]
    pressed = tm.compose(hold, tm.Trim(0.001).to(float(hold.t[down]) + 0.5, -0.001, cfg))
    np.testing.assert_allclose(pressed.tip[-1] - hold.tip[-1], -0.001 * page[:3, 2], atol=1e-12)
    np.testing.assert_allclose(kin.fk(pressed.q[-1])[:3, 3] - kin.fk(hold.q[-1])[:3, 3], -0.001 * page[:3, 2], atol=5e-6)
    again = tm.dwell(traj, down, down, 2.0, dt)
    assert again.t[0] == 0.0 and again.t[-1] == pytest.approx(2.0) and np.all(again.q == traj.q[down])


def test_a_trim_change_eases_in_ahead_and_leaves_the_past_alone(kin, motion, page):
    """A change mid-goal: the composed goal is the running one until the change starts, then a quintic ramp no
    faster than pen.trim speed_m_s, its velocity feed-forward the composed joints' own rate."""
    cfg = motion["pen"]["trim"]
    q0 = _pose_over(kin, page, (-0.01, -0.01), 0.01)
    traj = tm.plan_op(_stroke(SQUARE), base_from_page=page, q_seed=q0, kin=kin, motion=motion, speed_m_s=SPEED)
    running = tm.Trim(-0.0003)
    trim = running.to(5.0, -0.0003 - 0.002, cfg)
    t0, span, a, b = trim.ramps[-1]
    assert (t0, a, b) == (5.0, -0.0003, pytest.approx(-0.0023)) and span == pytest.approx(1.875, rel=1e-6)
    assert trim.settled_s() == pytest.approx(6.875) and trim.end_m == pytest.approx(-0.0023)
    assert running.to(1.0, -0.0004, cfg).ramps[-1][1] == cfg["min_s"]
    before, after = tm.compose(traj, running), tm.compose(traj, trim)
    early = traj.t < t0
    np.testing.assert_array_equal(after.q[early], before.q[early])
    np.testing.assert_array_equal(after.qd[early], before.qd[early])
    t = np.linspace(0.0, 8.0, 801)
    assert np.abs(np.diff(trim.value(t))).max() <= cfg["speed_m_s"] * 0.01 + 1e-12
    ramp = (traj.t > t0) & (traj.t < t0 + span)
    rate = np.gradient(after.q, traj.t, axis=0)
    assert np.abs(rate[ramp] - after.qd[ramp]).max() < 0.02 * np.abs(after.qd[ramp]).max()
    assert after.qd[-1].tolist() == [0.0] * 7


def test_only_planned_strokes_carry_a_depth_axis(kin, motion, page):
    q0 = _pose_over(kin, page, (0.0, 0.0), 0.03)
    above = kin.fk(q0)
    above[2, 3] += 0.01
    travel = tm.plan_travel(q_seed=q0, base_from_tcp=above, kin=kin, motion=motion)
    assert travel.axis is None and travel.dq_dh is None
    with pytest.raises(ValueError, match="no depth axis"):
        tm.compose(travel, tm.Trim(0.0001))


def test_a_hover_stops_over_the_strokes_start_and_the_stroke_descends_from_it(kin, motion, page):
    """Stencil tracking's stop: at rest at the standoff over the start, pen rotation; the stroke from there
    turns straight down."""
    op = _stroke([[0.004, 0.002], [0.014, 0.002]])
    q0 = _pose_over(kin, page, (-0.02, -0.01), 0.03)
    hover = tm.plan_hover(op, base_from_page=page, q_seed=q0, kin=kin, motion=motion)
    standoff = motion["approach"]["standoff_m"]
    start = (page @ [0.004, 0.002, tm.pen_down(motion).height_m + standoff, 1.0])[:3]
    assert np.linalg.norm(hover.tip[-1] - start) < 2e-4
    assert np.allclose(hover.qd[-1], 0.0) and hover.axis is None
    assert set(_segments(hover.phase)) <= {tm.PHASE_TRAVEL}
    end = kin.fk(hover.q[-1])
    np.testing.assert_allclose(end[:3, 2], -page[:3, 2], atol=1e-3)            # the drawing rotation
    stroke = tm.plan_op(op, base_from_page=page, q_seed=hover.q[-1], kin=kin, motion=motion, speed_m_s=SPEED)
    travel = stroke.phase == tm.PHASE_TRAVEL
    assert not travel.any() or np.linalg.norm(stroke.tip[travel] - start, axis=1).max() < 1e-3


class _Cartesian:
    """A six-joint plant whose joints are the tip (q[:3]) and a fixed tool (q[3:6]), for the guard band alone."""
    arm, n, revolute = "plant", 6, slice(0, 6)
    joint_names = [f"j{i}" for i in range(6)]
    lower, upper = np.zeros(6), np.ones(6)

    def evaluate(self, q):
        jac = np.zeros((6, 6))
        jac[:3, :3], jac[3:, 3:6] = np.eye(3), np.eye(3)
        return np.asarray(q[:3], float).copy(), np.eye(3), jac

    def fk(self, q):
        pose = np.eye(4)
        pose[:3, 3] = np.asarray(q[:3], float)
        return pose


def test_a_plan_may_start_inside_the_joint_margin_and_never_goes_farther_toward_the_stop():
    """A start already inside the margin (as on 2026-10-21, when a snag trip left the arm ~1 deg off joint 1's
    stop) failed every plan from it, the withdraw too, at sample 0 and ended the run."""
    from tatbot_motion.clik import PlanError, clik

    cfg = {"damping": 0.02, "position_gain_s": 4.0, "orientation_gain_s": 2.0, "joint_limit_margin_rad": 0.0333}
    q0, n, dt = np.array([0.5, 0.0166, 0.5, 0.5, 0.5, 0.5]), 50, 0.01

    def plan(dy):
        p = np.array([[0.5, 0.0166 + dy * k / n, 0.5] for k in range(1, n + 1)])
        v = np.tile([0.0, dy / (n * dt), 0.0], (n, 1))
        return clik(_Cartesian(), q0, p, v, np.repeat(np.eye(3)[None], n, 0), dt, cfg)

    assert plan(+0.05).q[-1, 1] == pytest.approx(0.0666, abs=2e-3)   # back out of the margin
    with pytest.raises(PlanError, match="guarded limit"):
        plan(-0.01)                                                    # toward the stop: refused


def test_guarded_limit_plan_error_reports_start_planned_guarded_and_urdf_bounds():
    """A guarded-limit PlanError distinguishes the planned sample from the start value, the effective guarded
    bounds (with joint_limit_margin_rad, relaxed to q0 when starting inside it) and the URDF limits."""
    from tatbot_motion.clik import PlanError, clik

    cfg = {"damping": 0.02, "position_gain_s": 4.0, "orientation_gain_s": 2.0, "joint_limit_margin_rad": 0.0333}
    dt = 0.01
    rot = np.repeat(np.eye(3)[None], 4, 0)
    # Starting just below the upper guarded limit (0.9667) and stepping past it at sample 0
    q_hi = np.array([0.5, 0.9666, 0.5, 0.5, 0.5, 0.5])
    p_hi = np.array([[0.5, 0.9666 + 0.002 * k, 0.5] for k in range(4)])
    v_hi = np.tile([0.0, 0.2, 0.0], (4, 1))
    with pytest.raises(PlanError) as exc_hi:
        clik(_Cartesian(), q_hi, p_hi, v_hi, rot, dt, cfg)
    msg_hi = str(exc_hi.value)
    assert "joint j1 reaches its guarded limit at sample 0:" in msg_hi
    assert "planned 0.9686 rad from start 0.9666 rad" in msg_hi
    assert "guarded [0.0333, 0.9667] rad, URDF [0.0000, 1.0000] rad" in msg_hi
    # Starting already inside the lower margin (0.0166 < 0.0333): the guarded lower bound relaxes to start
    q_lo = np.array([0.5, 0.0166, 0.5, 0.5, 0.5, 0.5])
    p_lo = np.array([[0.5, 0.0166 - 0.002 * k, 0.5] for k in range(4)])
    v_lo = np.tile([0.0, -0.2, 0.0], (4, 1))
    with pytest.raises(PlanError) as exc_lo:
        clik(_Cartesian(), q_lo, p_lo, v_lo, rot, dt, cfg)
    msg_lo = str(exc_lo.value)
    assert "joint j1 reaches its guarded limit at sample 0:" in msg_lo
    assert "planned 0.0146 rad from start 0.0166 rad" in msg_lo
    assert "guarded [0.0166, 0.9667] rad, URDF [0.0000, 1.0000] rad" in msg_lo


@pytest.mark.parametrize("dy", [0., .01], ids=["nominal", "nearby_joint_approaching_guard"])
def test_inward_posture_backs_a_joint_out_of_the_margin(motion, dy):
    from tatbot_motion.clik import JointLimitError, clik

    class Redundant(_Cartesian):
        n, revolute = 7, slice(0, 7)
        joint_names = [f"j{i}" for i in range(7)]
        lower, upper = np.zeros(7), np.ones(7)
        arm_model = SimpleNamespace(posture=SimpleNamespace(target=np.full(7, .5), gain_s=1.,
                                                           weights=np.ones(7), max_rad_s=1.))

        def evaluate(self, q):
            pos, rot, jac = super().evaluate(q)
            pos[0] += q[6]   # j0 and j6 share the x task
            return pos, rot, np.column_stack((jac, jac[:, 0]))

    kin = Redundant()
    cfg = motion["clik"]
    margin = cfg["joint_limit_margin_rad"]
    q0 = np.full(7, .5)
    q0[0] = kin.upper[0] - np.deg2rad(1)
    q0[1] = kin.upper[1] - 1.5 * margin   # positive dy triggers the guarded pass
    dt, ticks = .01, 20

    def plan(dx):
        velocity = np.tile([dx, dy, 0.], (ticks, 1))
        position = kin.evaluate(q0)[0] + np.arange(ticks)[:, None] * dt * velocity
        return clik(kin, q0, position, velocity, np.tile(np.eye(3), (ticks, 1, 1)), dt, cfg)

    recovered = plan(.04)
    assert np.all(recovered.q[:, 0] < q0[0])
    assert recovered.q[-1, 0] < kin.upper[0] - margin
    with pytest.raises(JointLimitError, match="j0 reaches its guarded limit at sample 0"):
        plan(1.2)


def test_nonfinite_tick_takes_precedence_over_earlier_joint_guard(motion, monkeypatch):
    from tatbot_motion.clik import PlanError, _Solve, clik

    monkeypatch.setattr(_Solve, "chain", lambda *args: np.array([100., 0., 0., 0., 0., np.nan]))
    q0 = np.full(6, .5)
    with pytest.raises(PlanError, match="j5 is non-finite at sample 0"):
        clik(_Cartesian(), q0, [q0[:3]], [[0., 0., 0.]], [np.eye(3)], .01, motion["clik"])


def test_plan_touch_without_a_slow_leg_does_not_crash_on_empty_touch_rows(motion):
    """When prior_distance_m - slow_above_m >= max_travel_m, fast_len equals total and no PHASE_TOUCH
    rows exist; plan_touch must produce a fast-only descent instead of indexing empty slow_rows."""
    q0 = np.full(6, 0.5)
    kin = _Cartesian()
    start = kin.fk(q0)
    traj = tm.plan_touch(q_seed=q0, start_base_from_tcp=start, direction=np.array([0.0, 0.0, -1.0]),
                         max_travel_m=0.010, kin=kin, motion=motion, prior_distance_m=0.025)
    assert _segments(traj.phase) == [tm.PHASE_SETTLE, tm.PHASE_DESCEND]
    assert tm.guard_arm_time_s(traj) is None
    assert traj.tip[-1, 2] == pytest.approx(0.490, abs=1e-4)


def test_travel_with_via_slows_every_chord_for_a_tight_joint_cap(motion):
    kin = _Cartesian()
    q0 = np.full(6, 0.5)
    slow = {**motion, "joint_speed": {**motion["joint_speed"], "pen_up_rad_s": 0.005}}
    target = kin.fk(q0)
    target[0, 3] += 0.04
    via = [np.array([0.501, 0.5, 0.5]), np.array([0.52, 0.5, 0.52])]
    travel = tm.plan_travel(q_seed=q0, base_from_tcp=target, kin=kin, motion=slow, via=via)
    assert travel.info["slowdowns"] and travel.info["max_joint_speed_rad_s"] <= 0.005


@pytest.mark.parametrize("gap_m", [0.0, 0.0005, 0.00098, 0.0011])
def test_a_touch_goes_back_to_its_start_from_any_gap(motion, gap_m):
    """2026-12-28: a second try from 0.98 mm under its start, where a missed touch had left the arm, was refused."""
    kin, q0 = _Cartesian(), np.full(6, 0.5)
    start = kin.fk(q0)
    start[2, 3] += gap_m
    traj = tm.plan_touch(q_seed=q0, start_base_from_tcp=start, direction=[0., 0., -1.], max_travel_m=0.007, kin=kin,
                         motion=motion, prior_distance_m=0.006, speed_m_s=motion["probe"]["slow_m_s"], keep_contact_feed=True)
    assert (tm.PHASE_TRAVEL in traj.phase) == (gap_m > 0.0002)
    settled = traj.tip[np.flatnonzero(traj.phase == tm.PHASE_SETTLE)[-1]]
    assert settled == pytest.approx(start[:3, 3], abs=1e-4)
    assert traj.tip[-1, 2] == pytest.approx(start[2, 3] - 0.007, abs=1e-4)


def test_touch_descent_slows_for_a_tight_joint_cap(motion):
    kin, q0 = _Cartesian(), np.full(6, 0.5)
    slow = {**motion, "joint_speed": {**motion["joint_speed"], "pen_up_rad_s": 0.005}}
    touch = tm.plan_touch(q_seed=q0, start_base_from_tcp=kin.fk(q0), direction=np.array([0.0, 0.0, -1.0]),
                          max_travel_m=0.025, kin=kin, motion=slow, prior_distance_m=0.025)
    scale = touch.info["slowdowns"]["travel"]
    rows = touch.phase == tm.PHASE_TOUCH
    assert touch.info["max_joint_speed_rad_s"] <= 0.005 and scale < 1.0
    assert np.median(-touch.qd[rows, 2]) == pytest.approx(slow["touch"]["slow_m_s"] * scale, rel=0.01)


def test_a_slowed_probe_approach_keeps_its_measuring_feed(motion):
    kin, q = _Cartesian(), np.full(6, 0.5)
    motion = {**motion, "joint_speed": {**motion["joint_speed"], "pen_up_rad_s": 0.005}}
    feed = motion["probe"]["slow_m_s"]
    traj = tm.plan_touch(q_seed=q, start_base_from_tcp=kin.fk(q), direction=[0., 0., -1.], max_travel_m=0.026,
                         prior_distance_m=0.025, kin=kin, motion=motion, speed_m_s=feed, keep_contact_feed=True)
    assert traj.info["slowdowns"] and traj.info["max_joint_speed_rad_s"] <= 0.005
    contact = np.argmin(np.abs(traj.tip[:, 2] - (q[2] - 0.025)))
    assert traj.phase[contact] == tm.PHASE_TOUCH
    assert -traj.qd[contact, 2] == pytest.approx(feed, rel=0.01)
    assert traj.tip[-1, 2] == pytest.approx(q[2] - 0.026, abs=1e-5)


def test_fly_ends_stops_on_a_dot_even_when_inset_is_zero(motion):
    """load_motion admits draw.fly.inset_m == 0.0; on a zero-length dot _fly_ends must return stopping ends
    instead of calling _end_tangent and raising IndexError."""
    fly = tm.plan.stroke_ends(_flying(motion, inset_m=0.0))
    dot = np.array([[0.0, 0.0]])
    start, end, why = tm.plan._fly_ends(fly, dot, dot, [0.1, 0.1], SPEED, joined=False, from_arc_m=0.0,
                                        lift_at_end=True)
    assert (start, end) == (False, False) and why


@pytest.mark.parametrize("clear_m", ([0.1, 0.1], None))
def test_a_fading_dot_has_no_direction_for_a_flying_run(kin, motion, page, clear_m):
    op = _stroke([[0.0, 0.0], [0.0, 0.0]], deposition=[1.0, 0.0])
    q = _pose_over(kin, page, (0.0, 0.0), 0.02)
    pen = tm.PenDown(tm.HOVER, 0.006, 0.0, fade_m=0.001)
    traj = tm.plan_op(op, base_from_page=page, q_seed=q, kin=kin, motion=_flying(motion, inset_m=0.0),
                      speed_m_s=SPEED, clear_m=clear_m, pen=pen)
    assert traj.info["ends"]["start"] == traj.info["ends"]["end"] == tm.STOP
    assert traj.info["stroke_m"] == pytest.approx(pen.fade_m)


# --- stroke ends drawn moving (motion.yaml draw.ends: fly) ----------------------------------------------------------
LINE = [[-0.01, 0.0], [0.01, 0.0]]


def _flying(motion, **fly):
    return {**motion, "draw": {**motion["draw"], "ends": "fly", "fly": {**motion["draw"]["fly"], **fly}}}


def _local(page, traj):
    return (traj.tip - page[:3, 3]) @ page[:3, :3]


def test_flying_ends_come_down_and_leave_at_the_draw_speed(kin, motion, page):
    q0 = _pose_over(kin, page, (-0.01, 0.0), 0.02)
    fly = tm.plan.stroke_ends(_flying(motion))
    traj = tm.plan_op(_stroke(LINE), base_from_page=page, q_seed=q0, kin=kin, motion=_flying(motion), speed_m_s=SPEED,
                      clear_m=[0.1, 0.1])
    assert traj.info["ends"] == {"start": "fly", "end": "fly", "why": []}
    assert _segments(traj.phase) == [tm.PHASE_TRAVEL, tm.PHASE_DESCEND, tm.PHASE_SETTLE, tm.PHASE_DESCEND,
                                     tm.PHASE_DRAW, tm.PHASE_LIFT]
    local, dt = _local(page, traj), traj.t[1] - traj.t[0]
    x, h = local[:, 0], local[:, 2]
    speed = np.r_[0.0, np.linalg.norm(np.diff(local[:, :2], axis=0), axis=1) / dt]
    marking = h < fly.band_m
    assert speed[marking].min() > 0.99 * SPEED and speed[marking].max() < 1.01 * SPEED   # never slow inside the band
    # band_m == clear_m == 1.5 mm puts the symmetric quintic's h == band_m midpoint right at the stroke ends (±10 mm).
    assert x[marking].min() == pytest.approx(-0.01, abs=1e-4) and x[marking].max() == pytest.approx(0.01, abs=1e-4)
    slow = speed < 0.5 * SPEED                                   # the eases and the vertical legs: over the band
    assert h[slow].min() > fly.band_m + 0.5 * fly.clear_m
    run = tm.plan.fly_run_m(fly, SPEED)
    assert x.min() == pytest.approx(-0.01 - run, abs=2e-4) and x.max() == pytest.approx(0.01 + run, abs=2e-4)
    drawn = traj.phase == tm.PHASE_DRAW
    assert traj.arc_m[drawn][0] < 2e-5 and traj.arc_m[drawn][-1] == pytest.approx(0.02, abs=2e-5)
    assert np.all(np.diff(traj.arc_m[drawn]) >= 0.0) and np.isnan(traj.arc_m[~drawn]).all()
    on_path = drawn & (x > -0.01 + fly.inset_m + 1e-4) & (x < 0.01 - fly.inset_m - 1e-4)
    assert np.abs(h[on_path]).max() < 2e-4                       # on its pen-down path between the insets
    assert np.abs(local[:, 1]).max() < 2e-4 and h[-1] == pytest.approx(motion["approach"]["standoff_m"], abs=2e-4)
    assert traj.info["max_model_error_m"] <= motion["clik"]["max_model_error_m"] and np.all(traj.qd[-1] == 0.0)
    assert np.allclose(traj.axis, page[:3, 2])                   # a trim still moves every knot along the normal


def test_an_end_without_room_or_joined_to_its_neighbour_stops(kin, motion, page):
    q0 = _pose_over(kin, page, (-0.01, 0.0), 0.02)
    flying = _flying(motion)
    edge = tm.plan_op(_stroke(LINE), base_from_page=page, q_seed=q0, kin=kin, motion=flying, speed_m_s=SPEED,
                      clear_m=[0.0205, 0.1])                     # 0.25 mm of clear area past each end
    assert (edge.info["ends"]["start"], edge.info["ends"]["end"]) == ("stop", "stop")
    assert "run-in would leave the page's clear area" in edge.info["ends"]["why"][0]
    stop = tm.plan_op(_stroke(LINE), base_from_page=page, q_seed=q0, kin=kin, motion=motion, speed_m_s=SPEED)
    assert np.array_equal(edge.q, stop.q)                        # exactly the stopping stroke
    # the op after it continues its path: the end stays down, eased to rest on the skin as it is today
    first = tm.plan_op(_stroke(LINE), base_from_page=page, q_seed=q0, kin=kin, motion=flying, speed_m_s=SPEED,
                       lift_at_end=False)
    assert first.info["ends"] == {"start": "fly", "end": "stop", "why": []}
    assert int(first.phase[-1]) == tm.PHASE_DRAW and abs(_height(page, first.tip[-1])) < 2e-4
    second = tm.plan_op(_stroke([[0.01, 0.0], [0.01, 0.01]], continues=True), base_from_page=page, q_seed=first.q[-1],
                        kin=kin, motion=flying, speed_m_s=SPEED, pen_down_at_start=True)
    assert second.info["joined"] and second.info["ends"] == {"start": "stop", "end": "fly", "why": []}
    assert _segments(second.phase) == [tm.PHASE_DRAW, tm.PHASE_LIFT]
    assert _local(page, second)[:, 2].min() > -2e-4
    # resumed part-way after a stop, pen up: it comes down on the arc it reached, and its end still flies
    resumed = tm.plan_op(_stroke(LINE), base_from_page=page, q_seed=q0, kin=kin, motion=flying, speed_m_s=SPEED,
                         from_arc_m=0.008)
    assert resumed.info["ends"] == {"start": "stop", "end": "fly", "why": []}
    short = tm.plan_op(_stroke([[0.0, 0.0], [0.002, 0.0]]), base_from_page=page, q_seed=q0, kin=kin, motion=flying,
                       speed_m_s=SPEED)
    assert short.info["ends"]["start"] == "stop" and "shorter than" in short.info["ends"]["why"][0]
    dot = tm.plan_op(_stroke([[0.0, 0.0]]), base_from_page=page, q_seed=q0, kin=kin, motion=flying, speed_m_s=SPEED)
    assert dot.info["ends"]["start"] == "stop"


def test_a_flying_plan_the_check_refuses_falls_back_to_stopping_ends(kin, motion, page):
    q0 = _pose_over(kin, page, (-0.01, 0.0), 0.02)
    stop = tm.plan_op(_stroke(LINE), base_from_page=page, q_seed=q0, kin=kin, motion=motion, speed_m_s=SPEED)
    longest = len(stop.q)
    seen = []

    def check(rows):   # a guard that refuses the longer way the flying ends take
        seen.append(len(rows))
        raise tm.PlanError("the arm's way brings its wrist onto its forearm")

    traj = tm.plan_op(_stroke(LINE), base_from_page=page, q_seed=q0, kin=kin, motion=_flying(motion), speed_m_s=SPEED,
                      check=check)
    assert len(seen) == 1 and seen[0] != longest == len(traj.q)   # asked about the flying way only
    assert traj.info["ends"]["start"] == traj.info["ends"]["end"] == "stop"
    assert "wrist onto its forearm" in traj.info["ends"]["why"][0] and np.array_equal(traj.q, stop.q)


def test_a_blend_radius_rounds_a_planned_corner_within_half_the_mark(kin, motion, page):
    q0 = _pose_over(kin, page, (-0.01, -0.01), 0.02)
    rounded = {**motion, "corners": {**motion["corners"], "blend_radius_m": 0.001}}
    op = _stroke(SQUARE, generation_width_m=0.0006)
    sharp = tm.plan_op(op, base_from_page=page, q_seed=q0, kin=kin, motion=motion, speed_m_s=SPEED)
    blent = tm.plan_op(op, base_from_page=page, q_seed=q0, kin=kin, motion=rounded, speed_m_s=SPEED)
    assert blent.duration_s < sharp.duration_s - 0.2             # three corners no longer slowed to 1.7 mm/s
    drawn = _local(page, blent)[blent.phase == tm.PHASE_DRAW][:, :2]
    corner = np.linalg.norm(drawn - [0.01, -0.01], axis=1).min()
    assert 5e-5 < corner <= 0.0003 * (np.sqrt(2.0) - 1.0) + 3e-5   # cut by at most the bulge of a 0.3 mm arc
    assert tm.joins(op, blent.tip[blent.phase == tm.PHASE_DRAW][0], base_from_page=page, motion=rounded)


def test_a_bottle_flank_turn_does_not_slow_the_whole_ring(motion):
    """15 mm radius print ring over the two-hold, depth-noisy fit of a synthetic 33 mm cylinder,
    planned on the production kinematics (the model's rest and posture), not the module's OLD_RIG_REST fixture."""
    import json
    from pathlib import Path

    from tatbot_motion.surface import HeightField, PageSurface

    fixture = json.loads((Path(__file__).parent / "data/bottle-r33-ring.json").read_text())
    page = np.array(fixture["base_from_page"])
    surface = PageSurface(page, HeightField.from_dict(fixture["field"]))
    # The tracked print's small affine correction puts this ring on the steep flank of the fitted field.
    print_from_page = np.array(fixture["print_from_page"])
    angle = np.arange(97) * (2 * np.pi / 96)
    xy = np.round(np.column_stack([0.003 + 0.015 * np.cos(angle), 0.015 * np.sin(angle)]), 8)
    corrected = np.linalg.solve(print_from_page[:, :2], (xy - print_from_page[:, 2]).T).T
    traj = tm.plan_op(_stroke(corrected.tolist(), closed=True), base_from_page=page, surface=surface,
                      q_seed=fixture["joints_at_start_rad"], kin=tm.Kinematics.from_repo(arm="xarm"), motion=motion,
                      speed_m_s=SPEED, pen=tm.PenDown(tm.HOVER, 0.010, 0.0), lean=tm.PenLean(9.0, 0.005),
                      pen_down_at_start=True, lift_at_end=False)
    assert traj.info["max_joint_speed_rad_s"] <= 0.375
    assert traj.duration_s < 80.0


def test_flat_plan_knots_match_the_position_only_time_law(kin, motion, page, monkeypatch):
    q = _pose_over(kin, page, SQUARE[0], 0.02)
    args = {"base_from_page": page, "q_seed": q, "kin": kin, "motion": motion, "speed_m_s": SPEED, "surface": None}
    actual = tm.plan_op(_stroke(SQUARE), **args)

    def position_only(poly, cruise, motion, **kwargs):
        dt, retime = tm.plan._cfg(motion)
        ease = tm.plan._stop_ease_s(tl.polyline_length(poly), cruise, motion)
        return tl.corner_time_law(poly, cruise, ease, dt, retime)

    monkeypatch.setattr(tm.plan, "drawing_time_law", position_only)
    original = tm.plan_op(_stroke(SQUARE), **args)
    for new, old in zip((actual.t, actual.q, actual.qd), (original.t, original.q, original.qd), strict=True):
        assert new.tobytes() == old.tobytes()


@pytest.mark.parametrize("hover", [True, False])
@pytest.mark.parametrize("tilt_deg", [0, 8])
def test_prescribed_page_heading_is_independent_of_incoming_wrist(kin, motion, page, hover, tilt_deg):
    from tatbot_motion.surface import HeightField, PageSurface

    # A field with constant gradient along page Y tilts the surface about X.
    tilt = np.radians(tilt_deg)
    extent = (-0.05, -0.05, 0.05, 0.05)
    heights = np.tile((np.arange(4) - 1.5)[:, None], (1, 4)) * 0.1 * np.tan(tilt)
    surface = PageSurface(page, HeightField(extent, heights)) if tilt_deg else None
    seed = _pose_over(kin, page, (0, 0), 0.02)
    r0 = kin.fk(seed)[:3, :3]
    yaw = np.arctan2(r0[1, 0], r0[0, 0]) + np.radians(12)
    op = _stroke([[0.001, 0.0], [0.004, 0.0]])
    planner = tm.plan_hover if hover else tm.plan_op
    kwargs = {} if hover else {"speed_m_s": SPEED}
    args = dict(base_from_page=page, q_seed=seed, kin=kin, motion=motion, surface=surface, **kwargs)
    original = planner(op, **args)
    np.testing.assert_array_equal(planner(op, **args, heading_rad=None).q, original.q)
    moved = planner(op, **args, heading_rad=yaw)
    rotation = kin.fk(moved.q[-1])[:3, :3]
    aligned_x = np.array([np.cos(yaw), np.sin(yaw) * np.cos(tilt), np.sin(yaw) * np.sin(tilt)])
    assert rotation[:, 0] @ aligned_x > np.cos(np.radians(0.5))
    assert rotation[:, 2] @ [0., np.sin(tilt), -np.cos(tilt)] > np.cos(np.radians(0.5))


def test_flying_approach_and_lift_account_for_fly_clearance_and_blend_corner(kin, motion, page):
    """Flying ends subtract fly.height_m from standoff/final_m/lift_first_m (never stacking standoff on top of
    fly.height_m) and round the horizontal-to-vertical approach corner while keeping PHASE_TRAVEL >= standoff_m."""
    q0 = _pose_over(kin, page, (-0.03, 0.02), motion["approach"]["standoff_m"])
    flying = _flying(motion)
    traj = tm.plan_op(_stroke([[0.0, 0.0], [0.02, 0.0]]), base_from_page=page, q_seed=q0, kin=kin,
                      motion=flying, speed_m_s=SPEED)
    assert traj.info["ends"]["start"] == traj.info["ends"]["end"] == "fly"
    heights = (traj.tip - page[:3, 3]) @ page[:3, 2] - tm.pen_down(flying).height_m
    standoff = float(flying["approach"]["standoff_m"])
    travel = traj.phase == tm.plan.PHASE_TRAVEL
    assert travel.any() and heights[travel].min() >= standoff - 1.5e-3
    # Never climbs above standoff_m + 1 mm on a flat page (previously climbed to standoff_m + fly.height_m = 13 mm)
    assert heights.max() <= standoff + 1.0e-3
    assert heights[-1] == pytest.approx(standoff, abs=2e-4)


def test_hop_from_fly_chains_directly_from_fly_end_over_bezier_arc(kin, motion, page):
    """plan_op(..., hop_from_fly=True) from a prior stroke's fly_end_t knot hops smoothly via hop_via
    peaking at standoff_m directly into fly_start, faster than stopping at standoff and descending."""
    flying = _flying(motion)
    q0 = _pose_over(kin, page, (-0.02, 0.0), flying["approach"]["standoff_m"])
    first = tm.plan_op(_stroke([[-0.015, 0.0], [0.005, 0.0]]), base_from_page=page, q_seed=q0, kin=kin,
                       motion=flying, speed_m_s=SPEED)
    assert "fly_end_t" in first.info and first.info["fly_end_t"] < first.t[-1]
    splice_idx = int(np.searchsorted(first.t, first.info["fly_end_t"]))
    q_splice = first.q[splice_idx]

    op2 = _stroke([[-0.015, 0.012], [0.005, 0.012]])
    plain = tm.plan_op(op2, base_from_page=page, q_seed=first.q[-1], kin=kin, motion=flying, speed_m_s=SPEED)
    chained = tm.plan_op(op2, base_from_page=page, q_seed=q_splice, kin=kin, motion=flying, speed_m_s=SPEED,
                         hop_from_fly=True)

    # Chained fly-to-fly hop skips the ending lift of stroke 1 and the slow vertical drop of stroke 2
    assert (first.info["fly_end_t"] + chained.t[-1]) < (first.t[-1] + plain.t[-1])
    heights = (chained.tip - page[:3, 3]) @ page[:3, 2] - tm.pen_down(flying).height_m
    fly = tm.plan.stroke_ends(flying)
    travel = chained.phase == tm.plan.PHASE_TRAVEL
    assert travel.any()
    assert heights[travel].min() >= fly.height_m - 1e-3
    assert heights[travel].max() >= float(flying["approach"]["standoff_m"]) - 1.5e-3
