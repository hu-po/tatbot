"""Ready poses, preferred heading selection, and bounded joint moves for the xArm."""
from __future__ import annotations

import numpy as np
import pytest
from tatbot_description import arm_model
from tatbot_session import geometry, ready

STAGED = np.array(arm_model.for_arm("xarm").rest)


@pytest.mark.parametrize('angle', [0., .4, np.pi-1e-7, np.pi])
def test_ready_rotation_residual_reconstructs_half_turns_in_base_frame(angle):
    from scipy.spatial.transform import Rotation

    axis = np.array([1., -2., 3.]) / np.sqrt(14)
    now = Rotation.from_euler('xyz', [.3, -.4, .7]).as_matrix()
    target = Rotation.from_rotvec(angle*axis).as_matrix() @ now
    error = ready._rotation_error(target, now)
    np.testing.assert_allclose(Rotation.from_rotvec(error).as_matrix() @ now, target, atol=2e-7)
    # The trace-based angle loses O(sqrt(machine epsilon)) precision at pi.
    assert np.linalg.norm(error) == pytest.approx(angle, abs=3e-8)


@pytest.fixture(scope="module")
def kin():
    from tatbot_description import repo_root, robot_description
    from tatbot_motion import Kinematics

    return Kinematics(robot_description(repo_root(None), arms=("xarm",)), "xarm")


def test_ready_ik_from_the_staged_pose(kin):
    from tatbot_description import load_stack

    fixed = load_stack()["page"]["fixed"]["xarm"]  # stack.yaml's page, read as page.source fixed reads it
    page = geometry.rpy_matrix(fixed["xyz"], fixed.get("rpy", [0.0, 0.0, 0.0]))
    target = geometry.tool_down_pose(page, [0.0, 0.0], 0.010, kin.fk(STAGED))
    q = ready.solve_ik(kin, target, STAGED)
    reached = kin.fk(q)
    assert np.linalg.norm(reached[:3, 3] - target[:3, 3]) < 1e-5
    assert geometry.rotation_angle(reached, target) < 1e-4
    assert np.all(q[:6] >= kin.lower[:6] + ready.MARGIN_RAD / 2 - 1e-12)
    assert np.all(q[:6] <= kin.upper[:6] - ready.MARGIN_RAD / 2 + 1e-12)


def test_joint_move_is_a_rest_to_rest_quintic_under_the_cap(kin):
    q_to = STAGED + np.array([0.4, 1.2, 0.9, -0.3, -0.5, -0.7, 0.002])
    move = ready.joint_move(kin.joint_names, STAGED, q_to, max_rad_s=1.0, rate_hz=100, kin=kin)
    assert np.allclose(move.q[0], STAGED) and np.allclose(move.q[-1], q_to)
    assert np.allclose(move.qd[0], 0) and np.allclose(move.qd[-1], 0)
    assert np.abs(move.qd).max() <= 1.0 + 1e-6
    assert np.all(np.diff(move.t) > 0) and move.t[0] == 0.0
    assert np.allclose(move.tip[-1], kin.fk(q_to)[:3, 3])
    with pytest.raises(ValueError):
        ready.solve_ik(kin, geometry.rpy_matrix([2.0, 0.0, 0.0], [0, 0, 0]), STAGED, iterations=50)


OFF_STOPS = STAGED + np.array([0.0, 0.6, 0.6, 0.0, 0.0, 0.0, 0.0])


def test_a_configured_joint_move_starts_and_stops_under_its_acceleration_and_jerk_caps(kin):
    """2026-10-20's ready move from the last locate view (0.67 rad) and its drop from the high ready pose to the
    standoff (0.19 rad): under the pen-up joint speed alone 1.26 s and the 0.5 s floor, at 2.4 and 4.4 rad/s^2 with
    the jerk stepping to 20 and 91 rad/s^3 as they started; under ready.JOINT_ACCEL_RAD_S2 and JOINT_JERK_RAD_S3, 2.0
    and 1.3 s. A move the caps do not bind (0.3 rad/s) keeps its time; an uncapped one is as it was."""
    motion = {"joint_speed": {"pen_up_rad_s": 1.0}}
    shape = np.array([0.8, -0.5, 1.0, 0.7, -0.9, 0.6, 0.0])
    for span, alone_s, capped_s in ((0.67, 1.256, 2.004), (0.19, 0.5, 1.316)):
        q_to = OFF_STOPS + span * shape
        alone = ready.joint_move(kin.joint_names, OFF_STOPS, q_to, max_rad_s=1.0, rate_hz=400)
        move = ready.pen_up_joint_move(kin, motion, OFF_STOPS, q_to, 400.0)
        assert alone.duration_s == pytest.approx(alone_s, abs=1e-3) and move.duration_s == pytest.approx(capped_s, abs=1e-3)
        accel = np.gradient(move.qd[:, :6], move.t, axis=0)
        assert np.abs(accel).max() <= ready.JOINT_ACCEL_RAD_S2 * 1.001
        assert np.abs(accel[1]).max() / move.t[1] <= ready.JOINT_JERK_RAD_S3 * 1.01   # the jerk it starts with
        assert np.allclose(move.q[-1], q_to) and np.allclose(move.qd[[0, -1]], 0.0)
    slow = ready.joint_move(kin.joint_names, STAGED, STAGED + 1.25 * shape, max_rad_s=0.3, rate_hz=100,
                            max_rad_s2=ready.JOINT_ACCEL_RAD_S2, max_rad_s3=ready.JOINT_JERK_RAD_S3)
    assert slow.duration_s == pytest.approx(15.0 / 8.0 * 1.25 / 0.3, abs=0.01)


def test_a_configured_joint_move_from_lower_stops_lifts_off_slowly_under_the_caps(kin):
    motion = {"joint_speed": {"pen_up_rad_s": 1.0}}
    at_stops = STAGED.copy()
    lift = list(kin.arm_model.of_roles("shoulder", "elbow"))
    at_stops[lift] = kin.lower[lift]
    way = np.array([-0.05, 1.25, 1.30, 1.16, -0.04, -0.04, 0.0])
    move = ready.pen_up_joint_move(kin, motion, at_stops, at_stops + way, 400.0)
    plain = ready.pen_up_joint_move(kin, motion, OFF_STOPS, OFF_STOPS + way, 400.0)
    assert plain.duration_s == pytest.approx(np.sqrt(ready.QUINTIC_ACCEL * 1.30), abs=1e-3)   # 2.74 s
    assert move.duration_s == pytest.approx(15.0 / 16.0 + np.sqrt(ready.QUINTIC_ACCEL * 1.20), abs=1e-3)   # 3.57 s
    speed = np.abs(move.qd[:, 2])   # joint_2 leads
    assert speed[np.abs(move.q[:, 2] - at_stops[2]) <= ready.LIFT_RAD / 2].max() <= ready.LIFT_RAD_S + 1e-9
    assert np.all(np.diff(speed[: int(np.argmax(speed)) + 1]) >= -1e-9)
    accel = np.gradient(move.qd[:, :6], move.t, axis=0)
    assert np.abs(move.qd[:, :6]).max() <= 1.0 and np.abs(accel).max() <= ready.JOINT_ACCEL_RAD_S2 * 1.001
    assert np.abs(np.diff(accel, axis=0) / np.diff(move.t)[:, None]).max() <= ready.JOINT_JERK_RAD_S3 * 1.01
    assert np.allclose(move.q[[0, -1]], [at_stops, at_stops + way]) and np.allclose(move.qd[[0, -1]], 0.0)
    short = ready.pen_up_joint_move(kin, motion, at_stops, at_stops + 0.15 * np.sign(way), 400.0)
    assert short.duration_s == pytest.approx(np.cbrt(ready.QUINTIC_JERK * 0.15 / ready.JOINT_JERK_RAD_S3), abs=1e-3)


def test_a_seeded_solve_falls_back_to_the_middle_of_the_limits(monkeypatch):
    from types import SimpleNamespace

    model = arm_model.load("ufactory-xarm7")
    kin = SimpleNamespace(lower=np.full(7, -1.0), upper=np.array([1.0, 3.0, 1.0, 1.0, 1.0, 1.0, 0.04]),
                          arm_model=model, revolute=model.arm_index)
    seeds = []

    def solve_ik(kin, target, q_seed):
        seeds.append(np.array(q_seed))
        if len(seeds) == 1:
            raise ValueError("no IK solution for the ready pose (residual 8.88 mm)")
        return np.array(q_seed)

    monkeypatch.setattr(ready, "solve_ik", solve_ik)
    got = ready.solve_ik_seeded(kin, np.eye(4), STAGED)
    assert np.allclose(seeds[0], STAGED)
    assert np.allclose(got[:6], [0.0, 1.0, 0.0, 0.0, 0.0, 0.0]) and got[6] == pytest.approx(-.48)


def test_a_station_goals_way_starts_in_joint_space_at_a_limit(kin):
    """ready.station_way, the executor's way to a goal under the probe guard (and the calibration's wrist check's):
    from a joint limit the joints over the start at the clearance plane; elsewhere the plane's corners
    for the Cartesian planner; nothing at the start itself."""
    from tatbot_motion import load_motion

    motion = load_motion()
    rise = float(motion["probe"]["clearance_m"])
    down = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]) @ np.diag([1.0, -1.0, -1.0])   # tool down

    def pose(xyz):
        out = np.eye(4)
        out[:3, :3], out[:3, 3] = down, xyz
        return out

    start = pose([0.25, 0.10, 0.07])
    near_limit = STAGED.copy()
    near_limit[6] = kin.upper[6] - 0.003
    q_over, via = ready.station_way(kin, motion, near_limit, start)
    z = max(float(kin.fk(near_limit)[2, 3]), 0.07 + rise)
    assert via == [] and np.allclose(kin.fk(q_over)[:3, 3], [0.25, 0.10, z], atol=1e-4)
    q = ready.solve_ik(kin, pose([0.30, -0.05, 0.15]), STAGED)   # off the limits
    q_over, via = ready.station_way(kin, motion, q, start)
    assert q_over is None and np.allclose(via, [[0.25, 0.10, 0.15]], atol=1e-4)   # already at the plane's height
    q_over, via = ready.station_way(kin, motion, ready.solve_ik(kin, start, q), start)
    assert q_over is None and via == []


def _base_yaw(page, heading) -> float:
    pose = geometry.tool_down_pose(page, (0.0, 0.0), 0.010, heading)
    return float(np.degrees(np.arctan2(pose[1, 0], pose[0, 0])))


def _touch(yaw_deg: float) -> np.ndarray:
    """A station touch's tool rotation: down, its x axis at yaw_deg in the base."""
    c, s = np.cos(np.radians(yaw_deg)), np.sin(np.radians(yaw_deg))
    return np.array([[c, s, 0.0], [s, -c, 0.0], [0.0, 0.0, -1.0]])


def test_a_new_page_takes_the_dips_heading_where_it_keeps_its_margin(kin):
    page = geometry.rpy_matrix([0.40, 0.0275, 0.15], [-0.0857, 0.1174, -0.0157])
    clear = [0.045, 0.063]
    preferred = _touch(-30.0)
    heading = ready.pen_heading(kin, page, clear, 0.010, STAGED, prefer=preferred)
    assert ready.heading_yaw(page, heading) == pytest.approx(ready.heading_yaw(page, preferred))
    assert abs(_base_yaw(page, ready.pen_heading(kin, page, clear, 0.010, STAGED)) + 30.0) > 15.0


def test_a_curved_pages_heading_leaves_the_last_wrist_joint_room_with_the_pen_leaned(kin):
    """2026-11-23, a print round a 33 mm bottle 363 mm ahead of the base and 3 mm up: the wrist's last joints stand
    15 deg from in line there, every heading's square margin is level, and the heading searched square left joint 7
    far up its window, where a leaning pen ran it to its limit. Searched with the pen leaned (ready.LEAN_RAD) the
    heading leaves that joint ROLL_MARGIN_RAD either way with the pen leaned 20 deg toward each side of the page."""
    page = np.array([[0.6774, 0.7168, -0.1654, 0.3631], [-0.6937, 0.6972, 0.1809, -0.0171],
                     [0.2450, -0.0078, 0.9695, 0.0030], [0.0, 0.0, 0.0, 1.0]])
    page[:3, :3] = np.linalg.qr(page[:3, :3])[0] * np.sign(np.diag(np.linalg.qr(page[:3, :3])[1]))
    clear, dips = [0.042, 0.042], ready._heading(page, 0.0)
    roll = kin.arm_model.wrist[-1]

    def ready_roll(heading) -> float:
        return float(ready.solve_ik_seeded(kin, geometry.tool_down_pose(page, (0.0, 0.0), 0.010, heading), STAGED)[roll])

    square = ready.pen_heading(kin, page, clear, 0.010, STAGED, prefer=dips)
    leaned = ready.pen_heading(kin, page, clear, 0.010, STAGED, prefer=dips, lean_rad=ready.LEAN_RAD)
    assert abs(ready_roll(square)) > np.radians(50.0)
    assert abs(ready_roll(leaned)) < np.radians(20.0)
    for toward in ((1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0)):
        lean = ready._leaned(page, toward, ready.LEAN_RAD)
        target = geometry.tool_down_pose(lean, (0.0, 0.0), 0.010, leaned)
        target[:3, 3] = page[:3, 3] + 0.010 * lean[:3, 2]
        q = ready.solve_ik(kin, target, ready.solve_ik_seeded(kin, geometry.tool_down_pose(page, (0.0, 0.0), 0.010,
                                                                                         leaned), STAGED))
        assert min(q[roll] - kin.lower[roll], kin.upper[roll] - q[roll]) >= ready.ROLL_MARGIN_RAD


def test_a_scan_reaches_for_the_places_it_presses_not_the_corners_of_its_page(kin):
    """A large forearm 0.6 m out: reached at the spot with 0.5 rad to spare, refused for the stickers' page corners."""
    page, clear = np.eye(4), [0.090, 0.134]
    page[:3, 3] = [0.6, 0.0, -0.013]
    tap = {"op": "probe_fan", "points_m": [[0.0, 0.0], [0.010, -0.005]]}
    asked = {"heading_deg": 3.4, "heading_tolerance_deg": 30.0, "joint_margin_rad": 0.0333, "lean_rad": ready.LEAN_RAD}
    worked = ready.worked_m({"ops": [tap, {"op": "wait"}]})
    np.testing.assert_allclose(worked, [0.025 / 0.45, 0.020 / 0.45])
    with pytest.raises(ValueError, match="nor does any turned up to 30 deg"):   # with the roll room asked for first
        ready.pen_heading(kin, page, clear, 0.010, STAGED, **asked, min_roll_rad=0.0)
    heading = ready.pen_heading(kin, page, worked, 0.010, STAGED, **asked)
    assert np.degrees(ready.heading_yaw(page, heading)) == pytest.approx(3.4)
    # A drawing goes all over its page, and a page with no program yet may: both keep the whole of it.
    for program in (None, {"ops": []}, {"ops": [tap, {"op": "stroke", "points_m": [[0.0, 0.0]]}]}):
        assert ready.worked_m(program) is None


@pytest.mark.parametrize(("tolerance_deg", "min_roll_rad", "taken"), [
    (30.0, None, True),    # leans are a guess at skin not yet touched: they choose a heading, and refuse none
    (30.0, 0.0, False),    # a first pass, asking for the last joint's room too, still wants the leans
    (0.0, None, False),    # a heading that may not turn is the one asked for, leans and all
])
def test_leans_no_heading_reaches_do_not_refuse_one_that_may_turn(kin, monkeypatch, tolerance_deg, min_roll_rad, taken):
    page, tried = np.eye(4), []
    page[:3, 3] = [0.4, 0.0, -0.013]

    def margins(kin, page, points, standoff_m, q_seed, lean_rad, **_):
        tried.append(lean_rad)
        return lambda heading: (-np.inf, -np.inf) if lean_rad else (0.5, 0.5)

    monkeypatch.setattr(ready, "_heading_margins", margins)
    options = {"heading_deg": 3.4, "heading_tolerance_deg": tolerance_deg, "joint_margin_rad": 0.0333,
               "lean_rad": ready.LEAN_RAD, "min_roll_rad": min_roll_rad}
    if taken:
        assert ready.pen_heading(kin, page, [0.05, 0.05], 0.010, STAGED, **options) is not None
        assert tried == [ready.LEAN_RAD, 0.0]
    else:
        with pytest.raises(ValueError, match="prescribed page heading"):
            ready.pen_heading(kin, page, [0.05, 0.05], 0.010, STAGED, **options)
        assert tried == [ready.LEAN_RAD]


def test_the_dips_heading_steps_to_the_nearest_heading_that_keeps_the_margin(kin, monkeypatch):
    page = geometry.rpy_matrix([0.40, 0.013, 0.15], [0.0, 0.0, 0.0])
    preferred = _touch(-75.0)

    def solve_at_heading(kin, target, q_seed):
        # A controlled limit margin on the first joint exercises the ordering over all five samples.
        yaw = round(_base_yaw(page, target))
        margin = {-75: 0.16, -90: 0.20, -60: 0.21, -105: 0.24, -45: 0.36, -30: 0.56}.get(yaw, 0.10)
        q = (kin.lower + kin.upper) / 2
        q[0] = kin.lower[0] + margin
        return q

    monkeypatch.setattr(ready, "solve_ik_seeded", solve_at_heading)

    def chosen(**kw):
        return _base_yaw(page, ready.pen_heading(kin, page, [0.090, 0.134], 0.010, STAGED, **kw))

    assert chosen() == pytest.approx(-30.0)
    assert chosen(prefer=preferred) == pytest.approx(-30.0)
    monkeypatch.setattr(ready, "PREFER_MARGIN_RAD", 0.30)
    assert chosen(prefer=preferred) == pytest.approx(-45.0)
    monkeypatch.setattr(ready, "PREFER_MARGIN_RAD", 1.0)
    assert chosen(prefer=preferred) == pytest.approx(-30.0)


@pytest.mark.parametrize("failure", [None, "corner", "lean", "ik"])
def test_prescribed_axis_scores_both_directions_over_the_page(kin, monkeypatch, failure):
    page = geometry.rpy_matrix([0.40, 0.02, 0.15], [0.07, 0.1, -0.33])
    roll = kin.arm_model.wrist[-1]
    seen = set()

    def square(kin, target, seed):
        yaw = round(np.degrees(ready.heading_yaw(page, target)))
        seen.add(yaw)
        assert yaw in (25, -155)
        if failure == "ik":
            raise ValueError("unreachable")
        q = (kin.lower + kin.upper) / 2
        q[roll] = kin.lower[roll] + (0.65 if yaw == 25 else 1.2)
        if failure == "corner" and (np.linalg.inv(page) @ target)[0, 3] > 0.01:
            q[0] = kin.lower[0] + 0.02
        return q

    def leaned(kin, target, seed):
        q = seed.copy()
        if failure == "lean":
            q[roll] = kin.upper[roll] - 0.02
        return q

    monkeypatch.setattr(ready, "solve_ik_seeded", square)
    monkeypatch.setattr(ready, "solve_ik", leaned)
    args = (kin, page, [0.05, 0.07], 0.01, STAGED)
    options = {"heading_deg": 205, "joint_margin_rad": 0.0333, "lean_rad": ready.LEAN_RAD}
    if failure:
        with pytest.raises(ValueError, match="neither axial direction"):
            ready.pen_heading(*args, **options)
    else:
        chosen = ready.pen_heading(*args, **options)
        assert np.degrees(ready.heading_yaw(page, chosen)) == pytest.approx(-155)
    assert seen == {25, -155}


@pytest.mark.parametrize(("positive_roll", "expected"), [(0.75, 90), (0.5, -90)])
def test_prescribed_axis_prefers_sign_away_from_overhead_when_both_clear_roll_margin(kin, monkeypatch, positive_roll, expected):
    page = geometry.rpy_matrix([0.40, 0.02, 0.15], [0.0, 0.0, 0.0])
    roll = kin.arm_model.wrist[-1]

    def square(kin, target, seed):
        yaw = round(np.degrees(ready.heading_yaw(page, target)))
        q = (kin.lower + kin.upper) / 2
        q[roll] = kin.lower[roll] + (positive_roll if yaw == 90 else 1.2)
        return q

    monkeypatch.setattr(ready, "solve_ik_seeded", square)
    monkeypatch.setattr(ready, "solve_ik", lambda kin, target, seed: seed.copy())
    # Overhead sits on page -Y, so +90 deg (+Y) points the wrist bracket away from it even though -90 deg has more roll headroom.
    overhead = np.array([0.40, -0.30, 0.85])
    chosen = ready.pen_heading(kin, page, [0.05, 0.07], 0.01, STAGED, heading_deg=90, joint_margin_rad=0.0333,
                               lean_rad=ready.LEAN_RAD, overhead_base=overhead)
    assert np.degrees(ready.heading_yaw(page, chosen)) == pytest.approx(expected)
    # Flipping overhead to +Y selects -90 deg instead.
    chosen_flip = ready.pen_heading(kin, page, [0.05, 0.07], 0.01, STAGED, heading_deg=90, joint_margin_rad=0.0333,
                                    lean_rad=ready.LEAN_RAD, overhead_base=np.array([0.40, 0.35, 0.85]))
    assert np.degrees(ready.heading_yaw(page, chosen_flip)) == pytest.approx(-90)


def test_leaned_heading_prefers_overhead_clear_yaw_and_respects_clear_dip_preference(kin, monkeypatch):
    """Curved-page heading search filters out overhead-occluding headings while preserving ROLL_MARGIN_RAD,
    ranks clear alternatives by margin and roll before overhead alignment, guards near-zenith overhead poses,
    and falls back to tied `kept` unchanged when no overhead-clear heading clears the margin limits."""
    page = geometry.rpy_matrix([0.40, 0.02, 0.15], [0.0, 0.0, 0.0])
    roll = kin.arm_model.wrist[-1]

    def make_solver(roll_by_yaw: dict[int, float]):
        def square(_kin, target, _seed):
            yaw = round(np.degrees(ready.heading_yaw(page, target))) % 360
            q = (kin.lower + kin.upper) / 2
            q[roll] = kin.lower[roll] + roll_by_yaw.get(yaw, 0.10)
            return q
        return square

    monkeypatch.setattr(ready, "solve_ik", lambda _kin, _target, seed: seed.copy())
    # All four cardinal directions tie on all-joint margin and clear ROLL_MARGIN_RAD.
    monkeypatch.setattr(ready, "solve_ik_seeded", make_solver({0: 0.90, 90: 0.90, 180: 0.90, 270: 0.90}))

    # Overhead sits on page +X (0 deg): kept[0] (0 deg) is occluded, so prefer=None picks the clear tie-break (180 deg).
    oh_pos_x = np.array([0.80, 0.02, 0.85])
    chosen = ready.pen_heading(kin, page, [0.05, 0.07], 0.01, STAGED, lean_rad=ready.LEAN_RAD, overhead_base=oh_pos_x)
    assert abs(np.degrees(ready.heading_yaw(page, chosen))) == pytest.approx(180.0)

    # Overhead sits on page +Y (+90 deg): kept[0] (0 deg, dot=0.0) is already overhead-clear so prefer=None keeps it.
    oh_pos_y = np.array([0.40, 0.40, 0.85])
    chosen_already_clear = ready.pen_heading(kin, page, [0.05, 0.07], 0.01, STAGED, lean_rad=ready.LEAN_RAD,
                                             overhead_base=oh_pos_y)
    assert np.degrees(ready.heading_yaw(page, chosen_already_clear)) == pytest.approx(0.0)

    # An overhead-clear dip preference (0 deg, dot=0.0) is honoured over -90 deg.
    dip_clear = ready._heading(page, 0.0)
    chosen_dip_clear = ready.pen_heading(kin, page, [0.05, 0.07], 0.01, STAGED, prefer=dip_clear,
                                         lean_rad=ready.LEAN_RAD, overhead_base=oh_pos_y)
    assert np.degrees(ready.heading_yaw(page, chosen_dip_clear)) == pytest.approx(0.0)

    # A dip preference pointing directly at overhead (+90 deg, dot=+1.0) is filtered out for a clear yaw (0/180 deg).
    dip_occluded = ready._heading(page, np.radians(90.0))
    chosen_dip_occ = ready.pen_heading(kin, page, [0.05, 0.07], 0.01, STAGED, prefer=dip_occluded,
                                       lean_rad=ready.LEAN_RAD, overhead_base=oh_pos_y)
    assert abs(np.degrees(ready.heading_yaw(page, chosen_dip_occ)) - 90.0) >= 85.0

    # N1: when kept[0] is occluded (0 deg pointing at +X) and widened clear headings differ in margin/roll,
    # rank by margin and roll first (90 deg: dot=0.0, roll=0.84) rather than smallest dot (180 deg: dot=-1.0, roll=0.65).
    monkeypatch.setattr(ready, "solve_ik_seeded", make_solver({0: 0.95, 90: 0.84, 180: 0.65}))
    chosen_margin_first = ready.pen_heading(kin, page, [0.05, 0.07], 0.01, STAGED, lean_rad=ready.LEAN_RAD,
                                            overhead_base=oh_pos_x)
    assert np.degrees(ready.heading_yaw(page, chosen_margin_first)) == pytest.approx(90.0)

    # B1 & N2: a widened overhead-clear heading below ROLL_MARGIN_RAD (0.50 rad = 28.6 deg < 35 deg) is rejected,
    # falling back to tied `kept` (0 deg) unchanged instead of dropping below 35 deg.
    monkeypatch.setattr(ready, "solve_ik_seeded", make_solver({0: 0.90, 180: 0.50}))
    chosen_strict_roll = ready.pen_heading(kin, page, [0.05, 0.07], 0.01, STAGED, lean_rad=ready.LEAN_RAD,
                                           overhead_base=oh_pos_x)
    assert np.degrees(ready.heading_yaw(page, chosen_strict_roll)) == pytest.approx(0.0)

    # N3: near-zenith overhead position (1 mm horizontal offset at 600 mm height) returns None and leaves choice intact.
    near_zenith = np.array([0.401, 0.02, 0.75])
    assert ready._overhead_plane_dir(page, near_zenith) is None
    monkeypatch.setattr(ready, "solve_ik_seeded", make_solver({0: 0.90, 180: 0.90}))
    chosen_zenith = ready.pen_heading(kin, page, [0.05, 0.07], 0.01, STAGED, lean_rad=ready.LEAN_RAD,
                                      overhead_base=near_zenith)
    assert np.degrees(ready.heading_yaw(page, chosen_zenith)) == pytest.approx(0.0)

    # When leaned roll collapses below ROLL_MARGIN_RAD (and best < PREFER_MARGIN_RAD), roll headroom takes precedence
    # whenever the overhead-clear heading falls outside HEADING_TIE_RAD.
    monkeypatch.setattr(ready, "solve_ik_seeded", make_solver({90: 0.40, 270: 0.25}))
    chosen_collapsed = ready.pen_heading(kin, page, [0.05, 0.07], 0.01, STAGED, lean_rad=ready.LEAN_RAD,
                                         overhead_base=oh_pos_y)
    assert np.degrees(ready.heading_yaw(page, chosen_collapsed)) == pytest.approx(90.0)


def _mock_leaned_margins(kin, page, monkeypatch, spec_by_yaw: dict[int, tuple[float, float, float, float]]):
    """Monkeypatch solve_ik_seeded / solve_ik so each 15-deg yaw bin reports exact (least, roll, sq_least, sq_roll)."""
    pitch, roll = kin.arm_model.wrist[-2], kin.arm_model.wrist[-1]

    def _yaw_bin(target) -> int:
        return (round(np.degrees(ready.heading_yaw(page, target)) / 15.0) * 15) % 360

    def square(_kin, target, _seed):
        _, _, sq_least, sq_roll = spec_by_yaw.get(_yaw_bin(target), (0.033, 0.033, 0.033, 0.033))
        q = STAGED.copy()
        q[kin.revolute] = np.clip(q[kin.revolute], kin.lower[kin.revolute] + 1.0, kin.upper[kin.revolute] - 1.0)
        q[pitch] = kin.lower[pitch] + sq_least
        q[roll] = kin.lower[roll] + sq_roll
        return q

    def leaned(_kin, target, seed):
        least, rolled, _, _ = spec_by_yaw.get(_yaw_bin(target), (0.033, 0.033, 0.033, 0.033))
        q = seed.copy()
        q[pitch] = kin.lower[pitch] + least
        q[roll] = kin.lower[roll] + rolled
        return q

    monkeypatch.setattr(ready, "solve_ik_seeded", square)
    monkeypatch.setattr(ready, "solve_ik", leaned)


def test_leaned_heading_breaks_low_margin_ties_toward_overhead_clear_without_sacrificing_roll(kin, monkeypatch):
    """Below both ROLL_MARGIN_RAD and PREFER_MARGIN_RAD, overhead-clear headings already tied within
    HEADING_TIE_RAD on all-joint and roll headroom are preferred, while non-tied roll or square-margin
    differences still pick the safer heading."""
    page = geometry.rpy_matrix([0.40, 0.02, 0.15], [0.0, 0.0, 0.0])
    # Overhead sits toward 135 deg in page plane: 135 deg has align ~1.0 (occluded), 45 deg has align ~0.0 (clear).
    oh_135 = np.array([0.40 - 0.30, 0.02 + 0.30, 0.85])

    def set_margins(spec_by_yaw: dict[int, tuple[float, float, float, float]]):
        _mock_leaned_margins(kin, page, monkeypatch, spec_by_yaw)

    # 1. Half-v5 cut-tilt 56 s regime: 45 deg (0.162, clear) and 135 deg (0.167, occluded) tie within HEADING_TIE_RAD.
    set_margins({
        45: (0.162, 0.162, 0.402, 0.853),
        135: (0.167, 0.167, 0.416, 0.900),
    })
    chosen_tied = ready.pen_heading(kin, page, [0.05, 0.07], 0.01, STAGED, lean_rad=ready.LEAN_RAD,
                                    overhead_base=oh_135)
    assert np.degrees(ready.heading_yaw(page, chosen_tied)) == pytest.approx(45.0)
    # Without overhead_base, the slightly larger roll margin (135 deg) still wins.
    chosen_no_oh = ready.pen_heading(kin, page, [0.05, 0.07], 0.01, STAGED, lean_rad=ready.LEAN_RAD)
    assert np.degrees(ready.heading_yaw(page, chosen_no_oh)) == pytest.approx(135.0)

    # 2. Clear heading outside HEADING_TIE_RAD on all-joint margin (0.112 vs 0.167): must keep 135 deg.
    set_margins({
        45: (0.112, 0.112, 0.402, 1.117),
        135: (0.167, 0.167, 0.416, 0.900),
    })
    chosen_far_least = ready.pen_heading(kin, page, [0.05, 0.07], 0.01, STAGED, lean_rad=ready.LEAN_RAD,
                                         overhead_base=oh_135)
    assert np.degrees(ready.heading_yaw(page, chosen_far_least)) == pytest.approx(135.0)

    # 3. Tied on all-joint margin (0.38 vs 0.40), but NOT tied on leaned roll (0.38 vs 0.55): must keep 135 deg.
    set_margins({
        45: (0.38, 0.38, 0.42, 0.90),
        135: (0.40, 0.55, 0.42, 0.90),
    })
    chosen_far_roll = ready.pen_heading(kin, page, [0.05, 0.07], 0.01, STAGED, lean_rad=ready.LEAN_RAD,
                                        overhead_base=oh_135)
    assert np.degrees(ready.heading_yaw(page, chosen_far_roll)) == pytest.approx(135.0)

    # 4. Tied on leaned margins, but clear heading has degraded square roll below ROLL_MARGIN_RAD: must keep 135 deg.
    set_margins({
        45: (0.162, 0.162, 0.402, 0.35),
        135: (0.167, 0.167, 0.416, 0.90),
    })
    chosen_bad_sq = ready.pen_heading(kin, page, [0.05, 0.07], 0.01, STAGED, lean_rad=ready.LEAN_RAD,
                                      overhead_base=oh_135)
    assert np.degrees(ready.heading_yaw(page, chosen_bad_sq)) == pytest.approx(135.0)


def test_leaned_heading_low_margin_preserves_no_overhead_invariance_and_handles_sq_roll_and_prefer(kin, monkeypatch):
    """Low-margin overhead banding leaves selection identical to main whenever overhead_dir is None, kept is
    already clear, or all banded headings are occluded; covers most_sq < ROLL_MARGIN_RAD and prefer interactions."""
    page = geometry.rpy_matrix([0.40, 0.02, 0.15], [0.0, 0.0, 0.0])
    oh_0 = np.array([0.40 + 0.30, 0.02, 0.85])
    oh_180 = np.array([0.40 - 0.30, 0.02, 0.85])
    oh_90 = np.array([0.40, 0.02 + 0.30, 0.85])
    oh_135 = np.array([0.40 - 0.30, 0.02 + 0.30, 0.85])

    def pick(**kw) -> float:
        chosen = ready.pen_heading(kin, page, [0.05, 0.07], 0.01, STAGED, lean_rad=ready.LEAN_RAD, **kw)
        return float(np.degrees(ready.heading_yaw(page, chosen))) % 360.0

    # 1. No-overhead invariance (B1 repro case A): higher sq_least on a lower leaned-roll heading (90 deg) must NOT
    #    displace 0 deg when overhead is absent or 0 deg is already overhead-clear; only when 0 deg is occluded.
    _mock_leaned_margins(kin, page, monkeypatch, {
        0: (0.20, 0.20, 0.30, 0.90),
        90: (0.16, 0.16, 0.40, 0.90),
    })
    assert pick() == pytest.approx(0.0)
    assert pick(overhead_base=oh_180) == pytest.approx(0.0)
    assert pick(overhead_base=oh_0) == pytest.approx(90.0)

    # 2. No-overhead invariance (B1 repro case B): equal sq_least with prefer=90 deg and no overhead must keep 0 deg.
    _mock_leaned_margins(kin, page, monkeypatch, {
        0: (0.20, 0.20, 0.30, 0.90),
        90: (0.16, 0.16, 0.30, 0.90),
    })
    assert pick(prefer=ready._heading(page, np.radians(90.0))) == pytest.approx(0.0)
    assert pick(prefer=ready._heading(page, np.radians(90.0)), overhead_base=oh_180) == pytest.approx(0.0)

    # 3. most_sq < ROLL_MARGIN_RAD band: clear 45 deg (sq_roll 0.32) beats occluded 135 deg (0.35) only when
    #    overhead occludes 135 deg and 45 deg is clear within HEADING_TIE_RAD; all-occluded (oh_90) keeps 135 deg.
    _mock_leaned_margins(kin, page, monkeypatch, {
        45: (0.16, 0.16, 0.20, 0.32),
        135: (0.16, 0.16, 0.20, 0.35),
    })
    assert pick() == pytest.approx(135.0)
    assert pick(overhead_base=oh_135) == pytest.approx(45.0)
    assert pick(overhead_base=oh_90) == pytest.approx(135.0)
    _mock_leaned_margins(kin, page, monkeypatch, {
        45: (0.16, 0.16, 0.20, 0.25),
        135: (0.16, 0.16, 0.20, 0.35),
    })
    assert pick(overhead_base=oh_135) == pytest.approx(135.0)

    # 4. prefer together with low-margin overhead fallback: occluded prefer=135 deg yields to clear 45 deg,
    #    keeps 135 deg when all banded headings are occluded or overhead_base is None, and ranks multiple clear hits.
    _mock_leaned_margins(kin, page, monkeypatch, {
        45: (0.162, 0.162, 0.402, 0.853),
        135: (0.167, 0.167, 0.416, 0.900),
    })
    assert pick(prefer=ready._heading(page, np.radians(135.0)), overhead_base=oh_135) == pytest.approx(45.0)
    assert pick(prefer=ready._heading(page, np.radians(135.0)), overhead_base=oh_90) == pytest.approx(135.0)
    assert pick(prefer=ready._heading(page, np.radians(45.0))) == pytest.approx(135.0)
    _mock_leaned_margins(kin, page, monkeypatch, {
        45: (0.162, 0.162, 0.402, 0.853),
        135: (0.167, 0.167, 0.416, 0.900),
        315: (0.155, 0.155, 0.400, 0.850),
    })
    assert pick(prefer=ready._heading(page, np.radians(315.0)), overhead_base=oh_135) == pytest.approx(315.0)
    assert pick(overhead_base=oh_135) == pytest.approx(45.0)


def test_ready_branch_margins_solves_high_and_center_at_explicit_origin(kin, monkeypatch):
    """_ready_branch_margins solves q_high and q_center at explicit (0, 0) rather than points[0],
    and only reuses q_center for points equal to (0, 0)."""
    page = geometry.rpy_matrix([0.40, 0.02, 0.15], [0.0, 0.0, 0.0])
    heading = ready._heading(page, 0.0)
    calls = []

    def spy_seeded(_kin, target, _seed):
        local = np.linalg.inv(page) @ target
        calls.append((round(float(local[0, 3]), 4), round(float(local[1, 3]), 4), round(float(local[2, 3]), 4)))
        return (kin.lower + kin.upper) / 2

    monkeypatch.setattr(ready, "solve_ik_seeded", spy_seeded)
    monkeypatch.setattr(ready, "solve_ik", lambda _kin, _target, seed: seed.copy())
    # Pass a non-origin points[0] and an origin point later in the list.
    pts = [(0.02, -0.01), (0.0, 0.0), (-0.02, 0.01)]
    ready._ready_branch_margins(kin, page, pts, 0.010, STAGED, 0.0, heading)
    assert calls[:2] == [(0.0, 0.0, ready.READY_HIGH_M), (0.0, 0.0, 0.010)]
    # Only the two non-origin points trigger additional solve_ik_seeded calls; (0, 0) reuses q_center.
    assert calls[2:] == [(0.02, -0.01, 0.010), (-0.02, 0.01, 0.010)]
