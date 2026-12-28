"""Regression tests keeping ultrasound probe ready poses, confirming touch holds, and forearm sweeps
clear of joint 7's unchanged guarded limit."""
from __future__ import annotations

import shutil
import xml.etree.ElementTree as ET
from types import SimpleNamespace

import numpy as np
import pytest
import yaml
from tatbot_description import arm_model, repo_root, robot_description
from tatbot_motion import PenDown, PenLean, collision, plan_lift, plan_op, plan_touch
from tatbot_motion import surface as surf_mod
from tatbot_motion.clik import JointLimitError, Kinematics
from tatbot_session import geometry, ready, state
from tatbot_session.executor import ArmExecutor

# Post-move silicone ultrasound page where an extra +15 mm obstacle clearance buffer rejects all healthy
# headings (leaving 12.9-14.1 mm clearance at one extreme leaned corner) while only a clip-wall heading
# (+105 deg, j7 = -1.8516 rad) clears 15.5 mm.
SILICONE_POST_MOVE_PAGE = np.array(
    [
        [0.9661206225850003, -0.2545792603325179, 0.04243044690454893, 0.44238894650263205],
        [0.25686629525633714, 0.9644497536395855, -0.06209975093208531, 0.06002011551714016],
        [-0.025112725404785954, 0.07089480173532177, 0.9971676278889389, -0.10533909909421077],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=float,
)
STATION_DIP_ROT = np.array(
    [
        [0.9659258262890682, -0.25881904510252074, 0.0],
        [-0.25881904510252074, -0.9659258262890682, 0.0],
        [0.0, 0.0, -1.0],
    ],
    dtype=float,
)
OVERHEAD_BASE_M = np.array([0.5409, 0.2019, 0.3739], dtype=float)
CONVEX_TIP_XYZ = (0.00486, -0.000198, 0.105322)
LINEAR_TIP_XYZ = (0.0, 0.0, 0.1017)

# Curved mount page where the linear ultrasound probe also hit the +15 mm bonus clip-wall trap (-135 deg,
# j7 = -1.8516 rad) and failed transverse sweeps on joint 7's guarded limit.
CURVED_MOUNT_LINEAR_PAGE = geometry.rpy_matrix([0.4, 0.1, -0.1745], [0.0, 0.0, -np.pi / 2])


def _kin_with_tip(root, tip_xyz: tuple[float, float, float]) -> Kinematics:
    urdf = robot_description(root, arms=("xarm",))
    el = ET.fromstring(urdf)
    for joint in el.findall("joint"):
        if joint.get("name") == "xarm/tcp_joint":
            joint.find("origin").set("xyz", f"{tip_xyz[0]} {tip_xyz[1]} {tip_xyz[2]}")
    return Kinematics(ET.tostring(el, encoding="unicode"), "xarm")


@pytest.fixture(scope="module")
def _rig_env():
    pytest.importorskip("pinocchio")
    root = repo_root(None)
    motion = yaml.safe_load((root / "ros/tatbot_motion/config/motion.yaml").read_text())
    stack = yaml.safe_load((root / "ros/tatbot_bringup/config/stack.yaml").read_text())
    rest = np.array(arm_model.load("ufactory-xarm7").rest, float)
    _, keepouts = collision.load_keepouts(root / "config/sim2/rig-scene-obstacles.yaml", inflate=False)
    guard = collision.Guard.from_registrations(root, {"xarm": np.eye(4)}, motion, {"xarm": rest})
    guard.set_keepouts(keepouts)
    kin_convex = _kin_with_tip(root, CONVEX_TIP_XYZ)
    kin_linear = _kin_with_tip(root, LINEAR_TIP_XYZ)
    return root, motion, stack, guard, kin_convex, kin_linear


def _make_bare_executor(kin, motion, stack, guard, *, dip_rot=None):
    bw = np.eye(4, dtype=float)
    bw[:3, 3] = OVERHEAD_BASE_M
    ex = state.bare(ArmExecutor)
    ex.arm = "xarm"
    ex._heading_deg = None
    ex._dip_heading = lambda: dip_rot
    ex._heading_lean = lambda: ready.LEAN_RAD
    ex.kin = kin
    ex.stack = stack
    ex.motion = motion
    ex.node = SimpleNamespace(base_from_world=lambda arm: bw, guard=guard)
    return ex


def test_post_move_silicone_search_heading_rejects_clip_wall_bonus_and_keeps_joint7_margin(_rig_env):
    """An optional +15 mm obstacle clearance buffer must not trade away joint-7 roll headroom for a
    clip-wall heading (-1.8516 rad) when the standard clearance pass has a centered upright heading."""
    _, motion, stack, guard, kin_convex, _ = _rig_env
    seed = ready.default_seed(kin_convex)
    standoff = float(motion["approach"]["standoff_m"])
    clear_m = stack["page"]["clear_m"]
    roll = kin_convex.arm_model.wrist[-1]
    guard_limit = float(kin_convex.upper[roll] - motion["clik"]["joint_limit_margin_rad"])

    # Confirm the unguarded +15 mm pass (min_roll_rad=None) would have picked the clip-wall +105 deg heading,
    # and that its third confirming touch descent fails with JointLimitError on joint 7.
    h_unfiltered = ready.pen_heading(
        kin_convex, SILICONE_POST_MOVE_PAGE, clear_m, standoff, seed,
        prefer=STATION_DIP_ROT, lean_rad=ready.LEAN_RAD, overhead_base=OVERHEAD_BASE_M,
        pose_ok=lambda q: guard.pose_clearance_m("xarm", q) >= 0.015,
        min_roll_rad=None,
    )
    assert h_unfiltered is not None
    q60_old = ready.solve_ik_seeded(
        kin_convex, geometry.tool_down_pose(SILICONE_POST_MOVE_PAGE, (0.0, 0.0), ready.READY_HIGH_M, h_unfiltered), seed
    )
    assert abs(float(q60_old[roll])) > guard_limit - 0.005
    # Reproduce the third confirming descent failure from the lifted try-1 posture (~-1.40 rad).
    turn_p20 = geometry.rpy_matrix([0.0, 0.0, 0.0], [0.0, 0.0, np.radians(20.0)])
    turn_m20 = geometry.rpy_matrix([0.0, 0.0, 0.0], [0.0, 0.0, np.radians(-20.0)])
    q_try1 = ready.solve_ik_seeded(
        kin_convex, geometry.tool_down_pose(SILICONE_POST_MOVE_PAGE, (0.0, 0.004), 0.015, h_unfiltered) @ turn_p20, q60_old
    )
    start_try2 = geometry.tool_down_pose(SILICONE_POST_MOVE_PAGE, (0.0, 0.004), -0.002, h_unfiltered) @ turn_m20
    with pytest.raises(JointLimitError, match="joint7"):
        plan_touch(
            q_seed=q_try1, start_base_from_tcp=start_try2, direction=-SILICONE_POST_MOVE_PAGE[:3, 2],
            max_travel_m=0.025, kin=kin_convex, motion=motion, prior_distance_m=-0.002, speed_m_s=0.002,
        )

    # With _search_heading's roll-headroom floor on the bonus pass, it falls back cleanly to extra=0.0 (-30 deg).
    ex = _make_bare_executor(kin_convex, motion, stack, guard, dip_rot=STATION_DIP_ROT)
    heading = ex._search_heading(SILICONE_POST_MOVE_PAGE, seed)
    assert heading is not None
    q60 = ready.solve_ik_seeded(
        kin_convex, geometry.tool_down_pose(SILICONE_POST_MOVE_PAGE, (0.0, 0.0), ready.READY_HIGH_M, heading), seed
    )
    q10 = ready.solve_ik_seeded(
        kin_convex, geometry.tool_down_pose(SILICONE_POST_MOVE_PAGE, (0.0, 0.0), standoff, heading), q60
    )
    assert guard.pose_clearance_m("xarm", q60) >= 0.0
    assert guard.pose_clearance_m("xarm", q10) >= 0.0
    assert guard_limit - abs(float(q60[roll])) >= 1.2
    assert guard_limit - abs(float(q10[roll])) >= 1.2


def test_post_move_silicone_holds_and_stroke_stay_clear_without_yaw_ratchet(_rig_env, tmp_path):
    """Repeated probe touch holds anchor confirming turns to the recorded ready heading (no -20 deg ratchet per
    hold), and ungaugeable strokes restore the ready heading after the last confirming touch."""
    root, motion, stack, guard, kin_convex, _ = _rig_env
    seed = ready.default_seed(kin_convex)
    standoff = float(motion["approach"]["standoff_m"])
    roll = kin_convex.arm_model.wrist[-1]
    guard_limit = float(kin_convex.upper[roll] - motion["clik"]["joint_limit_margin_rad"])

    (tmp_path / "config" / "tools").mkdir(parents=True)
    shutil.copy(root / "config" / "tools" / "eagleview-dual-convex.yaml", tmp_path / "config" / "tools")
    (tmp_path / "config" / "workspace.yaml").write_text("xarm:\n  tool_id: eagleview-dual-convex\n")

    ex = _make_bare_executor(kin_convex, motion, stack, guard, dip_rot=STATION_DIP_ROT)
    ex.repo = tmp_path
    ex.camera = SILICONE_POST_MOVE_PAGE.copy()
    ex.correction = np.eye(4)
    ex.prior_correction = np.eye(4)
    heading = ex._search_heading(SILICONE_POST_MOVE_PAGE, seed)
    q60 = ready.solve_ik_seeded(
        kin_convex, geometry.tool_down_pose(SILICONE_POST_MOVE_PAGE, (0.0, 0.0), ready.READY_HIGH_M, heading), seed
    )
    q10 = ready.solve_ik_seeded(
        kin_convex, geometry.tool_down_pose(SILICONE_POST_MOVE_PAGE, (0.0, 0.0), standoff, heading), q60
    )
    ex.page_record = {"ready": {"q": q10.tolist(), "heading": heading.tolist()}}

    q_cur = q60.copy()
    ex.io = SimpleNamespace(seed=lambda: q_cur.copy())
    peak_j7 = abs(float(q60[roll]))
    hold_end_j7 = []

    for xy in ((0.0, 0.004), (0.012, 0.004), (-0.012, 0.0)):
        trips: list[float] = []
        # Mirrors page_touches(): anchors heading from page_record['ready']['heading'], never self.tcp().
        touch_heading = np.asarray(ex.page_record["ready"]["heading"], float)
        for tries, trip_h in ((0, -0.00514), (1, -0.00482), (2, -0.00500)):
            above, start = ex._touch_start(
                SILICONE_POST_MOVE_PAGE, np.array(xy), trips, tries, {"known": False, "level": 0.0}, touch_heading
            )
            traj = plan_touch(
                q_seed=q_cur, start_base_from_tcp=start, direction=-SILICONE_POST_MOVE_PAGE[:3, 2],
                max_travel_m=0.025, kin=kin_convex, motion=motion, prior_distance_m=above, speed_m_s=0.002,
            )
            peak_j7 = max(peak_j7, float(np.max(np.abs(traj.q[:, roll]))))
            heights = (traj.tip - SILICONE_POST_MOVE_PAGE[:3, 3]) @ SILICONE_POST_MOVE_PAGE[:3, 2]
            q_trip = traj.q[int(np.argmin(np.abs(heights - trip_h)))]
            trips.append(trip_h)
            lift = plan_lift(
                q_seed=q_trip, direction=SILICONE_POST_MOVE_PAGE[:3, 2], distance_m=0.020,
                kin=kin_convex, motion=motion,
            )
            peak_j7 = max(peak_j7, float(np.max(np.abs(lift.q[:, roll]))))
            q_cur = lift.q[-1].copy()
        hold_end_j7.append(float(q_cur[roll]))

    # Consecutive holds do not ratchet j7 toward the limit (all three finish within 0.08 rad of each other).
    assert max(hold_end_j7) - min(hold_end_j7) < 0.08

    # Ungaugeable stroke restores the optimal ready heading instead of keeping the -20 deg confirming touch twist.
    stroke_heading = ex._stroke_heading()
    assert "heading_rad" in stroke_heading
    assert stroke_heading["heading_rad"] == pytest.approx(
        ready.heading_yaw(SILICONE_POST_MOVE_PAGE, heading), abs=1e-6
    )
    stroke = {
        "op": "stroke",
        "id": "s0002",
        "points_m": [[x, 0.004] for x in np.linspace(0.012, -0.012, 13)],
        "closed": False,
    }
    tr = plan_op(
        stroke, base_from_page=SILICONE_POST_MOVE_PAGE, q_seed=q_cur, kin=kin_convex, motion=motion,
        speed_m_s=0.004, pen=PenDown("press", -0.0005, 1.0), **stroke_heading,
    )
    peak_j7 = max(peak_j7, float(np.max(np.abs(tr.q[:, roll]))))
    assert guard_limit - peak_j7 >= 1.15


def test_touch_start_turns_toward_open_side_when_confirm_turn_would_hit_joint7(_rig_env):
    """When a prescribed heading starts close to one joint-7 bound, _touch_start avoids turning into the wall
    and picks a distinct confirming yaw toward the open side so plan_touch stays inside guarded limits."""
    _, motion, stack, guard, kin_convex, _ = _rig_env
    seed = ready.default_seed(kin_convex)
    roll = kin_convex.arm_model.wrist[-1]
    guard_limit = float(kin_convex.upper[roll] - motion["clik"]["joint_limit_margin_rad"])

    # +75 deg on SILICONE_POST_MOVE_PAGE sits near j7 = -1.66 rad (~0.19 rad from -1.8517, while +1.8517 is 3.5 rad away).
    h_near = ready._heading(SILICONE_POST_MOVE_PAGE, np.radians(75.0))
    q_start = ready.solve_ik_seeded(
        kin_convex, geometry.tool_down_pose(SILICONE_POST_MOVE_PAGE, (0.0, 0.0), 0.020, h_near), seed
    )
    assert q_start[roll] < -1.55

    ex = _make_bare_executor(kin_convex, motion, stack, guard)
    ex.io = SimpleNamespace(seed=lambda: q_start.copy())
    above, start_try2 = ex._touch_start(
        SILICONE_POST_MOVE_PAGE, np.array([0.0, 0.0]), [-0.005, -0.005], 2, {"known": False, "level": 0.0}, h_near
    )
    # Try 2 must NOT use the nominal -20 deg turn into the -1.8517 rad wall; it must plan cleanly away from it.
    traj = plan_touch(
        q_seed=q_start, start_base_from_tcp=start_try2, direction=-SILICONE_POST_MOVE_PAGE[:3, 2],
        max_travel_m=0.025, kin=kin_convex, motion=motion, prior_distance_m=above, speed_m_s=0.002,
    )
    assert float(np.max(np.abs(traj.q[:, roll]))) < guard_limit - 0.05


def test_curved_mount_linear_ultrasound_sweeps_stay_clear_of_joint7_guard(_rig_env):
    """Both longitudinal and transverse curved sweeps with eagleview-dual-linear stay far from joint 7's
    guarded limit after rejecting the clip-wall bonus heading."""
    _, motion, stack, guard, _, kin_linear = _rig_env
    seed = ready.default_seed(kin_linear)
    roll = kin_linear.arm_model.wrist[-1]
    guard_limit = float(kin_linear.upper[roll] - motion["clik"]["joint_limit_margin_rad"])

    ex = _make_bare_executor(kin_linear, motion, stack, guard)
    heading = ex._search_heading(CURVED_MOUNT_LINEAR_PAGE, seed)
    assert heading is not None
    q60 = ready.solve_ik_seeded(
        kin_linear, geometry.tool_down_pose(CURVED_MOUNT_LINEAR_PAGE, (0.0, 0.0), ready.READY_HIGH_M, heading), seed
    )
    assert guard_limit - abs(float(q60[roll])) >= 1.2

    xs = np.linspace(-0.032, 0.032, 21)
    ys = np.linspace(-0.045, 0.045, 21)
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    radius = 0.042
    gz = np.sqrt(np.maximum(0.0, radius**2 - gx**2)) - radius
    hf = surf_mod.fit_height(np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()]), extent=(-0.04, -0.05, 0.04, 0.05))
    surf = surf_mod.PageSurface(CURVED_MOUNT_LINEAR_PAGE, hf, surf_mod.unfold(hf))
    pen = PenDown("press", -0.0005, 1.0)
    lean = PenLean(max_deg=0.0, smooth_m=0.005)
    yaw_rad = ready.heading_yaw(CURVED_MOUNT_LINEAR_PAGE, heading)

    for op in (
        {"op": "stroke", "id": "s_long", "points_m": [[0.0, y] for y in np.linspace(-0.028, 0.028, 15)], "closed": False},
        {"op": "stroke", "id": "s_trans", "points_m": [[x, 0.0] for x in np.linspace(-0.020, 0.020, 15)], "closed": False},
    ):
        tr = plan_op(
            op, base_from_page=CURVED_MOUNT_LINEAR_PAGE, q_seed=q60, kin=kin_linear, motion=motion,
            speed_m_s=0.006, pen=pen, surface=surf, lean=lean,
            clear_m=stack["page"]["clear_m"], heading_rad=yaw_rad,
        )
        assert guard_limit - float(np.max(np.abs(tr.q[:, roll]))) >= 0.85


def test_prescribed_axial_heading_rejects_low_roll_on_bonus_clearance_pass(_rig_env, monkeypatch):
    """When min_roll_rad is supplied (extra clearance pass), _axial_heading refuses a low-roll axial sign so
    _search_heading falls through to extra=0.0 where the opposite high-roll sign clears."""
    _, motion, stack, _, kin_convex, _ = _rig_env
    page = geometry.rpy_matrix([0.40, 0.02, 0.15], [0.0, 0.0, 0.0])
    roll = kin_convex.arm_model.wrist[-1]

    def fake_square(_kin, target, _seed):
        yaw = round(np.degrees(ready.heading_yaw(page, target))) % 360
        q = (kin_convex.lower + kin_convex.upper) / 2.0
        # 90 deg has low roll (0.20 rad), 270 deg has healthy roll (1.20 rad).
        q[roll] = kin_convex.lower[roll] + (0.20 if yaw == 90 else 1.20)
        return q

    monkeypatch.setattr(ready, "solve_ik_seeded", fake_square)
    monkeypatch.setattr(ready, "solve_ik", lambda _kin, _target, q_seed: q_seed.copy())

    class _Guard:
        def pose_clearance_m(self, _arm, q):
            # Only the low-roll 90 deg sign clears 0.015 m; the high-roll 270 deg sign clears 0.008 m (> 0.0).
            return 0.020 if abs(q[roll] - (kin_convex.lower[roll] + 0.20)) < 0.05 else 0.008

    ex = _make_bare_executor(kin_convex, motion, stack, _Guard())
    ex._heading_deg = 90.0
    chosen = ex._search_heading(page, ready.default_seed(kin_convex))
    assert np.degrees(ready.heading_yaw(page, chosen)) % 360.0 == pytest.approx(270.0)


def _touching(lines, *, age_s=0.5, **status):
    """An executor whose probe's newest status reads `lines` coupled lines."""
    ex = state.bare(ArmExecutor)
    ex.arm, ex.motion = "xarm", {"touch": {"confirm_trips": 6}}
    ex.clock, ex.said = SimpleNamespace(now=lambda: 100.0), []
    ex.event = lambda kind, text, *a: ex.said.append(text)
    ex.cancelled = lambda: False
    ex.ultrasound_status = (100.0 - age_s, {
        "source": "probe", "fitted": {"tool_id": "eagleview-dual-convex"}, "head_mismatch": False,
        "link": {"frame_s_ago": 0.05}, "contact": {"reference": {"origin": "auto"}, "coupled_lines": lines}, **status})
    return ex


def test_the_probes_picture_says_which_trips_met_skin_and_nothing_when_it_cannot_tell():
    assert _touching(90)._picture_skin() is True
    assert _touching(0)._picture_skin() is False
    assert _touching(3)._picture_skin() is None                                    # a few lines only
    assert _touching(90, age_s=4.0)._picture_skin() is None
    assert _touching(0, link={"frame_s_ago": 9.0})._picture_skin() is None         # frozen
    assert _touching(0, contact={"reference": None})._picture_skin() is None
    assert _touching(0, source="sim")._picture_skin() is None
    assert _touching(0, head_mismatch=True)._picture_skin() is None
    ex = _touching(0)
    del ex.ultrasound_status
    assert ex._picture_skin() is None                                              # any other tool


def test_a_trip_waits_for_a_picture_taken_after_it():
    ex, now = _touching(0), [100.0]
    air, skin = ex.ultrasound_status[1], {"coupled_lines": 90, "reference": {"origin": "auto"}}

    def sleep(s):
        now[0] += s
        if now[0] >= 100.6 and ex.ultrasound_status[0] < 100.6:                    # the status after the trip
            ex.ultrasound_status = (now[0], {**air, "contact": skin})

    ex.clock = SimpleNamespace(now=lambda: now[0], sleep=sleep)
    ex._await_picture()
    assert ex._picture_skin() is True and now[0] < 100.8
    ex.ultrasound_status = (90.0, air)                                             # a probe that stopped: no wait
    before = now[0]
    ex._await_picture()
    assert now[0] == before


def _trips(ex, heights, readings):
    trips, seen, shown = [], [], {True: [], False: []}
    paper = {"known": False, "level": 0.0}
    for n, (h, lines) in enumerate(zip(heights, readings, strict=True), start=1):
        seen.append(h)
        ex.ultrasound_status[1]["contact"]["coupled_lines"] = lines
        skin = ex._picture_skin()
        if skin is not None:
            shown[skin].append(h)
        if ex._trip_met(0, trips, seen, paper, shown):
            return n, trips, paper["level"]
    return None, trips, None


def test_the_forearms_false_trips_are_not_counted_and_two_on_the_skin_are_enough():
    """The forearm scan's first hold (2026-12-22), trips in metres over the prior: three in the air, then the skin.
    By height alone it took the sixth and last trip it is allowed."""
    heights = [0.00622, 0.00864, 0.00119, -0.00990, -0.00761, -0.00746]
    ex = _touching(0)
    n, trips, level = _trips(ex, heights, [0, 0, 0, 110, 95, 95])
    assert n == 5 and trips == heights[3:5] and level == pytest.approx(-0.008755)
    assert sum("showing no skin" in said for said in ex.said) == 3
    assert _trips(_touching(3), heights, [3] * 6)[0] == 6                          # no word from the picture: as before


def test_trips_the_picture_never_shows_on_skin_still_end_refused():
    with pytest.raises(RuntimeError, match="no paper in 6 trips"):
        _trips(_touching(0), [-0.001 * n for n in range(6)], [0] * 6)


def test_trips_that_repeat_with_no_line_coupled_are_a_surface_and_scattered_ones_are_air():
    flank = [-0.00630, -0.00591, -0.00675, -0.00599]                               # a calf's flank, 2026-12-23
    n, trips, level = _trips(_touching(0), flank, [0] * 4)
    assert n == 4 and trips == flank and level == pytest.approx(np.mean(flank))
    assert _trips(_touching(0), [-0.001, -0.003, -0.006, -0.0085, -0.0100], [0] * 5)[0] is None


def _first_trip(lines, height, others=()):
    ex = _touching(lines)
    ex._face_skin = [np.array([0.4, 0.0, h]) for h in others]
    skin = ex._picture_skin()
    return ex._one_is_enough([height], {True: [height] if skin else [], False: [] if skin else [height]}, np.eye(4))


def test_a_spots_first_trip_is_enough_when_the_picture_shows_skin_near_the_other_holds():
    assert _first_trip(90, -0.0050) and _first_trip(90, -0.0050, others=[-0.0055])
    assert not _first_trip(0, -0.0050) and not _first_trip(3, -0.0050)             # in the air, or no telling
    assert not _first_trip(90, -0.0085, others=[-0.0050])                          # far off the others: again
    ex = _touching(90)
    after_air = [0.0062, -0.0099]                                                  # the forearm's false trip first
    assert not ex._one_is_enough(after_air, {True: after_air[1:], False: after_air[:1]}, np.eye(4))


def test_a_probes_next_spot_starts_over_the_highest_skin_met_and_the_first_nearer_than_a_pens():
    ex = _touching(90)
    ex.motion = {"touch": {"start_above_m": 0.010, "face_start_above_m": 0.005, "face_next_above_m": 0.005}}
    assert ex._face_start(np.eye(4)) == 0.005
    ex._face_skin = [np.array([0.4, 0.0, -0.0055]), np.array([0.4, 0.0, -0.0048])]
    assert ex._face_start(np.eye(4)) == pytest.approx(0.0002)
    ex._face_skin = [np.array([0.4, 0.0, 0.004])]                                  # skin over the page: no higher start
    assert ex._face_start(np.eye(4)) == 0.005


def _friction_touch():
    """A touch's recording as along a calf (2026-12-25), trip at 0: the 10 mm/s approach to 2.6 mm over the trip, whose
    friction reads -51 N, the 1 mm/s descent at -44 N, and 0.3 s after the arm stopped. No force rises at the skin."""
    h = np.concatenate([np.linspace(0.0195, 0.0026, 676), np.linspace(0.0026, 0.0, 1040), np.zeros(120)])
    f = np.where(np.arange(h.size) < 676, -51.0, -44.0)
    return [(np.array([0.335, 0.098, z]), np.array([0.0, 0.0, -n]), k / 400.0) for k, (z, n) in enumerate(zip(h, f, strict=True))]


def test_a_probes_touch_stands_where_it_tripped_whatever_the_approachs_friction_reads():
    """A scan's press is measured from the trip. Two touches raised 3.1 and 3.6 mm by the approach's friction, read as a
    force rising at the skin, left the next 3 and 4 mm presses in the air (2026-12-25)."""
    tool_down = np.diag([1.0, -1.0, -1.0])
    trip = np.eye(4)
    trip[:3, 3] = [0.335, 0.098, 0.0]
    ex = _touching(90)
    ex.kin = SimpleNamespace(revolute=slice(0, 3), evaluate=lambda q: (q, tool_down, np.eye(3)),
                             fk=lambda q: geometry.rpy_matrix(q, [0.0, 0.0, 0.0]))
    ex.motion, ex.io, ex.event = {"touch": {}}, SimpleNamespace(ee_samples=[]), lambda *a: None
    samples, up = _friction_touch(), np.array([0.0, 0.0, 1.0])
    assert ex.refine_contact(samples, up)["offset_m"] > 0.003                      # what the friction reads as
    ex.page_record, ex._ungaugeable = {"touches": []}, lambda: True
    point = ex._record_touch(0, [0.0, 0.0], np.zeros(7), trip, samples, up, [0.0, 0.0002], shift=0.0001)
    assert point == pytest.approx([0.335, 0.098, 0.0001], abs=1e-9)
    assert ex.page_record["touches"][0]["contact"] == pytest.approx(point.tolist())
    assert ex.page_record["touches"][0]["first_contact"] is None
    ex._ungaugeable = lambda: False                                                # a pen's is refined as before
    assert ex._record_touch(1, [0.0, 0.0], np.zeros(7), trip, samples, up, [0.0])[2] > 0.003
