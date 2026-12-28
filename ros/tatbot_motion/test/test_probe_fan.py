"""Unit tests for `plan_probe_fan` (press + RCM fan + R45 rock + multi-station hop)."""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pytest
from tatbot_description import arm_model, robot_description
from tatbot_motion import clik, load_motion, plan

REPO = Path(__file__).resolve().parents[3]


@pytest.fixture(scope="module")
def xarm_env():
    motion = load_motion()
    model = arm_model.for_arm("xarm", REPO)
    q_rest = np.asarray(model.rest, float)
    urdf = robot_description(REPO, arms=("xarm",), registrations={"xarm": np.eye(4)})
    kin = clik.Kinematics(urdf, "xarm")
    page = np.eye(4, dtype=float)
    page[:3, 3] = [0.42, 0.02, -0.10]
    return motion, kin, q_rest, page


def test_probe_fan_holds_rcm_apex_while_fanning_out_of_plane(xarm_env):
    motion, kin, q_rest, page = xarm_env
    op = {
        "op": "probe_fan",
        "id": "f0001",
        "points_m": [[0.0, 0.0]],
        "press_m": 0.002,
        "fan_deg": [-20.0, 20.0],
        "rock_deg": [0.0, 0.0],
        "angular_speed_deg_s": 20.0,
        "dwell_s": 0.1,
    }
    pen = plan.PenDown("press", 0.0, 0.05)
    traj = plan.plan_op(op, base_from_page=page, q_seed=q_rest, kin=kin, motion=motion, speed_m_s=0.008, pen=pen)
    assert traj.info["probe_fan"] is True
    assert traj.info["stations"] == 1
    draw_idx = np.nonzero(traj.phase == plan.PHASE_DRAW)[0]
    assert len(draw_idx) > 20
    # During fanning around apex RCM, TCP tip stays pinned at page + (0, 0, -press_m)
    expected_tip = page[:3, 3] - np.array([0.0, 0.0, 0.002])
    max_tip_drift = float(np.max(np.linalg.norm(traj.tip[draw_idx] - expected_tip, axis=1)))
    assert max_tip_drift < 0.0005, f"RCM apex drifted by {max_tip_drift * 1e3:.2f} mm"
    # Tool +z tilts away from -page_z by ~20 deg at the fan extremes
    axes = np.array([kin.fk(traj.q[k])[:3, 2] for k in draw_idx])
    tilts_deg = np.degrees(np.arccos(np.clip(-axes[:, 2], -1.0, 1.0)))
    assert float(np.max(tilts_deg)) == pytest.approx(20.0, abs=1.0)


def test_probe_fan_rolls_around_r45_center_during_rock(xarm_env):
    motion, kin, q_rest, page = xarm_env
    radius_m = 0.045
    op = {
        "op": "probe_fan",
        "id": "f0002",
        "points_m": [[0.0, 0.0]],
        "press_m": 0.002,
        "fan_deg": [0.0, 0.0],
        "rock_deg": [-12.0, 12.0],
        "pivot_radius_m": radius_m,
        "angular_speed_deg_s": 20.0,
        "dwell_s": 0.1,
    }
    pen = plan.PenDown("press", 0.0, 0.05)
    traj = plan.plan_probe_fan(op, base_from_page=page, q_seed=q_rest, kin=kin, motion=motion, pen=pen)
    draw_idx = np.nonzero(traj.phase == plan.PHASE_DRAW)[0]
    p_press = page[:3, 3] - np.array([0.0, 0.0, 0.002])
    expected_center = p_press + np.array([0.0, 0.0, radius_m])
    centers = []
    for k in draw_idx:
        fk = kin.fk(traj.q[k])
        centers.append(fk[:3, 3] - radius_m * fk[:3, 2])
    center_drift = float(np.max(np.linalg.norm(np.asarray(centers) - expected_center, axis=1)))
    assert center_drift < 0.0005, f"R45 roll center drifted by {center_drift * 1e3:.2f} mm"
    # Rolling around the center of curvature never drives the tip deeper than p_press
    assert float(np.min(traj.tip[draw_idx, 2])) >= p_press[2] - 0.0003


def test_probe_fan_hover_rehearsal_and_depth_bound_and_multi_station(xarm_env):
    motion, kin, q_rest, page = xarm_env
    op = {
        "op": "probe_fan",
        "id": "f0003",
        "points_m": [[-0.015, 0.0], [0.015, 0.0]],
        "press_m": 0.002,
        "fan_deg": [-15.0, 15.0],
        "rock_deg": [0.0, 0.0],
        "angular_speed_deg_s": 25.0,
        "dwell_s": 0.05,
        "hop_m": 0.012,
    }
    # Rehearsal (hover) must not press into the surface
    hover_pen = plan.PenDown("hover", 0.008, 0.05)
    rehearsal = plan.plan_probe_fan(op, base_from_page=page, q_seed=q_rest, kin=kin, motion=motion, pen=hover_pen)
    assert rehearsal.info["press_m"] == 0.0
    assert float(np.min(rehearsal.tip[:, 2])) >= page[2, 3] + 0.0075

    # Multi-station press lifts cleanly between stations
    press_pen = plan.PenDown("press", 0.0, 0.05)
    traj = plan.plan_probe_fan(op, base_from_page=page, q_seed=q_rest, kin=kin, motion=motion, pen=press_pen)
    draw_idx = np.nonzero(traj.phase == plan.PHASE_DRAW)[0]
    splits = np.nonzero(np.diff(draw_idx) > 1)[0]
    assert len(splits) == 1
    between = traj.tip[int(draw_idx[splits[0]]):int(draw_idx[splits[0] + 1])]
    assert float(np.max(between[:, 2])) >= page[2, 3] + 0.011

    # Exceeding safety.max_depth_below_surface_m is refused
    too_deep = {**op, "points_m": [[0.0, 0.0]], "press_m": 0.007}
    with pytest.raises(plan.PlanError):
        plan.plan_probe_fan(too_deep, base_from_page=page, q_seed=q_rest, kin=kin, motion=motion, pen=press_pen)


def _tilting(env, motion_kind, fan, rock, press_m=0.002):
    motion, kin, q_rest, page = env
    op = {"op": "probe_fan", "id": "f0004", "points_m": [[0.0, 0.0]], "press_m": press_m, "motion": motion_kind,
          "fan_deg": fan, "rock_deg": rock, "angular_speed_deg_s": 15.0, "dwell_s": 0.1}
    pen = plan.PenDown("press", 0.0, 0.05)
    traj = plan.plan_probe_fan(op, base_from_page=page, q_seed=q_rest, kin=kin, motion=motion, pen=pen)
    poses = np.array([kin.fk(traj.q[k]) for k in np.nonzero(traj.phase == plan.PHASE_DRAW)[0]])
    return traj, poses, page


@pytest.mark.parametrize("kind", ["roll", "wobble"])
def test_a_rolling_lens_keeps_its_depth_and_carries_its_contact_the_arc_it_rolled(xarm_env, kind):
    traj, poses, page = _tilting(xarm_env, kind, [0.0, 0.0], [-20.0, 20.0])
    assert traj.info["motion"] == kind
    centres = poses[:, :3, 3] - 0.045 * poses[:, :3, 2]
    assert np.ptp(centres[:, 2]) < 0.0004                                      # never deeper than the press
    assert centres[:, 2].mean() == pytest.approx(page[2, 3] - 0.002 + 0.045, abs=0.0004)
    along = (centres - centres[0]) @ poses[0, :3, 0]
    assert np.ptp(along) == pytest.approx(0.045 * np.radians(40.0), abs=0.001)   # 31 mm of skin, no slip
    sideways = np.degrees(np.arcsin(np.clip(poses[:, :3, 2] @ poses[0, :3, 0], -1.0, 1.0)))
    slip = along + 0.045 * np.radians(sideways)                                # the lens moves against its turn
    assert np.ptp(slip) < 0.0006


def test_a_wobble_turns_through_both_ranges_at_once(xarm_env):
    _, poses, _ = _tilting(xarm_env, "wobble", [-6.0, 6.0], [-15.0, 15.0])
    rock = np.degrees(np.arcsin(poses[:, :3, 2] @ poses[0, :3, 0]))
    fan = np.degrees(np.arcsin(poses[:, :3, 2] @ poses[0, :3, 1]))
    assert (rock.min(), rock.max()) == (pytest.approx(-15.0, abs=0.5), pytest.approx(15.0, abs=0.5))
    assert (fan.min(), fan.max()) == (pytest.approx(-6.0, abs=0.5), pytest.approx(6.0, abs=0.5))


def test_an_unknown_probe_motion_is_refused(xarm_env):
    with pytest.raises(ValueError, match="motion"):
        _tilting(xarm_env, "slide", [0.0, 0.0], [0.0, 0.0])


def test_a_roll_of_one_angle_comes_down_and_lifts_already_tilted(xarm_env):
    rolled, turning, _ = _tilting(xarm_env, "roll", [0.0, 0.0], [0.0, 15.0])
    held, poses, _ = _tilting(xarm_env, "roll", [0.0, 0.0], [15.0, 15.0])
    furthest = turning[np.argmax(turning[:, :3, 2] @ turning[0, :3, 0])]
    assert np.ptp(poses[:, :3, 3], axis=0).max() < 0.0003                         # nothing turns on the skin
    assert poses[0] == pytest.approx(furthest, abs=0.002)                         # the pose the roll reaches at 15
    assert held.t[-1] < rolled.t[-1]


@pytest.mark.parametrize("count", [1, 3])
def test_cross_plane_returns_to_the_same_spot_and_turns_only_in_air(xarm_env, count):
    motion, kin, q_rest, page = xarm_env
    op = {"id": "f0001", "op": "probe_fan", "motion": "roll", "cross_plane": True,
          "points_m": [[0.01 * (i - count // 2), 0.] for i in range(count)],
          "fan_deg": [0., 0.], "rock_deg": [0., 0.], "press_m": 0.002, "dwell_s": 0.6}
    traj = plan.plan_probe_fan(op, base_from_page=page, q_seed=q_rest, kin=kin, motion=motion,
                               pen=plan.PenDown("press", 0., 0.05))
    assert traj.info["stations"] == count + 1
    ref = np.flatnonzero(traj.arc_m == count // 2)[-1]
    cross = np.flatnonzero(traj.arc_m == count)[0]
    assert np.linalg.norm(traj.tip[cross] - traj.tip[ref]) < 0.0005
    axis = kin.fk(traj.q[ref])[:3, 0]
    assert abs(axis @ kin.fk(traj.q[cross])[:3, 0]) < 0.02
    for i in range(ref, len(traj.q), 4):
        alignment = abs(axis @ kin.fk(traj.q[i])[:3, 0])
        if 0.03 < alignment < 0.97:
            assert traj.tip[i, 2] >= page[2, 3] + motion["approach"]["standoff_m"] - 0.001
    assert axis @ kin.fk(traj.q[-1])[:3, 0] > 0.99


@pytest.mark.parametrize(("heading_deg", "side"), [(0.0, 1.0), (-60.0, -1.0)])
def test_a_cross_view_turns_to_the_side_the_last_joint_has_room_on(xarm_env, heading_deg, side):
    """At -60 deg the last joint stands 60 deg from its limit, and a quarter turn that way was refused."""
    motion, kin, q_rest, page = xarm_env
    op = {"id": "f0001", "op": "probe_fan", "motion": "roll", "cross_plane": True, "points_m": [[0.0, 0.0]],
          "fan_deg": [0., 0.], "rock_deg": [0., 0.], "press_m": 0.002, "dwell_s": 0.6}
    traj = plan.plan_op(op, base_from_page=page, q_seed=q_rest, kin=kin, motion=motion, speed_m_s=0.008,
                        pen=plan.PenDown("press", 0., 0.05), heading_rad=np.radians(heading_deg))
    level, across = traj.q[np.flatnonzero(traj.arc_m == 0)[-1]], traj.q[np.flatnonzero(traj.arc_m == 1)[0]]
    assert np.degrees(across[6] - level[6]) * side > 45.0
    assert abs(kin.fk(level)[:3, 0] @ kin.fk(across)[:3, 0]) < 0.02


def test_a_look_slows_only_where_the_wrist_must(xarm_env, monkeypatch):
    """The whole look went at the pace of its hardest 10 degrees: 277 s of a heart, not 73 (simulated, 2026-12-27)."""
    motion, kin, q_rest, page = xarm_env
    op = {"op": "probe_fan", "id": "f0001", "points_m": [[0.0, 0.0]], "motion": "roll", "fan_deg": [-20.0, 20.0],
          "rock_deg": [-20.0, 20.0], "angular_speed_deg_s": 15.0}
    asked = {"base_from_page": page, "q_seed": q_rest, "kin": kin, "motion": motion, "pen": plan.PenDown("press", 0.0, 0.05)}
    usual = plan.plan_probe_fan(op, **asked)
    caps = {**motion["joint_speed"], "pen_down_rad_s": 0.8 * usual.info["max_joint_speed_rad_s"]}
    asked["motion"] = {**motion, "joint_speed": caps}
    slowed = plan.plan_probe_fan(op, **asked)
    down = slowed.phase == plan.PHASE_DRAW
    assert np.abs(slowed.qd[down]).max() <= caps["pen_down_rad_s"] * 1.001
    assert usual.duration_s < slowed.duration_s
    farthest = [min(float(-kin.fk(q)[:3, 2] @ page[:3, 2]) for q in traj.q[traj.phase == plan.PHASE_DRAW])
                for traj in (usual, slowed)]
    assert farthest[0] == pytest.approx(farthest[1], abs=1e-3)   # it looks as far round
    monkeypatch.setattr(plan, "PACE_BIN_S", 1e6)              # every leg as one
    assert slowed.duration_s < plan.plan_probe_fan(op, **asked).duration_s


def test_a_look_through_the_wrists_singularity_is_refused_with_the_slow_plan_in_hand(xarm_env, monkeypatch):
    motion, kin, q_rest, page = xarm_env
    op = {"op": "probe_fan", "id": "f0001", "points_m": [[0.0, 0.0]], "motion": "roll", "fan_deg": [-10.0, 10.0],
          "rock_deg": [-10.0, 10.0], "angular_speed_deg_s": 15.0}
    asked = {"base_from_page": page, "q_seed": q_rest, "kin": kin, "motion": motion, "pen": plan.PenDown("press", 0.0, 0.05)}
    assert plan.plan_probe_fan(op, **asked).duration_s < 60.0
    monkeypatch.setattr(plan, "FAN_SLOWEST_DEG_S", 16.0)
    with pytest.raises(clik.SlowPlanError, match="singularity") as slow:
        plan.plan_probe_fan(op, **asked)
    again = pickle.loads(pickle.dumps(slow.value))              # it crosses from the planning process
    assert again.trajectory.duration_s == slow.value.trajectory.duration_s and str(again) == str(slow.value)
    level = {**op, "fan_deg": [5.0, 5.0], "rock_deg": [0.0, 0.0]}
    assert plan.plan_probe_fan(level, **asked).duration_s < 60.0   # a tap turns no lens on the skin
