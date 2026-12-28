"""Tests for DomePrior regional patch partitioning, PageSurface fitting, and guarded planning."""
from __future__ import annotations

import numpy as np
import pytest
import yaml
from tatbot_description import arm_model, repo_root, robot_description
from tatbot_motion import clik, collision, dome, plan

REPO = repo_root()


def _load_motion() -> dict:
    return yaml.safe_load((REPO / "ros/tatbot_motion/config/motion.yaml").read_text())


def test_dome_partition_covers_60_deg_and_plans_cleanly_with_guard():
    prior = dome.DomePrior()
    base_from_head = np.eye(4, dtype=float)
    base_from_head[:3, 3] = [0.390, -0.014, -0.030]

    patches = prior.partition_patches(max_polar_deg=60.0, max_patch_tilt_deg=30.0)
    assert patches[0].patch_id == "crown"
    assert len(patches) == 7  # crown + 6 overlapping azimuthal flank patches

    motion = _load_motion()
    model = arm_model.for_arm("xarm", REPO)
    q_rest = np.asarray(model.rest, float)
    urdf = robot_description(REPO, arms=("xarm",), registrations={"xarm": np.eye(4)})
    kin = clik.Kinematics(urdf, "xarm")
    scene = collision.Scene.from_repo(REPO, arms=("xarm",), registrations={"xarm": np.eye(4)})
    guard = collision.Guard(scene, {"xarm": q_rest}, obstacle_margin_m=0.010)
    guard.set_obstacles([*prior.obstacles(base_from_head), dome.overhead_pole_obstacle([0.78, 0.20, 0.39])])

    # Plan cable-safe hover entries across crown + front/left/right patches (excluding base-facing back occiput)
    stroke_op = {"id": "probe-1", "kind": "stroke", "points_m": [[-0.015, 0.0], [0.015, 0.0]]}
    hover_pen = plan.PenDown(plan.HOVER, 0.010, 0.0)
    crown_traj, _ = dome.plan_patch_hover(
        surf=prior.patch_surface(base_from_head, patches[0]),
        op=stroke_op, q_seed=q_rest, kin=kin, motion=motion, pen=hover_pen, guard=guard,
    )
    assert len(crown_traj.q) > 0
    assert dome.wrist_cable_ok(crown_traj.q, max_q7_deg=85.0, max_q5_deg=95.0)
    q_crown = crown_traj.q[-1]
    for patch in patches[1:]:
        if patch.patch_id == "back":
            continue
        surf = prior.patch_surface(base_from_head, patch)
        traj, _ = dome.plan_patch_hover(
            surf=surf, op=stroke_op, q_seed=q_crown, kin=kin, motion=motion, pen=hover_pen, guard=guard,
        )
        assert len(traj.q) > 0
        assert dome.wrist_cable_ok(traj.q, max_q7_deg=85.0, max_q5_deg=95.0)
        assert guard.refusal("xarm", traj.q) is None, f"patch {patch.patch_id} refused"
    # Verify cable guard explicitly rejects contorted wrist roll
    twisted = np.zeros((2, 7))
    twisted[1, 6] = np.radians(100.0)
    assert not dome.wrist_cable_ok(twisted, max_q7_deg=85.0, max_q5_deg=95.0)
    # Verify two-stage apex retract to rest clears dome + wider 110 mm overhead pole envelope
    ret = dome.plan_apex_transit(traj.q[-1], q_rest, q_crown, kin, motion, guard=guard)
    assert ret.info.get("via_apex") is True
    assert guard.refusal("xarm", ret.q, check_tool=True) is None


def test_measured_scalp_surface_recovers_tilted_ellipsoid_apex_and_normals():
    # Generate a tilted, non-default ellipsoid (rx=68mm, ry=88mm, rz=72mm, tilted 8 deg) + depth outliers
    rng = np.random.default_rng(7)
    tilt = np.radians(8.0)
    rot = np.array([
        [np.cos(tilt), 0.0, np.sin(tilt)],
        [0.0, 1.0, 0.0],
        [-np.sin(tilt), 0.0, np.cos(tilt)],
    ])
    center = np.array([0.385, 0.095, -0.002])
    rx, ry, rz = 0.068, 0.088, 0.072
    th = rng.uniform(0.0, np.radians(40.0), 1200)
    ph = rng.uniform(0.0, 2.0 * np.pi, 1200)
    local = np.column_stack([rx * np.sin(th) * np.cos(ph), ry * np.sin(th) * np.sin(ph), rz * np.cos(th)])
    pts = local @ rot.T + center + rng.normal(0.0, 0.0003, size=local.shape)
    # Inject 40 flying depth outliers (+20 mm off the surface)
    outliers = pts[:40] + np.array([0.0, 0.0, 0.020])
    cloud = np.vstack([pts, outliers])

    frame, c_stats = dome.fit_crown_frame(cloud, patch_radius_m=0.045)
    assert c_stats["rms_mm"] < 0.6
    # Highest point of the tilted ellipsoid in world z is where grad_z = 0
    surf, s_stats = dome.measured_patch_surface(cloud, frame, radius_m=0.025)
    assert s_stats["spline_rms_mm"] < 0.6
    assert s_stats["n_rejected"] >= 20
    # Verify fitted B-spline height and normals across a 20 mm disk match true ellipsoid within <0.5mm and <1.5deg
    probes = np.array([[0.0, 0.0], [0.012, 0.0], [-0.012, 0.0], [0.0, 0.012], [0.0, -0.012]])
    pts_fit, ns_fit = surf.lift(probes)
    for (u, v), pt, n_fit in zip(probes, pts_fit, ns_fit, strict=True):
        loc = rot.T @ (pt - center)
        # Ellipsoid implicit value should be ~1.0 (radius error < 0.6 mm)
        f_val = (loc[0] / rx) ** 2 + (loc[1] / ry) ** 2 + (loc[2] / rz) ** 2
        assert abs(np.sqrt(f_val) - 1.0) * min(rx, ry, rz) < 0.0006
        grad_loc = np.array([loc[0] / (rx * rx), loc[1] / (ry * ry), loc[2] / (rz * rz)])
        n_true = rot @ (grad_loc / np.linalg.norm(grad_loc))
        ang_deg = np.degrees(np.arccos(np.clip(float(np.dot(n_fit, n_true)), -1.0, 1.0)))
        assert ang_deg < 1.5, f"normal error {ang_deg:.2f} deg at ({u}, {v})"


@pytest.mark.parametrize("hop_m", [0.003, 0.006])
def test_plan_stipple_holds_constant_angle_during_pullout_and_plunge(hop_m):
    """Inter-dot hops pull out and plunge in at constant tool-axis tilt, re-orienting only in air, and both normal
    legs are fast pen-up legs: under a second each, never over approach.descend_m_s, and never below the intended
    dot."""
    prior = dome.DomePrior()
    base_from_head = np.eye(4, dtype=float)
    base_from_head[:3, 3] = [0.360, 0.095, -0.002]
    crown_surf = prior.patch_surface(base_from_head, dome.DomePatch("crown", 0.0, 0.0, 0.030))

    motion = _load_motion()
    model = arm_model.for_arm("xarm", REPO)
    q_rest = np.asarray(model.rest, float)
    urdf = robot_description(REPO, arms=("xarm",), registrations={"xarm": np.eye(4)})
    kin = clik.Kinematics(urdf, "xarm")

    # Two dots 30 mm apart across the curved crown -> >20 deg normal difference between dot 0 and dot 1
    op = {"op": "stipple", "points_m": [[-0.015, 0.0], [0.015, 0.0]], "dwell_s": 0.06, "hop_m": hop_m}
    pen = plan.PenDown(plan.RIDE, 0.003, 0.0)
    traj_entry, heading = dome.plan_patch_hover(
        surf=crown_surf, op=op, q_seed=q_rest, kin=kin, motion=motion, pen=pen, look_m=0.015,
    )
    traj = plan.plan_stipple(
        op, base_from_page=crown_surf.base, q_seed=traj_entry.q[-1], kin=kin, motion=motion,
        pen=pen, surface=crown_surf, lift_at_end=True, heading_rad=heading,
    )
    # Find the two dwell segments (PHASE_DRAW) and verify pull-out after dot 0 and plunge into dot 1
    draw_idx = np.nonzero(traj.phase == plan.PHASE_DRAW)[0]
    splits = np.nonzero(np.diff(draw_idx) > 1)[0]
    assert len(splits) == 1, "expected exactly 2 stipple dwells"
    dot0_end = int(draw_idx[splits[0]])
    dot1_start = int(draw_idx[splits[0] + 1])

    r_dot0 = kin.fk(traj.q[dot0_end])[:3, :3]
    r_dot1 = kin.fk(traj.q[dot1_start])[:3, :3]
    # Confirm the two dots genuinely have >15 deg different surface normals
    dot_sep_deg = np.degrees(np.arccos(np.clip(float(np.dot(r_dot0[:, 2], r_dot1[:, 2])), -1.0, 1.0)))
    assert dot_sep_deg > 15.0

    # Every PHASE_LIFT sample immediately after dot 0 must stay aligned with r_dot0 tool axis (< 0.25 deg)
    between = np.arange(dot0_end + 1, dot1_start)
    lift_samples = between[traj.phase[between] == plan.PHASE_LIFT]
    descend_samples = between[traj.phase[between] == plan.PHASE_DESCEND]
    assert len(lift_samples) > 0 and len(descend_samples) > 0
    for idx in lift_samples:
        r_cur = kin.fk(traj.q[idx])[:3, :3]
        err_deg = np.degrees(np.arccos(np.clip(float(np.dot(r_cur[:, 2], r_dot0[:, 2])), -1.0, 1.0)))
        assert err_deg < 0.25, f"needle rotated {err_deg:.2f} deg during pull-out at sample {idx}"
    for idx in descend_samples:
        r_cur = kin.fk(traj.q[idx])[:3, :3]
        err_deg = np.degrees(np.arccos(np.clip(float(np.dot(r_cur[:, 2], r_dot1[:, 2])), -1.0, 1.0)))
        assert err_deg < 0.25, f"needle rotated {err_deg:.2f} deg during plunge-in at sample {idx}"

    # The touchdown budget (corners.touchdown_m_s2) over a whole hop took ~2 s each way, 5.7 s a dot in all.
    dt = np.diff(traj.t, prepend=traj.t[0])
    assert dt[lift_samples].sum() < 1.0 and dt[descend_samples].sum() < 1.0
    # The plunge stays under the descent's cap and stops at the intended dot (surface + ride): no overshoot into skin.
    plunge = np.arange(descend_samples[0] - 1, dot1_start + 1)
    speed = np.linalg.norm(np.diff(traj.tip[plunge], axis=0), axis=1) / np.diff(traj.t[plunge])
    assert speed.max() <= float(motion["approach"]["descend_m_s"]) + 1e-6
    surf_pt, surf_n = crown_surf.lift(np.array([[0.015, 0.0]]))
    intended_dot1 = surf_pt[0] + pen.height_m * surf_n[0]
    inward = -surf_n[0]
    plunge_and_dwell = np.arange(descend_samples[0] - 1, int(draw_idx[-1]) + 1)
    below_m = float(((traj.tip[plunge_and_dwell] - intended_dot1) @ inward).max())
    assert below_m < 2e-5, f"the plunge/dwell passes {below_m * 1e3:.3f} mm below the intended dot"


def test_plan_stipple_interdot_legs_respond_to_lift_slowdown():
    """Inter-dot normal legs are tagged _GROUP_LIFT and must read lift scale so _solve's slowdowns apply on retry."""
    motion = _load_motion()
    urdf = robot_description(REPO, arms=("xarm",), registrations={"xarm": np.eye(4)})
    kin = clik.Kinematics(urdf, "xarm")
    q = np.array([0.61089, 0.19175, -0.57003, 0.16, 0.04228, 0.02569, 0.533])
    page = kin.fk(q)
    page[:3, :3] = page[:3, :3] @ np.diag([1, -1, -1])
    page[:3, 3] -= 0.013 * page[:3, 2]
    op = {"op": "stipple", "points_m": [[0.0, 0.0], [0.001, 0.0]], "dwell_s": 0.06, "hop_m": 0.015}
    traj = plan.plan_op(
        op, base_from_page=page, q_seed=q, kin=kin, motion=motion,
        speed_m_s=0.02, pen=plan.PenDown(plan.RIDE, 0.003, 0.0), lift_at_end=False,
    )
    assert "lift" in traj.info["slowdowns"], f"expected lift slowdown, got {traj.info['slowdowns']}"
    assert traj.info["slowdowns"]["lift"] < 1.0


def test_measured_flank_frame_and_ztilt_refinement():
    # Build a synthetic sphere (R=65mm) and verify flank frame tilt + 3-point D405 Z-tilt correction
    rng = np.random.default_rng(13)
    center = np.array([0.360, 0.095, 0.008])
    rad = 0.065
    th = rng.uniform(0.0, np.radians(55.0), 2500)
    ph = rng.uniform(0.0, 2.0 * np.pi, 2500)
    pts = center + np.column_stack([rad * np.sin(th) * np.cos(ph), rad * np.sin(th) * np.sin(ph), rad * np.cos(th)])
    crown_frame, _ = dome.fit_crown_frame(pts, patch_radius_m=0.045)

    # Flank at dy = +37 mm on R=65mm sphere: coarse quadric frame within 2.5 deg, B-spline surface normal within 0.5 deg
    flank_frame, f_stats = dome.measured_flank_frame(pts, crown_frame, (0.0, 0.037), patch_radius_m=0.025)
    n_true = (flank_frame[:3, 3] - center) / np.linalg.norm(flank_frame[:3, 3] - center)
    assert np.degrees(np.arccos(np.clip(float(np.dot(flank_frame[:3, 2], n_true)), -1.0, 1.0))) < 2.5
    assert 30.0 < f_stats["tilt_deg"] < 40.0
    flank_surf, s_stats = dome.measured_patch_surface(pts, flank_frame, radius_m=0.020)
    assert s_stats["spline_rms_mm"] < 0.4
    fp, fn = flank_surf.lift(np.zeros((1, 2)))
    n_true_s = (fp[0] - center) / np.linalg.norm(fp[0] - center)
    assert np.degrees(np.arccos(np.clip(float(np.dot(fn[0], n_true_s)), -1.0, 1.0))) < 0.5

    # Inject a +2.0 mm Z bias and 2.5 deg linear tilt warp, then recover via 3-point refine_surface_ztilt
    crown_surf, _ = dome.measured_patch_surface(pts, crown_frame, radius_m=0.025)
    probe_uv = np.array([[0.0, 0.014], [-0.012, -0.008], [0.012, -0.008]])
    probe_pts, _ = crown_surf.lift(probe_uv)
    true_dz = 0.0020 + np.tan(np.radians(2.5)) * probe_uv[:, 0]
    refined, r_stats = dome.refine_surface_ztilt(crown_surf, probe_pts, true_dz)
    assert abs(r_stats["dz_mm"] - 2.0) < 0.05
    assert abs(r_stats["tilt_deg"] - 2.5) < 0.1
    assert r_stats["rms_after_mm"] < 0.05
    # Verify refined surface sits +2.0 mm higher at center and tilted by ~2.5 deg
    ref_pt, ref_n = refined.lift(np.zeros((1, 2)))
    orig_pt, orig_n = crown_surf.lift(np.zeros((1, 2)))
    assert abs((ref_pt[0, 2] - orig_pt[0, 2]) * 1e3 - 2.0) < 0.1
    assert abs(np.degrees(np.arccos(np.clip(float(np.dot(ref_n[0], orig_n[0])), -1.0, 1.0))) - 2.5) < 0.15
