"""Parity and regression tests for tatbot_motion native C++ kernels and Python fast paths."""
from __future__ import annotations

import numpy as np
import pytest
from tatbot_motion import clik as clik_mod
from tatbot_motion import collision as coll_mod
from tatbot_motion import plan as plan_mod
from tatbot_motion import surface as surf_mod
from tatbot_motion import timelaw as tl


def test_align_rotations_matches_scalar():
    rng = np.random.default_rng(42)
    a = np.array([0.0, 0.0, -1.0])
    b_rows = rng.normal(size=(25, 3))
    b_rows /= np.linalg.norm(b_rows, axis=1, keepdims=True)
    # Include exact parallel and antiparallel edge cases.
    b_rows[0] = a
    b_rows[1] = -a
    vec = tl.align_rotations(a, b_rows)
    for k, b in enumerate(b_rows):
        ref = tl.align_rotation(a, b)
        np.testing.assert_allclose(vec[k], ref, atol=1e-12)


def test_to_knots_idempotent_at_same_rate():
    t = np.linspace(0.0, 1.0, 101)
    q = np.zeros((101, 7))
    qd = np.zeros((101, 7))
    tip = np.zeros((101, 3))
    arc = np.linspace(0.0, 0.05, 101)
    phase = np.full(101, plan_mod.PHASE_DRAW, dtype=np.uint8)
    traj = plan_mod.Trajectory(("j1", "j2", "j3", "j4", "j5", "j6", "j7"), t, q, qd, tip, arc, phase)
    k1 = plan_mod.to_knots(traj, 100.0)
    k2 = plan_mod.to_knots(k1, 100.0)
    assert k2 is k1


def test_page_surface_cached_inverse_and_feet():
    xs = np.linspace(-0.04, 0.04, 15)
    ys = np.linspace(-0.04, 0.04, 15)
    gx, gy = np.meshgrid(xs, ys)
    gz = -0.005 * (gx / 0.04) ** 2 + 0.002 * (gy / 0.04)
    pts = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])
    field = surf_mod.fit_height(pts, extent=(-0.04, -0.04, 0.04, 0.04), stiffness=1.0, min_points=10)
    angle = 0.25
    page = np.eye(4)
    page[:3, :3] = np.array([
        [np.cos(angle), -np.sin(angle), 0.0],
        [np.sin(angle), np.cos(angle), 0.0],
        [0.0, 0.0, 1.0],
    ])
    page[:3, 3] = [0.35, -0.05, 0.12]
    surf = surf_mod.PageSurface(page, field)
    np.testing.assert_allclose(surf._page_from_base, np.linalg.inv(page), atol=1e-12)
    uv = np.array([[0.01, -0.01], [-0.02, 0.015]])
    lifted, normals = surf.lift(uv, offset_m=0.010)
    for k in range(len(uv)):
        uv_f, gap, n_f = surf.foot(lifted[k])
        assert abs(gap - 0.010) < 1e-6
        np.testing.assert_allclose(n_f, normals[k], atol=1e-5)


def test_ramp_pass_native_parity():
    if tl._native_mod is None:
        pytest.skip("native extension not built in this environment")
    rng = np.random.default_rng(7)
    arc = np.linspace(0.0, 0.08, 4001)
    caps = np.full(len(arc), 0.015)
    caps[1000:1200] = 0.004
    caps[2500:2600] = 0.002
    accel = np.full(len(arc) - 1, 0.05) + 0.01 * rng.random(len(arc) - 1)
    jerk = accel / 0.2

    tl._USE_NATIVE = True
    nat_plain = tl.accel_limited_speeds(arc, caps, accel, v_start=0.0, v_end=0.0, jerk=None)
    nat_jerk = tl.accel_limited_speeds(arc, caps, accel, v_start=0.0, v_end=0.0, jerk=jerk)
    tl._USE_NATIVE = False
    try:
        py_plain = tl.accel_limited_speeds(arc, caps, accel, v_start=0.0, v_end=0.0, jerk=None)
        py_jerk = tl.accel_limited_speeds(arc, caps, accel, v_start=0.0, v_end=0.0, jerk=jerk)
    finally:
        tl._USE_NATIVE = True

    np.testing.assert_allclose(nat_plain, py_plain, atol=1e-14)
    np.testing.assert_allclose(nat_jerk, py_jerk, atol=1e-14)


def test_clik_and_collision_native_parity():
    if clik_mod._native_mod is None:
        pytest.skip("native extension not built in this environment")
    from tatbot_description import repo_root
    from tatbot_motion import Kinematics, load_motion, motion_path

    repo = repo_root()
    kin = Kinematics.from_repo(repo, arm="xarm")
    motion = load_motion(motion_path())
    guard = coll_mod.Guard(
        coll_mod.Scene.from_repo(repo, arms=("xarm",)),
        {"xarm": np.asarray(kin.arm_model.rest, float)},
        motion["collision"]["step_rad"],
        motion["collision"].get("self_m", 0.010),
    )
    ko_path = repo / coll_mod.RIG_KEEPOUTS
    if ko_path.exists():
        arm, parts = coll_mod.load_keepouts(ko_path)
        guard.set_keepouts(parts, arm)

    posture = kin.arm_model.posture
    q0 = np.asarray(posture.target if posture is not None else kin.arm_model.rest, float).copy()
    seed = kin.fk(q0)
    page = np.eye(4)
    page[:3, 3] = seed[:3, 3] - np.array([0.0, 0.0, 0.025])
    op = {"id": "s0001", "op": "stroke", "points_m": [[-0.02, 0.0], [0.0, 0.01], [0.02, 0.0]]}
    pen = plan_mod.PenDown(plan_mod.HOVER, 0.006, 0.0)

    clik_mod._USE_NATIVE = True
    coll_mod._USE_NATIVE = True
    traj_nat = plan_mod.plan_op(op, base_from_page=page, q_seed=q0, kin=kin, motion=motion, speed_m_s=0.0035, pen=pen)
    ref_nat = guard.refusal("xarm", traj_nat.q)
    clr_nat = guard.pose_clearance_m("xarm", q0)

    clik_mod._USE_NATIVE = False
    coll_mod._USE_NATIVE = False
    try:
        traj_py = plan_mod.plan_op(op, base_from_page=page, q_seed=q0, kin=kin, motion=motion, speed_m_s=0.0035, pen=pen)
        ref_py = guard.refusal("xarm", traj_py.q)
        clr_py = guard.pose_clearance_m("xarm", q0)
    finally:
        clik_mod._USE_NATIVE = True
        coll_mod._USE_NATIVE = True

    np.testing.assert_allclose(traj_nat.q, traj_py.q, atol=1e-9)
    np.testing.assert_allclose(traj_nat.qd, traj_py.qd, atol=1e-8)
    np.testing.assert_allclose(traj_nat.tip, traj_py.tip, atol=1e-9)
    if traj_nat.dq_dh is not None and traj_py.dq_dh is not None:
        np.testing.assert_allclose(traj_nat.dq_dh, traj_py.dq_dh, atol=1e-7)
    assert ref_nat == ref_py
    assert abs(clr_nat - clr_py) < 1e-9

    # Verify clearance token caching and invalidation on obstacle update.
    assert guard.refusal_for_trajectory("xarm", traj_nat) == ref_nat
    if ref_nat is None:
        assert "_clearance_ok" in traj_nat.info
        v_before = guard.version
        guard.set_obstacles([])
        assert guard.version == v_before + 1


def test_native_unfold_grid_parity():
    from tatbot_motion import _native
    from tatbot_motion import surface as surf_mod

    xs = np.linspace(-0.04, 0.04, 31)
    ys = np.linspace(-0.05, 0.05, 41)
    gx, gy = np.meshgrid(xs, ys)
    # Doubly-curved saddle + dome surface so BFS traversal order and edge lengths are exercised
    z = 0.015 * np.cos(gx / 0.03) - 0.006 * (gy / 0.05) ** 2 + 0.004 * gx * gy / (0.04 * 0.05)
    p3 = np.ascontiguousarray(np.stack([gx, gy, z], axis=-1), dtype=np.float64)
    si, sj = 20, 15
    nat = _native.unfold_grid(p3, si, sj)
    py = surf_mod._unfold_grid_py(p3, si, sj)
    np.testing.assert_allclose(nat, py, atol=1e-13)
