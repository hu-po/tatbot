"""CLIK tracking-error slowdown in plan._solve: wrist-singularity escape, steep-flank plan_op, and invariance."""
from __future__ import annotations

import math
import warnings
from types import SimpleNamespace

import numpy as np
import pytest
import tatbot_motion as tm
from tatbot_motion import plan as pplan
from tatbot_motion import timelaw as tl
from tatbot_motion.clik import ClikResult
from tatbot_motion.surface import PageSurface, fit_height

SPEED = 0.0035
# Wrist pose near/across xArm 7's joint6 = 0 singularity (curved-surface stroke end).
_Q_BASE = np.array([0.61089, 0.19175, -0.57003, 0.40993, 0.04228, 0.02569, 0.533])
# 20.4 mm / 7.34 deg pen-up travel near xArm wrist roll coupling (s0051 curved-surface geometry shifted -47 mm X):
# peak joint speed is ~1.052x pen_up_rad_s on an accel-limited velocity plateau.
_Q_PLATEAU_REF0 = np.array([0.0127, 0.186, -0.0405, 0.5661, 0.0611, 0.3385, 0.1767])
_Q_PLATEAU_REF1 = np.array([-0.1591, 0.151, 0.0927, 0.4846, 0.4582, 0.255, -0.2482])


@pytest.fixture(scope="module")
def kin():
    return tm.Kinematics.from_repo(arm="xarm")


# The posture CLIK's self-motion pulls toward while the seeds above were captured: the arm model's rest until
# 2026-12-04, the pen straight down 400 mm out along base x. The tucked rest since then swivels joints 1 and 3
# toward it, and from _Q_BASE the singular hover is refused under that pull: its travel stays over the joint-speed
# cap through slowdown_tries, and slowed further the tip still trails 2.6 mm (over max_model_error_m). These seeds
# would then test a refusal, not the slow-down that escapes.
_CAPTURE_POSTURE = (0.0, -0.246998996, 0.0, 0.909002381, 0.0, 1.156437709, 0.0)


@pytest.fixture(scope="module")
def captured_kin():
    """The arm whose self-motion pulls toward _CAPTURE_POSTURE: the escapes the near-singular seeds stand for."""
    import dataclasses

    kin = tm.Kinematics.from_repo(arm="xarm")
    model = kin.arm_model
    kin.arm_model = dataclasses.replace(model, posture=dataclasses.replace(model.posture, target=_CAPTURE_POSTURE))
    return kin


@pytest.fixture(scope="module")
def motion():
    return tm.load_motion()


def _q_with_q6(q6: float) -> np.ndarray:
    q = _Q_BASE.copy()
    q[5] = q6
    return q


def _normal_page(fk: np.ndarray) -> np.ndarray:
    page = np.eye(4)
    page[:3, 3] = fk[:3, 3]
    n0 = -fk[:3, 2]
    x_ax = np.array([1.0, 0.0, 0.0]) - n0[0] * n0
    x_ax /= np.linalg.norm(x_ax)
    y_ax = np.cross(n0, x_ax)
    page[:3, 0], page[:3, 1], page[:3, 2] = x_ax, y_ax, n0
    return page


def _cylinder_surface(page: np.ndarray, radius_m: float = 0.033) -> PageSurface:
    xy = np.stack(np.meshgrid(np.linspace(-0.025, 0.025, 25), np.linspace(-0.025, 0.025, 25)), -1).reshape(-1, 2)
    z = np.sqrt(np.maximum(1e-6, radius_m**2 - xy[:, 0] ** 2)) - radius_m
    return PageSurface(page, fit_height(np.c_[xy, z]))


def test_plan_hover_and_retract_escape_wrist_singularity_by_slowing_on_model_error(captured_kin, motion):
    """Crossing xArm 7's joint6 = 0 wrist singularity attenuates DLS velocity so max_qd <= pen_up_rad_s while
    model_error_m exceeds max_model_error_m. Slowing down in _solve lets both plan_hover and safety _retract
    (plan_lift 60 mm) pass within max_model_error_m without weakening any limit."""
    kin = captured_kin
    max_err = float(motion["clik"]["max_model_error_m"])
    max_rot = float(motion["clik"]["max_orientation_error_rad"])
    pen_up_cap = float(motion["joint_speed"]["pen_up_rad_s"])

    # 1. plan_hover from q6 = -0.39 across q6 = 0 onto a flat page (4.69 mm tip trail without model-error slowdown)
    q_sing = _q_with_q6(-0.39)
    page = np.eye(4)
    page[:3, 3] = [0.400, 0.0, 0.010]
    op = {"op": "stroke", "id": "s_hover", "closed": False, "continues": False,
          "points_m": [[-0.010, -0.015], [0.010, -0.015]]}
    hover = tm.plan_hover(op, base_from_page=page, q_seed=q_sing, kin=kin, motion=motion,
                          pen=tm.PenDown(tm.PRESS, 0.0, 0.0))
    assert hover.info["max_model_error_m"] <= max_err
    assert hover.info["max_orientation_error_rad"] <= max_rot
    assert hover.info["max_joint_speed_rad_s"] <= pen_up_cap
    assert 0.0 < hover.info["slowdowns"]["travel"] < 1.0

    # 2. Safety _retract plan_lift(60 mm) from q6 = -0.39 (+z) and q6 = -0.30 (+z and -tcp_z)
    for q6, directions in ((-0.39, (np.array([0.0, 0.0, 1.0]),)),
                           (-0.30, (np.array([0.0, 0.0, 1.0]), None))):
        q_seed = _q_with_q6(q6)
        fk0 = kin.fk(q_seed)
        for direction in directions:
            d = -fk0[:3, 2] if direction is None else direction
            d = d / np.linalg.norm(d)
            lift = tm.plan_lift(q_seed=q_seed, direction=d, distance_m=0.060, kin=kin, motion=motion)
            assert lift.info["max_model_error_m"] <= max_err
            assert lift.info["max_orientation_error_rad"] <= max_rot
            assert lift.info["max_joint_speed_rad_s"] <= pen_up_cap
            assert 0.0 < lift.info["slowdowns"]["lift"] < 1.0
            np.testing.assert_allclose(lift.tip[-1], fk0[:3, 3] + 0.060 * d, atol=max_err)


def test_steep_flank_plan_op_slows_on_model_error_within_limits(captured_kin, motion):
    """Steep curved-flank plan_op whose tracking error exceeds 1.50 mm even after satisfying joint_speed caps
    slows the lagging group in _solve while keeping max_model_error_m, joint caps, and depth bounds intact."""
    kin = captured_kin
    max_err = float(motion["clik"]["max_model_error_m"])
    max_rot = float(motion["clik"]["max_orientation_error_rad"])
    pen_down_cap = float(motion["joint_speed"]["pen_down_rad_s"])
    max_depth = float(motion["safety"]["max_depth_below_surface_m"])

    # Pen-down draw leg on an R = 33 mm cylinder from q6 = -0.38 (1.61 mm > 1.50 mm without lag slowdown)
    q_draw = _q_with_q6(-0.38)
    page = _normal_page(kin.fk(q_draw))
    surf = _cylinder_surface(page, radius_m=0.033)
    op = {"op": "stroke", "id": "s_flank", "closed": False, "continues": False,
          "points_m": [[0.0, 0.0], [0.012, 0.004], [0.020, 0.008]]}
    traj = tm.plan_op(op, base_from_page=page, q_seed=q_draw, kin=kin, motion=motion, speed_m_s=SPEED,
                      pen=tm.PenDown(tm.PRESS, 0.0, 0.0), surface=surf, pen_down_at_start=True, lift_at_end=False)
    assert traj.info["max_model_error_m"] <= max_err
    assert traj.info["max_orientation_error_rad"] <= max_rot
    assert traj.info["max_joint_speed_rad_s"] <= pen_down_cap
    assert 0.0 < traj.info["slowdowns"]["draw"] < 1.0
    assert traj.info["min_height_m"] >= -max_depth

    # Approach/travel lag in plan_op slows only travel and leaves the pen-down draw group at full speed
    q_sing = _q_with_q6(-0.39)
    flat_page = np.eye(4)
    flat_page[:3, 3] = [0.400, 0.0, 0.010]
    op_flat = {"op": "stroke", "id": "s_approach", "closed": False, "continues": False,
               "points_m": [[-0.010, -0.015], [0.005, -0.015]]}
    approached = tm.plan_op(op_flat, base_from_page=flat_page, q_seed=q_sing, kin=kin, motion=motion,
                            speed_m_s=SPEED, pen=tm.PenDown(tm.PRESS, 0.0, 0.0))
    assert approached.info["max_model_error_m"] <= max_err
    assert approached.info["max_orientation_error_rad"] <= max_rot
    assert 0.0 < approached.info["slowdowns"]["travel"] < 1.0
    assert "draw" not in approached.info["slowdowns"]


def test_impossible_error_bound_fails_with_plan_error_and_respects_slowdown_tries(kin, motion):
    """Unattainable tracking bounds still raise PlanError after bounded retries, and slowdown_tries=0 does not retry."""
    q_sing = _q_with_q6(-0.39)
    no_retry = {**motion, "clik": {**motion["clik"], "slowdown_tries": 0}}
    with pytest.raises(tm.PlanError, match="trails its reference"):
        tm.plan_lift(q_seed=q_sing, direction=np.array([0.0, 0.0, 1.0]), distance_m=0.060, speed_m_s=0.030,
                     kin=kin, motion=no_retry)

    strict_pos = {**motion, "clik": {**motion["clik"], "max_model_error_m": 1e-9}}
    q_ok = np.array(kin.arm_model.rest)
    with pytest.raises(tm.PlanError, match="trails its reference"):
        tm.plan_lift(q_seed=q_ok, direction=np.array([0.0, 0.0, 1.0]), distance_m=0.015, kin=kin, motion=strict_pos)


def test_healthy_non_singular_plans_take_zero_extra_iterations_and_are_bit_identical(kin, motion, monkeypatch):
    """Healthy non-singular plans never enter the error-slowdown retry path and stay bit-for-bit identical."""
    page = np.eye(4)
    page[:3, 3] = [0.400, 0.0, 0.150]
    q_rest = np.array(kin.arm_model.rest)
    fk0 = kin.fk(q_rest)
    target = np.eye(4)
    target[:3, :3] = pplan.pen_rotation(page, fk0[:3, :3])
    target[:3, 3] = (page @ [0.0, 0.0, 0.025, 1.0])[:3]
    q0 = kin.solve(target, q_rest)
    op = {"op": "stroke", "id": "s_ok", "closed": False, "continues": False,
          "points_m": [[-0.010, -0.005], [0.010, -0.005], [0.010, 0.005]]}
    pen = tm.PenDown(tm.PRESS, 0.0, 0.0)

    calls = []
    real_clik = pplan.clik

    def counted_clik(*args, **kwargs):
        res = real_clik(*args, **kwargs)
        calls.append(res)
        return res

    monkeypatch.setattr(pplan, "clik", counted_clik)

    for label, fn in (
        ("plan_op", lambda: tm.plan_op(op, base_from_page=page, q_seed=q0, kin=kin, motion=motion,
                                       speed_m_s=SPEED, pen=pen)),
        ("plan_hover", lambda: tm.plan_hover(op, base_from_page=page, q_seed=q0, kin=kin, motion=motion, pen=pen)),
        ("plan_lift", lambda: tm.plan_lift(q_seed=q0, direction=page[:3, 2], distance_m=0.020, kin=kin, motion=motion)),
        ("plan_travel", lambda: tm.plan_travel(q_seed=q0, base_from_tcp=kin.fk(q0) @ np.array(
            [[1, 0, 0, 0.015], [0, 1, 0, -0.010], [0, 0, 1, 0.0], [0, 0, 0, 1]]), kin=kin, motion=motion)),
    ):
        calls.clear()
        traj = fn()
        assert len(calls) == 1, f"{label} took {len(calls)} CLIK calls on a healthy plan"
        assert traj.info["slowdowns"] == {}, f"{label} unexpectedly slowed down: {traj.info['slowdowns']}"
        # Confirm exact knot agreement with the single CLIK pass (no extra re-solve or drift)
        dt = 1.0 / float(motion["control_rate_hz"])
        step = int(round(float(motion["control_rate_hz"]) / float(motion["knot_rate_hz"])))
        np.testing.assert_array_equal(traj.q[:-1], calls[0].q[::step][: len(traj.q) - 1])
        np.testing.assert_array_equal(traj.q[-1], calls[0].q[-1])
        np.testing.assert_array_equal(traj.tip[-1], calls[0].tip[-1])
        assert traj.info["max_model_error_m"] == float(calls[0].model_error_m.max())
        assert traj.info["samples"] == len(calls[0].q)
        assert traj.duration_s == pytest.approx((len(calls[0].q) - 1) * dt)


def _plateau_poses(kin):
    p_start, p_tgt = kin.fk(_Q_PLATEAU_REF0), kin.fk(_Q_PLATEAU_REF1)
    p_start[0, 3] -= 0.047
    p_tgt[0, 3] -= 0.047
    q_seed = kin.solve(p_start, _Q_PLATEAU_REF0)
    page = _normal_page(p_tgt)
    page[:3, 3] = p_tgt[:3, 3] - 0.010 * page[:3, 2]
    return q_seed, p_tgt, page


def test_accel_limited_travel_plateau_steps_decisively_past_joint_speed_cap(kin, motion):
    """Accel-limited pen-up travel (~1.05x pen_up_rad_s) sits on a velocity plateau where repeated 0.95 / r
    slowdowns never lower the travel chord's peak speed within slowdown_tries=5, both on a single-chord
    plan_travel (flat tick count) and on a multi-chord plan_op approach (where final_m_s descent lengthens
    total travel ticks while the offending travel chord stays flat). Bounded plateau stepping resolves both."""
    q_seed, p_tgt, page = _plateau_poses(kin)
    pen_up_cap = float(motion["joint_speed"]["pen_up_rad_s"])
    max_err = float(motion["clik"]["max_model_error_m"])
    max_rot = float(motion["clik"]["max_orientation_error_rad"])
    max_depth = float(motion["safety"]["max_depth_below_surface_m"])

    # slowdown_tries=0 must still refuse immediately without stepping
    no_retry = {**motion, "clik": {**motion["clik"], "slowdown_tries": 0}}
    with pytest.raises(tm.PlanError, match="joint speed stays over its cap"):
        tm.plan_travel(q_seed=q_seed, base_from_tcp=p_tgt, kin=kin, motion=no_retry)

    # 1. Single-chord plan_travel plateau (ticks flat across naive 0.95 / r retries)
    travel = tm.plan_travel(q_seed=q_seed, base_from_tcp=p_tgt, kin=kin, motion=motion)
    assert travel.info["max_joint_speed_rad_s"] <= pen_up_cap
    assert travel.info["max_model_error_m"] <= max_err
    assert travel.info["max_orientation_error_rad"] <= max_rot
    assert 0.0 < travel.info["slowdowns"]["travel"] < 0.6

    # 2. Multi-chord plan_op approach plateau (final descent lengthens ticks while travel chord stays flat)
    op = {"op": "stroke", "id": "s_plateau", "closed": False, "continues": False,
          "points_m": [[0.0, 0.0], [0.002, 0.0]]}
    traj = tm.plan_op(op, base_from_page=page, q_seed=q_seed, kin=kin, motion=motion, speed_m_s=SPEED,
                      pen=tm.PenDown(tm.PRESS, 0.0, 0.0), lift_at_end=False)
    assert traj.info["max_joint_speed_rad_s"] <= pen_up_cap
    assert traj.info["max_model_error_m"] <= max_err
    assert traj.info["max_orientation_error_rad"] <= max_rot
    assert traj.info["min_height_m"] >= -max_depth
    assert 0.0 < traj.info["slowdowns"]["travel"] < 0.6
    assert "draw" not in traj.info["slowdowns"]


def test_orientation_only_lag_slows_down_without_position_error(kin, motion):
    """When only orientation_error_rad exceeds max_orientation_error_rad (position error well within cap),
    _solve slows the lagging group and passes without relaxing the orientation bound."""
    q_sing = _q_with_q6(-0.39)
    rot_cfg = {**motion, "clik": {**motion["clik"], "max_model_error_m": 1.0, "max_orientation_error_rad": 0.00227}}
    no_retry = {**rot_cfg, "clik": {**rot_cfg["clik"], "slowdown_tries": 0}}
    with pytest.raises(tm.PlanError, match="tool axis lags its reference"):
        tm.plan_lift(q_seed=q_sing, direction=np.array([0.0, 0.0, 1.0]), distance_m=0.060, speed_m_s=0.030,
                     kin=kin, motion=no_retry)

    lift = tm.plan_lift(q_seed=q_sing, direction=np.array([0.0, 0.0, 1.0]), distance_m=0.060, speed_m_s=0.030,
                        kin=kin, motion=rot_cfg)
    assert lift.info["max_orientation_error_rad"] <= 0.00227
    assert lift.info["max_joint_speed_rad_s"] <= float(motion["joint_speed"]["pen_up_rad_s"])
    assert lift.info["speed_tries"] == 0 and lift.info["lag_tries"] > 0
    assert 0.0 < lift.info["slowdowns"]["lift"] < 1.0


def _fake_kin():
    return SimpleNamespace(
        joint_names=("j1",),
        revolute=np.array([0]),
        fk=lambda q: np.eye(4),
    )


def _fake_build(n_for_scale, *, pen=False, group="travel"):
    def build(scales):
        n = n_for_scale(scales.get(group, 1.0))
        return [pplan._Leg(np.zeros((n, 3)), np.repeat(np.eye(3)[None], n, axis=0), pen, pplan.PHASE_TRAVEL, group)]
    return build


def test_lag_and_speed_slowdowns_respect_max_ticks_clamp(motion, monkeypatch):
    """Both lag and joint-speed slowdowns clamp scales against 0.9 * timelaw.MAX_TICKS and raise PlanError
    instead of overflowing timelaw.MAX_TICKS with an uncaught ValueError."""
    monkeypatch.setattr(tl, "MAX_TICKS", 1000)
    # 1. _lag_scales directly: 450 ticks at scale 1.0 -> floor = 450 / 900 = 0.5
    scales, speed_scales, prev_lag = {}, {}, {}
    group = np.array(["travel"] * 450)
    pen = np.zeros(450, dtype=bool)
    lag_ratio = np.full(450, 10.0)
    assert pplan._lag_scales(scales, speed_scales, prev_lag, group, pen, lag_ratio)
    assert scales["travel"] == pytest.approx(0.5)
    # Already at the 0.9 * MAX_TICKS floor (900 ticks at scale 0.5 -> floor = 0.5)
    group_full = np.array(["travel"] * 900)
    assert not pplan._lag_scales(scales, speed_scales, prev_lag, group_full, np.zeros(900, dtype=bool),
                                 np.full(900, 10.0))

    # 2. _solve with persistent lag or joint-speed over raises PlanError and never requests > 900 ticks
    seen_ticks = []
    for mode, match in (("lag", "trails its reference"), ("speed", "joint speed stays over its cap")):
        seen_ticks.clear()

        def fake_clik(kin, q_seed, p, v, rot, dt, cfg, mode=mode):
            n = len(p)
            seen_ticks.append(n)
            qd = np.full((n, 1), 2.0 if mode == "speed" else 0.1)
            err = np.full(n, 0.01 if mode == "lag" else 0.0)
            return ClikResult(np.zeros((n, 1)), qd, p.copy(), err, np.zeros(n))

        monkeypatch.setattr(pplan, "clik", fake_clik)
        with pytest.raises(tm.PlanError, match=match):
            pplan._solve(_fake_build(lambda s: max(1, int(round(450 / s)) - 1)), np.zeros(1), _fake_kin(), motion)
        assert max(seen_ticks) <= int(0.9 * tl.MAX_TICKS) + 1


def test_speed_scales_do_not_compound_after_lag_slowdown(motion, monkeypatch):
    """A joint-speed slowdown occurring after a lag slowdown must not fold the lag reduction into the
    pen-down joint-speed baseline used for MIN_PEN_DOWN_LAG_FACTOR."""
    seen_scales = []
    seq = iter([
        (0.1, 0.0030),   # pass 0: lag ratio = 2.0 -> scales['draw'] = 0.45 (pure speed_scales still 1.0)
        (0.45, 0.0),     # pass 1: pen_down over r = 1.2 -> scales['draw'] = 0.35625, pure speed_scales = 0.95 / 1.2
        (0.1, 0.0150),   # pass 2: lag ratio = 10.0 -> must floor at 0.25 * (0.95 / 1.2) = 0.197917, NOT 0.25 * 0.35625
        (0.1, 0.0001),   # pass 3: succeeds at the uncompounded floor
    ])

    def build(scales):
        s = scales.get("draw", 1.0)
        seen_scales.append(s)
        n = max(10, int(round(100 / s)))
        return [pplan._Leg(np.zeros((n, 3)), np.repeat(np.eye(3)[None], n, axis=0), True, pplan.PHASE_DRAW, "draw")]

    def fake_clik(kin, q_seed, p, v, rot, dt, cfg):
        qd_val, err_val = next(seq)
        n = len(p)
        return ClikResult(np.zeros((n, 1)), np.full((n, 1), qd_val), p.copy(), np.full(n, err_val), np.zeros(n))

    monkeypatch.setattr(pplan, "clik", fake_clik)
    traj = pplan._solve(build, np.zeros(1), _fake_kin(), motion)
    expected_floor = (0.95 / 1.2) * pplan.MIN_PEN_DOWN_LAG_FACTOR
    assert traj.info["slowdowns"]["draw"] == pytest.approx(expected_floor, rel=1e-6)
    assert seen_scales[-1] == pytest.approx(expected_floor, rel=1e-6)
    assert (traj.info["speed_tries"], traj.info["lag_tries"]) == (1, 2)


def _speed_sequence_clik(ratios, cap):
    """A fake CLIK whose pass k peaks at ratios[k] times the joint-speed cap, with no tracking error."""
    seq = iter(ratios)

    def fake_clik(kin, q_seed, p, v, rot, dt, cfg):
        n = len(p)
        return ClikResult(np.zeros((n, 1)), np.full((n, 1), next(seq) * cap), p.copy(), np.zeros(n), np.zeros(n))
    return fake_clik


def test_non_plateau_second_speed_step_keeps_proportional_scaling(motion, monkeypatch):
    """A second joint-speed retry whose ticks grew and whose peak ratio fell by more than 1% is not a plateau:
    it scales by 0.95 / r again rather than halving (r: 1.5 -> 1.2 -> within the cap)."""
    cap = float(motion["joint_speed"]["pen_up_rad_s"])
    monkeypatch.setattr(pplan, "clik", _speed_sequence_clik([1.5, 1.2, 0.9], cap))
    seen = []

    def n_for_scale(s):
        seen.append(int(round(100 / s)))
        return seen[-1]

    traj = pplan._solve(_fake_build(n_for_scale), np.zeros(1), _fake_kin(), motion)
    assert seen[0] < seen[1] < seen[2]  # each slow-down lengthened the group
    assert traj.info["slowdowns"]["travel"] == pytest.approx((0.95 / 1.5) * (0.95 / 1.2), rel=1e-12)
    assert (traj.info["speed_tries"], traj.info["lag_tries"]) == (2, 0)  # the re-solves each slow-down took


def test_speed_plan_error_reports_the_slow_downs_taken_at_the_max_ticks_floor(motion, monkeypatch):
    """When a group reaches its 0.9 * timelaw.MAX_TICKS floor before slowdown_tries run out, the PlanError
    names the slow-downs actually taken, not the configured slowdown_tries."""
    assert int(motion["clik"]["slowdown_tries"]) > 1
    monkeypatch.setattr(tl, "MAX_TICKS", 1000)
    monkeypatch.setattr(pplan, "clik", _speed_sequence_clik(
        [2.0] * 3, float(motion["joint_speed"]["pen_up_rad_s"])))
    # 451 ticks (with the seed row) at scale 1.0 -> floor 451 / 900; at 899 ticks a last step to the floor at
    # 900 ticks, where no further step is possible: two slow-downs of the configured five
    with pytest.raises(tm.PlanError, match=r"joint speed stays over its cap after 2 slow-downs"):
        pplan._solve(_fake_build(lambda s: int(round(450 / s))), np.zeros(1), _fake_kin(), motion)


@pytest.mark.parametrize("key", ("max_model_error_m", "max_orientation_error_rad"))
@pytest.mark.parametrize("bad", (0.0, -1e-3, math.nan, math.inf))
def test_non_positive_tracking_bounds_raise_value_error(motion, monkeypatch, key, bad):
    """Non-positive or non-finite CLIK tracking bounds fail fast with ValueError and no nan warnings."""
    called = False

    def fail_if_called(*args, **kwargs):
        nonlocal called
        called = True
        raise AssertionError("clik must not run on invalid tracking bounds")

    monkeypatch.setattr(pplan, "clik", fail_if_called)
    bad_motion = {**motion, "clik": {**motion["clik"], key: bad}}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(ValueError, match="positive"):
            pplan._solve(_fake_build(lambda s: 10), np.zeros(1), _fake_kin(), bad_motion)
    assert not called
    assert not caught


def test_lag_scales_preserves_pen_down_floor_below_low_speed_scale():
    """Lowering MIN_PEN_UP_ERROR_SCALE to 0.025 must not relax the 0.05 absolute pen-down lag floor."""
    group = np.array(["draw"] * 10)
    lag_ratio = np.full(10, 10.0)
    scales_down, speed_down, prev_down = {"draw": 0.10}, {"draw": 0.10}, {}
    assert pplan._lag_scales(scales_down, speed_down, prev_down, group, np.ones(10, dtype=bool), lag_ratio)
    assert scales_down["draw"] == pytest.approx(0.05)

    scales_up, speed_up, prev_up = {"travel": 0.10}, {"travel": 0.10}, {}
    assert pplan._lag_scales(scales_up, speed_up, prev_up, np.array(["travel"] * 10), np.zeros(10, dtype=bool),
                             lag_ratio)
    assert scales_up["travel"] == pytest.approx(0.025)
