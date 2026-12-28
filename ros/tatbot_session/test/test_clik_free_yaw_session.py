"""Deterministic session tests for 5-DOF free tool-axis yaw in retract, clear_view, and elevated rest."""
from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest
import tatbot_motion
import yaml
from tatbot_description import arm_model, names, repo_root
from tatbot_motion import Kinematics
from tatbot_motion.clik import JointLimitError, PlanError
from tatbot_motion.keepout_replay import DEFAULT_KEEPOUTS, build_guard
from tatbot_session import config as cfg_mod
from tatbot_session import executor as ex_mod
from tatbot_session import geometry, ready
from test_session_executor import FakeIO, FakeNode

XARM = arm_model.load("ufactory-xarm7")
REST = np.array(XARM.rest, float)
POSTURE = np.array(XARM.posture.target, float)
J7_LIMIT_DEG = 108.0

RESTING_HALF_V4 = np.array([
    [0.0, 0.99996215, 0.00870019, 0.4],
    [-0.99760372, -0.00060208, 0.06918412, 0.0],
    [0.06918674, -0.00867934, 0.99756596, -0.0161],
    [0.0, 0.0, 0.0, 1.0],
])
TILTED_HALF_V4 = np.array([
    [-0.005783885039842934, 0.992444857566969, -0.12255509521323137, 0.4000687869257266],
    [-0.9924203128338318, 0.009347725204395805, 0.12253384311406426, 5.31759862898995e-05],
    [0.1227536938289223, 0.12233488759295702, 0.9848683698489731, -0.01637472260661299],
    [0.0, 0.0, 0.0, 1.0],
])


@pytest.fixture(scope="module")
def kin():
    return Kinematics.from_repo(repo_root(), arm="xarm")


@pytest.fixture(scope="module")
def rig_guard():
    g, _ = build_guard(keepouts_path=DEFAULT_KEEPOUTS, inflate=False)
    return g


def _real_executor(tmp_path, kin, *, guard=None, tool_id: str = "lutin-3rl-bugpin"):
    root = repo_root()
    motion = yaml.safe_load((root / "ros/tatbot_motion/config/motion.yaml").read_text())
    stack = yaml.safe_load((root / "ros/tatbot_bringup/config/stack.yaml").read_text())
    io, node = FakeIO(), FakeNode(np.eye(4))
    if guard is not None:
        io.clearance = guard.refusal
    ex = ex_mod.ArmExecutor(node, io, kin, motion, stack, root)
    ex.tool_id = tool_id
    return ex, io, node


def _tool_yaw_drift_deg(r0: np.ndarray, r_cur: np.ndarray) -> float:
    return abs(math.degrees(math.atan2(float(r_cur[:, 1] @ r0[:, 0]), float(r_cur[:, 0] @ r0[:, 0]))))


def test_solve_ik_5dof_rescues_tilted_curved_mount_where_6dof_stalls_and_keeps_high_elbow(kin, rig_guard):
    """At 60 mm over tilted half-v4 with heading 0 deg, 6-DOF solve_ik_seeded stalls at 0.23 mm;
    5-DOF free-yaw IK succeeds with high elbow, centered j7 inside +-108 deg, and Coal keep-out clearance."""
    h0 = ready._heading(TILTED_HALF_V4, 0.0)
    target = geometry.tool_down_pose(TILTED_HALF_V4, [0.0, 0.0], ex_mod.ArmExecutor.READY_HIGH_M, h0)
    with pytest.raises(ValueError, match="no IK solution"):
        ready.solve_ik_seeded(kin, target, POSTURE)

    q5 = ready.solve_ik_5dof_seeded(kin, target, POSTURE)
    fk5 = kin.fk(q5)
    assert np.linalg.norm(fk5[:3, 3] - target[:3, 3]) < 1e-5
    assert float(fk5[:3, 2] @ target[:3, 2]) > math.cos(1e-4)
    assert abs(math.degrees(float(q5[6]))) < 15.0
    assert abs(math.degrees(float(q5[6]))) <= J7_LIMIT_DEG
    elbow_name = kin.joint_names[XARM.of_roles("elbow")[-1]]
    assert float(kin.frame(q5, elbow_name)[2, 3]) * 1e3 > 500.0
    assert rig_guard.refusal("xarm", q5[None, :]) is None


def test_lift_plan_stays_6dof_for_snag_clear_touch_and_lift_off(tmp_path, kin, rig_guard, monkeypatch):
    """B1: lift_plan never frees yaw, so _lift_clear (snag and non-snag), lift(), and lift_off()
    remain strictly 6-DOF even with a round tool and no prescribed heading."""
    ex, io, _ = _real_executor(tmp_path, kin, guard=rig_guard, tool_id="lutin-3rl-bugpin")
    ex.camera, ex.correction = RESTING_HALF_V4.copy(), np.eye(4)
    heading = ready._heading(RESTING_HALF_V4, math.radians(45.0))
    q_low = ready.solve_ik_seeded(kin, geometry.tool_down_pose(RESTING_HALF_V4, [0.0, 0.0], 0.002, heading), POSTURE)

    real_plan_lift = tatbot_motion.plan_lift
    recorded: list[tuple[str, bool]] = []
    phase_tag = {"name": ""}

    def spy_plan_lift(**kw):
        recorded.append((phase_tag["name"], bool(kw.get("free_yaw", False))))
        return real_plan_lift(**kw)

    monkeypatch.setattr(tatbot_motion, "plan_lift", spy_plan_lift)

    # 1. _lift_clear (non-snag)
    phase_tag["name"] = "lift_clear_nonsnag"
    io.q = q_low.copy()
    assert ex._lift_clear() is None

    # 2. _lift_clear (snag-guarded)
    phase_tag["name"] = "lift_clear_snag"
    io.q = q_low.copy()
    io.safety["latched"], io.safety["latch_reason"] = 1.0, names.LATCH_GUARD_SNAG
    assert ex._lift_clear() is None
    io.safety["latched"], io.safety["latch_reason"] = 0.0, 0

    # 3. lift() (touch lift / pre-ready lift)
    phase_tag["name"] = "lift"
    io.q = q_low.copy()
    ex.lift("touch lift")

    # 4. lift_off() (per-op / depth-hold / reading / pre-dip / pre-clear lift)
    phase_tag["name"] = "lift_off"
    io.q = q_low.copy()
    ex.lift_off("reading lift")

    by_phase = {}
    for name, fy in recorded:
        by_phase.setdefault(name, []).append(fy)
    assert set(by_phase) == {"lift_clear_nonsnag", "lift_clear_snag", "lift", "lift_off"}
    assert all(fy is False for _, fy in recorded), recorded


def test_round_tool_gate_allows_round_tools_and_fails_closed_for_non_round(tmp_path, kin, monkeypatch):
    """B2: is_round_tool and _tool_allows_free_yaw allow only rotationally symmetric tools with no
    heading constraint and fail closed on magnums, asymmetric handpieces, unknown/empty tools, and headings."""
    root = repo_root()
    assert cfg_mod.is_round_tool(root, "lutin-3rl-bugpin") is True
    assert cfg_mod.is_round_tool(root, "lutin-7rl") is True
    assert cfg_mod.is_round_tool(root, "picosecond-laser-pen") is True
    assert cfg_mod.is_round_tool(root, "lutin-5m-ex") is False
    assert cfg_mod.is_round_tool(root, "lutin-9m-ex") is False
    assert cfg_mod.is_round_tool(root, "braun-pl7") is False
    assert cfg_mod.is_round_tool(root, "clarius-l15") is False
    assert cfg_mod.is_round_tool(root, "") is False
    assert cfg_mod.is_round_tool(root, None) is False
    assert cfg_mod.is_round_tool(root, "unknown-tool") is False

    # Synthetic datasheets for non-round kinds and round markers/ballpoints
    fake_specs = {
        "braun-pl7": SimpleNamespace(tool_id="braun-pl7", kind="ipl_handpiece", raw={}),
        "clarius-l15": SimpleNamespace(tool_id="clarius-l15", kind="ultrasound_probe", raw={}),
        "sharpie-fine": SimpleNamespace(tool_id="sharpie-fine", kind="marker", raw={}),
        "bic-ballpoint": SimpleNamespace(tool_id="bic-ballpoint", kind="ballpoint", raw={}),
        "ambiguous-pen": SimpleNamespace(tool_id="ambiguous-pen", kind="rotary_pen", raw={"cartridge": ""}),
    }
    real_ds = cfg_mod.tool_datasheet
    monkeypatch.setattr(cfg_mod, "tool_datasheet",
                        lambda repo, tid, arm=None: fake_specs[tid] if tid in fake_specs else real_ds(repo, tid, arm))
    assert cfg_mod.is_round_tool(root, "braun-pl7") is False
    assert cfg_mod.is_round_tool(root, "clarius-l15") is False
    assert cfg_mod.is_round_tool(root, "sharpie-fine") is True
    assert cfg_mod.is_round_tool(root, "bic-ballpoint") is True
    assert cfg_mod.is_round_tool(root, "ambiguous-pen") is False

    ex, _, _ = _real_executor(tmp_path, kin, tool_id="lutin-3rl-bugpin")
    assert ex._tool_allows_free_yaw() is True
    ex._heading_deg = 0.0
    assert ex._tool_allows_free_yaw() is False
    ex._heading_deg = None
    for non_round in ("lutin-5m-ex", "lutin-9m-ex", "braun-pl7", "clarius-l15"):
        ex.tool_id = non_round
        assert ex._tool_allows_free_yaw() is False, non_round
    ex.tool_id = ""
    ex.repo = tmp_path   # no workspace.yaml -> fail closed
    assert ex._tool_allows_free_yaw() is False


def test_sim2_tool_grouping_reads_every_sim2_tool_file_and_fails_closed(tmp_path, monkeypatch):
    """N-A: the sim2 grouping layer parses the real files (PyYAML cannot) and refuses free yaw on its
    own when a file declares a magnum, even if the datasheet would otherwise read as round."""
    root = repo_root()
    assert cfg_mod._sim2_tool_grouping(root, "lutin-5m-ex") == "magnum"
    assert cfg_mod._sim2_tool_grouping(root, "lutin-9m-ex") == "magnum"
    for path in sorted((root / "config" / "sim2" / "tools").glob("*.yaml")):
        assert cfg_mod._sim2_tool_grouping(root, path.stem) in {"round", "magnum"}, path.name
    assert cfg_mod._sim2_tool_grouping(root, "lutin-7rl") == "round"
    assert cfg_mod._sim2_tool_grouping(root, "picosecond-laser-pen") is None   # no sim2 file

    # The layer alone refuses: a magnum sim2 file over a datasheet that reads as a round rotary pen.
    round_spec = SimpleNamespace(tool_id="lutin-5m-ex", kind="rotary_pen", raw={"cartridge": "7RL"})
    monkeypatch.setattr(cfg_mod, "tool_datasheet", lambda repo, tid, arm=None: round_spec)
    assert cfg_mod.is_round_tool(root, "lutin-5m-ex") is False

    # An unparseable sim2 file fails closed instead of being skipped.
    fake = tmp_path / "config" / "sim2" / "tools"
    fake.mkdir(parents=True)
    (fake / "odd-7rl.yaml").write_text("grouping round\n")
    assert cfg_mod._sim2_tool_grouping(tmp_path, "odd-7rl") == "unreadable"
    assert cfg_mod.is_round_tool(tmp_path, "odd-7rl") is False


def test_retract_keeps_first_leg_6dof_frees_upper_leg_for_round_tools_and_locks_magnums(
    tmp_path, kin, rig_guard, monkeypatch
):
    """B2: _retract keeps the first approach.lift_first_m 6-DOF (0 deg yaw drift), frees yaw only on the
    upper leg for round tools, falls back to 6-DOF on Guard refusal, and stays 6-DOF throughout for
    magnums and prescribed-heading tools."""
    ex, io, _ = _real_executor(tmp_path, kin, guard=rig_guard, tool_id="lutin-3rl-bugpin")
    lift_first_m = float(ex.motion["approach"]["lift_first_m"])
    ex.camera, ex.correction = TILTED_HALF_V4.copy(), np.eye(4)
    h0 = ready._heading(TILTED_HALF_V4, 0.0)
    q_lim = ready.solve_ik_seeded(kin, geometry.tool_down_pose(TILTED_HALF_V4, [0.03, -0.03], 0.010, h0), POSTURE)
    r_lim = kin.fk(q_lim)[:3, :3]
    io.q = q_lim.copy()

    # Round tool on near-j7-limit tilted pose: escapes JointLimitError, holds 0 deg yaw drift over
    # the first lift_first_m, and moves j7 safely away from the +-108 deg limit.
    ex._retract(None)
    assert len(io.executed) == 1
    traj = io.executed[0]
    assert traj.info["free_yaw"] is True
    assert traj.info["free_yaw_after_m"] == pytest.approx(lift_first_m)
    up = TILTED_HALF_V4[:3, 2]
    travel = (traj.tip - traj.tip[0]) @ up
    first_leg = np.flatnonzero(travel <= lift_first_m + 1e-6)
    assert len(first_leg) >= 2
    assert max(_tool_yaw_drift_deg(r_lim, kin.fk(traj.q[i])[:3, :3]) for i in first_leg) < 0.05
    assert abs(math.degrees(float(traj.q[-1, 6]))) < abs(math.degrees(float(q_lim[6]))) - 15.0
    assert np.all(np.abs(np.degrees(traj.q[:, 6])) <= J7_LIMIT_DEG)
    assert rig_guard.refusal("xarm", traj.q) is None

    # Round tool off the guard band (RESTING_HALF_V4): first lift_first_m stays 6-DOF (0 deg yaw drift)
    # while upper leg unwinds j7 substantially toward 0.
    io.executed.clear()
    ex.camera = RESTING_HALF_V4.copy()
    q_rest = ready.solve_ik_seeded(
        kin, geometry.tool_down_pose(RESTING_HALF_V4, [0.0, 0.0], 0.005, ready._heading(RESTING_HALF_V4, 0.8)), POSTURE
    )
    r_rest = kin.fk(q_rest)[:3, :3]
    io.q = q_rest.copy()
    ex._retract(None)
    assert len(io.executed) == 1
    t_round = io.executed[0]
    assert t_round.info["free_yaw"] is True
    up_rest = RESTING_HALF_V4[:3, 2]
    first_rest = np.flatnonzero(((t_round.tip - t_round.tip[0]) @ up_rest) <= lift_first_m + 1e-6)
    assert len(first_rest) >= 2
    assert max(_tool_yaw_drift_deg(r_rest, kin.fk(t_round.q[i])[:3, :3]) for i in first_rest) < 0.05
    assert _tool_yaw_drift_deg(r_rest, kin.fk(t_round.q[-1])[:3, :3]) > 5.0
    assert abs(float(t_round.q[-1, 6])) < abs(float(q_rest[6])) - 0.1

    # Collision clearance refusal on the unwound 5-DOF wrist falls back cleanly to 6-DOF.
    io.executed.clear()
    io.q = q_rest.copy()
    io.clearance = lambda arm, rows: ("end_effector_1 near link4" if abs(float(rows[-1, 6] - q_rest[6])) > 0.05
                                      else rig_guard.refusal(arm, rows))
    ex._retract(None)
    assert len(io.executed) == 1
    assert not io.executed[0].info.get("free_yaw")
    assert rig_guard.refusal("xarm", io.executed[0].q) is None
    io.clearance = rig_guard.refusal

    # Magnum tool (lutin-5m-ex / lutin-9m-ex): stays strictly 6-DOF throughout the full 60 mm retract
    for magnum in ("lutin-5m-ex", "lutin-9m-ex"):
        io.executed.clear()
        ex.tool_id = magnum
        io.q = q_rest.copy()
        ex._retract(None)
        assert len(io.executed) == 1
        t_mag = io.executed[0]
        assert not t_mag.info.get("free_yaw"), magnum
        assert max(_tool_yaw_drift_deg(r_rest, kin.fk(row)[:3, :3]) for row in t_mag.q) < 0.05, magnum

    # Prescribed heading keeps free_yaw=False even on a round tool
    seen = []   # each plan asked for; the guard reads the plan it is handed (_retract_lift), here the arm where it stands
    monkeypatch.setattr(tatbot_motion, "plan_lift",
                        lambda **kw: seen.append(kw) or SimpleNamespace(q=np.atleast_2d(kw["q_seed"])))
    monkeypatch.setattr(ex, "knots", lambda traj: traj)
    monkeypatch.setattr(ex, "move", lambda make, phase, what, ledger: make())
    ex.tool_id = "lutin-3rl-bugpin"
    ex._heading_deg = 0.0
    ex._retract(None)
    assert seen and seen[0]["free_yaw"] is False


@pytest.mark.parametrize("err", [PlanError("5-DOF lag"), JointLimitError("5-DOF limit")])
def test_plan_lift_with_yaw_fallback_retries_6dof_on_plan_error(tmp_path, kin, monkeypatch, err):
    """N1: _plan_lift_with_yaw_fallback catches PlanError/JointLimitError from the 5-DOF attempt and
    retries at 6-DOF."""
    ex, _, _ = _real_executor(tmp_path, kin, tool_id="lutin-3rl-bugpin")
    calls = []

    def fake_plan_lift(**kw):
        calls.append(bool(kw.get("free_yaw", False)))
        if kw.get("free_yaw"):
            raise err
        return SimpleNamespace(q=np.zeros((2, 7)))

    monkeypatch.setattr(tatbot_motion, "plan_lift", fake_plan_lift)
    monkeypatch.setattr(ex, "knots", lambda traj: traj)
    out = ex._plan_lift_with_yaw_fallback(
        q_seed=POSTURE, direction=np.array([0.0, 0.0, 1.0]), distance_m=0.060, free_yaw=True,
    )
    assert out is not None
    assert calls == [True, False]


def test_clear_view_high_uses_5dof_ik_directly_when_tool_yaw_is_free(tmp_path, kin, rig_guard, monkeypatch):
    """N2: When direct move to rest dips below the page floor and tool yaw is free (round tool, no heading),
    clear_view high() solves with 5-DOF IK directly, rising cleanly over a tilted page where 6-DOF stalls;
    a magnum stays 6-DOF."""
    ex, io, node = _real_executor(tmp_path, kin, guard=rig_guard, tool_id="lutin-3rl-bugpin")
    ex.camera, ex.correction = TILTED_HALF_V4.copy(), np.eye(4)
    h0 = ready._heading(TILTED_HALF_V4, 0.0)
    q0 = ready.solve_ik_seeded(kin, geometry.tool_down_pose(TILTED_HALF_V4, [0.03, -0.03], 0.010, h0), POSTURE)
    io.q = q0.copy()

    real_low = ex.lowest_over_page
    calls = {"n": 0}

    def low_with_initial_dip(traj, page=None):
        calls["n"] += 1
        if calls["n"] == 1:
            return 0.001   # under 5 mm floor -> triggers high()
        return real_low(traj, page)

    monkeypatch.setattr(ex, "lowest_over_page", low_with_initial_dip)
    ex.clear_view()
    assert len(io.executed) == 2   # high() over page, then to rest
    assert not any("not moving" in text for _, _, text in node.events)
    assert np.allclose(io.executed[-1].q[-1], REST, atol=1e-6)
    for traj in io.executed:
        assert np.all(np.abs(np.degrees(traj.q[:, 6])) <= J7_LIMIT_DEG)
        assert rig_guard.refusal("xarm", traj.q) is None

    # Magnum tool refuses 5-DOF high() on the same tilted pose where 6-DOF stalls -> holds rather than rotating
    io.executed.clear()
    node.events.clear()
    ex.tool_id = "lutin-5m-ex"
    io.q = q0.copy()
    calls["n"] = 0
    ex.clear_view()
    assert io.executed == []
    assert any("not moving" in text for _, _, text in node.events)


def test_elevated_rest_falls_back_to_5dof_when_6dof_rest_yaw_is_blocked(tmp_path, kin, rig_guard):
    """When collision clearance refuses the 6-DOF elevated-rest wrist yaw on a near-branch retracted pose,
    _elevated_rest_move falls back to 5-DOF free-yaw elevated rest for round tools (staying non-dipping and
    inside +-108 deg), skips 5-DOF for magnums, and still refuses far-branch straight sweeps."""
    ex, io, _ = _real_executor(tmp_path, kin, tool_id="lutin-3rl-bugpin")
    rest_pose = kin.fk(REST)
    start_pose = rest_pose.copy()
    start_pose[:3, 3] = [0.400, 0.0, float(rest_pose[2, 3]) + 0.030]
    q0 = ready.solve_ik_seeded(kin, start_pose, POSTURE)
    io.q = q0.copy()

    def refuse_rest_j7(arm, rows):
        if abs(float(rows[-1, 6]) - float(REST[6])) < 0.25:
            return "blocked by rest j7 bracket yaw"
        return rig_guard.refusal(arm, rows)

    io.clearance = refuse_rest_j7
    retracted_z = float(kin.fk(q0)[2, 3])
    traj, above_m = ex._elevated_rest_move(REST, retracted_z)
    assert traj is not None
    assert above_m >= 0.030 - 1e-4
    assert float(np.min(traj.tip[:, 2] - traj.tip[0, 2])) >= -1e-6
    assert abs(float(traj.q[-1, 6]) - float(REST[6])) >= 0.25
    assert np.all(np.abs(np.degrees(traj.q[:, 6])) <= J7_LIMIT_DEG)
    assert rig_guard.refusal("xarm", traj.q) is None

    # Magnum tool does NOT fall back to 5-DOF elevated rest
    ex.tool_id = "lutin-9m-ex"
    assert ex._elevated_rest_move(REST, retracted_z) == (None, 0.0)

    # Far-branch retracted pose is still rejected by _elevated_rest_move (leaves base-swing fallback intact)
    ex.tool_id = "lutin-3rl-bugpin"
    io.q = np.array([2.528546, -1.306324, -1.427481, 1.359505, 1.840748, -1.659619, 1.035101])
    io.clearance = rig_guard.refusal
    assert ex._elevated_rest_move(REST, float(kin.fk(io.q)[2, 3])) == (None, 0.0)


@pytest.mark.parametrize("msg", [
    "joint xarm/joint7 reaches its guarded limit at sample 3295",
    "the tip trails its reference by 6.12 mm at t=16.38 s",
])
def test_solve_ends_free_yaw_fallback_on_guarded_limit(monkeypatch, msg):
    """_solve_ends retries 5-DOF free_yaw=True when free_yaw_fallback is True and 6-DOF raises PlanError."""
    from tatbot_motion import plan as plan_mod

    seen = []

    def fake_solve(build, q_seed, kin, motion, *, check=None, free_yaw=False, free_yaw_after_m=0.0):
        seen.append(free_yaw)
        if not free_yaw:
            raise PlanError(msg)
        return SimpleNamespace(q=np.zeros((2, 7)), info={})

    monkeypatch.setattr(plan_mod, "_solve", fake_solve)

    # With free_yaw_fallback=False, the error propagates without 5-DOF retry
    with pytest.raises(PlanError):
        plan_mod._solve_ends(lambda *a: None, POSTURE, None, {}, None, False, False, [], None,
                             free_yaw_fallback=False)
    assert seen == [False]

    # With free_yaw_fallback=True, it retries with free_yaw=True and tags info["free_yaw"] = True
    seen.clear()
    traj, info = plan_mod._solve_ends(lambda *a: None, POSTURE, None, {}, None, False, False, [], None,
                                      free_yaw_fallback=True)
    assert seen == [False, True]
    assert info.get("free_yaw") is True
    assert traj is not None


def test_plan_hover_free_yaw_fallback_on_guarded_limit(monkeypatch):
    """plan_hover retries 5-DOF free_yaw=True ONLY when free_yaw_fallback is True and 6-DOF hits a guarded limit."""
    from tatbot_motion import plan as plan_mod

    seen = []

    def fake_solve(build, q_seed, kin, motion, *, check=None, free_yaw=False, free_yaw_after_m=0.0):
        seen.append(free_yaw)
        if not free_yaw:
            raise PlanError("joint xarm/joint7 reaches its guarded limit at sample 457")
        return SimpleNamespace(q=np.zeros((2, 7)), info={})

    class FakeKin:
        def fk(self, q):
            return np.eye(4)

    motion = {
        "approach": {"standoff_m": 0.015},
        "pen": {"mode": "hover", "hover": {"height_m": 0.008, "settle_s": 0.0}},
        "corners": {"blend_m": 0.0, "velocity_change_m_s2": 0.1},
        "tip_speed": {"pen_up_max_m_s": 0.1},
    }
    op = {"id": "s0003", "op": "stroke", "points_m": [[0.0, 0.0], [0.01, 0.0]]}
    monkeypatch.setattr(plan_mod, "_solve", fake_solve)

    with pytest.raises(PlanError, match="guarded limit"):
        plan_mod.plan_hover(op, base_from_page=np.eye(4), q_seed=POSTURE, kin=FakeKin(), motion=motion,
                            free_yaw_fallback=False)
    assert seen == [False]

    seen.clear()
    traj = plan_mod.plan_hover(op, base_from_page=np.eye(4), q_seed=POSTURE, kin=FakeKin(), motion=motion,
                               free_yaw_fallback=True)
    assert seen == [False, True]
    assert traj.info.get("free_yaw") is True


def test_rehead_ready_rotates_around_pen_axis_to_clear_obstacle(tmp_path, kin):
    """_rehead_ready rotates around a round tool's axis when the ready transit clips an obstacle,
    and respects a prescribed heading (_heading_deg)."""
    ex, io, _ = _real_executor(tmp_path, kin, tool_id="lutin-3rl-bugpin")
    ex.camera, ex.correction = RESTING_HALF_V4.copy(), np.eye(4)
    io.q = REST.copy()
    h0 = ready._heading(RESTING_HALF_V4, 0.0)
    q0 = ready.solve_ik_seeded(kin, geometry.tool_down_pose(RESTING_HALF_V4, [0.0, 0.0], ex.READY_HIGH_M, h0), POSTURE)

    def fake_clearance(_arm, q_rows):
        rows = np.atleast_2d(q_rows)
        if np.linalg.norm(rows[-1] - q0) < 0.05:
            return "end_effector_1 2 mm from camera_pole_mast, under the 10 mm obstacle clearance; not sent"
        return None

    io.clearance = fake_clearance
    chosen = ex._rehead_ready(ex.READY_HIGH_M, 0.015, h0, POSTURE, 0.0075)
    assert abs(ready.heading_yaw(RESTING_HALF_V4, chosen)) > math.radians(20.0)

    ex._heading_deg = 0.0
    kept = ex._rehead_ready(ex.READY_HIGH_M, 0.015, h0, POSTURE, 0.0075)
    assert np.allclose(kept, h0)


def test_the_high_ready_pose_goes_lower_under_something_overhead(tmp_path, kin):
    """A guard that refuses every way ending 60 or 45 mm over the page leaves the 30 mm one, which this page's later
    ways then keep; with nothing in the way the next page goes back to 60, and one no height clears is refused there."""
    ex, io, node = _real_executor(tmp_path, kin, tool_id="lutin-3rl-bugpin")
    ex.camera, ex.correction = RESTING_HALF_V4.copy(), np.eye(4)
    io.q = REST.copy()
    full, ceiling = type(ex).READY_HIGH_M, [0.040]

    def under(_arm, q_rows):
        p = kin.fk(np.atleast_2d(q_rows)[-1])[:3, 3]
        over = float((p - RESTING_HALF_V4[:3, 3]) @ RESTING_HALF_V4[:3, 2])
        return "link6_0 -1 mm from overhead/panel_diffuser; not sent" if over > ceiling[0] else None

    io.clearance = under
    ex._approach_high = True
    ex.go_ready()
    over = float((kin.fk(io.q)[:3, 3] - RESTING_HALF_V4[:3, 3]) @ RESTING_HALF_V4[:3, 2])
    assert over == pytest.approx(0.030, abs=5e-4) and ex.READY_HIGH_M == 0.030
    h0 = ready._heading(RESTING_HALF_V4, 0.0)
    for ceiling[0] in (1.0, 0.0):
        assert ex._ready_high(0.015, h0, POSTURE, 0.0075, {})[1] == full == ex.READY_HIGH_M


def test_go_ready_plans_transit_once_without_redundant_recomputes(tmp_path, kin, rig_guard, monkeypatch):
    """go_ready reuses the transit trajectory planned during _rehead_ready and the dip check
    instead of calling _transit three times for the same posture and heading."""
    ex, io, _ = _real_executor(tmp_path, kin, guard=rig_guard, tool_id="lutin-3rl-bugpin")
    ex.camera, ex.correction = RESTING_HALF_V4.copy(), np.eye(4)
    ex._approach_high = True
    io.q = REST.copy()
    real_transit = ex._transit
    calls = []

    def spy_transit(q_from, q_to, floor=None):
        calls.append((np.asarray(q_from, float).copy(), np.asarray(q_to, float).copy()))
        return real_transit(q_from, q_to, floor=floor)

    monkeypatch.setattr(ex, "_transit", spy_transit)
    ex.go_ready()
    assert len(calls) == 1


def test_base_swing_move_falls_back_to_partial_swing_when_full_swing_clips_obstacle(tmp_path, kin):
    """When the full base-joint swing toward rest's azimuth clips an obstacle (e.g. d555_housing),
    _base_swing_move takes a partial constant-height swing instead of leaving the arm over the workspace."""
    ex, io, _ = _real_executor(tmp_path, kin, tool_id="lutin-3rl-bugpin")
    q_start = POSTURE.copy()
    q_start[0] = 0.0
    io.q = q_start.copy()
    q_rest = REST.copy()
    q_rest[0] = -1.2

    def refuse_far_swing(_arm, q_rows):
        rows = np.atleast_2d(q_rows)
        if np.any(rows[:, 0] < -0.95):
            return "link6_0 -3 mm from d555_housing, under the 10 mm obstacle clearance; not sent"
        return None

    io.clearance = refuse_far_swing
    traj, swing_rad = ex._base_swing_move(q_rest)
    assert traj is not None
    assert -0.95 <= swing_rad <= -0.3
    assert np.min(traj.tip[:, 2] - traj.tip[0, 2]) >= -1e-6




