"""Unit tests for seeding ready / over-centre IK from arm_model.posture.target and logging go_ready posture."""
from __future__ import annotations

import dataclasses
from types import SimpleNamespace

import numpy as np
import pytest
import yaml
from tatbot_description import arm_model, repo_root
from tatbot_session import executor as ex_mod
from tatbot_session import geometry, ready, transit
from tatbot_session import inspect as ins
from tatbot_session.ports import Event
from test_session_executor import MOTION, STACK, FakeIO, FakeKin, FakeNode, _ready_executor

XARM = arm_model.load("ufactory-xarm7")
REST = np.array(XARM.rest, float)
POSTURE_TARGET = np.array(XARM.posture.target, float)

# Overhead pose of a curved silicone-ring mount and station-touch dip heading where side-tucked rest seeding sits
# on an elbow bifurcation (a 5 mm height perturbation flips rest-seeded IK to j1 ~ -3.03 rad, j2 ~ -0.64 rad).
CURVED_MOUNT_PAGE = np.array(
    [
        [-0.17216046, -0.98483021, -0.02168507, 0.42659368],
        [0.98480637, -0.17258109, 0.01929222, 0.09521890],
        [-0.02274199, -0.01803424, 0.99957870, -0.17147423],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=float,
)
# The overhead camera on its pole when this ring was set (the rig's keep-outs of 2026-12-08), 34 deg off its normal.
# From its boom (2026-12-18) the camera hangs 12 deg off it, and at 10 of the 11 ring heights no heading clear of its
# view keeps the ready margins: the occlusion choice is tested with the pole's.
RING_OVERHEAD_M = np.array([0.7698, 0.2156, 0.3815])
DIP_ROTATION = np.array(
    [
        [np.sqrt(0.5), np.sqrt(0.5), 0.0],
        [np.sqrt(0.5), -np.sqrt(0.5), 0.0],
        [0.0, 0.0, -1.0],
    ],
    dtype=float,
)

# Overhead pose of a curved half-v4 mount after an 8 deg tilt where an extreme corner's 20 deg lean hits the j7 clip
# wall across all headings, collapsing leaned margins to MARGIN_RAD / 2. Previously _leaned_heading fell back to the
# first yaw (0 deg), where even the square pose is pinned at j7=+1.85 rad and go_ready's 60 mm high pose fails IK.
TILTED_HALF_V4_PAGE = np.array(
    [
        [-0.005783885039842934, 0.992444857566969, -0.12255509521323137, 0.4000687869257266],
        [-0.9924203128338318, 0.009347725204395805, 0.12253384311406426, 5.31759862898995e-05],
        [0.1227536938289223, 0.12233488759295702, 0.9848683698489731, -0.01637472260661299],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=float,
)

# Resting curved half-v4 page where multiple headings clear ROLL_MARGIN_RAD when leaned.
RESTING_HALF_V4_PAGE = np.array(
    [
        [0.0, 0.99996215, 0.00870019, 0.4],
        [-0.99760372, -0.00060208, 0.06918412, 0.0],
        [0.06918674, -0.00867934, 0.99756596, -0.0161],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=float,
)

# Perturbed curved pages where applying the square-margin filter before the leaned ROLL_MARGIN_RAD filter
# dropped the heading with better leaned j7 roll headroom:
# - RAND15_CURVED_PAGE (rest seed): drops 240 deg (clears 35 deg leaned j7) for 255 deg (21.8 deg).
# - RAND16_TILTV4_PAGE (posture.target seed): drops 165 deg (16.1 deg leaned j7) for 75 deg (1.9 deg clip wall).
RAND15_CURVED_PAGE = np.array(
    [
        [0.6176314339944836, -0.7521354915050216, -0.2298339029329194, 0.5036950149112157],
        [0.7846491190347208, 0.609165660062234, 0.1150780924836391, 0.0843928758830428],
        [0.0534526078198528, -0.251414814374171, 0.9664023071400887, -0.1823706500561794],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=float,
)
RAND16_TILTV4_PAGE = np.array(
    [
        [-0.4102164609343049, 0.8757308103671494, -0.2545937999092469, 0.3370161847988985],
        [-0.9118541587988432, -0.3986357280663195, 0.0980385097310681, 0.0266851651936015],
        [-0.0156348412140179, 0.2723694257487994, 0.9620657189909022, -0.0235492664134211],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=float,
)


def _kin_without_posture():
    no_posture = dataclasses.replace(XARM, posture=None)
    return SimpleNamespace(
        arm="xarm",
        arm_model=no_posture,
        n=no_posture.n,
        revolute=no_posture.arm_index,
        joint_names=tuple(f"xarm/j{i}" for i in range(7)),
        lower=np.full(7, -10.0),
        upper=np.full(7, 10.0),
        fk=lambda q: np.eye(4),
    )


def test_default_seed_uses_posture_target_and_falls_back_to_rest(tmp_path, monkeypatch):
    """_ready_seed, _ready_for, and over_centre(seed=None) use posture.target when present, else rest,
    while preserving recorded ready reuse and keeping _rest() on the physical parking pose."""
    ex = ex_mod.ArmExecutor(FakeNode(np.eye(4)), FakeIO(), FakeKin(), MOTION, STACK, tmp_path)
    ex.camera, ex.correction, ex.page_record = np.eye(4), np.eye(4), {}
    monkeypatch.setattr(ex, "_search_heading", lambda page, seed, **kw: np.eye(4))

    assert np.allclose(ex._rest(), REST)
    assert np.allclose(ex._ready_seed(), POSTURE_TARGET)
    assert not np.allclose(POSTURE_TARGET, REST)

    _, seed_new = ex._ready_for(np.eye(4), "p")
    assert np.allclose(seed_new, POSTURE_TARGET)

    recorded_q = np.array([0.12, 0.45, -0.05, 0.88, -0.20, 0.30, 0.15])
    ex.page_record["ready"] = {"q": recorded_q.tolist(), "heading": np.eye(4).tolist()}
    assert np.allclose(ex._ready_seed(), recorded_q)

    # Without posture on the arm model, default_seed falls back cleanly to rest.
    kin_no_posture = _kin_without_posture()
    assert np.allclose(ready.default_seed(kin_no_posture), REST)
    ex_plain = ex_mod.ArmExecutor(FakeNode(np.eye(4)), FakeIO(), kin_no_posture, MOTION, STACK, tmp_path)
    ex_plain.camera, ex_plain.correction, ex_plain.page_record = np.eye(4), np.eye(4), {}
    monkeypatch.setattr(ex_plain, "_search_heading", lambda page, seed, **kw: np.eye(4))
    assert np.allclose(ex_plain._ready_seed(), REST)
    assert np.allclose(ex_plain._ready_for(np.eye(4), "p")[1], REST)

    # inspect.over_centre defaults to posture.target when seed=None (and rest when posture is absent).
    seen_seeds = []

    def capture_solve(_kin, _target, q_seed):
        seen_seeds.append(np.asarray(q_seed, float).copy())
        return np.zeros(7)

    def fake_frame(_q, _name):
        return np.array([[1, 0, 0, 0.0], [0, 1, 0, 0.0], [0, 0, 1, 0.25], [0, 0, 0, 1.0]], float)

    def fk_over(_q):
        return np.array([[1, 0, 0, 0.0], [0, 1, 0, 0.0], [0, 0, 1, 0.05], [0, 0, 0, 1.0]], float)
    kin_with = SimpleNamespace(
        arm="xarm", arm_model=XARM, n=XARM.n, revolute=XARM.arm_index,
        lower=np.full(7, -3.0), upper=np.full(7, 3.0), fk=fk_over, frame=fake_frame,
        model=SimpleNamespace(frames=[]),
    )
    kin_without = SimpleNamespace(
        arm="xarm", arm_model=kin_no_posture.arm_model, n=XARM.n, revolute=XARM.arm_index,
        lower=np.full(7, -3.0), upper=np.full(7, 3.0), fk=fk_over, frame=fake_frame,
        model=SimpleNamespace(frames=[]),
    )
    ins.over_centre(kin_with, capture_solve, np.eye(4), (0.0, 0.0), REST, np.eye(4),
                    frame="cam", clearance_m=0.015, height_m=0.050)
    ins.over_centre(kin_without, capture_solve, np.eye(4), (0.0, 0.0), REST, np.eye(4),
                    frame="cam", clearance_m=0.015, height_m=0.050)
    assert np.allclose(seen_seeds[0], POSTURE_TARGET)
    assert np.allclose(seen_seeds[1], REST)


def test_posture_target_seed_eliminates_curved_mount_bifurcation_and_clears_rig_obstacles(tmp_path, monkeypatch):
    """Across curved-mount height perturbations where side-tucked rest flips across an elbow bifurcation,
    seeding from posture.target holds one upright branch, keeps leaned j7 margin, stays clear of all 17
    calibrated workspace obstacles (both static and on rest -> ready transit), and keeps tuck fold at rest."""
    pytest.importorskip("pinocchio")
    from tatbot_description import robot_description
    from tatbot_motion import collision
    from tatbot_motion.clik import Kinematics

    root = repo_root(None)
    kin = Kinematics(robot_description(root, arms=("xarm",)), "xarm")
    motion = yaml.safe_load((root / "ros/tatbot_motion/config/motion.yaml").read_text())
    stack = yaml.safe_load((root / "ros/tatbot_bringup/config/stack.yaml").read_text())
    stack["page"]["clear_m"] = list(STACK["page"]["clear_m"])
    clear_m = stack["page"]["clear_m"]
    standoff_m = float(motion["approach"]["standoff_m"])

    # Confirm the branch-flip guard keeps even side-tucked rest seeding off the backwards-shoulder branch (|j1| > 2, j2 < 0).
    bifurcated_page = CURVED_MOUNT_PAGE.copy()
    bifurcated_page[2, 3] -= 0.005
    h_rest = ready.pen_heading(kin, bifurcated_page, clear_m, standoff_m, REST, prefer=DIP_ROTATION, lean_rad=ready.LEAN_RAD)
    q60_rest = ready.solve_ik_seeded(kin, geometry.tool_down_pose(bifurcated_page, [0.0, 0.0], 0.060, h_rest), REST)
    assert abs(float(q60_rest[0])) < 1.5 and float(q60_rest[1]) > 0.0

    # Verify Guard with all 17 calibrated rig keep-outs (measured mode) + tuck stays folded at rest.
    keepouts_path = root / "config/sim2/rig-scene-obstacles.yaml"
    _, keepouts = collision.load_keepouts(keepouts_path, inflate=False)
    guard = collision.Guard.from_registrations(root, {"xarm": np.eye(4)}, motion, {"xarm": REST})
    guard.set_keepouts(keepouts)

    # Confirm tuck still folds toward physical rest, never posture.target.
    tucked = transit.tuck(kin, np.zeros(7), 1.0)
    rolls = set(transit.roll_joints(kin))
    folding = [j for j in range(kin.n) if j not in rolls]
    assert np.allclose(tucked[folding], REST[folding])

    pts = [
        (0.0, 0.0),
        (-0.45 * clear_m[0], -0.45 * clear_m[1]),
        (0.45 * clear_m[0], -0.45 * clear_m[1]),
        (-0.45 * clear_m[0], 0.45 * clear_m[1]),
        (0.45 * clear_m[0], 0.45 * clear_m[1]),
    ]

    for dz in (-0.005, 0.0, 0.005):
        page = CURVED_MOUNT_PAGE.copy()
        page[2, 3] += dz
        ex = ex_mod.ArmExecutor(FakeNode(np.eye(4)), FakeIO(), kin, motion, stack, root)
        ex.camera, ex.correction, ex.page_record = page, np.eye(4), {}
        ex.page_record["surface"] = {"kind": "field"}
        monkeypatch.setattr(ex, "_dip_heading", lambda: DIP_ROTATION)
        monkeypatch.setattr(ex, "_curved", lambda: True)

        heading, seed = ex._ready_for(page, "p")
        assert np.allclose(seed, POSTURE_TARGET)
        assert np.allclose(ex._ready_seed(), POSTURE_TARGET)

        q60 = ready.solve_ik_seeded(kin, geometry.tool_down_pose(page, [0.0, 0.0], ex.READY_HIGH_M, heading), seed)
        q10 = ready.solve_ik_seeded(kin, geometry.tool_down_pose(page, [0.0, 0.0], standoff_m, heading), seed)

        # Consistent upright branch without dropping the elbow.
        assert abs(float(q60[0])) < 0.5
        assert float(q60[1]) > 0.5
        assert abs(float(q60[2])) < 0.5
        elbow_z_mm = float(kin.frame(q60, kin.joint_names[kin.arm_model.of_roles("elbow")[-1]])[2, 3]) * 1e3
        assert elbow_z_mm > 440.0

        # Healthy leaned j7 and all-joint margin.
        least_all, least_j7 = ready._heading_margins(kin, page, pts, standoff_m, seed, ready.LEAN_RAD)(heading)
        assert least_all >= 0.45
        assert np.degrees(least_j7) >= 30.0

        # Both static poses and rest -> ready transit clear all 17 calibrated obstacles under Guard.
        assert guard.refusal("xarm", q60[None, :]) is None
        assert guard.refusal("xarm", q10[None, :]) is None
        traj_no_guard = transit.tucked_move(kin, motion, REST, q60, 100.0, arm="xarm")
        traj_guarded = transit.tucked_move(kin, motion, REST, q60, 100.0, clearance=guard.refusal, arm="xarm")
        assert "tuck_share" not in traj_no_guard.info and "tuck_share" not in traj_guarded.info
        assert guard.refusal("xarm", traj_no_guard.q) is None


def test_go_ready_logs_joint_branch_and_elbow_z(tmp_path, monkeypatch):
    """go_ready emits a concise one-line Event.KIND_PAGE summary with j1..j4, j7, and elbow z (mm)."""
    pytest.importorskip("pinocchio")
    from tatbot_description import robot_description
    from tatbot_motion.clik import Kinematics

    root = repo_root(None)
    kin = Kinematics(robot_description(root, arms=("xarm",)), "xarm")
    motion = yaml.safe_load((root / "ros/tatbot_motion/config/motion.yaml").read_text())
    stack = yaml.safe_load((root / "ros/tatbot_bringup/config/stack.yaml").read_text())
    io, node = FakeIO(), FakeNode(np.eye(4))
    io.q = REST.copy()
    ex = ex_mod.ArmExecutor(node, io, kin, motion, stack, root)
    ex.camera, ex.correction, ex.page_record = CURVED_MOUNT_PAGE.copy(), np.eye(4), {}
    ex._approach_high = True
    monkeypatch.setattr(ex, "_dip_heading", lambda: None)
    monkeypatch.setattr(ex, "_curved", lambda: True)

    ex.go_ready()
    ready_lines = [text for kind, _, text in node.events if kind == Event.KIND_PAGE and text.startswith("go_ready (")]
    assert len(ready_lines) == 1
    line = ready_lines[0]
    assert "go_ready (60 mm):" in line
    for token in ("j1=", "j2=", "j3=", "j4=", "j7=", "rad, elbow z ", " mm"):
        assert token in line, line
    elbow_z_mm = float(line.split("elbow z ")[1].split(" mm")[0])
    assert elbow_z_mm > 440.0

    # Stub kinematics without .frame() still log the joint summary cleanly without raising.
    ex_fake, _, _, node_fake = _ready_executor(tmp_path, monkeypatch, high_q3=0.0)
    ex_fake.go_ready()
    fake_lines = [text for kind, _, text in node_fake.events if kind == Event.KIND_PAGE and text.startswith("go_ready (")]
    assert len(fake_lines) == 1 and "go_ready (10 mm): j1=" in fake_lines[0] and "elbow z" not in fake_lines[0]

    # A pinocchio RuntimeError in the log-only _elbow_z_mm helper must never abort go_ready.
    monkeypatch.setattr(ex_fake.kin, "frame", lambda _q, _name: (_ for _ in ()).throw(RuntimeError("pinocchio")),
                        raising=False)
    assert ex_fake._elbow_z_mm(REST) is None

    # drawrun.record_ready_posture appends the same summary to the tail of console.log and run.jsonl.
    from tatbot_session import drawrun

    events = []
    run = SimpleNamespace(dir=tmp_path, event=lambda kind, **fields: events.append((kind, fields)))
    tail_line = drawrun.record_ready_posture(run, [ex])
    assert tail_line == f"ready posture: xarm {line}"
    assert events == [("ready_posture", {"entries": [f"xarm {line}"]})]
    assert tail_line in (tmp_path / "console.log").read_text(encoding="utf-8")
    assert drawrun.record_ready_posture(run, [SimpleNamespace(arm="xarm", ready_postures=[])]) is None


def test_leaned_heading_breaks_collapsed_ties_by_square_headroom_and_centers_roll():
    """When leaned margins collapse to the clip wall on a tilted curved mount, _leaned_heading must still reject
    limit-pinned square headings (like 0 deg where 60 mm ready IK stalls at 0.23 mm) and pick an upright heading
    with healthy square/roll headroom; when prefer is None it centers roll headroom rather than taking the 0-deg edge."""
    pytest.importorskip("pinocchio")
    from tatbot_description import robot_description
    from tatbot_motion.clik import Kinematics

    root = repo_root(None)
    kin = Kinematics(robot_description(root, arms=("xarm",)), "xarm")
    motion = yaml.safe_load((root / "ros/tatbot_motion/config/motion.yaml").read_text())
    standoff_m = float(motion["approach"]["standoff_m"])
    clear_m = [0.09, 0.134]
    roll = kin.arm_model.wrist[-1]

    # 1. Tilted half-v4: both prefer=None and a near-limit prefer=0 deg must stay off the pinned 0 deg edge
    #    and solve both go_ready's 60 mm high pose and 10 mm standoff cleanly on an upright branch.
    for prefer in (None, ready._heading(TILTED_HALF_V4_PAGE, 0.0)):
        heading = ready.pen_heading(
            kin, TILTED_HALF_V4_PAGE, clear_m, standoff_m, POSTURE_TARGET, prefer=prefer, lean_rad=ready.LEAN_RAD
        )
        assert heading is not None
        q60 = ready.solve_ik_seeded(
            kin, geometry.tool_down_pose(TILTED_HALF_V4_PAGE, [0.0, 0.0], ex_mod.ArmExecutor.READY_HIGH_M, heading),
            POSTURE_TARGET,
        )
        q10 = ready.solve_ik_seeded(
            kin, geometry.tool_down_pose(TILTED_HALF_V4_PAGE, [0.0, 0.0], standoff_m, heading), POSTURE_TARGET
        )
        elbow_z_mm = float(kin.frame(q60, kin.joint_names[kin.arm_model.of_roles("elbow")[-1]])[2, 3]) * 1e3
        assert abs(float(q60[0])) < 0.5
        assert elbow_z_mm > 500.0
        for q in (q60, q10):
            j7_margin = float(min(q[roll] - kin.lower[roll], kin.upper[roll] - q[roll]))
            assert j7_margin >= ready.ROLL_MARGIN_RAD

    # 2. When leaned roll is healthy (resting half-v4), prefer=None keeps the existing first-clearing heading (75 deg)
    #    while tilted half-v4 (collapsed leaned roll) centers square roll headroom (~120 deg).
    tilted_none = ready.pen_heading(
        kin, TILTED_HALF_V4_PAGE, clear_m, standoff_m, POSTURE_TARGET, prefer=None, lean_rad=ready.LEAN_RAD
    )
    assert np.degrees(ready.heading_yaw(TILTED_HALF_V4_PAGE, tilted_none)) == pytest.approx(120.0, abs=1.0)
    resting_heading = ready.pen_heading(
        kin, RESTING_HALF_V4_PAGE, clear_m, standoff_m, POSTURE_TARGET, prefer=None, lean_rad=ready.LEAN_RAD
    )
    assert resting_heading is not None
    assert np.degrees(ready.heading_yaw(RESTING_HALF_V4_PAGE, resting_heading)) == pytest.approx(75.0, abs=1.0)


def test_leaned_heading_filters_leaned_roll_before_square_headroom():
    """Square-pose tie breaking must run only after leaned ROLL_MARGIN_RAD filtering when leaned roll collapses:
    otherwise healthy or partially-clearing leaned j7 headings are dropped for lower-roll or clip-wall headings."""
    pytest.importorskip("pinocchio")
    from tatbot_description import robot_description
    from tatbot_motion.clik import Kinematics

    root = repo_root(None)
    kin = Kinematics(robot_description(root, arms=("xarm",)), "xarm")
    motion = yaml.safe_load((root / "ros/tatbot_motion/config/motion.yaml").read_text())
    standoff_m = float(motion["approach"]["standoff_m"])

    cases = [
        # (page, clear_m, seed, expected_deg, min_leaned_roll_deg)
        (RAND15_CURVED_PAGE, [0.062, 0.112], REST, 240.0, 35.0),
        (RAND16_TILTV4_PAGE, [0.09, 0.134], POSTURE_TARGET, 165.0, 15.0),
    ]
    for page, clear_m, seed, expected_deg, min_roll_deg in cases:
        hx, hy = (0.45 * v for v in clear_m)
        pts = [(0.0, 0.0), (-hx, -hy), (hx, -hy), (-hx, hy), (hx, hy)]
        margins = ready._heading_margins(kin, page, pts, standoff_m, seed, ready.LEAN_RAD)
        for prefer in (None, DIP_ROTATION):
            heading = ready.pen_heading(kin, page, clear_m, standoff_m, seed, prefer=prefer, lean_rad=ready.LEAN_RAD)
            assert heading is not None
            yaw_deg = float(np.degrees(ready.heading_yaw(page, heading)) % 360.0)
            assert yaw_deg == pytest.approx(expected_deg, abs=1.0)
            _, leaned_roll = margins(heading)
            assert np.degrees(leaned_roll) >= min_roll_deg


@pytest.fixture(scope="module")
def _ring_overhead_env():
    """The ring's kinematics, RING_OVERHEAD_M, and a guard on the rig's keep-outs as they stand."""
    pytest.importorskip("pinocchio")
    from tatbot_description import robot_description
    from tatbot_motion import collision
    from tatbot_motion.clik import Kinematics

    root = repo_root(None)
    kin = Kinematics(robot_description(root, arms=("xarm",)), "xarm")
    motion = yaml.safe_load((root / "ros/tatbot_motion/config/motion.yaml").read_text())
    stack = yaml.safe_load((root / "ros/tatbot_bringup/config/stack.yaml").read_text())
    _, keepouts = collision.load_keepouts(root / "config/sim2/rig-scene-obstacles.yaml", inflate=False)
    guard = collision.Guard.from_registrations(root, {"xarm": np.eye(4)}, motion, {"xarm": REST})
    guard.set_keepouts(keepouts)
    return root, kin, motion, stack, RING_OVERHEAD_M, guard


@pytest.mark.parametrize("dz_mm", tuple(range(-5, 6)))
def test_leaned_heading_avoids_overhead_occlusion_on_curved_ring_while_keeping_upright_posture(
    _ring_overhead_env, monkeypatch, dz_mm
):
    """Across all 11 1-mm steps of the dz = -5..+5 mm curved silicone-ring height band,
    ArmExecutor._search_heading forwards overhead_base even when heading_deg is None, moving the selected
    heading out of the overhead-occluding +25..+40 deg sector while keeping upright go_ready posture, full
    >= 35 deg leaned roll along both the first and recorded later go_ready branches, and obstacle clearance."""
    root, kin, motion, stack, overhead_base, guard = _ring_overhead_env
    standoff_m = float(motion["approach"]["standoff_m"])
    clear_m = stack["page"]["clear_m"]
    base_from_world = np.eye(4)
    base_from_world[:3, 3] = overhead_base

    # Dip heading (+37.5 deg in base) sits directly in the overhead occlusion cone.
    dip_37 = np.array(
        [
            [np.cos(np.radians(37.5)), np.sin(np.radians(37.5)), 0.0],
            [np.sin(np.radians(37.5)), -np.cos(np.radians(37.5)), 0.0],
            [0.0, 0.0, -1.0],
        ],
        dtype=float,
    )

    ring_page = CURVED_MOUNT_PAGE.copy()
    ring_page[2, 3] += dz_mm * 1e-3
    overhead_dir = ready._overhead_plane_dir(ring_page, overhead_base)
    assert overhead_dir is not None

    if dz_mm == 0:
        # Without overhead_base, prefer=dip_37 pulls into the overhead-occluding +40 deg sector (align > 0.90).
        occluded = ready.pen_heading(
            kin, ring_page, clear_m, standoff_m, POSTURE_TARGET, prefer=dip_37, lean_rad=ready.LEAN_RAD
        )
        assert occluded is not None
        assert float(occluded[:3, 0] @ overhead_dir) > 0.85

    hx, hy = (0.45 * v for v in clear_m)
    pts = [(0.0, 0.0), (-hx, -hy), (hx, -hy), (-hx, hy), (hx, hy)]

    for dip_pref in (None, dip_37):
        node = FakeNode(np.eye(4))
        node.world = base_from_world.copy()
        io = FakeIO()
        io.q = REST.copy()
        ex = ex_mod.ArmExecutor(node, io, kin, motion, stack, root)
        ex.camera, ex.correction, ex.page_record = ring_page.copy(), np.eye(4), {}
        ex._approach_high = True
        monkeypatch.setattr(ex, "_dip_heading", lambda pref=dip_pref: pref)
        monkeypatch.setattr(ex, "_curved", lambda: True)

        heading, seed = ex._ready_for(ring_page, "p")
        assert np.allclose(seed, POSTURE_TARGET)
        assert float(heading[:3, 0] @ overhead_dir) <= ready.OVERHEAD_CLEAR_DOT, f"dz={dz_mm:+d}mm"

        yaw_base_deg = float(np.degrees(np.arctan2(heading[1, 0], heading[0, 0])))
        assert not (20.0 <= yaw_base_deg <= 45.0), f"dz={dz_mm:+d}mm stayed in occluded sector ({yaw_base_deg:+.1f} deg)"

        ex.go_ready()
        q60 = io.measured()
        q_ref = np.asarray(ex.page_record["ready"]["q"], float)
        assert np.allclose(ex._ready_seed(), q_ref)
        q10 = ready.solve_ik_seeded(
            kin, geometry.tool_down_pose(ring_page, [0.0, 0.0], standoff_m, heading), q60
        )
        assert np.allclose(q_ref, q10, atol=1e-6)
        elbow_z_mm = float(kin.frame(q60, kin.joint_names[kin.arm_model.of_roles("elbow")[-1]])[2, 3]) * 1e3
        assert abs(float(q60[0])) <= 0.60
        assert float(q60[1]) >= 0.40
        assert elbow_z_mm >= 400.0

        # Full ROLL_MARGIN_RAD (35 deg) and PREFER_MARGIN_RAD preserved on BOTH first and later go_ready branches.
        for label, branch_seed in (("first", seed), ("later", ex._ready_seed())):
            branch_all, branch_j7, _, _ = ready._ready_branch_margins(
                kin, ring_page, pts, standoff_m, branch_seed, ready.LEAN_RAD, heading
            )
            assert branch_all >= ready.PREFER_MARGIN_RAD, f"dz={dz_mm:+d}mm {label} all={branch_all:.3f}"
            assert branch_j7 >= ready.ROLL_MARGIN_RAD, (
                f"dz={dz_mm:+d}mm {label} j7={np.degrees(branch_j7):.1f}deg"
            )

        assert guard.refusal("xarm", q60[None, :]) is None
        assert guard.refusal("xarm", q10[None, :]) is None
        traj = transit.tucked_move(kin, motion, REST, q60, 100.0, arm="xarm")
        assert guard.refusal("xarm", traj.q) is None


def test_go_ready_high_seeds_recorded_standoff_reference_from_reached_posture_with_fallback(tmp_path, monkeypatch):
    """go_ready(high=True) solves the recorded standoff reference q_ref from the reached READY_HIGH_M posture
    (falling back to the initial seed only if that IK fails), and _ready_seed() returns it afterwards."""
    ex_fake, _, _, _ = _ready_executor(tmp_path, monkeypatch, high_q3=0.0)
    ex_fake._approach_high = True
    seen_seeds = []
    real_seeded = ready.solve_ik_seeded

    def spy_seeded(kin_arg, target, q_seed):
        seen_seeds.append((float(target[2, 3]), np.asarray(q_seed, float).copy()))
        return real_seeded(kin_arg, target, q_seed)

    monkeypatch.setattr(ready, "solve_ik_seeded", spy_seeded)
    ex_fake.go_ready()
    # Last solve is the standoff q_ref: it must be seeded from reached q_high (z=READY_HIGH_M), not POSTURE_TARGET.
    assert seen_seeds[-1][0] == pytest.approx(float(MOTION["approach"]["standoff_m"]))
    assert np.allclose(seen_seeds[-1][1], ex_fake.io.measured())
    assert np.allclose(ex_fake._ready_seed(), ex_fake.page_record["ready"]["q"])

    # Fallback path: if solve_ik_seeded(standoff, reached) raises ValueError, go_ready falls back to initial seed.
    ex_fb, _, _, _ = _ready_executor(tmp_path, monkeypatch, high_q3=0.0)
    ex_fb._approach_high = True
    fallback_seeds = []

    def fail_reached(kin_arg, target, q_seed):
        q_seed = np.asarray(q_seed, float).copy()
        fallback_seeds.append((float(target[2, 3]), q_seed))
        if np.isclose(target[2, 3], float(MOTION["approach"]["standoff_m"])) and np.allclose(q_seed, ex_fb.io.measured()):
            raise ValueError("reached seed stalled")
        return real_seeded(kin_arg, target, q_seed)

    monkeypatch.setattr(ready, "solve_ik_seeded", fail_reached)
    ex_fb.go_ready()
    assert np.allclose(fallback_seeds[-2][1], ex_fb.io.measured())
    assert np.allclose(fallback_seeds[-1][1], POSTURE_TARGET)
    assert np.allclose(ex_fb._ready_seed()[:4], [0.0, 0.0, 0.010, 1.0])


def test_go_ready_high_keeps_later_ready_moves_on_35_deg_branch_on_curved_ring(_ring_overhead_env, monkeypatch):
    """On CURVED_MOUNT_PAGE with overhead-clear heading, go_ready(high=True) records q_ref along the reached
    READY_HIGH_M branch so every later go_ready re-enters the same continuous branch and keeps >= 35 deg roll."""
    root, kin, motion, stack, overhead_base, _ = _ring_overhead_env
    standoff_m = float(motion["approach"]["standoff_m"])
    clear_m = stack["page"]["clear_m"]
    hx, hy = (0.45 * v for v in clear_m)
    pts = [(0.0, 0.0), (-hx, -hy), (hx, -hy), (-hx, hy), (hx, hy)]
    dip_37 = np.array(
        [
            [np.cos(np.radians(37.5)), np.sin(np.radians(37.5)), 0.0],
            [np.sin(np.radians(37.5)), -np.cos(np.radians(37.5)), 0.0],
            [0.0, 0.0, -1.0],
        ],
        dtype=float,
    )
    node = FakeNode(np.eye(4))
    node.world = np.eye(4)
    node.world[:3, 3] = overhead_base
    io = FakeIO()
    io.q = REST.copy()
    ex = ex_mod.ArmExecutor(node, io, kin, motion, stack, root)
    ex.camera, ex.correction, ex.page_record = CURVED_MOUNT_PAGE.copy(), np.eye(4), {}
    ex._approach_high = True
    monkeypatch.setattr(ex, "_dip_heading", lambda: dip_37)
    monkeypatch.setattr(ex, "_curved", lambda: True)

    heading, _ = ex._ready_for(CURVED_MOUNT_PAGE, "p")
    ex.go_ready()
    q60_first = io.measured().copy()
    q_ref = ex._ready_seed()
    q_ref_direct = ready.solve_ik_seeded(
        kin, geometry.tool_down_pose(CURVED_MOUNT_PAGE, [0.0, 0.0], standoff_m, heading), POSTURE_TARGET
    )
    # Confirm direct seeding from posture.target would have dropped below 35 deg, while recorded q_ref clears it.
    _, direct_roll, _, _ = ready._ready_branch_margins(
        kin, CURVED_MOUNT_PAGE, pts, standoff_m, q_ref_direct, ready.LEAN_RAD, heading
    )
    later_all, later_roll, _, _ = ready._ready_branch_margins(
        kin, CURVED_MOUNT_PAGE, pts, standoff_m, q_ref, ready.LEAN_RAD, heading
    )
    assert direct_roll < ready.ROLL_MARGIN_RAD
    assert later_all >= ready.PREFER_MARGIN_RAD
    assert later_roll >= ready.ROLL_MARGIN_RAD

    # Second go_ready (from recorded q_ref) stays on the same continuous branch with no branch-mismatch warning.
    io.q = REST.copy()
    ex.go_ready()
    q60_second = io.measured().copy()
    assert float(np.max(np.abs(q60_second - q60_first))) < 0.05
    assert not any("another IK branch" in text for _, _, text in node.events)


# Post-tilt (8 deg) curved half-v5 fitted pages (8-marker without tag 257 and 9-marker with tag 257) where 45 deg
# (least/roll ~0.162 rad, overhead alignment ~0.22) and 135 deg (~0.167/0.160 rad, overhead alignment ~0.98) tie
# within HEADING_TIE_RAD below both ROLL_MARGIN_RAD and PREFER_MARGIN_RAD.
HALF_V5_TILT_8_PAGE = np.array(
    [
        [-0.00021649349228791147, 0.9903087342592318, -0.1388832746605818, 0.39984208451258696],
        [-0.9999818116098415, 0.0006227139197109222, 0.005999056331948695, -7.336242166935958e-05],
        [0.00602740243118812, 0.13888204735405155, 0.9902905873240841, -0.0162429557797856],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=float,
)
HALF_V5_TILT_9_PAGE = np.array(
    [
        [0.0004228069240061185, 0.9900836164851178, -0.14047865888474287, 0.39987919622295864],
        [-0.9999965036670494, 0.0007853102991968458, 0.0025250626548960005, -7.2479565292073e-05],
        [0.0026103425028505007, 0.1404771001106049, 0.9900804868577769, -0.01631001617908789],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=float,
)


def test_leaned_heading_stays_overhead_clear_on_tilted_half_v5_for_both_8_and_9_marker_fits(_ring_overhead_env):
    """On tilted curved half-v5, both 8-marker and 9-marker fits select the overhead-clear 45 deg heading
    (alignment ~0.22 <= OVERHEAD_CLEAR_DOT) instead of flipping to the overhead-occluding 135 deg heading
    (alignment ~0.98) on a 5 mrad roll tie-break, while keeping upright posture and healthy square roll."""
    import json

    root, kin, motion, _, _, _ = _ring_overhead_env
    # Intentionally read overhead_base from overhead-registration.json (the calibrated D555 registration used
    # on half-v5) rather than _ring_overhead_env's ring camera (RING_OVERHEAD_M).
    reg = json.loads((root / "config/sim2/overhead-registration.json").read_text())
    overhead_base = np.linalg.inv(np.asarray(reg["world_from_arm_base"], float))[:3, 3]
    standoff_m = float(motion["approach"]["standoff_m"])
    clear_m = [0.09, 0.134]
    roll = kin.arm_model.wrist[-1]

    # Without overhead_base, the 8-marker fit prefers 135 deg by 5 mrad of leaned roll.
    no_oh = ready.pen_heading(
        kin, HALF_V5_TILT_8_PAGE, clear_m, standoff_m, POSTURE_TARGET, prefer=None, lean_rad=ready.LEAN_RAD
    )
    assert np.degrees(ready.heading_yaw(HALF_V5_TILT_8_PAGE, no_oh)) == pytest.approx(135.0, abs=1.0)

    for label, page in (("8-marker", HALF_V5_TILT_8_PAGE), ("9-marker", HALF_V5_TILT_9_PAGE)):
        heading = ready.pen_heading(
            kin, page, clear_m, standoff_m, POSTURE_TARGET, prefer=None, lean_rad=ready.LEAN_RAD,
            overhead_base=overhead_base,
        )
        assert heading is not None, label
        assert np.degrees(ready.heading_yaw(page, heading)) == pytest.approx(45.0, abs=1.0), label
        overhead_dir = ready._overhead_plane_dir(page, overhead_base)
        assert overhead_dir is not None
        assert float(heading[:3, 0] @ overhead_dir) <= ready.OVERHEAD_CLEAR_DOT, label

        q60 = ready.solve_ik_seeded(
            kin, geometry.tool_down_pose(page, [0.0, 0.0], ex_mod.ArmExecutor.READY_HIGH_M, heading), POSTURE_TARGET
        )
        q10 = ready.solve_ik_seeded(
            kin, geometry.tool_down_pose(page, [0.0, 0.0], standoff_m, heading), q60
        )
        assert abs(float(q60[0])) < 0.5
        for q in (q60, q10):
            j7_margin = float(min(q[roll] - kin.lower[roll], kin.upper[roll] - q[roll]))
            assert j7_margin >= ready.ROLL_MARGIN_RAD, label


def test_solve_ik_native_returns_writable_array():
    """Native pybind11 Eigen views are read-only; solve_ik and solve_ik_5dof must return writable copies."""
    q_ro = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7], dtype=float)
    q_ro.setflags(write=False)
    res = SimpleNamespace(ok=True, q=q_ro, err_m=0.0, err_rad=0.0)
    kin = SimpleNamespace(
        arm_model=XARM,
        _native=SimpleNamespace(
            solve_ik=lambda *a: res,
            solve_ik_5dof=lambda *a: res,
        ),
    )
    q6 = ready.solve_ik(kin, np.eye(4), REST)
    q5 = ready.solve_ik_5dof(kin, np.eye(4), REST)
    for q in (q6, q5):
        assert q.flags.writeable
        q[0] = -0.25
        assert q[0] == pytest.approx(-0.25)
    assert q_ro[0] == pytest.approx(0.1)
