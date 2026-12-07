"""The D555 registration's holds, solve and bundle, without the stack or a camera: holds point the tool down over
the table; tag sightings synthesised from forward kinematics and a known camera give that camera back, with a
bad sighting dropped; a hold the arm did not reach is named, and holds repeating one pose count as one view; a
bundle is reused only while it still describes the camera."""
from __future__ import annotations

import json
import re

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from tatbot_calib import register  # noqa: E402


def test_holds_point_the_tool_down_over_the_table_in_a_grid():
    poses = register.hold_poses((0.30, 0.0), 0.003, heading_deg=-90.0, spread_m=0.07, heights_m=(0.12, 0.17))
    assert len(poses) == 27
    # the first attitude is the arm's own heading: the tool's x axis along base -y for a heading of -90 deg
    assert np.allclose(poses[0][:3, 0], [0.0, -1.0, 0.0], atol=1e-12)
    for pose in poses:
        assert np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1e-12)
        assert pose[2, 2] < -np.cos(np.radians(25.0))            # the tool's axis within 25 deg of straight down
        assert round(pose[2, 3] - 0.003, 6) in (0.12, 0.17)
        assert abs(pose[0, 3] - 0.30) <= 0.07 + 1e-9 and abs(pose[1, 3]) <= 0.07 + 1e-9
    # consecutive grid points are neighbours: the serpentine never jumps across the grid
    points = [tuple(np.round(p[:2, 3], 3)) for p in poses[::3]]
    assert all(np.linalg.norm(np.subtract(a, b)) <= 0.07 + 1e-6 for a, b in zip(points, points[1:], strict=False))


def _synthetic(kin, arm, camera_from_base, k, dist, rng, holds=16, one_pose=False):
    from fiducials import tag_model_corners

    sightings = []
    q = np.zeros(7)
    for hold in range(holds):
        if hold == 0 or not one_pose:
            q = np.zeros(7)
            q[:6] = rng.uniform(-0.4, 0.4, 6)
        for tag in (5, 30, 4):
            points = register.corner_points(kin, arm, q, tag, 0.046)
            pixels = register._project(camera_from_base, points, k, dist) + rng.normal(0.0, 0.3, (4, 2))
            sightings.append({"hold": hold, "tag": tag, "points": points, "pixels": pixels, "tcp": kin.fk(q)})
    assert tag_model_corners(0.047).shape == (4, 3)
    return sightings


K = np.array([[322.2, 0.0, 323.4], [0.0, 321.7, 181.4], [0.0, 0.0, 1.0]])
DIST = np.array([-0.0527, 0.057, -0.0008, -0.0001, -0.0179])


def _kin():
    from tatbot_description import robot_description
    from tatbot_motion import Kinematics

    register._lib(register.Path(__file__).resolve().parents[3])
    return Kinematics(robot_description(None, arms=("xarm",)), "xarm")


def _camera():
    camera_from_base = np.eye(4)
    camera_from_base[:3, :3] = cv2.Rodrigues(np.array([2.6, 0.3, -0.2]))[0]
    camera_from_base[:3, 3] = [0.05, 0.10, 0.75]
    return camera_from_base


def test_the_solve_gives_back_a_known_camera_and_drops_a_bad_sighting():
    kin, rng, camera_from_base, k, dist = _kin(), np.random.default_rng(7), _camera(), K, DIST
    sightings = _synthetic(kin, "xarm", camera_from_base, k, dist, rng)
    sightings[5] = dict(sightings[5], pixels=sightings[5]["pixels"] + 25.0)   # one tag misread
    solved, kept = register.solve(sightings, k, dist)
    assert len(kept) == len(sightings) - 1 and all(s is not sightings[5] for s in kept)
    assert np.linalg.norm(solved[:3, 3] - camera_from_base[:3, 3]) < 0.002
    assert register._angle_deg(solved, camera_from_base) < 0.1
    out = register.hold_out(kept, solved, k, dist)
    assert out["views"] == 16 and out["max_mm"] < 2.0


def test_a_hold_the_arm_did_not_reach_is_named():
    """The measured tool within half a centimetre and two degrees of the hold is there; the arm left at rest by a
    move that succeeded is not (2026-09-29: 57-111 mm and 29-70 deg away, every hold of two runs)."""
    kin = _kin()
    rest = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 1.5708, 0.0])
    q = np.array([0.2, 0.9, 0.8, -0.8, 0.1, 1.2, 0.0])
    hold = kin.fk(q)
    assert register.off_hold(kin, q, hold) is None
    nudged = hold.copy()
    nudged[:3, 3] += [0.001, -0.001, 0.0]
    assert register.off_hold(kin, q, nudged) is None
    assert "mm" in register.off_hold(kin, rest, hold)
    turned = hold.copy()
    turned[:3, :3] = hold[:3, :3] @ cv2.Rodrigues(np.array([0.0, 0.0, np.radians(3.0)]))[0]
    assert "3.0 deg" in register.off_hold(kin, q, turned)


def _bundle():
    optics = {"intrinsics": {"fx": K[0, 0], "fy": K[1, 1], "cx": K[0, 2], "cy": K[1, 2]},
              "distortion": {"coefficients": DIST.tolist()}}
    return {"bundle_id": "synthetic", "cameras": {register.COLOR: optics}}


def test_holds_that_repeat_one_pose_are_one_view_and_refused():
    """Twenty-seven holds that all saw the arm at one pose fit that view as closely as any, and leaving a hold out
    moves nothing: they count as one view, and the gates refuse it. Holds at random joints pass."""
    from fiducials import load_inventory

    kin, rng, camera_from_base = _kin(), np.random.default_rng(3), _camera()
    target = load_inventory(register.Path(__file__).resolve().parents[3] / "config" / "fiducials.json").target("xarm_cube")
    stuck = register.fit("xarm", _bundle(), True, _synthetic(kin, "xarm", camera_from_base, K, DIST, rng, holds=27,
                                                              one_pose=True), target)
    assert stuck["fit"]["holds"] == 27 and stuck["fit"]["poses"] == 1 and stuck["fit"]["median_px"] < 1.0
    assert stuck["hold_out"]["max_mm"] is None
    assert any("27 holds at 1 distinct poses" in why for why in stuck["refused"])
    moving = register.fit("xarm", _bundle(), True, _synthetic(kin, "xarm", camera_from_base, K, DIST, rng, holds=20),
                          target)
    assert moving["fit"]["poses"] >= register.MIN_HOLDS and moving["refused"] == []
    assert register.pose_views([np.eye(4), np.eye(4)]) == [0, 0]


def _metadata(coefficients=(-0.0527, 0.057, -0.0008, -0.0001, -0.0179), serial="000000000000"):
    intrinsics = {"schema": "tatbot.camera-intrinsics/1", "width": 640, "height": 360, "fx": 322.2, "fy": 321.7,
                  "ppx": 323.4, "ppy": 181.4, "distortion_model": "BrownConrady",
                  "distortion_coefficients": list(coefficients)}
    return {"profile": {"stream": "color", "width": 640, "height": 360, "fps_num": 30, "fps_den": 1, "format": "yuyv"},
            "attributes": {"intrinsics": json.dumps(intrinsics), "device_serial": serial}}


def test_a_bundle_is_drafted_at_identity_and_reused_only_for_the_same_camera():
    draft = register.draft_bundle(_metadata(), None)
    assert draft["world_frame"] == register.WORLD_FRAME and draft["bundle_id"] == ""
    color, depth = draft["cameras"][register.COLOR], draft["cameras"][register.DEPTH]
    assert color["world_from_camera"] == depth["world_from_camera"]
    assert color["world_from_camera"]["rotation"] == [1.0, 0, 0, 0, 1.0, 0, 0, 0, 1.0]
    assert depth["profile"]["format"] == "z16" and color["intrinsics"] == depth["intrinsics"]
    assert color["distortion"]["model"] == "brown_conrady"
    installed = dict(draft, bundle_id="abc")
    # a warmer camera reports another focal length: the same camera, the bundle stands
    warmer = register.draft_bundle(json.loads(json.dumps(_metadata())), None)
    warmer["cameras"][register.COLOR]["intrinsics"]["fx"] = 323.2
    assert register.reusable(installed, warmer)
    assert not register.reusable(installed, register.draft_bundle(_metadata(coefficients=(0, 0, 0, 0, 0)), None))
    assert not register.reusable(installed, register.draft_bundle(_metadata(serial="other"), None))
    assert not register.reusable(dict(installed, world_frame="camera2_optical"), draft)


def test_a_bundle_binds_the_stream_the_owner_opens_not_the_bus_encoding():
    """A capture over the bus relabels colour rgb8 (it travels as JPEG) and keeps the camera's own format in
    bus_source_format; a bundle drafted from it must name the owner's yuyv, or the owner refuses it at start."""
    metadata = _metadata()
    metadata["profile"]["format"] = "rgb8"
    metadata["attributes"]["bus_source_format"] = "yuyv"
    draft = register.draft_bundle(metadata, None)
    assert draft["cameras"][register.COLOR]["profile"]["format"] == "yuyv"
    assert draft["cameras"][register.DEPTH]["profile"]["format"] == "z16"
    assert register.draft_bundle(_metadata(), None)["cameras"][register.COLOR]["profile"]["format"] == "yuyv"


def test_gates_refuse_thin_or_unsteady_fits():
    report = {"fit": {"holds": 20, "poses": 20, "median_px": 0.6, "p95_px": 1.8},
              "per_tag": {"2": {"poses": 9}, "3": {"poses": 2}}, "hold_out": {"max_mm": 1.2, "max_deg": 0.1}}
    assert register.gates(report) == ["tags ['3'] were each seen at fewer than 3 distinct poses"]
    report["per_tag"]["3"]["poses"] = 5
    assert register.gates(report) == []
    report["hold_out"]["max_mm"] = 9.0
    assert "one view moves" in register.gates(report)[0]
    report["hold_out"]["max_mm"], report["fit"]["poses"] = 1.2, 4
    assert register.gates(report) == ["20 holds at 4 distinct poses saw tags (need 12 poses, 3 cm or 15 deg apart)"]


def _target():
    from fiducials import load_inventory

    return load_inventory(register.Path(__file__).resolve().parents[3] / "config" / "fiducials.json").target("xarm_cube")


def _overhead(at=(0.40, 0.0, 0.75)):
    """camera <- base for a camera straight over `at` looking down."""
    base_from_camera = np.eye(4)
    base_from_camera[:3, :3] = np.diag([1.0, -1.0, -1.0])
    base_from_camera[:3, 3] = at
    return np.linalg.inv(base_from_camera)


def test_the_chooser_takes_holds_that_separate_the_chain_over_a_cluster():
    kin, rng = _kin(), np.random.default_rng(2)

    prior = {"k": K, "dist": DIST, "camera_from_base": _overhead()}
    clustered = [np.r_[0.1, 0.6, 0.6, -1.0, 0.0, 1.5, 0.0] + np.r_[rng.normal(0, 0.03, 6), 0.0] for _ in range(20)]
    wide = [np.r_[0.1, 0.6, 0.6, -1.0, 0.0, 1.5, 0.0] + np.r_[rng.uniform(-0.4, 0.4, 6), 0.0] for _ in range(20)]
    candidates = [(kin.fk(q), q, [5, 30, 4]) for q in clustered + wide]
    jacobians = {}
    chosen = register.choose_holds(kin, "xarm", prior, _target(), candidates, 8, jacobians)
    assert len(chosen) == 8 and sum(i >= len(clustered) for i in chosen) >= 5
    assert all(i in jacobians for i in chosen)
    for a in chosen:   # no two chosen holds are one view
        for b in chosen:
            pa, pb = candidates[a][0], candidates[b][0]
            assert a == b or (np.linalg.norm(pa[:3, 3] - pb[:3, 3]) >= register.DISTINCT_M
                              or register._angle_deg(pa, pb) >= register.DISTINCT_DEG)


def test_a_hold_is_upright_only_near_its_pen_down_joints_and_clear_of_the_arm_itself():
    from tatbot_session import ready

    kin = _kin()
    pose = register.hold_poses((0.40, 0.0), -0.04, heading_deg=register.rest_heading_deg(kin))[0]
    posture = register.Posture(kin, ready, -0.04)
    q = posture.reference(pose)
    assert q is not None
    pose = kin.fk(q)   # the pen-down heading over this point is free
    assert posture.ok(pose, q)
    twisted = q.copy()
    twisted[4] += 1.0                                   # the wrist turned 57 deg off its pen-down joints
    assert not posture.ok(pose, twisted)
    assert not register.Posture(kin, ready, -0.04, self_gap=lambda q: 0.005).ok(pose, q)   # 5 mm off itself


def test_planned_holds_stay_upright_solved_from_the_hold_before_each():
    from tatbot_session import ready

    kin, target = _kin(), _target()
    prior = {"k": K, "dist": DIST, "camera_from_base": _overhead(), "size": (640, 360)}
    posture = register.Posture(kin, ready, -0.04)
    poses, sigma = register.planned_poses(kin, "xarm", prior, target, (0.40, 0.0), -0.04,
                                          heading_deg=register.rest_heading_deg(kin), spread_m=0.06,
                                          heights_m=(0.15,), count=8, ready=ready, posture=posture)
    assert len(poses) >= 6 and not sigma["dq_mrad"]
    q = np.array(kin.arm_model.rest)
    for pose in poses:
        q = ready.solve_ik_seeded(kin, pose, q)
        assert posture.ok(pose, q)
        assert register.off_hold(kin, q, pose) is None


def test_an_arm_with_no_registration_plans_holds_clear_of_itself_upright_over_its_own_cube(tmp_path, monkeypatch):
    """The xArm's first registration: no registration places it, and the installed stack.yaml drove another arm, yet
    its holds are checked against its own bodies and its cube's tags (5, 30, 4) stand over its tool mount."""
    from types import SimpleNamespace

    from fiducials import load_inventory
    from tatbot_description import robot_description
    from tatbot_motion import Kinematics
    from tatbot_session import ready

    repo = register.Path(__file__).resolve().parents[3]
    register._lib(repo)
    kin = Kinematics(robot_description(None, arms=("xarm",)), "xarm")
    guard = register.self_guard(repo, kin)
    target = load_inventory(repo / "config" / "fiducials.json").target(register.TARGETS["xarm"])
    posture = register.Posture(kin, ready, -0.04, lambda q: guard.self_gap("xarm", q))
    assert sorted(posture.cube) == sorted(f"xarm/wrist_tag{tag}" for tag in target.ids)
    args = SimpleNamespace(arm="xarm", prior=None, dry_run=True, max_holds=None, spread=0.07, heights=(0.12, 0.17))
    run = SimpleNamespace(dir=tmp_path, update=lambda **fields: None)
    kept = []
    monkeypatch.setattr(register, "plan_only", lambda kin, poses, ready, posture=None: kept.extend(poses))
    assert register._main(args, run, repo, kin, np.eye(4), target, None, ready, None, (0.40, 0.0), -0.04) == 0
    assert len(set(register.pose_views(kept))) >= register.MIN_HOLDS
    q = posture.rest
    for pose in kept:
        q = ready.solve_ik_seeded(kin, pose, q)
        assert guard.self_gap("xarm", q) >= posture.inspect.VIEW_SELF_MARGIN_M
        assert posture.ok(pose, q)


def test_register_keeps_the_rigs_keepouts_as_a_real_stack_does(tmp_path):
    """The installed stack.yaml says mock, but a registration drives the rig's arm, whose real stack refuses every way
    into the rig's keep-outs: register plans with the same ones (collision.keepouts_spec on hardware real) and the
    table they measured. stack.yaml `keepouts` still decides, none included; a spec in another arm's base raises."""
    import yaml
    from tatbot_calib import cli

    repo = register.Path(__file__).resolve().parents[3]
    stack = cli._stack(repo)
    assert stack["hardware"] == "mock" and "keepouts" not in stack
    parts, table, text = register.workspace_keepouts(repo, stack, "xarm")
    spec = yaml.safe_load((repo / "config/sim2/rig-scene-obstacles.yaml").read_text())
    assert len(parts) == len(spec["obstacles"]) == 17 and text == "17 workspace keep-outs (rig-scene-obstacles.yaml)"
    assert "overhead_light_touchscreen_env" in {part[0] for part in parts}
    assert table == spec["table_top_z_m"] < stack["page"]["fixed"]["xarm"]["xyz"][2]
    assert register.workspace_keepouts(repo, {**stack, "keepouts": None}, "xarm")[:2] == ([], None)
    other = tmp_path / "other.yaml"
    other.write_text(yaml.safe_dump({**spec, "frame": "left/base_link"}))
    with pytest.raises(ValueError, match="left arm's base, not the xarm arm's"):
        register.workspace_keepouts(repo, {**stack, "keepouts": str(other)}, "xarm")


def test_the_holds_stand_over_the_table_the_keepouts_measured_not_the_fixed_pages_air():
    assert register.default_table_z(None, -0.207, 0.150) == -0.207
    assert register.default_table_z(0.0, -0.207, 0.150) == 0.0     # --table-z 0.0 is a table height, not unset
    assert register.default_table_z(None, None, 0.150) == 0.150    # no keep-outs (a mock's): the fixed page's


def test_a_hold_is_upright_only_past_the_keepout_clearance_by_the_view_margin():
    from tatbot_motion.collision import Gap
    from tatbot_session import ready

    kin = _kin()
    posture = register.Posture(kin, ready, -0.04)
    q = posture.reference(register.hold_poses((0.40, 0.0), -0.04, heading_deg=register.rest_heading_deg(kin))[0])
    pose = kin.fk(q)
    margin = posture.inspect.VIEW_SELF_MARGIN_M
    for gap, ok in ((margin, True), (margin - 0.001, False), (-0.005, False), (float("inf"), True)):
        clear = register.Posture(kin, ready, -0.04, keepout_gap=lambda q, gap=gap: Gap(gap, "xarm/link5", "light"))
        assert clear.ok(pose, q) is ok


def _default_grid_dry_run(tmp_path, capsys, table_z, keepouts):
    from types import SimpleNamespace

    from tatbot_session import ready

    repo = register.Path(__file__).resolve().parents[3]
    kin = _kin()
    args = SimpleNamespace(arm="xarm", prior=None, dry_run=True, max_holds=None, spread=0.07, heights=(0.12, 0.17))
    run = SimpleNamespace(dir=tmp_path, update=lambda **fields: None)
    code = register._main(args, run, repo, kin, np.eye(4), _target(), None, ready, None, (0.40, 0.0), table_z,
                          keepouts=keepouts)
    out = capsys.readouterr().out
    return code, out, [float(m) for m in PAST.findall(out)]


PAST = re.compile(r"^hold \d+ xyz .* reach ok, joint margin [-\d.]+ rad, (-?[\d.]+) mm past the keep-out "
                                r"clearance", re.M)


def test_the_default_grid_stands_over_the_rigs_table_clear_of_every_keepout(tmp_path, capsys):
    """`ros register` with no arguments: the grid about the fixed page's centre at the default heights, over the
    table the keep-outs measured. Each hold it keeps stands the view margin past the guard's clearance from every
    keep-out, the tool included, and enough of them for the fit's gate. Over the fixed page's 150 mm of air the same
    grid went into the light's envelope, where the keep-outs now drop those holds."""
    pytest.importorskip("coal")
    from tatbot_calib import cli
    from tatbot_session import inspect, ready

    repo = register.Path(__file__).resolve().parents[3]
    stack = cli._stack(repo)
    keepouts = register.workspace_keepouts(repo, stack, "xarm")
    table = register.default_table_z(None, keepouts[1], stack["page"]["fixed"]["xarm"]["xyz"][2])
    code, out, past = _default_grid_dry_run(tmp_path, capsys, table, keepouts)
    assert code == 0 and "17 workspace keep-outs (rig-scene-obstacles.yaml)" in out
    holds = [line for line in out.splitlines() if line.startswith("hold ")]
    assert len(past) == len(holds) >= register.MIN_HOLDS, out
    assert min(past) >= inspect.VIEW_SELF_MARGIN_M * 1000.0 - 0.05, out

    # the fixed page's air: without the keep-outs the grid's high holds go into the light's envelope ...
    kin = _kin()
    guard = register.self_guard(repo, kin)
    clearance = register.Clearance(guard, "xarm", keepouts[0])
    blind = register.Posture(kin, ready, 0.150, lambda q: guard.self_gap("xarm", q))
    grid = register.hold_poses((0.40, 0.0), 0.150, heading_deg=register.rest_heading_deg(kin))
    q, into = blind.rest, []
    for pose in register.upright_grid(grid, blind, blind.rest):
        q = ready.solve_ik_seeded(kin, pose, q)
        gap = clearance.keepout_gap(q)
        into += [gap.body_b] if gap.distance_m < 0.0 else []
    assert into and set(into) == {"overhead_light_touchscreen_env"}
    # ... and with them every hold register keeps there stands clear of it
    code, out, past = _default_grid_dry_run(tmp_path, capsys, 0.150, keepouts)
    assert min(past, default=float("inf")) >= inspect.VIEW_SELF_MARGIN_M * 1000.0 - 0.05, out


@pytest.mark.parametrize("center, expected_holds", [((0.24, 0.12), 6), ((0.24, 0.18), 0)])
def test_fixed_grid_refuses_before_motion_when_fewer_than_min_holds_qualify(
        tmp_path, monkeypatch, capsys, center, expected_holds):
    """When upright_grid leaves fewer than MIN_HOLDS distinct poses, _main refuses (exit 3) before dry-run or motion."""
    from types import SimpleNamespace

    from tatbot_description import robot_description
    from tatbot_motion import Kinematics
    from tatbot_session import ready

    repo = register.Path(__file__).resolve().parents[3]
    kin = Kinematics(robot_description(None, arms=("xarm",)), "xarm")
    target = SimpleNamespace(ids=[5, 30, 4], edge_m=0.046)
    monkeypatch.setattr(register, "plan_only", lambda *a, **k: pytest.fail("dry-run accepted a sub-minimum grid"))
    monkeypatch.setattr(register, "capture_holds", lambda *a, **k: pytest.fail("moved arm on a sub-minimum grid"))
    for dry_run in (True, False):
        meta = {}
        args = SimpleNamespace(arm="xarm", prior=None, dry_run=dry_run, max_holds=None, spread=0.07, heights=(0.12, 0.17))
        run = SimpleNamespace(dir=tmp_path, update=meta.update)
        rig = None if dry_run else SimpleNamespace(joints=lambda: np.array(kin.arm_model.rest, float))
        assert register._main(args, run, repo, kin, np.eye(4), target, None, ready, rig, center, -0.04) == 3
        assert meta == {"holds": expected_holds, "hold_plan": "grid"}
        summary = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
        assert summary["ok"] is False and f"need {register.MIN_HOLDS}" in summary["why"][0]


def test_rest_prior_returns_none_when_solve_rejects_sightings(monkeypatch):
    """When sightings at rest fail solve() (e.g. outlier pruning leaves fewer than 3), rest_prior must return None so
    register falls back to the fixed grid instead of crashing."""
    from types import SimpleNamespace

    from tatbot_bridge import capture

    closed = []

    class FakeCamera:
        def __init__(self, repo):
            pass

        def capture(self, stamp_ns):
            return {"image": np.zeros((360, 640, 3), np.uint8), "stamp_ns": stamp_ns,
                    "metadata": _metadata()}

        def close(self):
            closed.append(True)

    monkeypatch.setattr(capture, "Camera", FakeCamera)
    monkeypatch.setattr(register, "corner_points", lambda kin, arm, q, tag_id, edge_m: np.zeros((4, 3)))
    monkeypatch.setattr(register, "solve",
                        lambda sightings, k, dist: (_ for _ in ()).throw(RuntimeError("2 tag sightings are too few")))
    detector = SimpleNamespace(detect=lambda *a: [SimpleNamespace(tag_id=5, corners_px=np.zeros((4, 2)))])
    rig = SimpleNamespace(joints=lambda: np.zeros(7))
    target = SimpleNamespace(edge_m=0.046)
    assert register.rest_prior("xarm", register.Path("."), None, target, detector, rig) is None
    assert closed == [True]


def test_rejected_rest_fit_is_recorded_and_the_grid_still_has_to_pass_its_own_fit(tmp_path, monkeypatch, capsys):
    import sys
    from types import SimpleNamespace

    import tatbot_description
    import tatbot_motion
    from fiducials import tag_model_corners
    from fiducials.detector import FiducialDetector
    from tatbot_bridge import capture
    from tatbot_calib import program

    # Three sightings across five stationary frames. Two agree, one has a corner shifted five pixels.
    corners = tag_model_corners(0.046)
    tags = {5: corners, 30: corners + [0.070, 0.0, 0.020]}
    pose = np.eye(4)
    pose[:3, 3] = [0.05, 0.10, 0.75]
    sightings = [{"tag": tag, "hold": i, "points": tags[tag], "tcp": np.eye(4),
                  "pixels": register._project(pose, tags[tag], K, np.zeros(5))} for i, tag in enumerate([5, 30, 30])]
    sightings[-1]["pixels"][0, 0] += 5.0
    detections = iter([[SimpleNamespace(tag_id=s["tag"], corners_px=s["pixels"])] for s in sightings] + [[], []])
    shot = {"metadata": _metadata(np.zeros(5).tolist()), "image": None, "stamp_ns": 1}
    events = []
    camera = SimpleNamespace(capture=lambda stamp: shot, close=lambda: events.append("rest camera closed"))
    monkeypatch.setattr(capture, "Camera", lambda repo: camera)
    monkeypatch.setattr(FiducialDetector, "from_inventory", lambda *a, **k: SimpleNamespace(detect=lambda *a: next(detections)))
    monkeypatch.setattr(register, "corner_points", lambda kin, arm, q, tag, edge: tags[tag])
    kin = SimpleNamespace(n=7, arm_model=SimpleNamespace(rest=np.zeros(7)), fk=lambda q: np.eye(4),
                          frame=lambda q, name: np.eye(4))
    monkeypatch.setattr(tatbot_description, "robot_description", lambda *a, **k: "")
    monkeypatch.setattr(tatbot_motion, "Kinematics", lambda *a: kin)
    # All 27 grid endpoints qualify in this test of the two independent camera fits.
    monkeypatch.setattr(register, "self_guard", lambda *a: None)
    monkeypatch.setattr(register, "Posture", lambda *a: SimpleNamespace(solve=lambda pose, seed: seed))
    monkeypatch.setattr(program, "Rig", lambda arm: SimpleNamespace(joints=lambda: np.zeros(7), close=lambda: events.append("closed")))
    run = SimpleNamespace(dir=tmp_path, update=lambda **fields: events.append(fields),
                          event=lambda kind, **fields: events.append((kind, fields)),
                          finalize=lambda code, status: events.append((code, status)))
    monkeypatch.setitem(sys.modules, "tatbot_runlog", SimpleNamespace(init=lambda *a, **k: run))
    monkeypatch.setattr(register, "capture_holds", lambda *a: (sightings, shot, []))
    bundle = _bundle()
    bundle["cameras"][register.COLOR]["distortion"]["coefficients"] = [0.0] * 5
    monkeypatch.setattr(register, "bundle_for", lambda *a: (bundle, True))
    monkeypatch.setattr(register, "adopt", lambda *a: pytest.fail("adopted after rejected fit"))
    reason = "2 tag sightings are too few to place the camera"
    with pytest.raises(RuntimeError, match=reason):
        register.main(["--prior", "rest", "--adopt"])
    assert events == ["rest camera closed", ("rest_prior", {"message": reason}),
                      {"holds": 27, "hold_plan": "grid"}, "closed", (1, "fail")]
    output = capsys.readouterr().out
    assert reason in output and "the holds are a grid" in output


def test_register_closes_the_capture_camera_on_a_failed_landing(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from tatbot_bridge import capture

    events = []

    def land():
        events.append("land")
        raise RuntimeError("controller did not land")

    monkeypatch.setattr(capture, "Camera", lambda repo: SimpleNamespace(close=lambda: events.append("closed")))
    with pytest.raises(RuntimeError, match="controller did not land"):
        register.capture_holds("xarm", tmp_path, None, None, None, [], tmp_path, SimpleNamespace(land=land))
    assert events == ["land", "closed"]
    assert (tmp_path / "holds.jsonl").is_file()
