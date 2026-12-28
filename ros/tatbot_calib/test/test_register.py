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


def _target():
    repo = register.Path(__file__).resolve().parents[3]
    register._lib(repo)
    from fiducials import load_inventory

    return load_inventory(repo / "config" / "fiducials.json").target("xarm_hub")


def _synthetic(kin, arm, camera_from_base, k, dist, rng, holds=16, one_pose=False):
    from fiducials import tag_model_corners

    sightings = []
    q = np.zeros(7)
    target = _target()
    for hold in range(holds):
        if hold == 0 or not one_pose:
            q = np.zeros(7)
            q[:6] = rng.uniform(-0.4, 0.4, 6)
        for tag in target.ids:
            points = register.corner_points(kin, arm, q, tag, target.edge_of(tag))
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
    assert out["corners"] == 4 * len(kept)
    assert 0 < out["median_px"] < out["p95_px"] < 2.0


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
    kin, rng, camera_from_base, target = _kin(), np.random.default_rng(3), _camera(), _target()
    stuck = register.fit("xarm", _bundle(), True, _synthetic(kin, "xarm", camera_from_base, K, DIST, rng, holds=27,
                                                              one_pose=True), target)
    assert stuck["fit"]["holds"] == 27 and stuck["fit"]["poses"] == 1 and stuck["fit"]["median_px"] < 1.0
    assert stuck["hold_out"]["max_mm"] is None
    assert any("27 holds at 1 distinct poses" in why for why in stuck["refused"])
    moving = register.fit("xarm", _bundle(), True, _synthetic(kin, "xarm", camera_from_base, K, DIST, rng, holds=20),
                          target)
    assert moving["fit"]["poses"] >= register.MIN_HOLDS and moving["refused"] == []
    assert register.pose_views([np.eye(4), np.eye(4)]) == [0, 0]


def test_a_tag_seen_from_too_few_poses_is_left_out_and_refuses_nothing(capsys):
    """2026-12-28: one glimpse of tag 254 refused a tour that passed every other gate. Even misread, it moves nothing."""
    kin, rng, camera_from_base, target = _kin(), np.random.default_rng(3), _camera(), _target()
    tour = _synthetic(kin, "xarm", camera_from_base, K, DIST, rng, holds=20)
    glimpsed = target.ids[0]
    rest = [s for s in tour if s["tag"] != glimpsed]
    glimpse = next(s for s in tour if s["tag"] == glimpsed)
    without = register.fit("xarm", _bundle(), True, rest, target)
    report = register.fit("xarm", _bundle(), True, [*rest, dict(glimpse, pixels=glimpse["pixels"] + 1.5)], target)
    assert report["refused"] == [] and report["left_out"] == {str(glimpsed): 1} and without["left_out"] == {}
    assert report["per_tag"][str(glimpsed)]["poses"] == 0
    np.testing.assert_allclose(report["camera_from_base"], without["camera_from_base"], atol=1e-9)
    register.summarize({**report, "adopted": []}, register.Path("run"))
    out = capsys.readouterr().out
    assert f"# left out: tag {glimpsed}, seen from 1 of the 3 distinct poses" in out
    assert json.loads(out.splitlines()[-1])["why"] == []


def test_a_tour_whose_every_tag_is_thin_is_refused_with_its_reasons_in_the_closing_line(capsys):
    kin, rng, target = _kin(), np.random.default_rng(3), _target()
    few = _synthetic(kin, "xarm", _camera(), K, DIST, rng, holds=2)
    report = register.fit("xarm", _bundle(), True, few, target)
    assert report["left_out"] == {} and any("fewer than 3 distinct poses" in why for why in report["refused"])
    register.summarize({**report, "adopted": []}, register.Path("run"))
    closing = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert closing["ok"] is False and closing["why"] == report["refused"]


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


def _overhead(at=(0.40, 0.0, 0.75)):
    """camera <- base for a camera straight over `at` looking down."""
    base_from_camera = np.eye(4)
    base_from_camera[:3, :3] = np.diag([1.0, -1.0, -1.0])
    base_from_camera[:3, 3] = at
    return np.linalg.inv(base_from_camera)


def _side_camera(at=(0.80, 0.20, 0.40), look_at=(0.40, 0.0, 0.15)):
    """camera <- base for a camera standing off past the page, low, looking at the wrist side-on (the overhead's
    place in config/sim2/rig-xarm.yaml)."""
    z = np.subtract(look_at, at)
    z = z / np.linalg.norm(z)
    x = np.cross(z, [0.0, 0.0, 1.0])
    x = x / np.linalg.norm(x)
    base_from_camera = np.eye(4)
    base_from_camera[:3, :3] = np.column_stack((x, np.cross(z, x), z))
    base_from_camera[:3, 3] = at
    return np.linalg.inv(base_from_camera)


def test_the_chooser_takes_holds_that_separate_the_chain_over_a_cluster():
    kin, rng, target = _kin(), np.random.default_rng(2), _target()

    prior = {"k": K, "dist": DIST, "camera_from_base": _overhead()}
    clustered = [np.r_[0.1, 0.6, 0.6, -1.0, 0.0, 1.5, 0.0] + np.r_[rng.normal(0, 0.03, 6), 0.0] for _ in range(20)]
    wide = [np.r_[0.1, 0.6, 0.6, -1.0, 0.0, 1.5, 0.0] + np.r_[rng.uniform(-0.4, 0.4, 6), 0.0] for _ in range(20)]
    candidates = [(kin.fk(q), q, list(target.ids)) for q in clustered + wide]
    jacobians = {}
    chosen = register.choose_holds(kin, "xarm", prior, target, candidates, 8, jacobians)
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
    tour, sigma = register.planned_poses(kin, "xarm", prior, target, (0.40, 0.0), -0.04,
                                          heading_deg=register.rest_heading_deg(kin), spread_m=0.06,
                                          heights_m=(0.15,), count=8, ready=ready, posture=posture)
    poses = tour.poses
    assert len(poses) >= 6 and not sigma["dq_mrad"]
    q = np.array(kin.arm_model.rest)
    for pose in poses:
        q = ready.solve_ik_seeded(kin, pose, q)
        assert posture.ok(pose, q)
        assert register.off_hold(kin, q, pose) is None


def test_an_arm_with_no_registration_plans_holds_clear_of_itself_upright_over_its_own_tags(tmp_path, monkeypatch):
    """The xArm's first registration: no registration places it, and the installed stack.yaml drove another arm, yet
    its holds are checked against its own bodies and its wrist target's tags stand over its tool mount."""
    from types import SimpleNamespace

    from tatbot_description import robot_description
    from tatbot_motion import Kinematics
    from tatbot_session import ready

    repo = register.Path(__file__).resolve().parents[3]
    register._lib(repo)
    from fiducials import load_inventory

    kin = Kinematics(robot_description(None, arms=("xarm",)), "xarm")
    guard = register.self_guard(repo, kin)
    target = load_inventory(repo / "config" / "fiducials.json").target(register.wrist_target(repo, "xarm"))
    posture = register.Posture(kin, ready, -0.04, lambda q: guard.self_gap("xarm", q), tags=target.ids)
    assert sorted(posture.tags) == sorted(f"xarm/wrist_tag{tag}" for tag in target.ids)
    args = SimpleNamespace(arm="xarm", prior=None, dry_run=True, max_holds=None, spread=0.07, heights=(0.12, 0.17))
    run = SimpleNamespace(dir=tmp_path, update=lambda **fields: None)
    kept = []
    monkeypatch.setattr(register, "plan_only", lambda kin, poses, ready, posture=None: kept.extend(poses) or 0)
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
    assert len(parts) > len(spec["obstacles"]) and text == f"{len(parts)} workspace keep-outs (rig-scene-obstacles.yaml)"
    assert {"d555_housing", "touchscreen"} <= {part[0] for part in parts}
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


def _default_grid_dry_run(tmp_path, capsys, table_z, keepouts, center=None):
    from types import SimpleNamespace

    from tatbot_session import ready

    repo = register.Path(__file__).resolve().parents[3]
    kin = _kin()
    args = SimpleNamespace(arm="xarm", prior=None, dry_run=True, max_holds=None, spread=0.07, heights=(0.12, 0.17))
    run = SimpleNamespace(dir=tmp_path, update=lambda **fields: None)
    code = register._main(args, run, repo, kin, np.eye(4), _target(), None, ready, None, center, table_z,
                          keepouts=keepouts)
    out = capsys.readouterr().out
    return code, out, [float(m) for m in PAST.findall(out)]


PAST = re.compile(r"^hold \d+ xyz .* reach ok, joint margin [-\d.]+ rad, (-?[\d.]+) mm past the keep-out "
                                r"clearance", re.M)


def test_the_default_grid_stands_over_the_rigs_table_clear_of_every_keepout(tmp_path, capsys):
    """Auto-select a reachable grid over the surveyed table. Compare with an explicit high grid
    over the old page centre, where the unguarded holds would intersect the light."""
    pytest.importorskip("coal")
    from tatbot_calib import cli
    from tatbot_session import inspect, ready

    repo = register.Path(__file__).resolve().parents[3]
    stack = cli._stack(repo)
    keepouts = register.workspace_keepouts(repo, stack, "xarm")
    table = register.default_table_z(None, keepouts[1], stack["page"]["fixed"]["xarm"]["xyz"][2])
    code, out, past = _default_grid_dry_run(tmp_path, capsys, table, keepouts)
    assert code == 0 and "workspace keep-outs (rig-scene-obstacles.yaml)" in out, out
    holds = [line for line in out.splitlines() if line.startswith("hold ")]
    assert len(past) == len(holds) >= register.MIN_HOLDS, out
    assert min(past) >= inspect.VIEW_SELF_MARGIN_M * 1000.0 - 0.05, out

    # the fixed page's air: without the keep-outs the grid's holds toward the camera go into its head ...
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
    assert set(into) == {"overhead/panel_back", "overhead/panel_diffuser"}
    # ... and with them every hold register keeps there stands clear of it
    code, out, past = _default_grid_dry_run(tmp_path, capsys, 0.150, keepouts, center=(.40, 0.))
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
    target = _target()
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
    target = SimpleNamespace(edge_of=lambda tag_id: 0.046)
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
    monkeypatch.setattr(register, "Posture", lambda *a, **k: SimpleNamespace(solve=lambda pose, seed: seed))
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


@pytest.mark.parametrize(("reason", "said"), [("estop", "the emergency stop was pressed"),
                                              ("tool_collision", "the arm stopped itself and is latched (tool collision)")])
def test_a_latched_arm_ends_the_tour_at_once(tmp_path, monkeypatch, capsys, reason, said):
    """2026-12-28: 48 holds were each refused in turn for three minutes while the e-stop was in."""
    from types import SimpleNamespace

    from tatbot_bridge import capture

    asked, landed = [], []

    def goal(pose, **_):
        asked.append(pose)
        raise RuntimeError(f"the Touch goal ended with status 6, not succeeded: 'error: move: latched: {reason}'")

    rig = SimpleNamespace(goal=goal, land=lambda: landed.append(1) or "landed and idle",
                          safety=SimpleNamespace(estop_ok=reason != "estop"))
    monkeypatch.setattr(capture, "Camera", lambda repo: SimpleNamespace(close=lambda: None))
    monkeypatch.setattr(register, "capture_poses", lambda poses, *_: poses)
    monkeypatch.setattr(register, "bundle_for", lambda *_: pytest.fail("fitted a tour that was stopped"))
    ns = SimpleNamespace(arm="xarm", dry_run=False, adopt=True)
    assert register._run(ns, tmp_path, None, None, None, _target(), None, range(48), (.3, 0), 0., None, rig) == 1
    assert len(asked) == 1 and len(landed) == (reason != "estop")   # the driver lands no arm while the e-stop is in
    assert json.loads(capsys.readouterr().out.splitlines()[-1])["why"] == [said]


def test_the_wrist_target_is_the_one_the_workspace_names(tmp_path):
    (tmp_path / "config").mkdir()
    (tmp_path / "config" / "workspace.yaml").write_text("xarm:\n  wrist_target: xarm_hub\n")
    assert register.wrist_target(tmp_path, "xarm") == "xarm_hub"
    (tmp_path / "config" / "workspace.yaml").write_text("xarm:\n  tip_frame: xarm/tool_mount\n")
    with pytest.raises(ValueError, match="no wrist_target"):
        register.wrist_target(tmp_path, "xarm")


def test_a_smaller_tag_counts_as_seen_at_fewer_pixels_down_to_a_floor():
    hub = _target()
    assert register.view_min_side_px(register.VIEW_GATE_EDGE_M) == register.VIEW_MIN_SIDE_PX
    assert register.view_min_side_px(hub.edge_m) == register.VIEW_MIN_SIDE_FLOOR_PX
    assert register.view_min_side_px(0.040) == pytest.approx(register.VIEW_MIN_SIDE_PX * 0.040 / 0.046)
    assert register.placement_model(hub) == "tags"


def test_each_tag_is_planned_and_solved_at_its_own_edge():
    """The hub, its camera modules' tags 14.6 mm beside its 19.5 mm stickers, with its second sticker made a 15 mm tag
    too: the view planner projects each tag at its own edge, and a hold's sightings place each tag's corners at its own
    edge."""
    import dataclasses
    from types import MappingProxyType

    from fiducials import load_inventory

    hub = load_inventory(register.Path(__file__).resolve().parents[3] / "config" / "fiducials.json").target("xarm_hub")
    small = hub.ids[1]
    mixed = dataclasses.replace(hub, edge_m_by_id=MappingProxyType({**hub.edge_m_by_id, small: 0.015}))
    kin = _kin()
    q = np.array(kin.arm_model.rest, float)
    plain, views = [register.predicted_views(kin, "xarm", q, _side_camera(), K, DIST, target, (640, 360))
                    for target in (hub, mixed)]
    assert views[small][2] / plain[small][2] == pytest.approx(0.015 / hub.edge_m, rel=0.02)
    assert all(views[tag] == plain[tag] for tag in hub.ids if tag != small)
    row = {"hold": 0, "still_rad": 0.0, "q": q.tolist(), "tags": {str(tag): np.zeros((4, 2)).tolist() for tag in hub.ids}}
    sightings = register.hold_sightings(row, kin, "xarm", mixed)
    edges = {s["tag"]: float(np.linalg.norm(s["points"][1] - s["points"][0])) for s in sightings}
    assert edges == pytest.approx({tag: mixed.edge_of(tag) for tag in hub.ids})


def test_the_holds_planned_for_the_hubs_stickers_show_every_one_the_candidates_can():
    """Four stickers 90 deg apart round the wrist: each that some candidate shows must face the camera at several
    chosen holds, which the per-tag information gives where the seat's would settle for the easiest tags."""
    from fiducials import load_inventory
    from tatbot_session import ready

    kin = _kin()
    target = load_inventory(register.Path(__file__).resolve().parents[3] / "config" / "fiducials.json").target("xarm_hub")
    prior = {"k": K, "dist": DIST, "camera_from_base": _side_camera(), "size": (640, 360)}
    posture = register.Posture(kin, ready, -0.04, tags=target.ids)
    candidates = register.view_candidates(kin, "xarm", prior, target, (0.40, 0.0), -0.04,
                                          heading_deg=register.rest_heading_deg(kin), spread_m=0.06,
                                          heights_m=(0.15,), ready=ready, posture=posture)
    chosen = register.choose_holds(kin, "xarm", prior, target, candidates, 16, {})
    offered = {tag: sum(tag in seen for _, _, seen in candidates) for tag in target.ids}
    shown = {tag: sum(tag in candidates[i][2] for i in chosen) for tag in target.ids}
    assert sum(count >= register.MIN_HOLDS_PER_TAG for count in offered.values()) >= 3, offered
    assert all(shown[tag] >= register.MIN_HOLDS_PER_TAG for tag, count in offered.items()
               if count >= register.MIN_HOLDS_PER_TAG), (offered, shown)


def test_cover_tags_uses_observations_and_current_joints_within_original_budget():
    from types import SimpleNamespace

    candidates = []
    for i in range(12):
        p = np.eye(4)
        p[0, 3] = i * 0.1
        # The planner predicted both tags throughout. The camera only found the second once.
        candidates.append((p, None, {1: 10, 2: i + 10}))
    reached = []

    def reach(p, q):
        reached.append(q)
        i = round(p[0, 3] * 10)
        return None if i == 11 else i

    tour = register.HoldTour(candidates, {i: np.eye(6) for i in range(12)}, list(range(8)), SimpleNamespace(travel=reach))
    sightings = []
    selected = []
    for pose in register.capture_poses(tour.poses, tour, sightings, SimpleNamespace(joints=lambda: 42)):
        selected.append(round(pose[0, 3] * 10))
        sightings.append({"tcp": pose, "tag": 1})
        if len(selected) == 1:
            sightings.extend([{"tcp": pose, "tag": 2}] * 5)
    assert selected == [0, 1, 2, 3, 4, 5, 10, 9]
    assert reached == [42, 42, 10, 10]
    assert len(list(register.capture_poses(tour.poses[:3], tour, [], None))) == 3
    sightings.extend({"tcp": pose, "tag": 2} for pose in tour.poses)
    assert list(register.capture_poses(tour.poses, tour, sightings, None)) == tour.poses


def test_auto_center_moves_with_table_reach_and_predicted_visibility(monkeypatch):
    from types import SimpleNamespace

    rest = np.zeros(7)
    kin = SimpleNamespace(arm="xarm", arm_model=SimpleNamespace(rest=rest), fk=lambda q: np.eye(4))
    posture = SimpleNamespace(solve=lambda pose, seed: pose[:3, 3] if pose[0, 3] < .7 else None)
    prior = {"camera_from_base": np.eye(4), "k": K, "dist": DIST, "size": (1280, 720)}
    table = ("lower_table_top", "box", np.array([.5, .5, 0.]), [.8, .6, .02], np.eye(3))
    monkeypatch.setattr(register, "predicted_views", lambda kin, arm, q, *args: {42: (q[1] > .6, 0., 35.)})
    center = register.search_center(kin, posture, [table], None, prior, 0., .05, [.1, .2])
    assert center[1] > .6 and center[0] < .7
    np.testing.assert_allclose(register.search_center(kin, posture, [], None, prior, 0., .05, [.1, .2]), [0, 0])
    # The centre grid fails actual sequential IK. Try another without overriding an explicit centre.
    posture.solve = lambda pose, seed: seed if pose[1, 3] < .43 else None
    def plan(xy):
        return register.reachable_grid(kin, posture, rest, [table], xy, 0., .05, [.1, .2])
    chosen, poses = plan(None)
    assert chosen[1] < .43 and len(poses) >= register.MIN_HOLDS
    assert not plan([.5, .5])[1]
    with pytest.raises(ValueError, match="footprint"):
        register._grid_centers([table], .31, np.zeros(2))


def _palette_site(camera, dx):
    from fiducials import tag_model_corners

    center = np.array([dx, 0., -0.1])
    corners = tag_model_corners(0.046) + center
    return {"binding": {"bundle": "synthetic"}, "measured_utc": "2026-01-01T12:00:00Z",
            "optical_center": (camera @ np.r_[center, 1.])[:3].tolist(), "depth_z": center[2],
            "corners": corners.tolist(), "pixels": register._project(camera, corners, K, DIST).tolist()}


def test_joint_registration_freezes_candidate_and_refuses_moved_mount_or_unmoved_site(tmp_path):
    from types import SimpleNamespace

    from tatbot_calib import joint_registration as joint

    kin, camera, bundle = _kin(), _camera(), _bundle()
    bundle["cameras"][register.COLOR]["intrinsics"]["width"] = 640
    installed = camera.copy()
    installed[0, 3] += 0.01
    rows = _synthetic(kin, "xarm", camera, K, DIST, np.random.default_rng(42))
    site = _palette_site(camera, .3)
    report = register.fit("xarm", bundle, True, rows, _target(), site, installed)
    assert not report["refused"] and report["hold_out"]["views"] == 16
    assert report["joint"]["candidate"]["xy_mm"] < 1 < report["joint"]["installed"]["xy_mm"]
    report["adopted"] = []
    (tmp_path / "report.json").write_text(json.dumps(report))
    fix = SimpleNamespace(measured_utc="2026-01-01T12:02:00Z")
    experiment = SimpleNamespace(binding=site["binding"], fix=fix, installed=installed, tag=np.eye(4))
    experiment.tag[0, 3] = .3
    with pytest.raises(ValueError, match="move the palette"):
        joint.source(tmp_path, experiment)
    experiment.tag[0, 3] = .45
    for key in ("eyes", "tool", "palette", "registration", "offsets"):
        experiment.binding = {**site["binding"], key: "changed"}
        with pytest.raises(ValueError, match="changed"):
            joint.source(tmp_path, experiment)
    experiment.binding = site["binding"]
    candidate = joint.source(tmp_path, experiment)
    joint.verify(candidate, _palette_site(camera, .45), installed, bundle, tmp_path.name)
    assert not candidate["refused"]
    assert candidate["camera_from_base"] == report["camera_from_base"]
    bad = _palette_site(camera, .45)
    bad["depth_z"] += .012
    joint.verify(report, bad, installed, bundle, tmp_path.name)
    assert any("height" in reason for reason in report["refused"])
    legacy = json.loads((tmp_path / "report.json").read_text())
    legacy["joint"]["method"] = "corner-rms-stereo-xyz/2"
    (tmp_path / "report.json").write_text(json.dumps(legacy))
    with pytest.raises(ValueError, match="optical"):
        joint.source(tmp_path, experiment)
    legacy["joint"]["method"] = joint.METHOD
    (tmp_path / "report.json").write_text(json.dumps(legacy))
    fix.measured_utc = "2026-01-01T12:15:00Z"
    with pytest.raises(ValueError, match="window"):
        joint.source(tmp_path, experiment, adopt=True)
    assert joint.source(tmp_path, experiment, adopt=False) == legacy
    fix.measured_utc = site["measured_utc"]
    with pytest.raises(ValueError, match="newer"):
        joint.source(tmp_path, experiment, adopt=False)


def test_stereo_intersection_uses_color_rays_and_rejects_parallel_or_mismatched_views():
    from tatbot_calib import joint_registration as joint

    camera = _camera()
    points = np.asarray(_palette_site(camera, .3)["corners"])
    views = []
    for shift in (-.08, .08):
        pose = camera.copy()
        pose[0, 3] += shift
        views.append({"base_from_camera": np.linalg.inv(pose), "k": K, "dist": DIST,
                      "pixels": register._project(pose, points, K, DIST)})
    recovered, gap = joint.triangulate(views)
    assert gap < 1e-5 and np.allclose(points, recovered, atol=1e-5)
    with pytest.raises(ValueError, match="degenerate"):
        joint.triangulate([views[0], views[0]])
    views[1]["pixels"][:, 1] += 12.
    with pytest.raises(ValueError, match="gap"):
        joint.triangulate(views)


def test_joint_route_checks_return_before_motion(monkeypatch):
    from types import SimpleNamespace

    from tatbot_calib import joint_capture as capture

    rows = np.array([[0.], [.5]])
    monkeypatch.setattr(capture.reach, "planned_path", lambda *args: rows)
    monkeypatch.setattr(capture.reach, "rest", lambda kin: rows[0])

    def check(cal, path):
        if path is not rows:
            raise RuntimeError("blocked return")

    monkeypatch.setattr(capture.program, "clear_way", check)
    exp = object.__new__(capture.Experiment)
    exp.cal = SimpleNamespace(kin=None, motion={}, rig=SimpleNamespace(joints=lambda: rows[0]), say=lambda *_: None)
    assert exp.route(None, rows[0]) is None
    assert not exp.move(None)


def test_legacy_marker_requires_exact_fit_and_correct_serial(tmp_path):
    from tatbot_calib.joint_capture import hand_eye

    file = tmp_path / "gauge.json"
    old = {"arm": "arm", "measured_with": "marker", "run": "fit",
           "optical_ball": {"role": "left", "serial": "a"}}
    file.write_text(json.dumps(old))
    candidate = tmp_path / "ros-calib/fit/candidate.json"
    candidate.parent.mkdir(parents=True)
    candidate.write_text(json.dumps({"gauge": old, "fit_mount_from_camera": "free"}))
    assert hand_eye(file, "left", "a", "arm", "marker", tmp_path) == "free"
    with pytest.raises(ValueError, match="independent"):
        hand_eye(file, "left", "b", "arm", "marker", tmp_path)
    file.write_text(json.dumps({**old, "tip": "changed"}))
    with pytest.raises(ValueError, match="independent"):
        hand_eye(file, "left", "a", "arm", "marker", tmp_path)


def test_auto_grid_prefers_three_turned_views_of_a_sparse_tag(monkeypatch):
    from types import SimpleNamespace

    kin = SimpleNamespace(arm="xarm", arm_model=SimpleNamespace(rest=np.zeros(7)), fk=lambda q: np.eye(4))
    posture = SimpleNamespace(solve=lambda pose, seed: pose)
    prior = {"camera_from_base": np.eye(4), "k": K, "dist": DIST, "size": (1280, 720)}
    table = ("lower_table_top", "box", np.array([.5, .5, 0.]), [.8, .6, .02], np.eye(3))

    def predict(kin, arm, pose, *args):
        turned = pose[0, 0] < 0 and abs(pose[1, 2]) > .1
        return {70: (True, 0., 30.), 99: (turned and pose[1, 3] > .6, 20., 25.)}

    monkeypatch.setattr(register, "predicted_views", predict)
    xy = register.search_center(kin, posture, [table], None, prior, 0., .05, [.1, .2])
    assert xy[1] > .6


def test_joint_preview_uses_travel_endpoint_as_seed_and_reports_blocked_route():
    from types import SimpleNamespace

    seeds = []

    def travel(pose, seed):
        seeds.append(seed[0])
        return seed + .1 if len(seeds) < 3 else None

    kin = SimpleNamespace(arm_model=SimpleNamespace(rest=[0.]), revolute=np.array([True]),
                          lower=np.array([-1.]), upper=np.array([1.]))
    assert register.plan_only(kin, [np.eye(4)] * 3, None, SimpleNamespace(route=True, travel=travel)) == 3
    assert seeds == pytest.approx([0., .1, .2])


def test_joint_fit_constrains_lateral_depth_and_does_not_count_repeated_hub_views_as_more_range_data():
    from tatbot_calib import joint_registration as joint

    camera = _camera()
    hub = _synthetic(_kin(), "xarm", camera, K, DIST, np.random.default_rng(11))
    site = _palette_site(camera, .3)
    initial = joint.solve(hub, K, DIST, camera, site)
    site["depth_center"] = np.asarray(site["optical_center"]) + camera[:3, 2] * .003
    np.testing.assert_array_equal(joint.solve(hub, K, DIST, camera, site), initial)
    diagnostic = joint.score(initial, site, K, DIST)["overhead_depth_minus_corners_mm"]
    np.testing.assert_allclose(diagnostic, [0, 0, 3], atol=.02)
    # Change only the observed 3D center along base x. A z-only range term cannot see this.
    site["optical_center"] = np.asarray(site["optical_center"]) + camera[:3, 0] * .004
    fitted = joint.solve(hub, K, DIST, initial, site)
    repeated = joint.solve(hub * 3, K, DIST, initial, site)
    assert joint.score(fitted, site, K, DIST)["xy_mm"] < joint.score(initial, site, K, DIST)["xy_mm"]
    np.testing.assert_allclose(repeated, fitted, atol=1e-7)
    # A gross range contradiction cannot be cured by shifting the transform.
    site["depth_z"] += .012
    bad = joint.solve(hub, K, DIST, initial, site)
    np.testing.assert_array_equal(bad, fitted)
    assert any("height" in s for s in joint.checks(joint.score(bad, site, K, DIST), 640))


def test_registration_ranks_existing_headings_by_both_wrist_borders():
    from fiducials import tag_model_corners
    from scipy.spatial.transform import Rotation
    from tatbot_calib import joint_capture as capture

    poses = []
    for yaw in (0, 15, 45, 90):
        pose = np.eye(4)
        pose[:3, :3] = Rotation.from_euler("z", yaw, degrees=True).as_matrix()
        poses.append(pose)
    points = tag_model_corners(0.046) + [0, 0, 0.2]
    view = {"k": [[640., 0., 640.], [0., 640., 360.], [0., 0., 1.]],
            "dist": np.zeros(5), "base_from_camera": np.eye(4)}
    second = dict(view, base_from_camera=np.eye(4))
    second["base_from_camera"][1, 3] = 0.078
    sample = {"corners": points.tolist(), "views": [view, second]}
    kept, samples = [], []
    order = capture._ordered_poses(poses, kept, samples)
    assert next(order) is poses[0]
    kept.append(poses[0])
    samples.append(sample)
    assert capture._border_margin(poses[2], poses[0], sample) < 0
    assert capture._border_margin(poses[3], poses[0], sample) > 0
    assert next(order) is poses[3]
    # A failed capture does not consume the other candidate. The 15 degree
    # neighbor of the accepted view is too close to be independent.
    assert next(order) is poses[2]
    assert list(order) == []


def test_joint_palette_center_uses_paired_corners_and_separate_overhead_depth():
    from tatbot_bridge.station import UnmeasuredError
    from tatbot_calib import joint_capture as capture

    camera = _camera()
    seat, optical, native = np.eye(4), np.eye(4), np.eye(4)
    seat[0, 3] = .032
    optical[0, 3] = native[0, 3] = .3
    native[2, 3] = .003
    row = {"placed_by": "depth", "base_from_palette": native, "corner_pose": optical}
    rows = [row, row, {"placed_by": "corners", "base_from_palette": np.eye(4)}]
    center, depth = capture.overhead_centers(rows, camera, seat)
    np.testing.assert_allclose(center, (camera @ optical @ seat)[:3, 3])
    np.testing.assert_allclose(depth, (camera @ native @ seat)[:3, 3])
    native[2, 3] = .008
    with pytest.raises(UnmeasuredError, match="range disagreement"):
        capture.overhead_centers(rows, camera, seat)
    with pytest.raises(UnmeasuredError, match="independent"):
        capture.overhead_centers(rows[1:], camera, seat)
    del row["corner_pose"]
    with pytest.raises(ValueError, match="missing optical"):
        capture.overhead_centers(rows, camera, seat)


def test_stationary_tour_adopts_only_after_independent_checks(tmp_path, monkeypatch, capsys):
    from types import SimpleNamespace

    from tatbot_calib import drift_reference, joint_registration

    kin, camera, bundle = _kin(), _camera(), _bundle()
    bundle["cameras"][register.COLOR]["intrinsics"]["width"] = 640
    installed = camera.copy()
    installed[0, 3] += .01
    rows = _synthetic(kin, "xarm", camera, K, DIST, np.random.default_rng(42), holds=24)
    rows.append(dict(rows[0], hold=24))
    training, withheld, count = joint_registration.split_views(rows)
    assert count == 5
    assert (0 in {s["hold"] for s in withheld}) == (24 in {s["hold"] for s in withheld})
    assert {s["hold"] for s in training}.isdisjoint(s["hold"] for s in withheld)
    opening, closing = (_palette_site(camera, .3) for _ in range(2))
    for site in (opening, closing):
        site["binding"]["arm"] = "xarm"
        site["depth_center"] = site["optical_center"]
    closing["measured_utc"] = "2026-01-01T12:12:00Z"
    experiment = SimpleNamespace(installed=installed, finish=lambda *, split: (opening, closing) if split else None)
    ns = SimpleNamespace(arm="xarm", dry_run=False, adopt=False, experiment=experiment)
    installs = []
    holds = [{"reached": True, "calibration_id": "synthetic"}]
    monkeypatch.setattr(register, "capture_holds", lambda *_: (rows, {}, holds))
    monkeypatch.setattr(register, "bundle_for", lambda *_: (bundle, True))
    monkeypatch.setattr(register, "chain_report", lambda *_: {})
    monkeypatch.setattr(register, "adopt", lambda *args: installs.append(args) or ["installed"])
    (tmp_path / "calibration.json").write_text(json.dumps(bundle))

    def run():
        return register._run(ns, tmp_path, None, kin, np.eye(4), _target(), None, range(25), (.3, 0), 0., None, None)

    assert run() == 0
    assert not installs
    ns.adopt = True
    assert run() == 0
    assert installs == [(tmp_path, "xarm", True)]
    record = json.loads((tmp_path / "arm-registration-xarm.json").read_text())
    assert drift_reference.verified(record) == closing
    assert record["joint"]["verification"]["mode"] == "stationary"
    assert record["withheld"]["observations"] == len(withheld)
    assert record["withheld"]["span_mm"] >= 100
    assert "move the palette" not in capsys.readouterr().out.lower()

    closing["depth_z"] += .010
    assert run() == 3
    assert "height error" in capsys.readouterr().out
    closing["depth_z"] -= .010
    for row in withheld:
        row["pixels"] = row["pixels"] + 30.
    assert run() == 3
    report = json.loads((tmp_path / "report.json").read_text())
    assert "withheld hub corner residuals exceed registration limits" in report["refused"]
    assert report["camera_from_base"] == record["world_from_arm_base"]
    holds[0]["calibration_id"] = "changed"
    with pytest.raises(ValueError, match="optics changed"):
        run()
    assert len(installs) == 1


def test_stationary_split_keeps_opening_and_closing_observations_separate(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from tatbot_calib import joint_capture

    def fix(second, shift):
        return SimpleNamespace(arm="xarm", ball=[shift, 0, 0], base_from_palette=np.eye(4),
                               measured_utc=f"2026-01-01T12:00:{second:02d}Z",
                               detail={"registration_sha256": "current", "calibration_id": "bundle",
                                       "placed_by_depth": 2, "palette_identity": {"seat": np.eye(4).tolist()}})

    exp = joint_capture.Experiment.__new__(joint_capture.Experiment)
    exp.cal = SimpleNamespace(run=SimpleNamespace(dir=tmp_path), arm="xarm", repo=None)
    exp.fix = fix(1, 0.)
    exp.binding = {"registration": "current", "bundle": "bundle"}
    exp.identity = exp.fix.detail["palette_identity"]
    exp.save_depth = False
    exp.opening = tmp_path / "opening"
    exp.installed = np.eye(4)
    exp.samples = [{"corners": np.full((4, 3), x), "z": [x, x]} for x in (0., .001, .002)]
    for folder, x in ((exp.opening, 0.), (tmp_path / "closing", .001)):
        folder.mkdir()
        pose = np.eye(4)
        pose[0, 3] = x
        row = {"placed_by": "depth", "corner_pose": pose.tolist(), "base_from_palette": pose.tolist(),
               "corners": np.full((4, 2), x).tolist()}
        (folder / "shots.jsonl").write_text((json.dumps(row) + "\n") * 2)
    end = fix(2, .001)
    monkeypatch.setattr(joint_capture.cli, "measure", lambda *a, **k: end)
    opening, closing = exp.finish(split=True)
    assert opening["depth_z"] == .0005 and closing["depth_z"] == .002
    assert opening["pixels"][0][0] == 0 and closing["pixels"][0][0] == .001
    assert opening["optical_center"][0] == 0 and closing["optical_center"][0] == .001
    assert exp.finish()["depth_z"] == .001
    end.measured_utc = exp.fix.measured_utc
    with pytest.raises(ValueError, match="fresh closing"):
        exp.finish(split=True)
    end = fix(3, .05)
    with pytest.raises(ValueError, match="moved during capture"):
        exp.finish(split=True)
    end = fix(4, 0.)
    end.detail["calibration_id"] = "changed"
    with pytest.raises(ValueError, match="moved during capture"):
        exp.finish(split=True)
