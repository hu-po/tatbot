"""Offline checks for the matched-return experiment."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
from tatbot_calib import approach, program, register
from tatbot_calib import approach_plan as plan


def _rows():
    rows = []
    for config in (0, 1):
        for joint, sign in plan.sequence(config):
            rows.append(
                {
                    "config": config,
                    "joint": joint,
                    "sign": sign,
                    "q": [0.0, 0.0, config * 0.24, 0.0, 0.0, 0.0, 0.0],
                    "center_mm": [config * 2, sign * (joint - 2) * 0.25, 0.0],
                    "tags": {"1": [[sign, 4.0]] * 4},
                }
            )
    return rows


def test_configuration_and_direction_are_separate_and_abba_cancels_linear_drift():
    rows = _rows()
    rows[0]["tags"] = {}
    score = approach.summarize(rows)
    assert score["configuration_norm_mm"] == 2.0
    assert score["direction"][0]["hub_positive_minus_negative_px"] == {}
    assert score["direction"][1]["hub_positive_minus_negative_px"] == {"1": [2.0, 0.0]}
    for i, row in enumerate(rows):
        row["center_mm"][2] += i * 0.2
    for block in approach.summarize(rows)["direction"]:
        np.testing.assert_allclose(
            block["positive_minus_negative_mm"], [0.0, 0.5 * (block["joint"] - 2), 0.0], atol=1e-10
        )
        np.testing.assert_allclose(block["repeat_mm"], [0.6, 0.2])


def test_incomplete_and_mismatched_returns_are_refused():
    rows = _rows()
    with pytest.raises(ValueError, match="unbalanced"):
        approach.summarize(rows[:-1])
    rows[0]["q"][1] = 0.02
    with pytest.raises(ValueError, match="inconsistent"):
        approach.summarize(rows)
    for row in rows:
        row["q"] = [0.0] * 7
    with pytest.raises(ValueError, match="separation"):
        approach.summarize(rows)


def test_approach_requires_measured_final_travel():
    def trace(x):
        return [[i * 0.02, 0.0, 0.0, 0.0, np.deg2rad(t), 0.0, 0.0, 0.0] for i, t in enumerate(x)]

    decreasing = np.linspace(3.0, 0.0, 31)
    assert approach.travel(trace(decreasing), 4, -1)[3] == pytest.approx(-3.0)
    for x in ([], decreasing[:8], -decreasing, decreasing[::5], [*decreasing, 0.21, 0.0]):
        with pytest.raises(ValueError):
            approach.travel(trace(x), 4, -1)


def test_checked_return_refuses_landing_collision(monkeypatch):
    cal = SimpleNamespace(
        kin=SimpleNamespace(arm_model=SimpleNamespace(rest=[0.0] * 7)), checked_view=lambda *args: np.ones(7)
    )

    def refuse(cal, rows):
        assert np.allclose(rows[-1], 0.0)
        raise RuntimeError("blocked landing")

    monkeypatch.setattr(program, "clear_way", refuse)
    monkeypatch.setattr(plan, "local_solution", lambda *args: np.ones(7))
    with pytest.raises(RuntimeError, match="blocked landing"):
        plan.checked(cal, np.zeros(7), np.eye(4))


def test_plan_only_never_collects_or_installs_and_failed_collection_lands(monkeypatch, tmp_path):
    landed = []
    rig = SimpleNamespace(joints=lambda: np.zeros(7), land=lambda clear: landed.append(clear))
    cal = SimpleNamespace(
        kin=SimpleNamespace(arm_model=SimpleNamespace(rest=[0.0] * 7)),
        run=SimpleNamespace(dir=tmp_path),
        say=lambda line: None,
        rig=None,
    )
    exp = SimpleNamespace(cal=cal, binding={})
    ns = SimpleNamespace(approach_test="tilted", dry_run=True)
    steps = [plan.Step(np.eye(4), np.zeros(7), 0)]
    monkeypatch.setattr(plan, "plan", lambda *a: steps)
    assert approach.run(ns, exp, None) == 0
    assert json.loads((tmp_path / "approach.json").read_text())["plan_only"]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["approach-plan.json", "approach.json"]
    ns.dry_run, cal.rig = False, rig
    monkeypatch.setattr(program, "_preflight", lambda cal: None)
    monkeypatch.setattr(program, "_latched", lambda cal: False)
    monkeypatch.setattr(program, "clear_way", lambda cal, rows: None)

    def fail(*args):
        raise ValueError("camera lost")

    monkeypatch.setattr(approach, "collect", fail)
    with pytest.raises(ValueError, match="camera lost"):
        approach.run(ns, exp, None)
    assert landed == [True]


def test_direct_entry_excludes_adoption_and_prior_before_opening_the_rig():
    for flags in (["--adopt"], ["--verify", "record"], ["--prior", "rest", "--dry-run"]):
        with pytest.raises(SystemExit) as error:
            register.main(["--joint", "--approach-test", "upright", *flags])
        assert error.value.code == 2


def test_live_step_rechecks_before_sending_and_logs_a_tripped_move(monkeypatch):
    q = np.zeros(7)
    calls = []
    logged = []

    def goal(pose, view):
        assert view
        calls.append(pose)
        return {"tripped": True}

    rig = SimpleNamespace(joints=lambda: q, safety=SimpleNamespace(machine_off=True), goal=goal)
    cal = SimpleNamespace(rig=rig, log=lambda name, entry: logged.append(entry))
    step = plan.Step(np.eye(4), q, 0)
    monkeypatch.setattr(plan, "checked", lambda *a: q + 0.05)
    with pytest.raises(ValueError, match="departed"):
        approach._move(cal, step, 0)
    assert not calls
    monkeypatch.setattr(plan, "checked", lambda *a: q)
    with pytest.raises(RuntimeError, match="tripped"):
        approach._move(cal, step, 1)
    assert len(calls) == 1 and logged[0]["step"] == 1 and rig.joint_trace is None
    monkeypatch.setattr(program, "_latched", lambda cal: True)
    with pytest.raises(RuntimeError, match="interrupted"):
        approach._land(cal)


def test_no_route_without_station_or_checked_detour(monkeypatch):
    cal = SimpleNamespace(world_parts=lambda: None)
    with pytest.raises(ValueError, match="collision scene"):
        plan.plan(SimpleNamespace(cal=cal), None, "upright")
    cal.kin = None
    cal.say = lambda line: None
    monkeypatch.setattr(plan.ready, "solve_ik_seeded", lambda *a: np.zeros(7))
    monkeypatch.setattr(plan, "_alternatives", lambda *a: [np.eye(4)])
    monkeypatch.setattr(plan, "_block", lambda *a: [plan.Step(np.eye(4), np.zeros(7), 0)])

    def blocked(*args):
        raise RuntimeError("blocked")

    monkeypatch.setattr(plan, "checked", blocked)
    with pytest.raises(ValueError, match="no checked way"):
        plan._route(cal, np.zeros(7), np.eye(4), 0.0)


def test_view_rejects_branch_changes_and_large_joint_steps(monkeypatch):
    q = np.zeros(7)
    monkeypatch.setattr(plan.ready, "solve_ik", lambda kin, pose, seed: seed)
    np.testing.assert_allclose(plan.local_solution(None, q, None), q)
    monkeypatch.setattr(plan.ready, "solve_ik", lambda kin, pose, seed: q + float(seed[4] < 0))
    with pytest.raises(ValueError, match="changes branch"):
        plan.local_solution(None, q, None)
    monkeypatch.setattr(plan.ready, "solve_ik", lambda *args: q + 2.)
    with pytest.raises(ValueError, match="large joint step"):
        plan.local_solution(None, q, None)


def test_measured_view_landing_never_falls_back_to_unchecked_line(monkeypatch):
    rig = SimpleNamespace(joints=lambda: np.ones(7), land=lambda **kw: pytest.fail("unchecked landing"))
    cal = SimpleNamespace(rig=rig, kin=SimpleNamespace(arm_model=SimpleNamespace(rest=[0.] * 7)))

    def blocked(cal, rows):
        assert np.allclose(rows[0], 1.)
        raise RuntimeError("blocked from measured joints")

    monkeypatch.setattr(program, "clear_way", blocked)
    with pytest.raises(RuntimeError, match="blocked from measured"):
        program.land_view(cal)


def test_view_extent_tracks_rotated_border_and_worse_camera():
    corners = np.array([[x, y, 1., 1.] for x in (-.1, .1) for y in (-.1, .1)])
    camera = np.eye(4)
    offset = camera.copy()
    offset[1, 3] = .2
    rotated = camera.copy()
    rotated[:2, :2] = np.array([[1., -1.], [1., 1.]]) / np.sqrt(2.)
    assert plan._extent(camera, [camera, offset], corners) == pytest.approx(.3)
    assert plan._extent(camera, [camera], corners) < plan._extent(rotated, [camera], corners)
    assert plan._extent(rotated, [camera], corners @ rotated.T) == pytest.approx(.1)
    assert np.isinf(plan._extent(camera, [camera], -corners))


def test_tilt_search_keeps_both_eyes_on_the_tag_as_heading_changes(monkeypatch):
    kin = SimpleNamespace(n=7, fk=lambda q: np.eye(4), frame=lambda q, frame: np.eye(4))
    cal = SimpleNamespace(kin=kin, arm="arm")
    eye = np.eye(4)
    eye[1, 3] = .03
    exp = SimpleNamespace(cal=cal, identity={"edge_m": .046}, tag=np.eye(4),
                          mounts={"left": (None, None, eye), "right": (None, None, np.eye(4))})
    monkeypatch.setattr(plan.wristcam, "HEADINGS_DEG", (0, 90))
    monkeypatch.setattr(register, "rest_heading_deg", lambda kin: 0.)
    assert len(plan.viewpoints(exp, "upright")) == 2
    choices = plan.viewpoints(exp, "tilted")
    assert len(choices) == 8
    for yaw in (0, 90):
        poses = [pose for heading, pose in choices if heading == yaw]
        assert len(poses) == 4
        for pose in poses:
            np.testing.assert_allclose(pose[:3, 3], [0., 0., .10])
            assert pose[2, 2] == pytest.approx(-np.cos(np.deg2rad(10.)))
        expected = register._hold_pose([0., 0., .10], yaw, "x" if yaw == 0 else "y", 10)
        np.testing.assert_allclose(poses[0], expected)


def test_palette_route_preserves_order_and_refuses_a_missing_heading(monkeypatch):
    exp = SimpleNamespace(cal=SimpleNamespace(world_parts=lambda: [1], kin=None), tag=np.eye(4))
    checked = []

    def check(cal, q, pose):
        checked.append(q[0])
        return q + 1

    monkeypatch.setattr(plan, "checked", check)
    monkeypatch.setattr(plan, "check_pose", lambda *a: None)
    headings = [75, 0, -15, 75]
    steps = plan.palette_route(exp, np.zeros(7), headings)
    assert [s.heading_deg for s in steps] == headings
    assert checked == [0, 1, 2, 3]
    heights = [80, 100, 125, 80]
    crossed = plan.palette_route(exp, np.zeros(7), headings, heights)
    assert [s.sample["height_mm"] for s in crossed] == heights
    np.testing.assert_allclose([s.pose[2, 3] for s in crossed], np.array(heights) / 1000)
    ns = SimpleNamespace(approach_test="palette", palette_headings=headings,
                         palette_heights_mm=heights, palette_offsets_mm=None)
    rows = [{"heading_deg": s.heading_deg, **s.sample} for s in crossed]
    approach._finish(ns, None, rows, {})
    with pytest.raises(ValueError, match="incomplete"):
        approach._finish(ns, None, [{**s, "height_mm": 100} for s in rows], {})
    ns.palette_offsets_mm = [10, -5, 0, 0, 8, 2, -10, 5]
    shifted = plan.palette_route(exp, np.zeros(7), headings, heights, ns.palette_offsets_mm)
    for old, new in zip(crossed, shifted, strict=True):
        delta = np.linalg.inv(old.pose) @ new.pose
        np.testing.assert_allclose(delta[:3, 3] * 1000, [*new.sample["offset_mm"], 0], atol=1e-10)
    with pytest.raises(ValueError, match="incomplete"):
        approach._finish(ns, None, rows, {})
    approach._finish(ns, None, [{"heading_deg": s.heading_deg, **s.sample} for s in shifted], {})
    for step in steps:
        assert step.pose[2, 3] == pytest.approx(.10)
        assert step.pose[2, 2] == -1

    def refuse(cal, q, pose):
        if q[0] == 1:
            raise ValueError("blocked")
        return q + 1

    monkeypatch.setattr(plan, "checked", refuse)
    with pytest.raises(ValueError, match="blocked"):
        plan.palette_route(exp, np.zeros(7), headings)


def test_native_depth_round_trip_and_reject_aligned(tmp_path):
    raw = np.arange(24, dtype=np.uint16).reshape(2, 3, 4)
    cam = SimpleNamespace(depth_metadata={"aligned_to_color": False}, raw_depth=list(raw), stamp_ns=8)
    views = [{}]
    hands = {"wrist_1": SimpleNamespace(camera=cam)}
    approach._native_depth(tmp_path, 3, hands, views)
    np.testing.assert_array_equal(np.load(tmp_path / views[0]["depth_file"])["raw"], raw)
    assert views[0]["stamp_ns"] == 8 and views[0]["role"] == "wrist_1"
    cam.depth_metadata["aligned_to_color"] = True
    with pytest.raises(ValueError, match="native depth"):
        approach._native_depth(tmp_path, 4, hands, views)


def test_palette_height_needs_matching_headings_and_no_adoption():
    headings = ["--palette-headings", "30", "0"]
    for flags in ([], [*headings, "--adopt"], [*headings, "--verify", "id"], [*headings, "60"]):
        with pytest.raises(SystemExit) as error:
            register.main(["--joint", "--palette-heights-mm", "80", "100", *flags])
        assert error.value.code == 2


@pytest.mark.parametrize("flags", [
    ["--palette-offsets-mm", "10", "0"],
    ["--palette-headings", "30", "0", "--palette-offsets-mm", "10", "0", "2"],
    ["--palette-headings", "30", "0", "--palette-offsets-mm", "0", "0", "25", "-25"],
    ["--palette-headings", "30", "0", "--palette-offsets-mm", "0", "0", "-10", "0", "--adopt"],
])
def test_reject_invalid_palette_offsets(flags):
    with pytest.raises(SystemExit) as error:
        register.main(["--joint", *flags])
    assert error.value.code == 2


def test_registration_first_pair_follows_palette_orientation(monkeypatch):
    from tatbot_calib import joint_capture

    kin = SimpleNamespace(n=7, fk=lambda q: np.eye(4), frame=lambda q, frame: np.eye(4))
    eye = np.eye(4)
    eye[1, 3] = .03
    exp = SimpleNamespace(cal=SimpleNamespace(kin=kin, arm="arm"), identity={"edge_m": .046},
                          mounts={"left": (None, None, eye), "right": (None, None, np.eye(4))})
    monkeypatch.setattr(register, "rest_heading_deg", lambda kin: 45.)
    for angle, expected in ((0, 0), (30, 30), (60, 60)):
        exp.tag = register._hold_pose([.3, .1, 0.], angle, "x", 0.)
        poses = joint_capture.Experiment.poses(exp)
        assert len(poses) == len(plan.wristcam.HEADINGS_DEG)
        target = register._hold_pose([.3, .1, plan.wristcam.HEIGHTS_M[1]], expected, "y", 0.)
        np.testing.assert_allclose(poses[0], target, atol=1e-12)


def test_palette_burst_keeps_only_supported_returns_without_mutating_capture():
    from tatbot_calib import joint_capture

    raw = np.array([[0, 0, 0, 0, 10], [0, 0, 0, 10, 20], [0, 0, 20, 20, 30],
                    [0, 30, 30, 31, 40], [99, 99, 99, 99, 99]], dtype=np.uint16)[:, None, :]
    before = raw.copy()
    cam = SimpleNamespace(raw_depth=raw, depth_metadata={"height": 1, "width": 5, "aligned_to_color": False})
    np.testing.assert_array_equal(joint_capture.burst_depth(cam), [[0, 0, 30, 25.5, 30]])
    np.testing.assert_array_equal(raw, before)
    cam.raw_depth = raw[:1]
    with pytest.raises(ValueError, match="complete native"):
        joint_capture.burst_depth(cam)
    cam.raw_depth = raw
    cam.depth_metadata["aligned_to_color"] = True
    with pytest.raises(ValueError, match="complete native"):
        joint_capture.burst_depth(cam)


def test_palette_depth_reports_each_view_without_filling_missing_data(monkeypatch):
    from tatbot_calib import joint_capture

    def plane(camera, transform, center, radius):
        if camera.bad:
            raise ValueError("insufficient depth")
        return -.15

    monkeypatch.setattr(joint_capture, "depth_height", plane)
    hands = {i: SimpleNamespace(camera=SimpleNamespace(raw_depth=[None]*5, bad=i)) for i in (0, 1)}
    views = [{"base_from_camera": np.eye(4)} for _ in hands]
    approach._palette_depth(SimpleNamespace(identity={"edge_m": .046}), hands, views, np.zeros(3))
    assert views[0]["depth_z_m"] == -.15 and views[0]["depth_median_frames"] == 5
    assert "depth_z_m" not in views[1] and views[1]["depth_refusal"] == "insufficient depth"


def test_independent_ball_tour_executes_transits_and_records_only_measured_views(tmp_path, monkeypatch):
    from tatbot_calib import paired_route

    cal = SimpleNamespace(partner_headings=None, mount_in_tcp=np.eye(3), run=SimpleNamespace(dir=tmp_path), rig=SimpleNamespace(joints=lambda: np.zeros(7)),
                          say=lambda *a: None, log=lambda *a: None)
    hand = SimpleNamespace(cal=cal, base_from_tag=np.eye(4), holds=[], detector=None, gauge=None,
                           cad_mount=lambda: np.eye(4))
    steps = [plan.Step(np.eye(4), np.zeros(7), 0),
             plan.Step(np.eye(4), np.zeros(7), 0, heading_deg=30, sample={"height_mm": 125, "tilt_deg": -12})]
    calls = []
    monkeypatch.setattr(paired_route, "plan", lambda exp, q, first: steps)
    monkeypatch.setattr(approach.station, "require_fresh", lambda *a: None)
    monkeypatch.setattr(approach, "_move", lambda cal, step, n: (np.zeros(7), calls.append(n)))
    monkeypatch.setattr(program, "_preflight", lambda *a: None)
    frames = iter([None, {"frames": 5}])
    hand.grab = lambda *a: next(frames)
    assert approach.reference_holds(hand, (None, 0)) == [{"frames": 5}]
    assert calls == [0, 1] and cal.reference_schedule == [[30, 125, -12]]
    hand.grab = lambda *a: None
    with pytest.raises(ValueError, match="missing palette tag"):
        approach.reference_holds(hand, (None, 0))


@pytest.mark.parametrize("off_mm, aimed_mm", [(2., 0.), (8., 8.)])
def test_the_route_aims_where_the_wrist_camera_first_sees_the_tag(tmp_path, monkeypatch, off_mm, aimed_mm):
    from tatbot_calib import paired_route

    seen = np.eye(4)
    seen[1:3, 3] = off_mm / 1000, -off_mm / 2000
    cal = SimpleNamespace(partner_headings=None, mount_in_tcp=np.eye(3), ball=np.array([.1, .2, .3]), run=SimpleNamespace(dir=tmp_path), rig=SimpleNamespace(joints=lambda: np.zeros(7)),
                          say=lambda *a: None, log=lambda *a: None)
    hand = SimpleNamespace(cal=cal, base_from_tag=np.eye(4), holds=[], detector=None,
                           gauge={"mount_from_camera": np.eye(4).tolist()})
    hand.grab = lambda *a: {"frames": 5, "base_from_mount": np.eye(4), "camera_from_tag": seen}
    steps = [plan.Step(np.eye(4), np.zeros(7), 0, heading_deg=30, sample={"height_mm": 100, "tilt_deg": 0})]
    aims = []
    monkeypatch.setattr(paired_route, "plan", lambda exp, q, first: aims.append(exp.tag[:3, 3] * 1000) or steps)
    monkeypatch.setattr(approach.station, "require_fresh", lambda *a: None)
    monkeypatch.setattr(approach, "_move", lambda *a: (np.zeros(7), None))
    monkeypatch.setattr(program, "_preflight", lambda *a: None)
    assert len(approach.reference_holds(hand, (None, 0))) == 1
    np.testing.assert_allclose(aims, [[0., 0., 0.], [0., aimed_mm, 0.]], atol=1e-9)   # across, never down
    np.testing.assert_allclose(cal.ball, [.1, .2 + aimed_mm / 1000, .3])
    assert hand.base_from_tag[1, 3] == 0.
    seen[1, 3] = .03
    with pytest.raises(ValueError, match="30 mm from where the overhead does"):
        approach.reference_holds(hand, (None, 0))


@pytest.mark.parametrize("side", [1, -1])
def test_the_route_passes_the_tag_so_it_stands_further_inside_either_cameras_picture(monkeypatch, side):
    """2026-12-27: both cameras, on opposite sides of the tool, held the tag's white border 6 px off the top edge."""
    from tatbot_calib import halo, paired_route

    mount = np.eye(4)   # beside the tool and looking down it, its picture's top toward the tool
    mount[:3, :3] = np.array([[side, 0, 0], [0, side, 0], [0, 0, 1.]])
    mount[1, 3] = side * .06
    tip = np.eye(4)
    tip[2, 3] = .1
    monkeypatch.setattr(plan, "checked", lambda cal, q, pose: q)
    monkeypatch.setattr(plan, "check_pose", lambda *a: None)
    hand = SimpleNamespace(cal=SimpleNamespace(kin=None, mount_in_tcp=np.eye(3)), gauge={"mount_from_camera": mount})
    tag, rows = np.eye(4), []
    for past in ((0., 0.), approach._past_tag(hand)):
        exp = SimpleNamespace(cal=hand.cal, tag=tag, past=past)
        upright = [s.pose for s in paired_route._steps(exp, np.zeros(7), (30, -60), False)
                   if s.sample and s.sample["tilt_deg"] == 0]
        rows.append([(np.linalg.inv(pose @ np.linalg.inv(tip) @ mount) @ tag)[1, 3] for pose in upright])
    np.testing.assert_allclose(np.subtract(*rows[::-1]), approach.PAST_TAG_M)    # +y is down the picture, at both headings
    assert halo.tool_pose(np.zeros(3), 0.)[2, 2] == pytest.approx(-1.)
