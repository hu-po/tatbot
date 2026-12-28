"""Synthetic two-camera data with independent pose and ordering failures."""

from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from fiducials import tag_model_corners
from scipy.spatial.transform import Rotation
from tatbot_calib import approach, approach_plan, halo, paired_route, paired_wrist, register


def _scene():
    k = np.array([[620.0, 0.0, 640.0], [0.0, 625.0, 360.0], [0.0, 0.0, 1.0]])
    corners = np.c_[tag_model_corners(0.046), np.ones(4)]
    eyes = {}
    data = {}
    for i, sign in enumerate((1, -1)):
        name = f"wrist_{i}"
        eye = np.eye(4)
        eye[:3, 3] = [sign * 0.045, 0, -0.11]
        data[name] = eye.copy()
        eye[:3, 3] += [0.002, sign * 0.0002, 0.001]
        eye[:3, :3] = Rotation.from_euler("x", sign * 0.001).as_matrix()
        eyes[name] = [str(i), eye.tolist()]
    rows = []
    for yaw, height, tilt, group in paired_route.schedule(90, 0):
        if group is None:
            continue
        base = halo.tool_pose(
            [0.0, 0.0, height / 1000], np.radians(yaw), np.radians(tilt), np.radians(yaw + 90)
        )
        views = []
        for role, m in data.items():
            pc = (np.linalg.inv(base @ m) @ corners.T)[:3].T.copy()
            uv = cv2.projectPoints(pc, np.zeros(3), np.zeros(3), k, np.zeros(5))[0].reshape(4, 2)
            native = {"center_m": pc.mean(axis=0).tolist(), "rms_m": 0.001}
            views.append({"role": role, "pixels": uv.tolist(), "k": k.tolist(), "dist": [0.0] * 5, "native": native})
        rows.append(
            {
                "step": len(rows),
                "group": group,
                "height_mm": height,
                "tilt_deg": tilt,
                "heading_deg": yaw,
                "base_from_mount": base.tolist(),
                "views": views,
            }
        )
    return rows, {"eyes": eyes, "palette": {"edge_m": 0.046}}, data


def test_joint_fit_recovers_both_mounts_without_overhead_truth():
    rows, binding, true = _scene()
    seed = np.eye(4)
    seed[:3, 3] += [0.005, -0.01, 0.002]
    result = paired_wrist.calibrate(rows, binding, seed)
    assert not result["adopted"] and not result["why"]
    for role in true:
        np.testing.assert_allclose(result["mount_from_camera"][role], true[role], atol=2e-6)
    np.testing.assert_allclose(result["base_from_tag"], np.eye(4), atol=2e-6)
    assert [s["candidate"]["count"] for s in result["scores"].values()] == [12, 6, 3]
    assert result["scores"]["heading"]["candidate"]["center_rms_mm"] < 1.0e-4
    for row in rows:
        if row["group"] != "fit":
            for view in row["views"]:
                view["pixels"] = (np.array(view["pixels"]) + [7.0, 0.0]).tolist()
    bad = paired_wrist.calibrate(rows, binding, seed)
    assert bad["why"]
    assert bad["mount_from_camera"] == result["mount_from_camera"]


def test_reject_missing_mixed_or_degenerate_views():
    rows, binding, _ = _scene()
    with pytest.raises(ValueError, match="incomplete"):
        paired_wrist.calibrate(rows[:-1], binding, np.eye(4))
    rows[1]["views"].reverse()
    with pytest.raises(ValueError, match="changed role"):
        paired_wrist.calibrate(rows, binding, np.eye(4))
    rows[1]["views"].reverse()
    for row in rows:
        row["base_from_mount"] = rows[0]["base_from_mount"]
    with pytest.raises(ValueError):
        paired_wrist.calibrate(rows, binding, np.eye(4))


def test_checked_route_and_candidate_only(monkeypatch):
    calls = []
    exp = SimpleNamespace(
        tag=np.eye(4), cal=SimpleNamespace(kin=None, world_parts=lambda: [1], say=calls.append)
    )
    monkeypatch.setattr(register, "rest_heading_deg", lambda kin: 30)
    monkeypatch.setattr(approach_plan, "checked", lambda cal, q, pose: q + 1)
    monkeypatch.setattr(approach_plan, "check_pose", lambda *args: None)
    route = approach_plan.plan(exp, np.zeros(7), "paired-wrist")
    assert route[-1].q[0] == len(route)
    assert len([s for s in route if s.sample]) == 21
    assert {s.sample["height_mm"] for s in route if s.sample} == {100, 112, 125}
    with pytest.raises(SystemExit):
        register.main(["--joint", "--approach-test", "paired-wrist", "--adopt"])
    with pytest.raises(ValueError, match="missing"):
        approach._finish(
            SimpleNamespace(approach_test="paired-wrist"), SimpleNamespace(binding={}, tag=np.eye(4)), [], {}
        )


def test_fit_is_independent_of_robot_base_origin_and_tag_yaw():
    rows, binding, true = _scene()
    target = np.eye(4)
    target[:3, :3] = Rotation.from_euler("z", 1.6).as_matrix()
    target[:3, 3] = [.45, .02, -.19]
    for row in rows:
        row["base_from_mount"] = (target @ row["base_from_mount"]).tolist()
    seed = target.copy()
    seed[:3, 3] += [.002, .008, .003]
    result = paired_wrist.calibrate(rows, binding, seed)
    assert not result["why"]
    np.testing.assert_allclose(result["base_from_tag"], target, atol=2e-6)
    for role in true:
        np.testing.assert_allclose(result["mount_from_camera"][role], true[role], atol=2e-6)


def test_recapture_pairs_are_fresh_bounded_and_stationary(monkeypatch):
    q = np.zeros(7)
    log = []
    cal = SimpleNamespace(rig=SimpleNamespace(joints=lambda: q), log=lambda *a: log.append(a), say=lambda msg: None)
    hands = {"left": "left", "right": "right"}
    exp = SimpleNamespace(cal=cal, mounts=dict.fromkeys(hands, (None, None, None)))
    monkeypatch.setattr(approach.program, "_preflight", lambda c: None)
    frames = iter([1, None, None, 2, 3, 4])
    monkeypatch.setattr(approach.joint_capture, "observation", lambda *a: next(frames))
    assert approach._observe_pair(exp, hands, 7, q, 3)[0] == [3, 4]
    assert [r[1]["missing"] for r in log] == [["right"], ["left"]]
    frames = iter([None, 1, None, 2, None, 3])
    assert approach._observe_pair(exp, hands, 7, q, 3)[0] == [None, 3]
    frames = iter([None, 1])
    cal.rig.joints = lambda: q + 0.01
    with pytest.raises(ValueError, match="moved"):
        approach._observe_pair(exp, hands, 7, q, 3)


def test_border_retry_preserves_real_coordinates_and_ambiguity():
    calls = []
    frame = np.zeros((100, 120, 3), np.uint8)
    corners = np.array([[36, 36], [36, 60], [60, 60], [60, 36]])
    hit = SimpleNamespace(corners_px=corners)

    def detect(camera, image, stamp, **kwargs):
        calls.append(image.shape)
        assert camera == "wrist" and stamp == 49
        if kwargs:
            assert kwargs == {"crop_offset": (-45, -45), "full_shape": (100, 120)}
            return [hit]
        return primary

    primary = [hit, hit]
    detector = paired_wrist.BorderRetry(
        SimpleNamespace(detect=detect, config=SimpleNamespace(adaptive_window_max=45))
    )
    assert detector.detect("wrist", frame, 49) == primary
    assert calls == [frame.shape]
    primary = []
    assert detector.detect("wrist", frame, 49) == [hit]
    assert calls[-1] == (190, 210, 3)
    corners[0, 0] = 22
    assert detector.detect("wrist", frame, 49) == [hit]
    corners[0, 0] = 21
    assert not detector.detect("wrist", frame, 49)


def test_depth_never_steers_stereo_or_common_pose():
    rows, binding, _ = _scene()
    reference = paired_wrist.calibrate(rows, binding, np.eye(4))
    for row in rows:
        if row["group"] != "fit":
            row["views"][1]["native"]["center_m"][1] += 0.004
    replay = paired_wrist.calibrate(rows, binding, np.eye(4))
    assert replay["mount_from_camera"] == reference["mount_from_camera"]
    assert replay["scores"]["heading"]["candidate"]["depth_gap_rms_mm"] == pytest.approx(4)
    for row in rows:
        if row["group"] == "fit":
            row["views"][1]["native"]["center_m"][2] += 0.002
    fit = paired_wrist.calibrate(rows, binding, np.eye(4))
    assert fit["mount_from_camera"] == reference["mount_from_camera"]
    assert fit["why"] == reference["why"]
    assert fit["depth"]["diagnostic_only"]
    assert fit["scores"]["fit"]["candidate"]["depth_gap_rms_mm"] == pytest.approx(2, abs=2e-5)
    assert any("depth disagreement exceeds" in why for why in fit["depth"]["why"])


def test_invalid_depth_and_changed_holdout_camera_are_refused():
    rows, binding, _ = _scene()
    for row in rows:
        if row["group"] == "heading":
            row["views"][0]["k"][0][0] += 1
    with pytest.raises(ValueError, match="changed intrinsics"):
        paired_wrist.calibrate(rows, binding, np.eye(4))
    view = rows[0]["views"][0]
    view["native"]["rms_m"] = float("nan")
    with pytest.raises(ValueError, match="invalid native"):
        paired_wrist.calibrate(rows, binding, np.eye(4))
    del view["native"]
    with pytest.raises(ValueError, match="missing native"):
        paired_wrist.calibrate(rows, binding, np.eye(4))


def test_staged_stereo_freezes_relative_pose_and_reports_camera_local_depth():
    rows, binding, true = _scene()
    first, second = true
    expected = np.linalg.inv(true[second]) @ true[first]
    result = paired_wrist.calibrate(rows, binding, np.eye(4))
    staged = result["staged_stereo"]
    assert result["mount_from_camera"] == staged["mount_from_camera"]
    assert staged["roles"] == [first, second]
    np.testing.assert_allclose(staged["second_from_first"], expected, atol=2e-6)
    mounts = staged["mount_from_camera"]
    for role in true:
        np.testing.assert_allclose(mounts[role], true[role], atol=2e-6)
    np.testing.assert_allclose(np.linalg.inv(mounts[second]) @ mounts[first], staged["second_from_first"], atol=1e-12)
    for group, score in staged["scores"].items():
        assert score["steps"] == [r["step"] for r in rows if r["group"] == group]
        np.testing.assert_allclose(score["stereo_edges_mm"], 46, atol=0.001)
        for samples in score["native_minus_stereo_z_mm"].values():
            np.testing.assert_allclose(samples, 0, atol=0.001)

    # Depth never steers either optical stage. Only its independent checks should change.
    for row in rows:
        row["views"][1]["native"]["center_m"][2] += 0.004
    changed = paired_wrist.calibrate(rows, binding, np.eye(4))["staged_stereo"]
    assert changed["mount_from_camera"] == mounts
    for score in changed["scores"].values():
        np.testing.assert_allclose(score["native_minus_stereo_z_mm"][second], 4, atol=0.001)
        np.testing.assert_allclose(score["native_minus_stereo_z_mm"][first], 0, atol=0.001)


def test_staged_stereo_independent_of_withheld_pixels_and_arm_frame():
    rows, binding, _ = _scene()
    reference = paired_wrist.calibrate(rows, binding, np.eye(4))["staged_stereo"]
    for row in rows:
        if row["group"] != "fit":
            for view in row["views"]:
                view["pixels"] = (np.array(view["pixels"]) + [7.0, 0.0]).tolist()
    changed = paired_wrist.calibrate(rows, binding, np.eye(4))["staged_stereo"]
    assert changed["mount_from_camera"] == reference["mount_from_camera"]
    assert any("corner RMS" in reason for reason in changed["why"])
    for row in rows:
        row["base_from_mount"][0][3] += row["step"] * 0.0001
    seed = np.eye(4)
    seed[:3, 3] += 0.001
    shifted = paired_wrist.calibrate(rows, binding, seed)["staged_stereo"]
    assert shifted["second_from_first"] == reference["second_from_first"]


def test_unavailable_optical_fit_never_falls_back_to_depth(monkeypatch):
    rows, binding, _ = _scene()

    def fail(*args, **kwargs):
        raise cv2.error("no stereo fit")

    monkeypatch.setattr(cv2, "stereoCalibrate", fail)
    with pytest.raises(ValueError, match="no stereo fit"):
        paired_wrist.calibrate(rows, binding, np.eye(4))


def test_single_camera_range_check_detects_depth_scale_without_hand_eye(monkeypatch):
    rows, binding, _ = _scene()
    for row in rows:
        row["views"][1]["native"]["center_m"][2] *= 1.012
    result = paired_wrist.calibrate(rows, binding, np.eye(4))
    depth = result["depth"]["by_role"][list(binding["eyes"])[1]]
    assert depth["scale"] == pytest.approx(1 / 1.012)
    assert depth["scores"]["heading"]["scaled_rms_mm"] < 1e-5
    for item in result["depth_observations"]:
        left, right = item["range_check"].values()
        assert left["native_minus_pnp_z_mm"] == pytest.approx(0, abs=1e-5)
        assert right["native_to_pnp_ratio"] / left["native_to_pnp_ratio"] == pytest.approx(1.012)
        assert right["corner_rms_px"] < 1e-4
    view = rows[0]["views"][1]
    reduced = paired_wrist._check_range(view, tag_model_corners(0.023))
    assert reduced["native_to_pnp_ratio"] == pytest.approx(2.024)
    monkeypatch.setattr(cv2, "solvePnP", lambda *a, **kw: (False, None, None))
    assert "why" in paired_wrist._check_range(view, tag_model_corners(0.046))


def test_split_and_shift_preserve_withheld_conditions(monkeypatch):
    exp = SimpleNamespace(tag=np.eye(4), cal=SimpleNamespace(kin=None, say=lambda line: None))
    monkeypatch.setattr(register, "rest_heading_deg", lambda kin: 0)
    monkeypatch.setattr(paired_route, "quadrants", lambda tag, home: iter([(0, -90)]))
    monkeypatch.setattr(approach_plan, "checked", lambda cal, q, pose: q + 1)
    monkeypatch.setattr(approach_plan, "check_pose", lambda *args: None)
    original = paired_route._steps
    attempts = []

    def checked(exp, start, pair, split):
        attempts.append((pair, split))
        if pair[0] != -10:
            raise ValueError("no checked path")
        yield from original(exp, start, pair, split)

    monkeypatch.setattr(paired_route, "_steps", checked)
    route = paired_route.plan(exp, np.zeros(7))
    assert attempts == [((0, -90), False), ((0, -90), True), ((10, -80), True), ((-10, -100), True)]
    assert route[-1].q[0] == len(route) == len(list(paired_route.schedule(-10, -100))) + 1
    rows = [dict(step.sample, heading_deg=step.heading_deg) for step in route if step.sample]
    paired_wrist._check_schedule(rows)
    assert len(rows) == 21
    attempts.clear()
    paired_route.plan(exp, np.zeros(7), first=(-10, -100))   # the other camera's route comes before the square's own
    assert attempts == [((-10, -100), False)]


def test_shadow_retry_uses_raw_edges_and_requires_one_supported_square():
    from fiducials.detector import Detection

    gray = np.full((170, 190), 120, dtype=np.uint8)
    gray[40:120, 50:130] = 20
    square = np.array([[50., 40.], [130., 40.], [130., 120.], [50., 120.]])
    hit = Detection("wrist", 1, square, 42, 80.)
    proposed = [hit]

    def detect(camera, image, stamp, **kwargs):
        if kwargs or image.ndim == 3:
            return []
        assert image.dtype == np.uint8 and image.shape == gray.shape
        if image.any():
            # Isolated sensor noise must not be amplified into a saturated dot.
            assert image[85, 90] < 255
        return proposed

    retry = paired_wrist.BorderRetry(SimpleNamespace(
        detect=detect, config=SimpleNamespace(adaptive_window_max=45, min_side_px=8.0)))
    gray[85, 90] = 80
    frame = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    found = retry.detect("wrist", frame, 42)
    assert len(found) == 1
    np.testing.assert_allclose(found[0].corners_px, square - .5, atol=.1)
    assert found[0].tag_id == 1 and found[0].timestamp_ns == 42
    assert not retry.detect("wrist", np.zeros_like(frame), 42)
    proposed.append(hit)
    assert not retry.detect("wrist", frame, 42)
    assert retry.normalized_hits == 1


def test_relative_depth_has_no_arm_pose_or_withheld_inputs():
    rows, binding, true = _scene()
    a, b = true.values()
    ref = paired_wrist.calibrate(rows, binding, np.eye(4))["staged_stereo"]["relative_depth"]
    assert ref["diagnostic_only"] and "mount_from_camera" not in ref
    np.testing.assert_allclose(ref["second_from_first"], np.linalg.inv(b) @ a, atol=2e-6)
    for group in ref["scores"].values():
        for metric in ("depth_gap_rms_mm", "edge_rms_mm", "ray_gap_rms_mm"):
            assert group["candidate"][metric] < 1e-4
    for row in rows:
        row["base_from_mount"][0][3] += 0.001 * np.sin(row["step"])
        if row["group"] == "heading":
            row["views"][0]["native"]["center_m"][0] += 0.003
    changed = paired_wrist.calibrate(rows, binding, np.eye(4))["staged_stereo"]["relative_depth"]
    assert changed["second_from_first"] == ref["second_from_first"]
    assert changed["scores"]["heading"]["candidate"]["depth_gap_rms_mm"] == pytest.approx(3)


def test_relative_failure_does_not_veto_other_fits(monkeypatch):
    rows, binding, _ = _scene()

    def failed(*args):
        raise ValueError("no depth fit")

    monkeypatch.setattr(paired_wrist.relative_depth, "_fit", failed)
    result = paired_wrist.calibrate(rows, binding, np.eye(4))
    staged = result["staged_stereo"]
    assert not result["why"] and "mount_from_camera" in staged
    assert "no depth fit" in staged["relative_depth"]["why"][0]


def test_joint_registration_uses_separate_retry_counts_per_eye_and_burst(monkeypatch):
    from contextlib import nullcontext

    from tatbot_calib import joint_capture

    shared = object()
    camera = SimpleNamespace(raw_depth=[1], k=np.eye(3), dist=np.zeros(5))
    hands = {role: SimpleNamespace(camera=camera, detector=shared) for role in ("left", "right")}
    exp = object.__new__(joint_capture.Experiment)
    exp.cal = SimpleNamespace()
    exp.hands = lambda: nullcontext(hands)
    monkeypatch.setattr(joint_capture.program, "_preflight", lambda cal: None)

    def check(pair):
        left, right = pair.values()
        assert left.detector.detector is right.detector.detector is shared
        assert left.detector is not right.detector
        counts = iter((2, 1))

        def grab(label, q):
            left.detector.normalized_hits += next(counts)
            return {"pixels": np.zeros((4, 2)), "base_from_mount": np.eye(4), "frames": 5}

        left.grab = grab
        for count in (2, 1):
            view = joint_capture.observation(left, np.eye(4), "left", np.zeros(7))
            assert view["normalized_frames"] == count
            assert right.detector.normalized_hits == 0
        right.grab = lambda label, q: None
        assert joint_capture.observation(right, np.eye(4), "right", np.zeros(7)) is None

    exp._holds = check
    exp.stereo()


def test_tilt_comparison_does_not_require_a_known_camera_mount():
    rows, binding, _ = _scene()
    result = paired_wrist.calibrate(rows, binding, np.eye(4))["staged_stereo"]["relative_depth"]
    for group, count in (("fit", 4), ("heading", 1), ("distance", 2)):
        tilts = result["scores"][group]["candidate"]["opposite_tilts"]
        assert len(tilts) == count
        for pair in tilts:
            plus, minus = (rows[i] for i in pair["steps"])
            assert plus["tilt_deg"] == -minus["tilt_deg"] > 0
            assert pair["fk"]["angle_deg"] == pytest.approx(2 * plus["tilt_deg"])
            assert pair["stereo"] == pytest.approx(pair["fk"], abs=1e-5)


def test_tilt_comparison_preserves_signed_axial_motion_across_frames():
    plus = {"step": 1, "base_from_mount": np.eye(4)}
    minus = {"step": 2, "base_from_mount": np.eye(4)}
    minus["base_from_mount"][:3, :3] = Rotation.from_euler("y", 24, degrees=True).as_matrix()
    minus["base_from_mount"][:3, 3] = [.04, -.003, .001]
    # Stereo measures a larger turn and travel in the opposite direction.
    points = tag_model_corners(0.046) + [.02, .01, .15]
    moved = Rotation.from_euler("x", 25, degrees=True).apply(points) + [.002, -.02, .03]
    pair = paired_wrist.relative_depth._contrast(plus, minus, {1: moved, 2: points})
    assert pair["fk"] == pytest.approx({"angle_deg": 24, "axial_mm": -3})
    assert pair["stereo"] == pytest.approx({"angle_deg": 25, "axial_mm": 2})
    with pytest.raises(ValueError, match="ambiguous"):
        paired_wrist.relative_depth._contrast(plus, minus, {1: points, 2: points})


def test_unsupported_plane_withholds_depth_only():
    rows, binding, _ = _scene()
    expected = paired_wrist.calibrate(rows, binding, np.eye(4))
    view = rows[0]["views"][0]
    del view["native"]
    view["depth_refusal"] = "insufficient support"
    result = paired_wrist.calibrate(rows, binding, np.eye(4))
    assert result["mount_from_camera"] == expected["mount_from_camera"]
    assert not result["why"] and result["depth"]["why"] == ["insufficient support"]
    assert "depth_gap_mm" not in result["scores"]["fit"]["candidate"]
