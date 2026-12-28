"""Tests for tatbot_session.constellation: multi-modal fusion, 3-view triangulation,
and compliance-regularized non-rigid tissue warping.
"""
from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from tatbot_session import state
from tatbot_session.constellation import (
    COMPLIANCE_PROFILES,
    CameraIntrinsics,
    CoarsePosePrior,
    ConstellationReference,
    ConstellationTracker,
    OverheadObservation,
    WristObservation,
    calibrate_overhead_bias,
    fit_constellation_frame,
    pool_reference_seeds,
    project_points,
    triangulate_reference,
)


def _make_intrinsics() -> CameraIntrinsics:
    k = np.array([[640.0, 0.0, 640.0], [0.0, 640.0, 360.0], [0.0, 0.0, 1.0]], dtype=float)
    dist = np.array([-0.05, 0.02, 0.001, -0.001, 0.0], dtype=float)
    return CameraIntrinsics(k=k, dist=dist)


def _make_cam_pose(pos: tuple[float, float, float], look_at: tuple[float, float, float]) -> np.ndarray:
    """Build base_from_cam with +z pointing from pos toward look_at."""
    p = np.asarray(pos, float)
    z = np.asarray(look_at, float) - p
    z /= np.linalg.norm(z)
    ref = np.array([1.0, 0.0, 0.0]) if abs(z[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    x = np.cross(ref, z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    t_bc = np.eye(4, dtype=float)
    t_bc[:3, 0], t_bc[:3, 1], t_bc[:3, 2], t_bc[:3, 3] = x, y, z, p
    return t_bc


def _make_scalp_constellation() -> dict[int, np.ndarray]:
    """Four 3D fiducial squares arranged around a curved dome centered near (0.31, 0.09, 0.06)."""
    specs = [
        (414, np.array([0.345, 0.060, 0.056]), 0.019),
        (415, np.array([0.310, 0.135, 0.050]), 0.019),
        (444, np.array([0.344, 0.102, 0.056]), 0.012),
        (445, np.array([0.274, 0.075, 0.074]), 0.011),
    ]
    out: dict[int, np.ndarray] = {}
    for mid, ctr, edge in specs:
        h = 0.5 * edge
        local = np.array([[-h, -h, 0.0], [h, -h, 0.0], [h, h, 0.0], [-h, h, 0.0]])
        out[mid] = ctr[None, :] + local
    return out


@pytest.mark.parametrize(("skip", "constellation"), [(True, True), (False, True), (True, False)])
def test_tracker_selects_gauge_frames_or_constellation_anchors(tmp_path, skip, constellation):
    from types import SimpleNamespace
    from unittest.mock import Mock, patch

    import cv2
    from tatbot_session.track import Tracker

    ref = ConstellationReference(_make_scalp_constellation())
    ex = SimpleNamespace(run_dir=tmp_path, stack={"page": {}}, overhead=np.eye(4), overhead_at=1., _curved=lambda: False)
    cfg = {"skip_gauge_seed": skip, "constellation_ref": ref.to_dict() if constellation else None}
    tracker = Tracker(ex, None, None, {"tip_cam_m": [0., 0., 0.]}, cfg)
    touches = tmp_path / "touches"
    touches.mkdir()
    depth = np.array([[123]], dtype=np.uint16)
    np.savez(touches / "gauge-0.npz", depth_raw=depth, meta="{}", q=np.zeros(7))
    assert cv2.imwrite(str(touches / "gauge-0.png"), np.zeros((1, 1, 3), dtype=np.uint8))
    tracker._submit = Mock()
    with patch.object(np, "load", wraps=np.load) as load:
        tracker._seed(0.)
    if skip and constellation:
        load.assert_not_called()
        tracker._submit.assert_not_called()
        centers = ref.centers()[:, :2]
        np.testing.assert_allclose([u for _, u, _ in tracker.field.samples][:len(centers)], centers)
    else:
        load.assert_called_once()
        assert load.call_args.args[0] == touches / "gauge-0.npz"
        tracker._submit.assert_called_once()
        assert tracker._submit.call_args.args[0] == "gauge-0"
        np.testing.assert_array_equal(tracker._submit.call_args.args[3], depth)
        assert not tracker.field.samples


def test_triangulate_reference_removes_single_view_depth_bias():
    true_corners = _make_scalp_constellation()
    intr = _make_intrinsics()
    apex = (0.31, 0.09, 0.06)

    # Corrupt initial depth by +4 mm Z bias (typical stereo depth offset)
    biased_init = {m: c + np.array([0.0, 0.0, 0.004]) for m, c in true_corners.items()}
    cam_poses = [
        _make_cam_pose((0.31, 0.09, 0.18), apex),
        _make_cam_pose((0.31, 0.17, 0.16), apex),
        _make_cam_pose((0.31, 0.01, 0.16), apex),
    ]
    views = []
    for i, t_bc in enumerate(cam_poses):
        px = {m: project_points(true_corners[m], t_bc, intr) for m in (414, 415, 444)}
        if i == 0:
            px[445] = project_points(true_corners[445], t_bc, intr)
        views.append(WristObservation(f"wrist_view_{i}", t_bc, intr, px, sigma_px=0.5))

    ref = triangulate_reference(biased_init, views, prior_sigma_m=0.010)
    # Multi-view markers (414, 415, 444) should recover true 3D position to < 0.3 mm
    for m in (414, 415, 444):
        err_mm = float(np.linalg.norm(ref.corners_base[m] - true_corners[m], axis=1).mean() * 1000.0)
        assert err_mm < 0.3, f"marker {m} triangulation err {err_mm:.2f} mm"
    # Round-trip serialization
    restored = ConstellationReference.from_dict(ref.to_dict())
    for m in ref.marker_ids():
        np.testing.assert_allclose(restored.corners_base[m], ref.corners_base[m], atol=1e-9)


def test_multimodal_fusion_cancels_overhead_bias_and_ignores_invalid_prior():
    ref_corners = _make_scalp_constellation()
    intr = _make_intrinsics()
    static_ov_bias = np.array([-0.0025, -0.0073, 0.0049])
    ov_setup = {m: c + static_ov_bias for m, c in ref_corners.items() if m in (414, 415, 444)}
    ref = ConstellationReference(ref_corners, calibrate_overhead_bias(ref_corners, ov_setup))

    # Apply a known rigid head shift: 6 mm translation + 4 deg rotation
    center = ref.centers().mean(axis=0)
    r_true = Rotation.from_euler("xyz", [2.5, -1.8, 3.0], degrees=True).as_matrix()
    t_true = np.array([0.005, -0.003, 0.002]) - (r_true - np.eye(3)) @ center

    t_bc = _make_cam_pose((0.31, 0.04, 0.16), (0.32, 0.09, 0.06))
    w_px = {m: project_points(ref_corners[m] @ r_true.T + t_true, t_bc, intr) for m in (414, 444)}
    ov_cur = {m: ref_corners[m] @ r_true.T + t_true + static_ov_bias for m in (414, 415, 444)}
    # Invalid (lost) face tracker reporting wildly wrong pose must be completely ignored
    bad_prior = CoarsePosePrior(
        source="headd",
        rot=Rotation.from_euler("xyz", [30.0, -25.0, 40.0], degrees=True).as_matrix(),
        trans=np.array([0.20, -0.15, 0.10]),
        sigma_pos_m=0.005,
        sigma_rot_rad=0.05,
        valid=False,
    )

    tracker = ConstellationTracker(ref, profile="scalp_rigid")
    field = tracker.update(
        wrist=[WristObservation("wrist_1", t_bc, intr, w_px)],
        overhead=OverheadObservation(ov_cur),
        priors=[bad_prior],
    )
    assert field.locked
    assert field.modalities_used == ("wrist_1", "overhead")
    assert field.reproj_rms_px is not None and field.reproj_rms_px < 0.1
    assert not field.peel_flags

    p_hat, n_hat = field.apply_point_normal(center, np.array([0.0, 0.0, 1.0]))
    p_true = r_true @ center + t_true
    n_true = r_true @ np.array([0.0, 0.0, 1.0])
    assert np.linalg.norm(p_hat - p_true) * 1000.0 < 0.1
    assert math.degrees(math.acos(float(np.clip(np.dot(n_hat, n_true), -1.0, 1.0)))) < 0.05


def test_dual_wrist_cameras_fuse_complementary_marker_subsets():
    ref_corners = _make_scalp_constellation()
    intr = _make_intrinsics()
    ref = ConstellationReference(ref_corners)
    center = ref.centers().mean(axis=0)
    r_true = Rotation.from_euler("xyz", [-2.0, 3.0, -1.5], degrees=True).as_matrix()
    t_true = np.array([-0.004, 0.005, -0.002]) - (r_true - np.eye(3)) @ center

    # wrist_1 sees only 414; wrist_2 (opposite side of pen) sees only 415 and 445
    t_w1 = _make_cam_pose((0.36, 0.03, 0.16), (0.32, 0.09, 0.06))
    t_w2 = _make_cam_pose((0.26, 0.15, 0.16), (0.32, 0.09, 0.06))
    obs1 = WristObservation("wrist_1", t_w1, intr, {414: project_points(ref_corners[414] @ r_true.T + t_true, t_w1, intr)})
    obs2 = WristObservation(
        "wrist_2",
        t_w2,
        intr,
        {m: project_points(ref_corners[m] @ r_true.T + t_true, t_w2, intr) for m in (415, 445)},
    )

    tracker = ConstellationTracker(ref, profile="rigid")
    field = tracker.update(wrist=[obs1, obs2])
    assert field.locked
    assert field.modalities_used == ("wrist_1", "wrist_2")
    p_hat = field.apply_point(center)
    assert np.linalg.norm(p_hat - (r_true @ center + t_true)) * 1000.0 < 0.1


def test_blackout_falls_back_to_valid_coarse_prior_and_unlocks_when_all_lost():
    ref_corners = _make_scalp_constellation()
    ref = ConstellationReference(ref_corners)
    tracker = ConstellationTracker(ref, profile="scalp_rigid")

    # Zero valid modalities -> unlocked, holds identity
    lost = tracker.update()
    assert not lost.locked
    assert lost.modalities_used == ()

    # Valid face/body prior bridges a total sticker blackout
    r_prior = Rotation.from_euler("xyz", [1.5, -2.0, 1.0], degrees=True).as_matrix()
    t_prior = np.array([0.003, -0.002, 0.001])
    prior = CoarsePosePrior("headd", r_prior, t_prior, sigma_pos_m=0.004, sigma_rot_rad=0.03, valid=True)
    bridged = tracker.update(priors=[prior])
    assert bridged.locked
    assert bridged.modalities_used == ("headd",)
    np.testing.assert_allclose(bridged.rot, r_prior, atol=1e-4)
    np.testing.assert_allclose(bridged.trans, t_prior, atol=1e-5)


def test_abdomen_compliance_reduces_nonrigid_bulge_and_stretch_error():
    ref_corners = _make_scalp_constellation()
    intr = _make_intrinsics()
    ref = ConstellationReference(ref_corners, {m: np.zeros((4, 3)) for m in ref_corners})
    center = ref.centers().mean(axis=0)

    r_true = Rotation.from_euler("xyz", [1.5, -1.0, 2.0], degrees=True).as_matrix()
    t_true = np.array([0.003, -0.002, 0.001]) - (r_true - np.eye(3)) @ center

    def warp_field(pts: np.ndarray) -> np.ndarray:
        d = pts - center
        r2 = np.sum(d[:, :2] ** 2, axis=1)
        dz = 0.007 * np.exp(-r2 / (2 * 0.050 ** 2))
        return np.column_stack([0.06 * d[:, 0], 0.06 * d[:, 1], dz])

    t_bc = _make_cam_pose((0.31, 0.09, 0.19), tuple(center))
    w_px = {}
    ov_cur = {}
    for m, c4 in ref_corners.items():
        pts_w = c4 @ r_true.T + t_true + warp_field(c4)
        w_px[m] = project_points(pts_w, t_bc, intr)
        ov_cur[m] = pts_w

    pt_target = center + np.array([0.005, 0.005, 0.004])
    pt_true = r_true @ pt_target + t_true + warp_field(pt_target[None, :])[0]

    rigid_field = ConstellationTracker(ref, profile="rigid").update(
        wrist=[WristObservation("wrist_1", t_bc, intr, w_px)],
        overhead=OverheadObservation(ov_cur),
    )
    spongy_field = ConstellationTracker(ref, profile="abdomen_spongy").update(
        wrist=[WristObservation("wrist_1", t_bc, intr, w_px)],
        overhead=OverheadObservation(ov_cur),
    )

    err_rigid_mm = float(np.linalg.norm(rigid_field.apply_point(pt_target) - pt_true) * 1000.0)
    err_spongy_mm = float(np.linalg.norm(spongy_field.apply_point(pt_target) - pt_true) * 1000.0)
    assert err_spongy_mm < err_rigid_mm * 0.65, f"expected spongy ({err_spongy_mm:.2f}) << rigid ({err_rigid_mm:.2f})"

    # Vectorized batch transform matches single-point transform
    pts_batch = np.vstack([pt_target, center])
    nrms_batch = np.array([[0.0, 0.0, 1.0], [0.1, 0.0, 0.995]])
    bp, bn = spongy_field.apply_points_normals(pts_batch, nrms_batch)
    sp, sn = spongy_field.apply_point_normal(pts_batch[0], nrms_batch[0])
    np.testing.assert_allclose(bp[0], sp, atol=1e-12)
    np.testing.assert_allclose(bn[0], sn, atol=1e-12)


def test_scalp_profile_flags_peeling_sticker_outlier():
    ref_corners = _make_scalp_constellation()
    intr = _make_intrinsics()
    ref = ConstellationReference(ref_corners, {m: np.zeros((4, 3)) for m in ref_corners})
    center = ref.centers().mean(axis=0)
    t_bc = _make_cam_pose((0.31, 0.09, 0.19), tuple(center))

    # Rigid head (no move), but marker 415 peeled/shifted by 5 mm
    w_px = {}
    ov_cur = {}
    for m, c4 in ref_corners.items():
        shift = np.array([0.003, 0.004, 0.001]) if m == 415 else np.zeros(3)
        w_px[m] = project_points(c4 + shift, t_bc, intr)
        ov_cur[m] = c4 + shift

    field = ConstellationTracker(ref, profile=COMPLIANCE_PROFILES["scalp_rigid"]).update(
        wrist=[WristObservation("wrist_1", t_bc, intr, w_px)],
        overhead=OverheadObservation(ov_cur),
    )
    assert 415 in field.peel_flags
    assert field.peel_flags[415] > COMPLIANCE_PROFILES["scalp_rigid"].peel_sigma_gate
    # Unpeeled markers stay well below the peel gate
    assert 414 not in field.peel_flags and 444 not in field.peel_flags


def test_shadow_constellation_logs_valid_track_reading_without_mutating_page_filter(tmp_path):
    import json
    from pathlib import Path
    from types import SimpleNamespace

    from tatbot_session.page_filter import PageFilter
    from tatbot_session.reading_log import ReadingLog
    from tatbot_session.track import Tracker

    repo = Path(__file__).resolve().parents[3]
    (tmp_path / "program.json").write_text(json.dumps({"substrate": "silicon_skin", "placement": {"site": "scalp"}}))
    ex = SimpleNamespace(repo=repo, run_dir=tmp_path, arm="xarm", pen=SimpleNamespace(mode="hover"),
                         tool_id=None, overhead_at=1.0)
    log = ReadingLog(ex, None, [])
    try:
        ref_corners = _make_scalp_constellation()
        intr = _make_intrinsics()
        ref = ConstellationReference(ref_corners)
        t_bc = _make_cam_pose((0.31, 0.09, 0.19), (0.31, 0.09, 0.06))
        w_px = {m: project_points(c4, t_bc, intr) for m, c4 in ref_corners.items()}

        trk = Tracker.__new__(Tracker)
        trk.field = PageFilter()
        trk.readings = log
        trk.tracker_modes = {"constellation": "shadow"}
        trk.constellation = None
        trk._constellation_t0 = 1.0
        trk.set_constellation(ref, profile="scalp_rigid", t0=1.0)

        x_before = trk.field.x.copy()
        warp = trk.shadow_constellation(2.5, wrist=[WristObservation("wrist_1", t_bc, intr, w_px)])
        assert warp is not None and warp.locked
        np.testing.assert_allclose(trk.field.x, x_before)

        # Off mode is a strict no-op
        trk.tracker_modes = {"constellation": "off"}
        assert trk.shadow_constellation(3.0, wrist=[WristObservation("wrist_1", t_bc, intr, w_px)]) is None
    finally:
        log.close()

    rows = [json.loads(line) for line in (tmp_path / "track-readings.jsonl").read_text().splitlines()]
    assert len(rows) == 1
    row = rows[0]
    assert row["tracker"] == "constellation"
    assert row["measures"] == "print_motion"
    assert row["reference"] == "since_setup"
    assert row["mode"] == "shadow"
    assert row["count"] == 4
    assert row["value"]["t0"] == 1.0 and row["value"]["t1"] == 2.5
    assert len(row["value"]["matrix"]) == 4


def test_maybe_shadow_constellation_pops_obs_and_logs_from_frame_row(tmp_path):
    import json
    from pathlib import Path
    from types import SimpleNamespace

    from tatbot_session.page_filter import PageFilter
    from tatbot_session.reading_log import ReadingLog
    from tatbot_session.track import Tracker

    repo = Path(__file__).resolve().parents[3]
    (tmp_path / "program.json").write_text(json.dumps({"substrate": "silicon_skin", "placement": {"site": "scalp"}}))
    ex = SimpleNamespace(repo=repo, run_dir=tmp_path, arm="xarm", pen=SimpleNamespace(mode="hover"),
                         tool_id=None, overhead_at=0.0)
    log = ReadingLog(ex, None, [])
    try:
        ref_corners = _make_scalp_constellation()
        intr = _make_intrinsics()
        ref = ConstellationReference(ref_corners)
        t_bc = _make_cam_pose((0.31, 0.09, 0.19), (0.31, 0.09, 0.06))
        shown = {m: project_points(c4, t_bc, intr) for m, c4 in ref_corners.items()}
        meta = {"color_intrinsics": {"k": intr.k.tolist(), "coeffs": intr.dist.tolist()}}

        trk = Tracker.__new__(Tracker)
        trk.field = PageFilter()
        trk.readings = log
        trk.tracker_modes = {"constellation": "shadow"}
        trk.constellation = None
        trk._constellation_t0 = 0.0
        trk.set_constellation(ref, profile="scalp_rigid", t0=0.0)

        row = {"_constellation_obs": (t_bc, meta, shown)}
        trk._maybe_shadow_constellation(4.2, row, "wrist_1")
        assert "_constellation_obs" not in row
    finally:
        log.close()

    rows = [json.loads(line) for line in (tmp_path / "track-readings.jsonl").read_text().splitlines()]
    assert len(rows) == 1
    assert rows[0]["tracker"] == "constellation"
    assert rows[0]["t"] == 4.2
    assert rows[0]["count"] == 4


def test_executor_constellation_page_setup_and_live_update():
    from types import SimpleNamespace

    from tatbot_session.executor_page import _PageMixin

    ref_corners = _make_scalp_constellation()
    intr = _make_intrinsics()
    ref = ConstellationReference(ref_corners)
    frame = np.eye(4, dtype=float)
    frame[:3, 3] = [0.31, 0.09, 0.06]

    events = []
    ex = state.bare(_PageMixin)
    ex.stack = {"page": {"source": "constellation"}}
    ex.clock = SimpleNamespace(now=lambda: 10.0)
    ex._setup_index = 0
    ex.tracker = None
    ex.snag_guard = lambda active: None
    ex.event = lambda kind, msg: events.append((kind, msg))

    program = {"page": {"constellation": {"frame": frame.tolist(), "reference": ref.to_dict(), "profile": "scalp_rigid"}}}
    ex.setup_page(program, touch=False)
    assert ex.page_record["source"] == "constellation"
    assert ex.page_record["markers"] == [414, 415, 444, 445]
    np.testing.assert_allclose(ex.camera, frame)

    # Apply a 5 mm X shift via live wrist observation
    t_shift = np.array([0.005, 0.0, 0.0])
    t_bc = _make_cam_pose((0.31, 0.09, 0.19), (0.31, 0.09, 0.06))
    w_px = {m: project_points(c4 + t_shift, t_bc, intr) for m, c4 in ref_corners.items()}
    warp = ex.update_constellation(11.0, wrist=[WristObservation("wrist_1", t_bc, intr, w_px)])
    assert warp is not None and warp.locked
    np.testing.assert_allclose(ex.camera[:3, 3], frame[:3, 3] + t_shift, atol=2e-4)


def test_pool_reference_seeds_recovers_markers_seen_only_in_side_views():
    true_corners = _make_scalp_constellation()
    intr = _make_intrinsics()
    apex = (0.31, 0.09, 0.06)

    # Top view only depth-lifts 444 & 445; right view lifts 415; left view lifts 414
    v_top = {m: true_corners[m] + np.array([0.0, 0.0, 0.003]) for m in (444, 445)}
    v_right = {m: true_corners[m] + np.array([0.0, 0.0, 0.002]) for m in (415, 444)}
    v_left = {m: true_corners[m] + np.array([0.0, 0.0, 0.002]) for m in (414, 444)}
    pooled = pool_reference_seeds([v_top, v_right, v_left])
    assert sorted(pooled.keys()) == [414, 415, 444, 445]

    cam_poses = [
        _make_cam_pose((0.31, 0.09, 0.18), apex),
        _make_cam_pose((0.31, 0.01, 0.16), apex),
        _make_cam_pose((0.31, 0.17, 0.16), apex),
    ]
    views = [
        WristObservation(f"v{i}", t_bc, intr, {m: project_points(true_corners[m], t_bc, intr) for m in (414, 415, 444, 445)})
        for i, t_bc in enumerate(cam_poses)
    ]
    ref = triangulate_reference([v_top, v_right, v_left], views, prior_sigma_m=0.010)
    assert ref.marker_ids() == [414, 415, 444, 445]
    for m in (414, 415, 444, 445):
        err_mm = float(np.linalg.norm(ref.corners_base[m] - true_corners[m], axis=1).mean() * 1000.0)
        assert err_mm < 0.3


def test_marker_size_guard_rejects_table_depth_dropout_and_recovers_via_pnp():
    true_corners = _make_scalp_constellation()
    intr = _make_intrinsics()
    apex = (0.31, 0.09, 0.06)

    # Simulate curved-limb depth dropout on marker 444: depth fell 80 mm onto the table,
    # scaling the apparent 12 mm sticker to ~24 mm wide along the viewing ray.
    cam_pose = _make_cam_pose((0.31, 0.09, 0.19), apex)
    cam_orig = cam_pose[:3, 3]
    bad_444 = cam_orig + 2.0 * (true_corners[444] - cam_orig)
    seeds = {444: bad_444, 445: true_corners[445] + np.array([0.0, 0.0, 0.001])}

    views = [
        WristObservation("v0", cam_pose, intr, {m: project_points(true_corners[m], cam_pose, intr) for m in (444, 445)}),
        WristObservation(
            "v1",
            _make_cam_pose((0.31, 0.04, 0.18), apex),
            intr,
            {m: project_points(true_corners[m], _make_cam_pose((0.31, 0.04, 0.18), apex), intr) for m in (444, 445)},
        ),
    ]
    # True corners in _make_scalp_constellation use 12 mm for 444/445
    size_444 = float(np.linalg.norm(true_corners[444][1] - true_corners[444][0]))
    ref = triangulate_reference([seeds], views, marker_sizes_m=size_444)
    assert ref.marker_ids() == [444, 445]
    err_444_mm = float(np.linalg.norm(ref.corners_base[444] - true_corners[444], axis=1).mean() * 1000.0)
    assert err_444_mm < 0.5, f"PnP + size guard failed to recover marker 444 (err={err_444_mm:.2f} mm)"
    sides = np.linalg.norm(np.roll(ref.corners_base[444], -1, axis=0) - ref.corners_base[444], axis=1)
    assert np.all(np.abs(sides - size_444) < 0.0005)


def test_constellation_camera_pose_uses_gauge_calibration_over_urdf():
    from tatbot_session.track import _constellation_camera_pose

    t_tcp = np.eye(4, dtype=float)
    t_tcp[:3, 3] = [0.35, 0.06, -0.10]
    cal = {
        "mount_from_camera": np.array([[1, 0, 0, 0.05], [0, 1, 0, -0.02], [0, 0, 1, 0.01], [0, 0, 0, 1]], float),
        "tip_mount_m": [0.0, 0.0, 0.07],
        "tip_cam_m": [-0.05, 0.02, 0.06],
    }
    urdf_pose = np.eye(4, dtype=float)
    urdf_pose[:3, 3] = [0.40, 0.04, -0.15]  # 10 mm off from gauge-calibrated pose

    pose = _constellation_camera_pose({"tcp": t_tcp, "cal": cal, "base_from_camera": urdf_pose})
    assert pose is not None
    # tip_cam projected through gauge-calibrated pose must land exactly on TCP
    np.testing.assert_allclose(pose[:3, :3] @ np.array(cal["tip_cam_m"]) + pose[:3, 3], t_tcp[:3, 3], atol=1e-9)
    # Without calibration, falls back cleanly to URDF base_from_camera
    fallback = _constellation_camera_pose({"base_from_camera": urdf_pose})
    np.testing.assert_allclose(fallback, urdf_pose)


def test_constellation_hand_eye_takes_precedence_and_flat_cad_pose_is_preserved():
    from tatbot_session import track

    tcp = _make_cam_pose((0.35, 0.06, -0.10), (0.19, 0.22, 0.04))
    mount = _make_cam_pose((0.04, -0.02, 0.01), (0.0, 0.03, 0.07))
    cad = np.eye(4)
    cal = {"tip_cam_m": [0.015, 0.021, 0.155]}
    job = {"fk_tcp": tcp, "cal": cal, "base_from_camera": cad, "read_turn_cam": [0.01, -0.02, 0.03]}
    np.testing.assert_array_equal(track._constellation_camera_pose(job), cad)
    cal.update(mount_from_camera=mount, tip_mount_m=[0.0, 0.0, 0.07])
    pose = track._constellation_camera_pose({**job, "curved": True})
    np.testing.assert_allclose(pose[:3, :3], tcp[:3, :3] @ mount[:3, :3], atol=1e-12)
    np.testing.assert_allclose(pose @ np.r_[cal["tip_cam_m"], 1.0], tcp[:, 3], atol=1e-12)


@pytest.mark.parametrize("pivot", ["optical_center", "tip"])
def test_curved_constellation_read_pins_the_tip_for_either_turn_pivot(pivot):
    from types import SimpleNamespace

    from tatbot_session import curved, track

    cad = _make_cam_pose((0.28, -0.03, 0.2), (0.33, 0.02, 0.04))
    tip = np.array([0.015, -0.021, 0.155])
    turn = [0.015, -0.009, 0.004]
    tcp = np.eye(4)
    tcp[:3, 3] = (cad @ np.r_[tip, 1.0])[:3] + [0.001, -0.002, 0.003]
    posed = cad.copy()
    posed[:3, :3] = cad[:3, :3] @ Rotation.from_rotvec(turn).as_matrix()
    if pivot == "tip":
        posed = curved.camera_pose(cad, tip, turn)
    job = {"curved": True, "cal": {"tip_cam_m": tip}, "tcp": tcp, "base_from_camera": posed}
    result = track._constellation_camera_pose(job)
    np.testing.assert_allclose(result[:3, :3], posed[:3, :3], atol=1e-12)
    np.testing.assert_allclose(result @ np.r_[tip, 1.0], tcp[:, 3], atol=1e-12)
    # Both rectifications must carry a sticker exactly as the hold carries its patch.
    sticker = np.array([[0.03, -0.04, 0.19]])
    held = curved.hold_patch(SimpleNamespace(patch=sticker), job["cal"], cad, tcp, turn)
    np.testing.assert_allclose(result @ np.r_[sticker[0], 1.0], np.r_[held[0], 1.0], atol=1e-12)


@pytest.mark.parametrize("file_turn", [None, [0.006, -0.007, 0.011], [0.0, 0.0, 0.0]])
def test_primary_constellation_frame_uses_file_or_hold_fitted_turn(tmp_path, monkeypatch, file_turn):
    import json
    from types import SimpleNamespace

    from tatbot_session import curved, track
    from tatbot_session.executor import ArmExecutor

    page = _make_cam_pose((0.3, 0.1, 0.04), (0.35, 0.08, 0.2))
    hold_cam = _make_cam_pose((0.4, 0.04, 0.2), (0.29, 0.07, 0.04))
    read_cam = hold_cam.copy()
    wrist_move = Rotation.from_euler("xyz", [18, 30, 70], degrees=True).as_matrix()
    read_cam[:3, :3] = wrist_move @ hold_cam[:3, :3]
    tip = np.array([0.015, -0.021, 0.155])
    hold_tcp, read_tcp = np.eye(4), np.eye(4)
    hold_tcp[:3, :3] = Rotation.from_euler("yz", [145, -25], degrees=True).as_matrix()
    read_tcp[:3, :3] = wrist_move @ hold_tcp[:3, :3]
    read_tcp[:3, 3] = (read_cam @ np.r_[tip, 1.0])[:3]

    turn_file = tmp_path / "turn.json"
    monkeypatch.setattr(curved, "turn_path", lambda arm, role: turn_file)
    if file_turn is not None:
        turn_file.write_text(json.dumps({"turn_cam_rad": file_turn}))
    tilt = [0.013, -0.008]
    ex = state.bare(ArmExecutor)
    ex.arm, ex.run_dir, ex.overhead_at = "xarm", tmp_path, 0.0
    ex.stack = {"page": {"source": "constellation", "size_m": [0.1, 0.1], "clear_m": [0.08, 0.08]}}
    ex.page_record = {"gauge": [{"tcp": hold_tcp.tolist()}], "surface": {
        "base_from_page": page.tolist(), "report": {"turn": "fitted", "camera_tilt_rad": tilt}}}
    ex._sensing, ex._stack_sensing = SimpleNamespace(wrist="real"), None
    ex.clock = SimpleNamespace(now=lambda: 1.0)
    ex._curved, ex._followed = lambda: True, lambda: np.eye(3)
    ex.used, ex.surface, ex.setup_surface = lambda: page, lambda: None, lambda: None
    ex._is_constellation_active = lambda: True
    ex.kin = SimpleNamespace(fk=lambda q: read_tcp, frame=lambda q, frame: read_cam)
    jobs = []
    tracker = track.Tracker(ex, None, SimpleNamespace(submit=lambda fn, job: jobs.append(job)),
                            {"tip_cam_m": tip}, {"mode": "log"})
    tracker.constellation = SimpleNamespace(active_marker_ids=lambda: [414])
    tracker._submit("moving", None, None, None, None, np.zeros(7), at=(1.0, 1.0))
    fitted = hold_cam[:3, :3].T @ page[:3, :2] @ tilt
    expected = read_cam[:3, :3] @ Rotation.from_rotvec(fitted if file_turn is None else file_turn).as_matrix()
    observed = track._constellation_camera_pose(jobs[0])
    np.testing.assert_allclose(observed[:3, :3], expected, atol=1e-12)
    np.testing.assert_allclose(observed @ np.r_[tip, 1.0], read_tcp[:, 3], atol=1e-12)
    if file_turn is None:
        hold_tcp[:3, 3] = (hold_cam @ np.r_[tip, 1.0])[:3]
        sticker = np.array([[0.03, -0.04, 0.19]])
        unturned = curved.hold_patch(SimpleNamespace(patch=sticker), {"tip_cam_m": tip}, hold_cam, hold_tcp)
        untilted = curved.untilt(page, unturned, hold_tcp[:3, 3], tilt)
        turned = curved.hold_patch(SimpleNamespace(patch=sticker), {"tip_cam_m": tip}, hold_cam, hold_tcp,
                                   jobs[0]["read_turn_cam"])
        np.testing.assert_allclose(turned, untilted, atol=1e-12)


def test_skin_camera_turn_filters_holds_and_truth_wrist():
    from types import SimpleNamespace

    from tatbot_session.executor import ArmExecutor

    page = _make_cam_pose((0.3, 0.1, 0.04), (0.35, 0.08, 0.2))
    cam = _make_cam_pose((0.4, 0.04, 0.2), (0.29, 0.07, 0.04))
    tcp_bad, tcp_good = np.eye(4), np.eye(4)
    tcp_bad[:3, :3] = Rotation.from_euler("xyz", [20, -15, 40], degrees=True).as_matrix()
    tcp_good[:3, :3] = Rotation.from_euler("yz", [145, -25], degrees=True).as_matrix()
    tilt = [0.013, -0.008]

    ex = state.bare(ArmExecutor)
    ex._sensing, ex._stack_sensing = SimpleNamespace(wrist="truth"), None
    ex.page_record = {"gauge": [{"tcp": tcp_good.tolist()}], "surface": {"base_from_page": page.tolist()}}
    assert ex.skin_camera_turn(tilt, tcp_good, cam) is None

    ex._sensing = SimpleNamespace(wrist="real")
    ex.page_record["gauge"] = [
        {"unused": True, "tcp": tcp_bad.tolist()},
        {"by": "wrist_2", "tcp": tcp_bad.tolist()},
        {"tcp": None},
    ]
    assert ex.skin_camera_turn(tilt, tcp_good, cam) is None

    ex.page_record["gauge"].append({"tcp": tcp_good.tolist()})
    got = ex.skin_camera_turn(tilt, tcp_good, cam)
    expected = cam[:3, :3].T @ page[:3, :2] @ tilt
    np.testing.assert_allclose(got, expected, atol=1e-12)


def test_tracker_new_has_constellation_class_defaults():
    """Tracker.__new__(Tracker) exposes constellation defaults so shadow hooks never raise AttributeError."""
    from tatbot_session.track import Tracker

    trk = Tracker.__new__(Tracker)
    assert trk.constellation is None
    assert trk._constellation_t0 == 0.0
    row = {"_constellation_obs": (np.eye(4), {}, {})}
    trk._maybe_shadow_constellation(1.0, row, "wrist_1")
    assert "_constellation_obs" not in row
    assert trk.shadow_constellation(1.0) is None


def test_page_layout_lays_the_stickers_on_the_page_in_page_metres():
    """A constellation page's stickers are its print's markers to the wrist tracker and the overhead's marker moves:
    id -> (4, 2) page metres on the page the reference was measured on, each sticker's side its edge."""
    from tatbot_session.constellation import page_layout

    ref = ConstellationReference(_make_scalp_constellation())
    frame = np.eye(4, dtype=float)
    frame[:3, :3] = Rotation.from_euler("z", 30.0, degrees=True).as_matrix()
    frame[:3, 3] = [0.31, 0.09, 0.06]
    layout = page_layout(ref, frame, (0.06, 0.08))
    assert layout.ids == frozenset({414, 415, 444, 445}) and layout.size_m == (0.06, 0.08)
    assert layout.family == "apriltag_36h11" and layout.record.get("layout") is None
    inv = np.linalg.inv(frame)
    for mid, pts in ref.corners_base.items():
        assert layout.corners[mid].shape == (4, 2)
        np.testing.assert_allclose(layout.corners[mid], (pts @ inv[:3, :3].T + inv[:3, 3])[:, :2], atol=1e-12)
    assert layout.sides_m[414] == pytest.approx(0.019) and layout.sides_m[445] == pytest.approx(0.011)


def _constellation_executor(node=None):
    from types import SimpleNamespace

    from tatbot_session.executor_page import _PageMixin

    ex = state.bare(_PageMixin)
    ex.stack = {"page": {"source": "constellation"}}
    ex.clock = SimpleNamespace(now=lambda: 10.0)
    ex._setup_index = 0
    ex.tracker = None
    ex.wrist_port = None
    ex._printed = {}
    ex.snag_guard = lambda active: None
    ex.event = lambda kind, msg: None
    if node is not None:
        ex.node = node
    return ex


def test_constellation_page_with_a_live_overhead_is_set_up_from_its_fresh_page():
    """With an overhead that follows the sheet the constellation page is set up as a stencil's is (its fresh page,
    afresh after a move), never at the configured frame; and the stickers are the print the session reads."""
    from types import SimpleNamespace

    ref = ConstellationReference(_make_scalp_constellation())
    frame = np.eye(4, dtype=float)
    frame[:3, 3] = [0.31, 0.09, 0.06]
    moved = frame.copy()
    moved[:3, 3] += [0.02, 0.0, 0.0]
    ex = _constellation_executor(SimpleNamespace(page_pose_live=True))
    calls = []

    def fixed(program, touch, ledger=None):
        calls.append((touch, ledger))
        ex.camera = ex.overhead = moved.copy()
        ex.overhead_at = 12.0
        ex.page_record = {"setup_index": 1, "source": "measured"}

    ex._setup_fixed_page = fixed
    program = {"page": {"size_m": [0.06, 0.08], "constellation": {"frame": frame.tolist(), "reference": ref.to_dict(),
                                                                   "profile": "scalp_rigid"}}}
    ex.setup_page(program, touch=True, ledger="ledger")
    assert calls == [(True, "ledger")]
    np.testing.assert_allclose(ex.camera, moved)
    assert ex.page_record["page_source"] == "constellation" and ex.page_record["markers"] == [414, 415, 444, 445]
    printed = ex._layout()
    assert sorted(printed) == [414, 415, 444, 445] and all(c.shape == (4, 2) for c in printed.values())
    assert ex._layout() == ex._constellation_layout.corners
    ex.setup_page(program, touch=False, ledger="ledger")   # a set-up again (after a move): the fixed/live flow again
    assert calls == [(True, "ledger"), (False, "ledger")]
    np.testing.assert_allclose(ex.camera, moved)


def test_constellation_page_without_a_live_overhead_stands_at_its_frame():
    from types import SimpleNamespace

    ref = ConstellationReference(_make_scalp_constellation())
    frame = np.eye(4, dtype=float)
    frame[:3, 3] = [0.31, 0.09, 0.06]
    ex = _constellation_executor(SimpleNamespace(page_pose_live=False))
    ex._setup_fixed_page = lambda *a, **k: pytest.fail("no overhead follows the page")
    program = {"page": {"constellation": {"frame": frame.tolist(), "reference": ref.to_dict()}}}
    ex.setup_page(program, touch=False)
    np.testing.assert_allclose(ex.camera, frame)
    printed = ex._layout()
    assert sorted(printed) == [414, 415, 444, 445] and all(c.shape == (4, 2) for c in printed.values())


def test_constellation_fiducial_cfg_and_mixed_marker_size_inference():
    """Mixed 12 mm and 20 mm stickers are inferred per-ID from config/fiducials.json and triangulated cleanly."""
    from pathlib import Path

    from tatbot_session.constellation import infer_marker_sizes_m
    from tatbot_session.executor_page import _PageMixin

    ex = state.bare(_PageMixin)
    ex.repo = Path(__file__).resolve().parents[3]
    allowed_ids, edge_sizes_m, default_edge_m = ex._constellation_fiducial_cfg()
    assert edge_sizes_m == [0.009, 0.012, 0.015, 0.020]
    assert default_edge_m == 0.012
    for rig_id in (0, 1, 4, 5, 30):
        assert rig_id not in allowed_ids
    assert 100 in allowed_ids and 586 in allowed_ids

    true_corners = _make_scalp_constellation()  # 414/415 ~19 mm, 444/445 ~11-12 mm
    sizes = infer_marker_sizes_m(true_corners, edge_sizes_m, default_edge_m)
    assert sizes[414] == 0.020 and sizes[415] == 0.020
    assert sizes[444] == 0.012 and sizes[445] == 0.012

    intr = _make_intrinsics()
    apex = (0.31, 0.09, 0.06)
    cam_poses = [
        _make_cam_pose((0.31, 0.09, 0.18), apex),
        _make_cam_pose((0.31, 0.17, 0.16), apex),
        _make_cam_pose((0.31, 0.01, 0.16), apex),
    ]
    views = [
        WristObservation(f"v{i}", t_bc, intr, {m: project_points(true_corners[m], t_bc, intr) for m in true_corners})
        for i, t_bc in enumerate(cam_poses)
    ]
    ref = triangulate_reference(true_corners, views, marker_sizes_m=sizes)
    assert ref.marker_ids() == [414, 415, 444, 445]


def test_fit_constellation_frame_pole_safe_across_orientations():
    """fit_constellation_frame produces orthonormal right-handed frames even for vertical/x-pole normals."""
    from tatbot_session.constellation import fit_constellation_frame

    for normal in (
        np.array([0.0, 0.0, 1.0]),
        np.array([1.0, 0.0, 0.0]),
        np.array([-1.0, 0.0, 0.0]),
        np.array([0.95, 0.20, 0.24]),
    ):
        n = normal / np.linalg.norm(normal)
        ref_ax = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        u = np.cross(ref_ax, n)
        u /= np.linalg.norm(u)
        v = np.cross(n, u)
        h = 0.006
        sq = np.array([-h * u - h * v, h * u - h * v, h * u + h * v, -h * u + h * v])
        corners = {
            110: np.array([0.3, 0.0, 0.1]) + sq,
            111: np.array([0.3, 0.0, 0.1]) + 0.04 * u + sq,
            112: np.array([0.3, 0.0, 0.1]) + 0.04 * v + sq,
        }
        frame = fit_constellation_frame(corners, up_hint=n)
        assert np.isfinite(frame).all()
        rot = frame[:3, :3]
        np.testing.assert_allclose(rot.T @ rot, np.eye(3), atol=1e-9)
        assert np.linalg.det(rot) == pytest.approx(1.0, abs=1e-9)


def test_detect_overhead_rgbd_excludes_rig_ids_and_lifts_12mm_tags():
    """_detect_overhead_rgbd decodes 12 mm stickers at 1280x720 via 2x CLAHE and excludes rig IDs."""
    import cv2
    from tatbot_session.executor_page import _PageMixin

    img = np.full((720, 1280, 3), 210, np.uint8)
    depth_m = np.full((720, 1280), 1.0, np.float32)

    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    draw_marker = getattr(cv2.aruco, "generateImageMarker", None) or cv2.aruco.drawMarker
    # Place rig tag ID 0 (should be excluded) and constellation tag ID 104 (12 mm at 1 m -> ~11 px)
    for tag_id, cx, cy, px_size in ((0, 420, 360, 42), (104, 640, 360, 14), (105, 740, 360, 20)):
        marker = draw_marker(dictionary, tag_id, 64)
        pad = 12
        canvas = np.full((64 + 2 * pad, 64 + 2 * pad), 235, np.uint8)
        canvas[pad:pad + 64, pad:pad + 64] = marker
        resized = cv2.resize(canvas, (px_size + 4, px_size + 4), interpolation=cv2.INTER_NEAREST)
        x0, y0 = cx - resized.shape[1] // 2, cy - resized.shape[0] // 2
        img[y0:y0 + resized.shape[0], x0:x0 + resized.shape[1]] = cv2.cvtColor(resized, cv2.COLOR_GRAY2BGR)

    import json
    shot = {
        "image": img,
        "depth_m": depth_m,
        "metadata": {
            "attributes": {
                "intrinsics": json.dumps({
                    "schema": "tatbot.camera-intrinsics/1",
                    "fx": 900.0, "fy": 900.0, "ppx": 640.0, "ppy": 360.0,
                    "distortion_coefficients": [0.0] * 5,
                }),
            },
        },
    }
    allowed = set(range(100, 587)) - {0, 1, 4, 5, 30}
    found = _PageMixin._detect_overhead_rgbd(shot, np.eye(4), allowed, [0.012, 0.020])
    assert 0 not in found
    assert 104 in found or 105 in found


def test_setup_constellation_page_auto_and_reference_only_with_dual_camera(tmp_path):
    """Automatic in-session setup routes page.kind=='constellation', handles partial dual-camera data,
    persists page_record['constellation'], keeps _cam open, and supports reference-only overhead lock."""
    from pathlib import Path
    from types import SimpleNamespace

    from tatbot_session.executor_page import _PageMixin

    true_corners = _make_scalp_constellation()
    intr = _make_intrinsics()
    ov_bias = np.array([0.002, -0.003, 0.004])
    ov_corners = {m: c + ov_bias for m, c in true_corners.items()}

    events, ready_calls, tracker_calls, moves = [], [], [], []
    joined = []

    class FakeThread:
        def is_alive(self):
            return True

        def join(self, timeout=None):
            joined.append(timeout)

    fake_cam = SimpleNamespace(
        k=intr.k, dist=intr.dist,
        depth_metadata={"color_intrinsics": {"k": intr.k.tolist(), "coeffs": intr.dist.tolist()},
                        "depth_units_m": 1e-4, "aligned_to_color": True},
        raw_depth=[None],
        preview=SimpleNamespace(thread=FakeThread()),
        grab_both=lambda n, fresh=True: ([np.zeros((720, 1280, 3), np.uint8)], [None]),
        close=lambda: pytest.fail("_setup_constellation_page must keep _cam open for Tracker.start"),
    )

    ex = state.bare(_PageMixin)
    ex.repo = Path(__file__).resolve().parents[3]
    ex.arm = "xarm"
    ex.run_dir = tmp_path
    ex.tool_id = "lutin-3rl-bugpin"
    ex.stack = {"page": {"source": "constellation", "locate": {"wrist": True, "camera": "wrist_1", "cameras": ["wrist_2"]},
                         "height": {"warn_m": 0.003}}}
    ex.clock = SimpleNamespace(now=lambda: 20.0, utc=lambda: 1700000020.0, sleep=lambda s: None)
    ex.sensing = SimpleNamespace(wrist="real")
    ex.wrist_port = None
    ex._cam = fake_cam
    ex._again = False
    ex._afresh = False
    ex._setup_index = 0
    ex.tracker = SimpleNamespace(set_constellation=lambda ref, profile, t0: tracker_calls.append((ref.marker_ids(), profile, t0)))
    ex.node = SimpleNamespace(
        wait_constellation_overhead=lambda arm, timeout, max_age_s=5.0, since=None: OverheadObservation(ov_corners),
        head_pose=lambda arm, max_age_s=5.0: None,
    )
    ex.io = SimpleNamespace(measured=lambda: np.zeros(7), seed=lambda: np.zeros(7))
    ex.kin = SimpleNamespace(fk=lambda q: np.eye(4), frame=lambda q, f: np.eye(4))
    ex.snag_guard = lambda active: None
    ex.clear_view = lambda ledger=None: events.append(("clear", ""))
    ex.go_ready = lambda ledger=None: ready_calls.append(ledger)
    ex.move = lambda fn, phase, desc, ledger=None: moves.append(desc)
    ex._transit = lambda a, b, c=0.0: None
    ex._curved = lambda: True
    ex.event = lambda kind, msg: events.append((kind, msg))

    t_w1 = _make_cam_pose((0.31, 0.09, 0.19), (0.31, 0.09, 0.06))
    t_w2 = _make_cam_pose((0.26, 0.15, 0.16), (0.31, 0.09, 0.06))
    # Simulate _plan_constellation_view_targets + dual-camera partial detections (wrist_1 sees 414/444; wrist_2 sees 415/445 with depth=None)
    ex._plan_constellation_view_targets = lambda cam, cfg, max_views=3: [("center", np.zeros(7))]
    ex._capture_constellation_view = lambda cam_dev, q, allowed, frames_n: (
        [
            WristObservation("wrist_1", t_w1, intr, {m: project_points(true_corners[m], t_w1, intr) for m in (414, 444)}),
            WristObservation("wrist_2", t_w2, intr, {m: project_points(true_corners[m], t_w2, intr) for m in (415, 445)}),
        ],
        [{414: true_corners[414], 444: true_corners[444]}],
    )

    program_site = {"page": {"kind": "constellation", "constellation": {"profile": "forearm_medium"}}}
    ex.setup_page(program_site, touch=False, ledger="LEDGER")

    assert joined == [3.0]
    assert ex._cam is fake_cam
    assert ex._approach_high is True
    assert ready_calls == ["LEDGER"]
    assert tracker_calls and tracker_calls[0][1] == "forearm_medium"
    assert ex.page_record["source"] == "constellation"
    c_rec = ex.page_record["constellation"]
    assert c_rec["profile"] == "forearm_medium"
    assert c_rec["marker_ids"] == [414, 415, 444, 445]
    assert "reference" in c_rec and "frame" in c_rec and "overhead_bias" in c_rec
    assert ex._constellation_ref is not None and ex._constellation_overhead_bias is not None

    # Reference-only path (no "frame" in cfg): locks via overhead Kabsch without running 3-view scan
    scan_calls = []
    ex._scan_constellation_views = lambda *a, **k: scan_calls.append(True)
    ref_only_prog = {"page": {"kind": "constellation", "constellation": {
        "profile": "scalp_rigid", "reference": ex._constellation_ref.to_dict(),
    }}}
    ex.setup_page(ref_only_prog, touch=False)
    assert scan_calls == []
    assert ex.page_record["constellation"]["profile"] == "scalp_rigid"

    # Reference-only path falls back to 3-view scan when initial overhead lock returns empty
    ex.node.wait_constellation_overhead = lambda *a, **k: None
    ov_seq = [{}, ov_corners]
    ex._capture_constellation_overhead = lambda *a, **k: ov_seq.pop(0)
    ex._scan_constellation_views = lambda *a, **k: (scan_calls.append("scanned") or (ex._constellation_ref, {}))
    ex.setup_page(ref_only_prog, touch=False)
    assert scan_calls == ["scanned"]


def test_setup_constellation_page_again_bypasses_prebuilt_and_exercises_dual_camera_capture(tmp_path, monkeypatch):
    """again=True ignores stale cfg['frame'], exercises real _capture_constellation_camera_set +
    _capture_constellation_view with wrist_2 missing calibration and depth=None."""
    from pathlib import Path
    from types import SimpleNamespace

    import cv2
    from tatbot_session import gauge
    from tatbot_session.executor_page import _PageMixin

    monkeypatch.setattr(gauge, "CALIB", tmp_path)
    intr = _make_intrinsics()
    t_w1 = _make_cam_pose((0.31, 0.09, 0.22), (0.31, 0.09, 0.06))
    t_w2 = _make_cam_pose((0.26, 0.14, 0.20), (0.31, 0.09, 0.06))

    def render_tag(tag_id: int, px_uv: np.ndarray) -> np.ndarray:
        img = np.full((720, 1280, 3), 230, np.uint8)
        dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
        draw_marker = getattr(cv2.aruco, "generateImageMarker", None) or cv2.aruco.drawMarker
        marker = draw_marker(dictionary, tag_id, 64)
        src = np.array([[0, 0], [64, 0], [64, 64], [0, 64]], np.float32)
        h_mat = cv2.getPerspectiveTransform(src, np.asarray(px_uv, np.float32))
        warped = cv2.warpPerspective(marker, h_mat, (1280, 720), borderValue=230)
        mask = cv2.warpPerspective(np.full((64, 64), 255, np.uint8), h_mat, (1280, 720), borderValue=0) > 0
        img[mask] = cv2.cvtColor(warped, cv2.COLOR_GRAY2BGR)[mask]
        return img

    true_corners = _make_scalp_constellation()
    bgr_w1 = render_tag(414, project_points(true_corners[414], t_w1, intr))
    bgr_w2 = render_tag(415, project_points(true_corners[415], t_w2, intr))
    depth_w1 = np.full((720, 1280), 1600, np.uint16)  # 0.16 m
    meta = {"color_intrinsics": {"k": intr.k.tolist(), "coeffs": intr.dist.tolist()},
            "depth_units_m": 1e-4, "aligned_to_color": True}

    cam_w2 = SimpleNamespace(
        serial="000000000000", raw_depth=[], depth_metadata=meta,
        grab_both=lambda n, fresh=True: ([bgr_w2] * n, []),
    )
    cam_w1 = SimpleNamespace(
        k=intr.k, dist=intr.dist, depth_metadata=meta, raw_depth=[depth_w1],
        preview=SimpleNamespace(cameras=[cam_w2]),
        grab_both=lambda n, fresh=True: ([bgr_w1] * n, [depth_w1 * 1e-4] * n),
    )

    ex = state.bare(_PageMixin)
    ex.repo = Path(__file__).resolve().parents[3]
    ex.arm = "xarm"
    ex.run_dir = tmp_path
    ex.tool_id = "lutin-3rl-bugpin"
    ex.stack = {"page": {"source": "constellation", "locate": {"wrist": True, "camera": "wrist_1", "cameras": ["wrist_2"]},
                         "height": {"warn_m": 0.003}}}
    ex.clock = SimpleNamespace(now=lambda: 30.0, utc=lambda: 1700000030.0, sleep=lambda s: None)
    ex.sensing = SimpleNamespace(wrist="real")
    ex.wrist_port = None
    ex._cam = cam_w1
    ex._again = True
    ex._afresh = False
    ex._setup_index = 0
    ex.tracker = None
    ex.node = SimpleNamespace(
        wait_constellation_overhead=lambda *a, **k: OverheadObservation(true_corners),
        head_pose=lambda *a, **k: None,
    )
    ex.io = SimpleNamespace(measured=lambda: np.zeros(7), seed=lambda: np.zeros(7), q=np.zeros(7))
    ex.kin = SimpleNamespace(
        fk=lambda q: np.eye(4),
        frame=lambda q, f: t_w2 if "realsense2" in f else t_w1,
    )
    ex.snag_guard = lambda active: None
    ex.clear_view = lambda ledger=None: None
    ex.go_ready = lambda ledger=None: None
    ex.move = lambda fn, phase, desc, ledger=None: None
    ex._transit = lambda a, b, c=0.0: None
    ex._curved = lambda: True
    ex.event = lambda kind, msg: None
    ex._plan_constellation_view_targets = lambda cam, cfg, max_views=3: [("center", np.zeros(7))]

    stale_frame = np.eye(4, dtype=float)
    stale_frame[:3, 3] = [9.0, 9.0, 9.0]  # must be ignored when _again=True
    program = {"page": {"constellation": {
        "frame": stale_frame.tolist(), "reference": ConstellationReference(true_corners).to_dict(),
        "profile": "scalp_rigid",
    }}}
    ex.setup_page(program, touch=False)
    assert not np.allclose(ex.camera[:3, 3], [9.0, 9.0, 9.0])
    assert ex._approach_high is True
    assert set(ex._constellation_ref.marker_ids()) == {414, 415, 444, 445}


@pytest.fixture(scope="module")
def _urdf_constellation_ctx():
    pytest.importorskip("pinocchio")
    pytest.importorskip("coal")
    from pathlib import Path
    from types import SimpleNamespace

    from tatbot_description import load_stack
    from tatbot_motion import Kinematics, collision, load_motion
    from tatbot_session import inspect as ins
    from tatbot_session.executor import ArmExecutor

    repo = Path(__file__).resolve().parents[3]
    kin = Kinematics.from_repo(repo, "xarm")
    motion = load_motion()
    stack = load_stack()
    rest = np.asarray(kin.arm_model.rest, float)
    guard = collision.Guard.from_registrations(None, {"xarm": np.eye(4)}, motion, {"xarm": rest})
    body = ins.wrist_bodies(kin)

    def make_exec():
        ex = state.bare(ArmExecutor)
        ex.repo = repo
        ex.arm = "xarm"
        ex.kin = kin
        ex.motion = motion
        ex.stack = stack
        ex.knot_rate = float(stack["session"]["knot_rate_hz"])
        ex.surface_source = None
        ex.node = SimpleNamespace(guard=guard, event=lambda *a, **k: None)
        ex.io = SimpleNamespace(measured=lambda: rest.copy(), seed=lambda: rest.copy(), clearance=guard.refusal)
        return ex

    return kin, rest, guard, body, ins, make_exec


def _assert_constellation_view_poses(ctx, poses, *, max_branch_deg: float | None = None):
    kin, rest, guard, body, ins, make_exec = ctx
    ex = make_exec()
    clear = 0.015
    for name, cam, min_views in poses:
        ex.camera = None
        planned = ex._plan_constellation_view_targets(cam, {"clearance_m": clear}, max_views=3)
        assert len(planned) >= min_views, f"{name} planned {len(planned)} < {min_views}"
        q_center = planned[0][1]
        q_prev = rest.copy()
        for idx, (label, q_t) in enumerate(planned):
            if max_branch_deg is not None:
                spread_deg = float(np.degrees(np.max(np.abs(q_t[:6] - q_center[:6]))))
                assert spread_deg < max_branch_deg, f"{name} view {idx} ({label}) spread {spread_deg:.1f} deg"
            assert ins.view_clear(kin, q_t, cam, margin_rad=0.0667, clearance_m=clear,
                                  body=body, body_clearance_m=ins.BODY_CLEARANCE_M, side=[], max_y=None), (
                f"{name} view {idx} ({label}) failed view_clear"
            )
            ex.camera, ex.surface_field = cam.copy(), None
            traj = ex._transit(q_prev, q_t, 0.5 * clear)
            assert guard.refusal("xarm", traj.q) is None, f"{name} view {idx} collided with guard"
            if idx > 0 or float((kin.fk(q_prev)[:3, 3] - cam[:3, 3]) @ cam[:3, 2]) >= 0.5 * clear:
                assert ex.lowest_over_page(traj, page=cam) >= 0.5 * clear, (
                    f"{name} transit {idx} dipped below {0.5 * clear}"
                )
            q_prev = q_t


def _make_pose_frame(pos, axis="y", deg=0.0):
    f = np.eye(4, dtype=float)
    f[:3, :3] = Rotation.from_euler(axis, deg, degrees=True).as_matrix()
    f[:3, 3] = pos
    return f


def test_real_urdf_plan_constellation_view_targets_horizontal_and_flanks(_urdf_constellation_ctx):
    """Real xArm URDF + Guard plans narrow same-branch views (< 15 deg) across horizontal and +/-31.6 deg flanks."""
    _assert_constellation_view_poses(_urdf_constellation_ctx, [
        ("horiz_center", _make_pose_frame([0.38, 0.0, 0.05]), 3),
        ("forearm_posX_31.6", _make_pose_frame([0.36, 0.0, 0.08], "y", 31.6), 3),
        ("forearm_negX_31.6", _make_pose_frame([0.36, 0.0, 0.08], "y", -31.6), 3),
    ], max_branch_deg=15.0)


def test_real_urdf_plan_constellation_view_targets_steep_scalp(_urdf_constellation_ctx):
    """Real xArm URDF + Guard plans reachable cleared views across steep 45/75 deg scalp poses."""
    _assert_constellation_view_poses(_urdf_constellation_ctx, [
        ("scalp_45", _make_pose_frame([0.35, 0.0, 0.12], "y", -45.0), 1),
        ("scalp_75", _make_pose_frame([0.35, 0.0, 0.15], "y", 75.0), 1),
    ])


def test_reference_only_setup_no_double_shift_and_overhead_lift_rejects_dropout(tmp_path, monkeypatch):
    """Path 2 reference-only setup anchors self.overhead to ref so subsequent updates do not double-shift,
    _lift_overhead_markers rejects a 25 mm 1-corner depth drop, and _capture_constellation_camera_set falls back to k."""
    from pathlib import Path
    from types import SimpleNamespace

    from tatbot_session import gauge
    from tatbot_session.constellation import fit_constellation_frame
    from tatbot_session.executor_page import _PageMixin

    ref_corners = _make_scalp_constellation()
    intr = _make_intrinsics()
    ref = ConstellationReference(ref_corners, {m: np.zeros((4, 3)) for m in ref_corners})
    base_frame = fit_constellation_frame(ref_corners)

    # Shift the live constellation by +30 mm in X and +8 deg yaw
    r_shift = Rotation.from_euler("z", 8.0, degrees=True).as_matrix()
    t_shift = np.array([0.030, -0.004, 0.002]) - (r_shift - np.eye(3)) @ base_frame[:3, 3]
    ov_shifted = {m: c @ r_shift.T + t_shift for m, c in ref_corners.items()}

    ex = state.bare(_PageMixin)
    ex.repo = Path(__file__).resolve().parents[3]
    ex.arm = "xarm"
    ex.run_dir = tmp_path
    ex.tool_id = "lutin-3rl-bugpin"
    ex.stack = {"page": {"source": "constellation", "locate": {"wrist": False, "camera": "wrist_1",
                                                               "cameras": ["wrist_2"]},
                         "height": {"warn_m": 0.003}}}
    ex.clock = SimpleNamespace(now=lambda: 50.0, utc=lambda: 1700000050.0, sleep=lambda s: None)
    ex.sensing = SimpleNamespace(wrist="none")
    ex.wrist_port = None
    ex._cam = None
    ex._again = False
    ex._afresh = False
    ex._setup_index = 0
    ex.tracker = None
    ex.node = SimpleNamespace(
        wait_constellation_overhead=lambda *a, **k: OverheadObservation(ov_shifted),
        head_pose=lambda *a, **k: None,
    )
    ex.snag_guard = lambda active: None
    ex._curved = lambda: True
    ex.event = lambda kind, msg: None

    program = {"page": {"kind": "constellation", "constellation": {"profile": "scalp_rigid",
                                                                    "reference": ref.to_dict()}}}
    ex.setup_page(program, touch=False)
    expected_cam = np.eye(4, dtype=float)
    expected_cam[:3, :3], expected_cam[:3, 3] = r_shift, t_shift
    expected_cam = expected_cam @ base_frame
    np.testing.assert_allclose(ex.overhead, base_frame, atol=1e-9)
    np.testing.assert_allclose(ex.camera, expected_cam, atol=1e-6)

    # Subsequent update at the exact same shifted pose must NOT double-apply t_shift
    t_bc = _make_cam_pose((0.34, 0.09, 0.19), tuple(expected_cam[:3, 3]))
    w_px = {m: project_points(ov_shifted[m], t_bc, intr) for m in ov_shifted}
    warp = ex.update_constellation(51.0, wrist=[WristObservation("wrist_1", t_bc, intr, w_px)],
                                   overhead=OverheadObservation(ov_shifted))
    assert warp is not None and warp.locked
    np.testing.assert_allclose(ex.camera, expected_cam, atol=5e-4)

    # _lift_overhead_markers rejects a 25 mm 1-corner background depth drop on a 12 mm sticker
    # while accepting a valid planar/curved 12 mm sticker
    depth = np.full((720, 1280), 0.700, np.float32)
    c_px = project_points(np.array([[-0.006, -0.006, 0.700], [0.006, -0.006, 0.700],
                                    [0.006, 0.006, 0.700], [-0.006, 0.006, 0.700]]), np.eye(4), intr)
    assert 104 in _PageMixin._lift_overhead_markers({104: c_px}, depth, intr.k, intr.dist, np.eye(4), [0.012, 0.020])
    u_drop, v_drop = np.round(c_px[1]).astype(int)
    depth[v_drop - 3:v_drop + 4, u_drop - 3:u_drop + 4] = 0.725
    assert 104 not in _PageMixin._lift_overhead_markers({104: c_px}, depth, intr.k, intr.dist, np.eye(4), [0.012, 0.020])

    # _capture_constellation_camera_set falls back to other.k/dist when depth_metadata is None
    # and _further_frames validates measured_with on wrist_1 when allow_uncalibrated=True
    monkeypatch.setattr(gauge, "CALIB", tmp_path)
    gauge.calibration_path("xarm").write_text('{"measured_with": "stale-tool", "tip_cam_m": [0, 0, 0.2], '
                                              '"cone_end_cam_m": [0, 0, 0.1]}')
    cam_w2 = SimpleNamespace(
        serial="000000000000", k=intr.k, dist=intr.dist, raw_depth=[], depth_metadata=None,
        grab_both=lambda n, fresh=True: ([np.zeros((720, 1280, 3), np.uint8)] * n, []),
    )
    cam_w1 = SimpleNamespace(
        k=intr.k, dist=intr.dist, depth_metadata=None, raw_depth=[],
        preview=SimpleNamespace(cameras=[cam_w2]),
        grab_both=lambda n, fresh=True: ([np.zeros((720, 1280, 3), np.uint8)] * n, []),
    )
    ex._cam = cam_w1
    ex.io = SimpleNamespace(q=np.zeros(7), measured=lambda: np.zeros(7))
    ex.kin = SimpleNamespace(frame=lambda q, f: np.eye(4))
    entries = ex._capture_constellation_camera_set(cam_w1, np.zeros(7), 1)
    assert len(entries) == 2
    assert "k" in entries[1][5]["color_intrinsics"]
    assert "no wrist gauge calibration" in entries[1][1]["source"]


def test_warp_field_se3_nonrigid_over_rigid_and_unapply_roundtrip():
    """WarpField.se3, peel_zscores, apply_nonrigid_over_rigid, and unapply_nonrigid_over_rigid match full warp."""
    from tatbot_session.constellation import WarpField

    ref_corners = _make_scalp_constellation()
    intr = _make_intrinsics()
    ref = ConstellationReference(ref_corners, {m: np.zeros((4, 3)) for m in ref_corners})
    center = ref.centers().mean(axis=0)
    r_true = Rotation.from_euler("xyz", [2.0, -1.5, 4.0], degrees=True).as_matrix()
    t_true = np.array([0.008, -0.005, 0.003]) - (r_true - np.eye(3)) @ center

    def bulge(pts: np.ndarray) -> np.ndarray:
        d = pts - center
        r2 = np.sum(d[:, :2] ** 2, axis=1)
        return np.column_stack([0.05 * d[:, 0], -0.03 * d[:, 1], 0.006 * np.exp(-r2 / (2 * 0.050 ** 2))])

    t_bc = _make_cam_pose((0.31, 0.09, 0.19), tuple(center))
    w_px = {m: project_points(c4 @ r_true.T + t_true + bulge(c4), t_bc, intr) for m, c4 in ref_corners.items()}
    ov_cur = {m: c4 @ r_true.T + t_true + bulge(c4) for m, c4 in ref_corners.items()}

    rigid_w = ConstellationTracker(ref, profile="rigid").update(
        wrist=[WristObservation("wrist_1", t_bc, intr, w_px)], overhead=OverheadObservation(ov_cur),
    )
    spongy_w = ConstellationTracker(ref, profile="abdomen_spongy").update(
        wrist=[WristObservation("wrist_1", t_bc, intr, w_px)], overhead=OverheadObservation(ov_cur),
    )
    assert isinstance(spongy_w, WarpField)
    np.testing.assert_allclose(spongy_w.se3[:3, :3], spongy_w.rot)
    np.testing.assert_allclose(spongy_w.se3[:3, 3], spongy_w.trans)
    assert spongy_w.peel_zscores == spongy_w.peel_flags

    pts_ref = np.array([center, center + [0.015, -0.010, 0.0], center + [-0.012, 0.014, 0.002]])
    nrms_ref = np.array([[0.0, 0.0, 1.0], [0.1, -0.05, 0.99], [-0.08, 0.04, 0.995]])
    # Rigid identity check
    p_rig_in = pts_ref @ rigid_w.rot.T + rigid_w.trans
    n_rig_in = nrms_ref @ rigid_w.rot.T
    pr_out, nr_out = rigid_w.apply_nonrigid_over_rigid(p_rig_in, n_rig_in)
    np.testing.assert_allclose(pr_out, p_rig_in, atol=1e-12)
    np.testing.assert_allclose(rigid_w.unapply_nonrigid_over_rigid(pr_out), p_rig_in, atol=1e-12)
    np.testing.assert_allclose(nr_out, n_rig_in / np.linalg.norm(n_rig_in, axis=1, keepdims=True), atol=1e-12)

    # Non-rigid agreement with apply_points_normals + round-trip inversion
    p_rig_sp = pts_ref @ spongy_w.rot.T + spongy_w.trans
    n_rig_sp = nrms_ref @ spongy_w.rot.T
    p_full, n_full = spongy_w.apply_points_normals(pts_ref, nrms_ref)
    p_res, n_res = spongy_w.apply_nonrigid_over_rigid(p_rig_sp, n_rig_sp)
    np.testing.assert_allclose(p_res, p_full, atol=1e-10)
    np.testing.assert_allclose(n_res, n_full, atol=1e-10)
    p_un = spongy_w.unapply_nonrigid_over_rigid(p_res, iters=5)
    np.testing.assert_allclose(p_un, p_rig_sp, atol=1e-5)


def test_warped_surface_and_plan_op_depth_bound():
    """WarpedSurface exposes PageSurface protocol for plan_op & check_depth_bound on compliant sites."""
    from pathlib import Path

    from tatbot_motion import Kinematics, PenDown, load_motion, plan_op
    from tatbot_motion.plan import check_depth_bound
    from tatbot_motion.surface import PageSurface
    from tatbot_session.curved import WarpedSurface

    repo = Path(__file__).resolve().parents[3]
    kin = Kinematics.from_repo(repo, "xarm")
    motion = load_motion()

    ref_corners = _make_scalp_constellation()
    intr = _make_intrinsics()
    ref = ConstellationReference(ref_corners, {m: np.zeros((4, 3)) for m in ref_corners})
    center = ref.centers().mean(axis=0)
    t_bc = _make_cam_pose((0.31, 0.09, 0.19), tuple(center))
    w_px = {m: project_points(c4 + [0.0, 0.0, 0.002 if m == 414 else 0.0], t_bc, intr) for m, c4 in ref_corners.items()}
    ov_cur = {m: c4 + [0.0, 0.0, 0.002 if m == 414 else 0.0] for m, c4 in ref_corners.items()}

    rigid_w = ConstellationTracker(ref, profile="rigid").update(
        wrist=[WristObservation("wrist_1", t_bc, intr, w_px)], overhead=OverheadObservation(ov_cur),
    )
    spongy_w = ConstellationTracker(ref, profile="abdomen_spongy").update(
        wrist=[WristObservation("wrist_1", t_bc, intr, w_px)], overhead=OverheadObservation(ov_cur),
    )

    page = np.eye(4, dtype=float)
    page[:3, 3] = center
    flat_warp = WarpedSurface(PageSurface(page), rigid_w)
    assert flat_warp.flat is True

    surf = WarpedSurface(PageSurface(page), spongy_w)
    assert surf.flat is False
    uv = np.array([[0.0, 0.0], [0.015, 0.005]])
    pts, nrms = surf.lift(uv, offset_m=0.004)
    np.testing.assert_allclose(surf.heights_over(pts), [0.004, 0.004], atol=2e-4)
    uv_foot, gap_foot, _ = surf.foot(pts[0])
    np.testing.assert_allclose(uv_foot, uv[0], atol=5e-4)
    assert gap_foot == pytest.approx(0.004, abs=2e-4)
    uv_along, s_along = surf.along(pts[0], -nrms[0])
    np.testing.assert_allclose(uv_along, uv[0], atol=5e-4)
    assert s_along == pytest.approx(0.004, abs=2e-4)

    moved_surf = surf.moved(page)
    assert isinstance(moved_surf, WarpedSurface) and not moved_surf.flat

    op = {"op": "stroke", "id": "s0000", "closed": False, "points_m": [[-0.01, 0.0], [0.01, 0.0]]}
    traj = plan_op(op, base_from_page=page, q_seed=np.asarray(kin.arm_model.rest, float),
                   kin=kin, motion=motion, speed_m_s=0.005, surface=surf, pen=PenDown("hover", 0.005, 0.0))
    tip = np.vstack([kin.fk(q)[:3, 3] for q in traj.q])
    check_depth_bound(tip, surface=surf, base_from_page=page, max_depth_m=0.010)


def test_constellation_path1_reload_preserves_overhead_and_avoids_double_shift():
    """Path 1 reload from page_record['constellation'] keeps overhead & slid separated so updates do not double-shift."""
    from pathlib import Path
    from types import SimpleNamespace

    from tatbot_session.constellation import fit_constellation_frame
    from tatbot_session.executor_page import _PageMixin

    ref_corners = _make_scalp_constellation()
    intr = _make_intrinsics()
    ref = ConstellationReference(ref_corners, {m: np.zeros((4, 3)) for m in ref_corners})
    base_frame = fit_constellation_frame(ref_corners)
    r_shift = Rotation.from_euler("z", 7.0, degrees=True).as_matrix()
    t_shift = np.array([0.025, -0.006, 0.002]) - (r_shift - np.eye(3)) @ base_frame[:3, 3]
    ov_shifted = {m: c @ r_shift.T + t_shift for m, c in ref_corners.items()}

    ex = state.bare(_PageMixin)
    ex.repo = Path(__file__).resolve().parents[3]
    ex.arm = "xarm"
    ex.stack = {"page": {"source": "constellation", "locate": {"wrist": False}, "height": {"warn_m": 0.003}}}
    ex.clock = SimpleNamespace(now=lambda: 60.0, utc=lambda: 1700000060.0, sleep=lambda s: None)
    ex.sensing = SimpleNamespace(wrist="none")
    ex.wrist_port = None
    ex._cam = None
    ex._again = False
    ex._afresh = False
    ex._setup_index = 0
    ex.tracker = None
    ex.node = SimpleNamespace(
        wait_constellation_overhead=lambda *a, **k: OverheadObservation(ov_shifted),
        head_pose=lambda *a, **k: None,
    )
    ex.snag_guard = lambda active: None
    ex._curved = lambda: True
    ex.event = lambda kind, msg: None

    program_p2 = {"page": {"kind": "constellation", "constellation": {"profile": "scalp_rigid", "reference": ref.to_dict()}}}
    ex.setup_page(program_p2, touch=False)
    saved_cfg = dict(ex.page_record["constellation"])
    expected_cam = ex.camera.copy()
    expected_slid = ex.slid.copy()
    assert "overhead" in saved_cfg and "slid" in saved_cfg

    # Reload via Path 1 on a fresh executor
    ex2 = state.bare(_PageMixin)
    ex2.repo = ex.repo
    ex2.arm = "xarm"
    ex2.stack = ex.stack
    ex2.clock = ex.clock
    ex2.sensing = ex.sensing
    ex2._again = False
    ex2._afresh = False
    ex2._setup_index = 0
    ex2.tracker = None
    ex2.node = ex.node
    ex2.snag_guard = lambda active: None
    ex2._curved = lambda: True
    ex2.event = lambda kind, msg: None
    ex2.setup_page({"page": {"kind": "constellation", "constellation": saved_cfg}}, touch=False)

    np.testing.assert_allclose(ex2.overhead, base_frame, atol=1e-9)
    np.testing.assert_allclose(ex2.slid, expected_slid, atol=1e-6)
    np.testing.assert_allclose(ex2.camera, expected_cam, atol=1e-6)

    t_bc = _make_cam_pose((0.335, 0.084, 0.19), tuple(expected_cam[:3, 3]))
    w_px = {m: project_points(ov_shifted[m], t_bc, intr) for m in ov_shifted}
    warp = ex2.update_constellation(61.0, wrist=[WristObservation("wrist_1", t_bc, intr, w_px)],
                                    overhead=OverheadObservation(ov_shifted))
    assert warp is not None and warp.locked
    np.testing.assert_allclose(ex2.camera, expected_cam, atol=5e-4)


def test_constellation_exclude_markers_and_peel_gate_policy():
    """exclude_markers removes 2.41 mm peel pull; single peel isolates while multi/extreme/<2 triggers reacquire."""
    from types import SimpleNamespace

    from tatbot_session.executor_page import _PageMixin
    from tatbot_session.ports import Event

    ref_corners = _make_scalp_constellation()
    intr = _make_intrinsics()
    ref = ConstellationReference(ref_corners, {m: np.zeros((4, 3)) for m in ref_corners})
    center = ref.centers().mean(axis=0)
    t_bc = _make_cam_pose((0.31, 0.09, 0.19), tuple(center))

    w_peel = {}
    ov_peel = {}
    for m, c4 in ref_corners.items():
        shift = np.array([0.003, 0.004, 0.001]) if m == 415 else np.zeros(3)
        w_peel[m] = project_points(c4 + shift, t_bc, intr)
        ov_peel[m] = c4 + shift

    tracker = ConstellationTracker(ref, profile="scalp_rigid")
    bad = tracker.update(wrist=[WristObservation("wrist_1", t_bc, intr, w_peel)], overhead=OverheadObservation(ov_peel))
    assert 415 in bad.peel_flags and np.linalg.norm(bad.trans) > 0.0015

    assert tracker.exclude_markers([415]) == [414, 444, 445]
    clean = tracker.update(wrist=[WristObservation("wrist_1", t_bc, intr, w_peel)], overhead=OverheadObservation(ov_peel))
    assert clean.locked and not clean.peel_flags
    assert clean.excluded_markers == (415,)
    assert np.linalg.norm(clean.trans) < 2e-4

    # Executor peel gate: single peel -> excludes on both trackers + Event.KIND_PAGE, no reacquire
    events, reacquires = [], []
    ex = state.bare(_PageMixin)
    ex.stack = {"page": {"source": "constellation"}}
    ex.clock = SimpleNamespace(now=lambda: 70.0)
    ex._setup_index = 0
    ex.snag_guard = lambda active: None
    ex.event = lambda kind, msg, op_id="": events.append((kind, msg))
    ex._reacquire_move = lambda prog, ledg, why, op_id="": reacquires.append(why)
    ex.tracker = SimpleNamespace(constellation=ConstellationTracker(ref, profile="scalp_rigid"),
                                 tracker_modes={"constellation": "shadow"})
    ex.setup_page({"page": {"kind": "constellation",
                            "constellation": {"frame": np.eye(4).tolist(), "reference": ref.to_dict(),
                                              "profile": "scalp_rigid"}}}, touch=False)

    warp_single = ex.update_constellation(71.0, wrist=[WristObservation("wrist_1", t_bc, intr, w_peel)],
                                          overhead=OverheadObservation(ov_peel), program={"ops": []}, ledger="L")
    assert warp_single.locked and not warp_single.peel_flags
    assert warp_single.excluded_markers == (415,)
    assert ex.tracker.constellation.active_marker_ids() == [414, 444, 445]
    assert reacquires == []
    assert any(k == Event.KIND_PAGE and "excluded marker 415" in msg for k, msg in events)

    # Extreme peel (10 mm -> z > 24) triggers _reacquire_move
    w_ext = {m: project_points(c4 + (np.array([0.008, 0.006, 0.0]) if m == 444 else np.zeros(3)), t_bc, intr)
             for m, c4 in ref_corners.items() if m != 415}
    ov_ext = {m: c4 + (np.array([0.008, 0.006, 0.0]) if m == 444 else np.zeros(3))
              for m, c4 in ref_corners.items() if m != 415}
    ex.update_constellation(72.0, wrist=[WristObservation("wrist_1", t_bc, intr, w_ext)],
                            overhead=OverheadObservation(ov_ext), program={"ops": []}, ledger="L")
    assert len(reacquires) == 1 and "peel gate" in reacquires[0]

    # < 2 clean remaining triggers _reacquire_move
    ex._constellation_tracker.exclude_markers([444])  # only 414 & 445 remain -> radial peel leaves < 2 clean
    baseline = ref_corners[445].mean(axis=0) - ref_corners[414].mean(axis=0)
    radial = (baseline / np.linalg.norm(baseline)) * 0.004
    w_low = {m: project_points(c4 + (radial if m == 445 else np.zeros(3)), t_bc, intr)
             for m, c4 in ref_corners.items() if m in (414, 445)}
    ov_low = {m: c4 + (radial if m == 445 else np.zeros(3))
              for m, c4 in ref_corners.items() if m in (414, 445)}
    ex.update_constellation(73.0, wrist=[WristObservation("wrist_1", t_bc, intr, w_low)],
                            overhead=OverheadObservation(ov_low), program={"ops": []}, ledger="L")
    assert len(reacquires) == 2


def test_warped_surface_blocks_unwarped_height_and_refuses_plunge_on_abdomen_spongy():
    """WarpedSurface must not expose unwarped HeightField.height so check_depth_bound refuses -3 mm plunge on +5 mm GP warp."""
    from tatbot_motion import PlanError
    from tatbot_motion.plan import check_depth_bound
    from tatbot_motion.surface import PageSurface
    from tatbot_session import curved

    ref_corners = _make_scalp_constellation()
    intr = _make_intrinsics()
    ref = ConstellationReference(ref_corners, {m: np.zeros((4, 3)) for m in ref_corners})
    center = ref.centers().mean(axis=0)
    t_bc = _make_cam_pose((0.31, 0.09, 0.19), tuple(center))

    # +5.00 mm GP warp around marker 445 (near uv = (-0.035, -0.025))
    w_px = {m: project_points(c4 + [0.0, 0.0, 0.005 if m == 445 else 0.0], t_bc, intr) for m, c4 in ref_corners.items()}
    ov_cur = {m: c4 + [0.0, 0.0, 0.005 if m == 445 else 0.0] for m, c4 in ref_corners.items()}
    spongy_w = ConstellationTracker(ref, profile="abdomen_spongy").update(
        wrist=[WristObservation("wrist_1", t_bc, intr, w_px)], overhead=OverheadObservation(ov_cur),
    )

    page = np.eye(4, dtype=float)
    page[:3, 3] = center
    surf = curved.WarpedSurface(PageSurface(page), spongy_w)
    assert not hasattr(surf, "height")
    assert surf.extent == surf.surface.height.extent

    # Plunge -3.00 mm below the +5.00 mm warped surface must be REFUSED under max_depth_m=0.002
    plunge_pts, _ = surf.lift(np.array([[-0.035, -0.025]]), offset_m=-0.003)
    with pytest.raises(PlanError, match="below the surface"):
        check_depth_bound(plunge_pts, base_from_page=page, surface=surf, max_depth_m=0.002)

    # _fitted_skin & skin_gap continue to work cleanly via surf.extent without .height
    grid_uv = np.array([[u, v] for u in np.linspace(-0.02, 0.02, 8) for v in np.linspace(-0.02, 0.02, 8)])
    ring_pts, _ = surf.lift(grid_uv, offset_m=0.001)
    assert curved.skin_gap(surf, ring_pts) == pytest.approx(0.001, abs=2e-4)


def test_normal_plus_z_peels_flagged_and_isolated_without_breaking_compliant_or_noisy_reads():
    """+Z normal sticker peels trigger peel_flags and isolate to <0.5 mm while 1-2 mm noise and smooth warps pass."""
    ref_corners = _make_scalp_constellation()
    intr = _make_intrinsics()
    ref = ConstellationReference(ref_corners, {m: np.zeros((4, 3)) for m in ref_corners})
    center = ref.centers().mean(axis=0)
    t_bc = _make_cam_pose((0.31, 0.09, 0.22), tuple(center))

    # 1) Normal noisy 1.5-2.0 mm overhead reading on scalp_rigid -> NOT flagged
    for dz in (0.0015, 0.0020):
        trk = ConstellationTracker(ref, profile="scalp_rigid")
        w_px = {m: project_points(c4, t_bc, intr) for m, c4 in ref_corners.items()}
        ov_noisy = {m: c4 + ([0.0, 0.0, dz] if m == 415 else np.zeros(3)) for m, c4 in ref_corners.items()}
        wf = trk.update(wrist=[WristObservation("wrist_1", t_bc, intr, w_px)], overhead=OverheadObservation(ov_noisy))
        assert not wf.peel_flags

    # 2) True +Z normal peels across scalp_rigid (4.0-8 mm), forearm_medium (11-20 mm), abdomen_spongy (40-80 mm)
    for profile, peels in (
        ("scalp_rigid", (0.0040, 0.0050, 0.0080)),
        ("forearm_medium", (0.0110, 0.0200)),
        ("abdomen_spongy", (0.0400, 0.0800)),
    ):
        for dz in peels:
            trk = ConstellationTracker(ref, profile=profile)
            w_px = {m: project_points(c4 + ([0.0, 0.0, dz] if m == 415 else np.zeros(3)), t_bc, intr)
                    for m, c4 in ref_corners.items()}
            ov_cur = {m: c4 + ([0.0, 0.0, dz] if m == 415 else np.zeros(3)) for m, c4 in ref_corners.items()}
            wf = trk.update(wrist=[WristObservation("wrist_1", t_bc, intr, w_px)], overhead=OverheadObservation(ov_cur))
            assert 415 in wf.peel_flags and len(wf.peel_flags) == 1, f"{profile} dz={dz} -> {wf.peel_flags}"
            trk.exclude_markers([415])
            isolated = trk.update(wrist=[WristObservation("wrist_1", t_bc, intr, w_px)],
                                  overhead=OverheadObservation(ov_cur))
            assert isolated.locked and not isolated.peel_flags
            assert np.linalg.norm(isolated.trans) * 1e3 < 0.5


def test_wrist_only_and_dual_wrist_plus_z_peels_flagged_without_false_positives():
    """Single-wrist (+Z without overhead) and dual-wrist 2.5 mm scalp peels trigger peel_flags while warps/noise pass."""
    ref_corners = _make_scalp_constellation()
    intr = _make_intrinsics()
    ref = ConstellationReference(ref_corners, {m: np.zeros((4, 3)) for m in ref_corners})
    center = ref.centers().mean(axis=0)
    t_bc1 = _make_cam_pose((0.31, 0.09, 0.22), tuple(center))
    t_bc2 = _make_cam_pose((0.31, 0.16, 0.20), tuple(center))

    # 1) Single-wrist (overhead=None) +Z peels on scalp_rigid, forearm_medium, abdomen_spongy
    for profile, peels in (
        ("scalp_rigid", (0.0065, 0.0080)),
        ("forearm_medium", (0.0110, 0.0200)),
        ("abdomen_spongy", (0.0400,)),
    ):
        for dz in peels:
            trk = ConstellationTracker(ref, profile=profile)
            w_px = {m: project_points(c4 + ([0.0, 0.0, dz] if m == 415 else np.zeros(3)), t_bc1, intr)
                    for m, c4 in ref_corners.items()}
            wf = trk.update(wrist=[WristObservation("wrist_1", t_bc1, intr, w_px)])
            assert 415 in wf.peel_flags and len(wf.peel_flags) == 1, f"wrist-only {profile} dz={dz} -> {wf.peel_flags}"

    # 2) Dual-wrist (wrist_1 + wrist_2, overhead=None) 2.5 mm scalp_rigid peel
    trk_w2 = ConstellationTracker(ref, profile="scalp_rigid")
    w1_px = {m: project_points(c4 + ([0.0, 0.0, 0.0025] if m == 415 else np.zeros(3)), t_bc1, intr)
             for m, c4 in ref_corners.items()}
    w2_px = {m: project_points(c4 + ([0.0, 0.0, 0.0025] if m == 415 else np.zeros(3)), t_bc2, intr)
             for m, c4 in ref_corners.items()}
    wf_w2 = trk_w2.update(wrist=[WristObservation("wrist_1", t_bc1, intr, w1_px),
                                 WristObservation("wrist_2", t_bc2, intr, w2_px)])
    assert 415 in wf_w2.peel_flags and len(wf_w2.peel_flags) == 1

    # 3) Smooth compliant warps and 0.8 px corner noise must NOT false-trigger
    for profile, dz_max in (("forearm_medium", 0.002), ("abdomen_spongy", 0.006)):
        trk_sm = ConstellationTracker(ref, profile=profile)
        shifts = {m: np.array([0.0, 0.0, dz_max * (c4.mean(axis=0)[0] - 0.274) / (0.345 - 0.274)])
                  for m, c4 in ref_corners.items()}
        w_sm = {m: project_points(c4 + shifts[m], t_bc1, intr) for m, c4 in ref_corners.items()}
        ov_sm = {m: c4 + shifts[m] for m, c4 in ref_corners.items()}
        assert not trk_sm.update(wrist=[WristObservation("wrist_1", t_bc1, intr, w_sm)],
                                 overhead=OverheadObservation(ov_sm)).peel_flags
        assert not ConstellationTracker(ref, profile=profile).update(
            wrist=[WristObservation("wrist_1", t_bc1, intr, w_sm)]
        ).peel_flags

    rng = np.random.default_rng(42)
    w_noise = {m: project_points(c4, t_bc1, intr) + rng.normal(0.0, 0.8, (4, 2)) for m, c4 in ref_corners.items()}
    assert not ConstellationTracker(ref, profile="scalp_rigid").update(
        wrist=[WristObservation("wrist_1", t_bc1, intr, w_noise)]
    ).peel_flags


def test_multi_marker_peel_protection_on_n3_and_n4_simultaneous_peels():
    """n=4 simultaneous 2-marker peels trigger >=2 peel_flags, and n=3 refuses excluding a clean marker."""
    import dataclasses
    from types import SimpleNamespace

    from tatbot_session.executor_page import _PageMixin

    ref_all = _make_scalp_constellation()
    intr = _make_intrinsics()
    t_bc = _make_cam_pose((0.31, 0.09, 0.22), tuple(np.mean([c.mean(axis=0) for c in ref_all.values()], axis=0)))

    # 1) n=4 abdomen_spongy 20/30 mm simultaneous +Z peels -> len(peel_flags) >= 2 (not {} and not 1 clean marker)
    ref4 = ConstellationReference(ref_all, {m: np.zeros((4, 3)) for m in ref_all})
    s4 = {414: np.array([0.0, 0.0, 0.020]), 415: np.array([0.0, 0.0, 0.030]), 444: np.zeros(3), 445: np.zeros(3)}
    w4 = [WristObservation("wrist_1", t_bc, intr, {m: project_points(c4 + s4[m], t_bc, intr) for m, c4 in ref_all.items()})]
    ov4 = OverheadObservation({m: c4 + s4[m] for m, c4 in ref_all.items()})
    wf4_wo = ConstellationTracker(ref4, profile="abdomen_spongy").update(wrist=w4, overhead=ov4)
    wf4_w1 = ConstellationTracker(ref4, profile="abdomen_spongy").update(wrist=w4)
    assert len(wf4_wo.peel_flags) >= 2 and 444 not in wf4_wo.peel_flags
    assert len(wf4_w1.peel_flags) >= 2 and 444 not in wf4_w1.peel_flags

    # 2) n=3 identical 2-marker +Z peels -> tracker flags the 2 peeled markers, never lone-flagging clean marker 444
    ref3_c = {m: ref_all[m] for m in (414, 415, 444)}
    ref3 = ConstellationReference(ref3_c, {m: np.zeros((4, 3)) for m in ref3_c})
    for profile, dz in (("scalp_rigid", 0.006), ("forearm_medium", 0.015)):
        s3 = {414: np.array([0.0, 0.0, dz]), 415: np.array([0.0, 0.0, dz]), 444: np.zeros(3)}
        w3 = [WristObservation("wrist_1", t_bc, intr, {m: project_points(c4 + s3[m], t_bc, intr) for m, c4 in ref3_c.items()})]
        ov3 = OverheadObservation({m: c4 + s3[m] for m, c4 in ref3_c.items()})
        wf3 = ConstellationTracker(ref3, profile=profile).update(wrist=w3, overhead=ov3)
        assert len(wf3.peel_flags) == 2 and 444 not in wf3.peel_flags

        # Even if a WarpField with a lone peel_flags={444} reaches _evaluate_constellation_peel, it refuses & rolls back
        trk3 = ConstellationTracker(ref3, profile=profile)
        forced = dataclasses.replace(wf3, peel_flags={444: 9.45})
        ex = state.bare(_PageMixin)
        ex.event = lambda *a, **k: None
        ex.page_record = {}
        ex._constellation_tracker = trk3
        ex.tracker = SimpleNamespace(constellation=ConstellationTracker(ref3, profile=profile))
        clean_w, why = ex._evaluate_constellation_peel(trk3, forced, wrist=w3, overhead=ov3)
        assert clean_w is None and "inward" in why
        assert trk3.active_marker_ids() == [414, 415, 444]
        assert ex.tracker.constellation.active_marker_ids() == [414, 415, 444]

    # 3) n=3 genuine single-marker +Z peel (444 peeled +6 mm) STILL excludes cleanly
    s3_ok = {414: np.zeros(3), 415: np.zeros(3), 444: np.array([0.0, 0.0, 0.006])}
    w3_ok = [WristObservation("wrist_1", t_bc, intr, {m: project_points(c4 + s3_ok[m], t_bc, intr) for m, c4 in ref3_c.items()})]
    ov3_ok = OverheadObservation({m: c4 + s3_ok[m] for m, c4 in ref3_c.items()})
    trk3_ok = ConstellationTracker(ref3, profile="scalp_rigid")
    wf3_ok = trk3_ok.update(wrist=w3_ok, overhead=ov3_ok)
    assert list(wf3_ok.peel_flags.keys()) == [444]
    ex_ok = state.bare(_PageMixin)
    ex_ok.event = lambda *a, **k: None
    ex_ok.page_record = {}
    ex_ok._constellation_tracker = trk3_ok
    ex_ok.tracker = SimpleNamespace(constellation=ConstellationTracker(ref3, profile="scalp_rigid"))
    clean_ok, why_ok = ex_ok._evaluate_constellation_peel(trk3_ok, wf3_ok, wrist=w3_ok, overhead=ov3_ok)
    assert clean_ok is not None and why_ok == "" and clean_ok.excluded_markers == (444,)
    assert trk3_ok.active_marker_ids() == [414, 415]


def _count_clean_noise_peel_fps(profile: str, *, use_overhead: bool, seeds: int = 50) -> int:
    ref_corners = _make_scalp_constellation()
    intr = _make_intrinsics()
    ref = ConstellationReference(ref_corners, {m: np.zeros((4, 3)) for m in ref_corners})
    center = ref.centers().mean(axis=0)
    t_bc = _make_cam_pose((0.31, 0.09, 0.22), tuple(center))
    fp_count = 0
    for seed in range(seeds):
        rng = np.random.default_rng(seed)
        w_obs = [WristObservation("wrist_1", t_bc, intr, {
            m: project_points(c4, t_bc, intr) + rng.normal(0.0, 0.8, (4, 2))
            for m, c4 in ref_corners.items()
        })]
        ov_obs = (OverheadObservation({
            m: c4 + rng.normal(0.0, 0.0012, (4, 3)) for m, c4 in ref_corners.items()
        }) if use_overhead else None)
        if ConstellationTracker(ref, profile=profile).update(wrist=w_obs, overhead=ov_obs).peel_flags:
            fp_count += 1
    return fp_count


def test_scalp_rigid_nominal_noise_50_seeds_zero_false_positive_peels():
    """50 seeds of nominal 0.8 px wrist + 1.2 mm overhead noise yield 0/50 peel flags on scalp_rigid."""
    for use_overhead in (False, True):
        assert _count_clean_noise_peel_fps("scalp_rigid", use_overhead=use_overhead, seeds=50) == 0


@pytest.mark.parametrize("profile", ["forearm_medium", "abdomen_spongy"])
@pytest.mark.parametrize("use_overhead", [False, True], ids=["wrist_only", "wrist_and_overhead"])
def test_compliant_sites_nominal_noise_50_seeds_zero_false_positive_peels(profile: str, use_overhead: bool):
    """50 seeds of nominal 0.8 px wrist + 1.2 mm overhead noise yield 0/50 peel flags on forearm_medium & abdomen_spongy."""
    assert _count_clean_noise_peel_fps(profile, use_overhead=use_overhead, seeds=50) == 0


def test_occluded_n4_with_two_plus_z_peels_never_excludes_clean_marker():
    """On n=4 with 1 occluded marker and 2 +Z peels, lone clean marker 444 is never excluded and peel gate fires."""
    import dataclasses
    from types import SimpleNamespace

    from tatbot_session.executor_page import _PageMixin

    ref_all = _make_scalp_constellation()
    intr = _make_intrinsics()
    ref4 = ConstellationReference(ref_all, {m: np.zeros((4, 3)) for m in ref_all})
    t_bc = _make_cam_pose((0.31, 0.09, 0.22), tuple(ref4.centers().mean(axis=0)))

    for profile, dz in (("scalp_rigid", 0.006), ("forearm_medium", 0.015), ("abdomen_spongy", 0.040)):
        shifts = {414: np.array([0.0, 0.0, dz]), 415: np.array([0.0, 0.0, dz]), 444: np.zeros(3)}
        w_obs = [WristObservation("wrist_1", t_bc, intr, {
            m: project_points(ref_all[m] + shifts[m], t_bc, intr) for m in (414, 415, 444)
        })]
        ov_obs = OverheadObservation({m: ref_all[m] + shifts[m] for m in (414, 415, 444)})
        for ov in (ov_obs, None):
            trk = ConstellationTracker(ref4, profile=profile)
            wf = trk.update(wrist=w_obs, overhead=ov)
            assert len(wf.peel_flags) == 2 and 444 not in wf.peel_flags
            ex = state.bare(_PageMixin)
            ex.event = lambda *a, **k: None
            ex.page_record = {}
            ex._constellation_tracker = trk
            ex.tracker = SimpleNamespace(constellation=ConstellationTracker(ref4, profile=profile))
            clean_w, why = ex._evaluate_constellation_peel(trk, wf, wrist=w_obs, overhead=ov)
            assert clean_w is None and "peel gate" in why
            assert trk.active_marker_ids() == [414, 415, 444, 445]

            # Even if lone clean marker 444 were flagged, 2-observed-marker inward check must refuse & roll back
            forced = dataclasses.replace(wf, peel_flags={444: 8.5})
            clean_f, why_f = ex._evaluate_constellation_peel(trk, forced, wrist=w_obs, overhead=ov)
            assert clean_f is None and "inward" in why_f
            assert trk.active_marker_ids() == [414, 415, 444, 445]


def test_planar_rect_abdomen_spongy_two_marker_peel_detected():
    """Planar 70x60 mm rect_16mm abdomen_spongy adjacent (20, 30 mm) peel triggers 2-marker L2O flags."""
    h = 0.008
    sq = np.array([[-h, -h, 0.0], [h, -h, 0.0], [h, h, 0.0], [-h, h, 0.0]])
    centers = {
        414: np.array([0.275, 0.060, 0.020]),
        415: np.array([0.345, 0.060, 0.020]),
        444: np.array([0.275, 0.120, 0.020]),
        445: np.array([0.345, 0.120, 0.020]),
    }
    rect = {m: c + sq for m, c in centers.items()}
    ref = ConstellationReference(rect, {m: np.zeros((4, 3)) for m in rect})
    intr = _make_intrinsics()
    t_bc = _make_cam_pose((0.31, 0.09, 0.22), tuple(ref.centers().mean(axis=0)))
    shifts = {414: np.array([0.0, 0.0, 0.020]), 415: np.array([0.0, 0.0, 0.030]),
              444: np.zeros(3), 445: np.zeros(3)}
    w_obs = [WristObservation("wrist_1", t_bc, intr, {
        m: project_points(c4 + shifts[m], t_bc, intr) for m, c4 in rect.items()
    })]
    ov_obs = OverheadObservation({m: c4 + shifts[m] for m, c4 in rect.items()})
    for ov in (ov_obs, None):
        wf = ConstellationTracker(ref, profile="abdomen_spongy").update(wrist=w_obs, overhead=ov)
        assert set(wf.peel_flags) == {414, 415}


def test_occluded_n4_asymmetric_two_marker_peels_refused_and_rigid_shifts_isolated():
    """Occluded n=4 asymmetric 2-marker +Z peels trigger (None, why) while 10-25 deg rigid single peels isolate."""
    from types import SimpleNamespace

    from tatbot_session.executor_page import _PageMixin

    ref_all = _make_scalp_constellation()
    intr = _make_intrinsics()
    ref4 = ConstellationReference(ref_all, {m: np.zeros((4, 3)) for m in ref_all})
    center = ref4.centers().mean(axis=0)
    t_bc = _make_cam_pose((0.31, 0.09, 0.22), tuple(center))

    for profile, dz1, dz2, use_ov in (
        ("scalp_rigid", 0.006, 0.015, True),
        ("forearm_medium", 0.011, 0.025, False),
    ):
        shifts = {414: np.array([0.0, 0.0, dz1]), 415: np.array([0.0, 0.0, dz2]), 444: np.zeros(3)}
        w_obs = [WristObservation("wrist_1", t_bc, intr, {
            m: project_points(ref_all[m] + shifts[m], t_bc, intr) for m in (414, 415, 444)
        })]
        ov_obs = OverheadObservation({m: ref_all[m] + shifts[m] for m in (414, 415, 444)}) if use_ov else None
        trk = ConstellationTracker(ref4, profile=profile)
        wf = trk.update(wrist=w_obs, overhead=ov_obs)
        ex = state.bare(_PageMixin)
        ex.event = lambda *a, **k: None
        ex.page_record = {}
        ex._constellation_tracker = trk
        ex.tracker = SimpleNamespace(constellation=ConstellationTracker(ref4, profile=profile))
        clean_w, why = ex._evaluate_constellation_peel(trk, wf, wrist=w_obs, overhead=ov_obs)
        assert clean_w is None and "tilt" in why
        assert trk.active_marker_ids() == [414, 415, 444, 445]

    # Legitimate 10-25 deg rigid shifts with a real 3- or 4-marker single peel still isolate cleanly
    for yaw_deg in (10.0, 25.0):
        r_z = Rotation.from_euler("z", yaw_deg, degrees=True).as_matrix()
        t_z = -(r_z - np.eye(3)) @ center
        pts3 = {m: ref_all[m] @ r_z.T + t_z + (np.array([0.0, 0.0, 0.006]) if m == 415 else np.zeros(3))
                for m in (414, 415, 444)}
        w3 = [WristObservation("wrist_1", t_bc, intr, {m: project_points(pts3[m], t_bc, intr) for m in pts3})]
        ov3 = OverheadObservation(pts3)
        trk = ConstellationTracker(ref4, profile="scalp_rigid")
        wf = trk.update(wrist=w3, overhead=ov3)
        ex = state.bare(_PageMixin)
        ex.event = lambda *a, **k: None
        ex.page_record = {}
        ex._constellation_tracker = trk
        ex.tracker = SimpleNamespace(constellation=ConstellationTracker(ref4, profile="scalp_rigid"))
        cw, why = ex._evaluate_constellation_peel(trk, wf, wrist=w3, overhead=ov3)
        assert cw is not None and why == "" and cw.excluded_markers == (415,)

    r_20 = Rotation.from_euler("xyz", [15.0, -12.0, 20.0], degrees=True).as_matrix()
    t_20 = -(r_20 - np.eye(3)) @ center
    pts3s = {m: ref_all[m] @ r_20.T + t_20 + (r_20 @ np.array([0.0, 0.0, 0.006]) if m == 415 else np.zeros(3))
             for m in (414, 415, 444)}
    w3s = [WristObservation("wrist_1", t_bc, intr, {m: project_points(pts3s[m], t_bc, intr) for m in pts3s})]
    ov3s = OverheadObservation(pts3s)
    trk_s = ConstellationTracker(ref4, profile="scalp_rigid")
    trk_s.set_seed_pose(r_20, t_20)
    wf_s = trk_s.update(wrist=w3s, overhead=ov3s)
    ex = state.bare(_PageMixin)
    ex.event = lambda *a, **k: None
    ex.page_record = {}
    ex._constellation_tracker = trk_s
    ex.tracker = SimpleNamespace(constellation=ConstellationTracker(ref4, profile="scalp_rigid"))
    cw_s, why_s = ex._evaluate_constellation_peel(trk_s, wf_s, wrist=w3s, overhead=ov3s)
    assert cw_s is not None and why_s == "" and cw_s.excluded_markers == (415,)


def _make_rect_16mm_constellation() -> dict[int, np.ndarray]:
    h = 0.008
    sq = np.array([[-h, -h, 0.0], [h, -h, 0.0], [h, h, 0.0], [-h, h, 0.0]])
    centers = {
        414: np.array([0.275, 0.060, 0.020]),
        415: np.array([0.345, 0.060, 0.020]),
        444: np.array([0.275, 0.120, 0.020]),
        445: np.array([0.345, 0.120, 0.020]),
    }
    return {m: c + sq for m, c in centers.items()}


@pytest.mark.parametrize("use_ov,min_hits", [(True, 17), (False, 13)], ids=["wrist_and_overhead", "wrist_only"])
def test_noisy_planar_rect_abdomen_spongy_l2o(use_ov: bool, min_hits: int):
    """Noisy rect_16mm abdomen_spongy (20, 30 mm) detects outward L2O peels across 20 seeds."""
    rect = _make_rect_16mm_constellation()
    ref = ConstellationReference(rect, {m: np.zeros((4, 3)) for m in rect})
    intr = _make_intrinsics()
    ctr = tuple(ref.centers().mean(axis=0))
    t_bc = _make_cam_pose((0.31, 0.09, 0.22), ctr)
    shifts = {414: np.array([0.0, 0.0, 0.020]), 415: np.array([0.0, 0.0, 0.030]),
              444: np.zeros(3), 445: np.zeros(3)}

    hits = 0
    for seed in range(20):
        rng = np.random.default_rng(seed)
        w_obs = [WristObservation("wrist_1", t_bc, intr, {
            m: project_points(c4 + shifts[m], t_bc, intr) + rng.normal(0.0, 0.8, (4, 2))
            for m, c4 in rect.items()
        })]
        ov_obs = (OverheadObservation({
            m: c4 + shifts[m] + rng.normal(0.0, 0.0012, (4, 3)) for m, c4 in rect.items()
        }) if use_ov else None)
        flags = set(ConstellationTracker(ref, profile="abdomen_spongy").update(
            wrist=w_obs, overhead=ov_obs
        ).peel_flags)
        assert flags in (set(), {414, 415}), f"unexpected wrong-marker flags {flags} on seed={seed}"
        if flags == {414, 415}:
            hits += 1
    assert hits >= min_hits, f"ov={use_ov}: expected >= {min_hits}/20 detections, got {hits}/20"


@pytest.mark.parametrize("seed_start,seed_stop", [(1000, 1050), (1050, 1100)], ids=["seeds_1000_1049", "seeds_1050_1099"])
def test_noisy_planar_rect_scalp_w1_zero_false_positives(seed_start: int, seed_stop: int):
    """Planar rect_16mm scalp_rigid w1-only sweep with rotated camera yields 0 FPs across seeds 1000..1099 (includes 1028)."""
    rect = _make_rect_16mm_constellation()
    ref = ConstellationReference(rect, {m: np.zeros((4, 3)) for m in rect})
    intr = _make_intrinsics()
    ctr = tuple(ref.centers().mean(axis=0))
    z_vec = np.asarray(ctr, float) - np.array([0.31, 0.09, 0.22])
    z_vec /= np.linalg.norm(z_vec)
    x_vec = np.cross(np.array([0.0, 1.0, 0.0]), z_vec)
    x_vec /= np.linalg.norm(x_vec)
    y_vec = np.cross(z_vec, x_vec)
    t_rot = np.eye(4, dtype=float)
    t_rot[:3, 0], t_rot[:3, 1], t_rot[:3, 2], t_rot[:3, 3] = x_vec, y_vec, z_vec, [0.31, 0.09, 0.22]
    fps = 0
    for seed in range(seed_start, seed_stop):
        rng = np.random.default_rng(seed)
        w_obs = [WristObservation("wrist_1", t_rot, intr, {
            m: project_points(c4, t_rot, intr) + rng.normal(0.0, 0.8, (4, 2))
            for m, c4 in rect.items()
        })]
        if ConstellationTracker(ref, profile="scalp_rigid").update(wrist=w_obs).peel_flags:
            fps += 1
    assert fps == 0, f"expected 0/{seed_stop - seed_start} planar scalp w1 FPs, got {fps}"


def test_rigid_marker_relock_residual_propagates_subset_covariance_and_readmits_clean_noise():
    """Rigid-profile marker_relock_residual propagates 6-DoF subset covariance so clean 0.0 mm markers re-admit while >=1.8/3.5 mm peels stay excluded."""
    ref_corners = _make_scalp_constellation()
    intr = _make_intrinsics()
    ref = ConstellationReference(ref_corners, {m: np.zeros((4, 3)) for m in ref_corners})
    center = ref.centers().mean(axis=0)
    t_bc = _make_cam_pose((0.31, 0.09, 0.22), tuple(center))

    def _run_seeds(dz_m: float) -> int:
        kept = 0
        for seed in range(20):
            rng = np.random.default_rng(seed)
            pts = {m: c4 + (np.array([0.0, 0.0, dz_m]) if m == 415 else np.zeros(3)) for m, c4 in ref_corners.items()}
            w_obs = [WristObservation("wrist_1", t_bc, intr, {
                m: project_points(c4, t_bc, intr) + rng.normal(0.0, 0.8, (4, 2)) for m, c4 in pts.items()
            })]
            ov_obs = OverheadObservation({m: c4 + rng.normal(0.0, 0.0012, (4, 3)) for m, c4 in pts.items()})
            trk = ConstellationTracker(ref, profile="rigid")
            trk.exclude_markers([415])
            sub_warp = trk.update(wrist=w_obs, overhead=ov_obs)
            z_m, noff_m = trk.marker_relock_residual(415, sub_warp, w_obs, ov_obs)
            if dz_m == 0.0 and seed == 0:
                sys_at = trk._obs_system_at(415, ref.corners_base[415] @ sub_warp.rot.T + sub_warp.trans, w_obs, ov_obs, ov_obs.sigma_m)
                z_raw_zero_cov = trk._innovation_zscore(sys_at[0], sys_at[1], np.zeros((3, 3)))
                assert z_m < z_raw_zero_cov
            if z_m > 2.0 or (noff_m is not None and abs(noff_m) > 0.0015):
                kept += 1
        return kept

    assert _run_seeds(0.0) <= 2
    assert _run_seeds(0.0018) >= 13
    assert _run_seeds(0.0035) == 20


def test_align_reference_to_overhead_filters_uncalibrated_bias_and_gates_collinear_roll():
    """Partial overhead_bias rejects uncalibrated markers, and 2-marker / collinear poses gate out-of-plane roll."""
    from tatbot_session.constellation import align_reference_to_overhead

    def sq(cx: float, cy: float, cz: float = 0.05, s: float = 0.012) -> np.ndarray:
        h = 0.5 * s
        return np.array([[cx - h, cy - h, cz], [cx + h, cy - h, cz], [cx + h, cy + h, cz], [cx - h, cy + h, cz]])

    # Geometry modeled after forearm replay: 415/471 spanning 140 mm, 469/473 narrow 47 mm pair 150 mm off center
    corners = {
        415: sq(0.31, 0.06, s=0.020),
        471: sq(0.45, 0.08, s=0.020),
        469: sq(0.37, 0.21, s=0.012),
        473: sq(0.415, 0.20, s=0.012),
    }
    bias = {415: np.full((4, 3), [0.003, 0.012, -0.002]), 471: np.full((4, 3), [0.002, 0.005, -0.006])}
    ref_partial = ConstellationReference(corners, bias)

    # Uncalibrated markers {469, 473} with 15 mm D555 bias must be ignored (returns None)
    ov_uncal = {469: corners[469] + [0.005, 0.015, 0.003], 473: corners[473] + [0.004, 0.014, 0.002]}
    assert align_reference_to_overhead(ref_partial, ov_uncal, plane_normal=np.array([0.0, 0.0, 1.0])) is None

    # Mixed calibrated + uncalibrated -> uses only calibrated {415}
    aligned_mix = align_reference_to_overhead(ref_partial, {415: corners[415] + bias[415], **ov_uncal})
    assert aligned_mix is not None
    assert np.linalg.norm(aligned_mix[1]) < 1e-9

    # Full bias on all markers: noisy 2-marker collinear out-of-plane slope gives < 2 mm & < 1 deg at page center
    full_bias = {**bias, 469: np.zeros((4, 3)), 473: np.zeros((4, 3))}
    ref_full = ConstellationReference(corners, full_bias)
    page_pt = np.array([0.38, 0.07, 0.05])
    # Tilted 2-marker observation: +1.5 mm Z on 469, -1.5 mm Z on 473 + 2 mm corner roll across 47 mm baseline
    tilt_pair = {
        469: corners[469] + np.array([[0.0, 0.0, 0.0015], [0.0, 0.0, 0.0015], [0.0, 0.0, 0.0025], [0.0, 0.0, 0.0025]]),
        473: corners[473] + np.array([[0.0, 0.0, -0.0015], [0.0, 0.0, -0.0015], [0.0, 0.0, -0.0005], [0.0, 0.0, -0.0005]]),
    }
    res_pair = align_reference_to_overhead(ref_full, tilt_pair, plane_normal=np.array([0.0, 0.0, 1.0]))
    assert res_pair is not None
    rot_p, trans_p = res_pair
    shift_at_page = float(np.linalg.norm(rot_p @ page_pt + trans_p - page_pt))
    ang_deg = float(np.degrees(Rotation.from_matrix(rot_p).magnitude()))
    assert shift_at_page < 0.002 and ang_deg < 1.0

    # Without plane_normal, minimal-arc swing strips roll about baseline while preserving pitch/yaw
    res_swing = align_reference_to_overhead(ref_full, {
        415: corners[415] + bias[415] + np.array([[0.0, -0.002, 0.002], [0.0, -0.002, 0.002],
                                                [0.0, 0.002, -0.002], [0.0, 0.002, -0.002]]),
        471: corners[471] + bias[471],
    })
    assert res_swing is not None
    assert float(np.degrees(Rotation.from_matrix(res_swing[0]).magnitude())) < 1.0

    # Real +12 mm translation & 10 deg in-plane yaw on 2 markers are both detected cleanly
    r_yaw = Rotation.from_euler("z", 10.0, degrees=True).as_matrix()
    ctr_pair = 0.5 * (corners[415].mean(axis=0) + corners[471].mean(axis=0))
    ov_moved = {
        m: (corners[m] - ctr_pair) @ r_yaw.T + ctr_pair + [0.012, 0.0, 0.0] + bias[m]
        for m in (415, 471)
    }
    res_moved = align_reference_to_overhead(ref_full, ov_moved, plane_normal=np.array([0.0, 0.0, 1.0]))
    assert res_moved is not None
    rot_m, trans_m = res_moved
    assert float(np.degrees(Rotation.from_matrix(rot_m).magnitude())) == pytest.approx(10.0, abs=0.2)
    assert float(np.linalg.norm(rot_m @ ctr_pair + trans_m - (ctr_pair + [0.012, 0.0, 0.0]))) < 1e-4


def test_setup_constellation_page_pools_overhead_and_logs_reproj_rms(tmp_path):
    """_setup_constellation_page pools intermittent overhead frames over pool_s and logs reproj_rms_px."""
    from pathlib import Path
    from types import SimpleNamespace

    from tatbot_session.constellation import reference_reproj_rms_px
    from tatbot_session.executor_page import _PageMixin

    ref_corners = _make_scalp_constellation()
    intr = _make_intrinsics()
    t_w1 = _make_cam_pose((0.31, 0.09, 0.22), tuple(np.mean([c.mean(axis=0) for c in ref_corners.values()], axis=0)))
    bias = {
        414: np.full((4, 3), [0.002, 0.008, -0.001]),
        415: np.full((4, 3), [-0.003, 0.004, 0.002]),
        444: np.full((4, 3), [0.004, -0.002, 0.001]),
        445: np.full((4, 3), [-0.001, 0.006, -0.003]),
    }
    ov_biased = {m: c + bias[m] for m, c in ref_corners.items()}

    # Intermittent frames after t=10.0: first frame only sees 414, later frames reveal 415/444/445
    frames = [
        (10.1, OverheadObservation({414: ov_biased[414]})),
        (10.4, OverheadObservation({414: ov_biased[414], 415: ov_biased[415]})),
        (10.7, OverheadObservation({414: ov_biased[414], 444: ov_biased[444], 445: ov_biased[445]})),
        (11.0, OverheadObservation({415: ov_biased[415], 444: ov_biased[444], 445: ov_biased[445]})),
    ]
    now = [10.0]

    def advance_sleep(dt: float):
        now[0] += dt

    events = []
    ex = state.bare(_PageMixin)
    ex.repo = Path(__file__).resolve().parents[3]
    ex.arm = "xarm"
    ex.run_dir = tmp_path
    ex.tool_id = "lutin-3rl-bugpin"
    ex.stack = {"page": {"source": "constellation", "locate": {"wrist": True, "camera": "wrist_1"},
                         "height": {"warn_m": 0.003}}}
    ex.clock = SimpleNamespace(now=lambda: now[0], utc=lambda: 1700000010.0 + now[0], sleep=advance_sleep)
    ex.sensing = SimpleNamespace(wrist="real")
    ex.wrist_port = None
    ex._cam = object()
    ex._again = False
    ex._afresh = False
    ex._setup_index = 0
    ex.tracker = None
    ex.node = SimpleNamespace(
        wait_constellation_overhead=lambda arm, timeout, max_age_s=5.0, since=None: frames[0][1],
        measured_constellations=lambda arm, since: [(t, o) for t, o in frames if t > since and t <= now[0]],
        head_pose=lambda *a, **k: None,
    )
    ex.snag_guard = lambda active: None
    ex._curved = lambda: True
    ex.event = lambda kind, msg: events.append((kind, msg))
    ex._ensure_constellation_camera = lambda: object()
    ex._plan_constellation_view_targets = lambda cam, cfg, max_views=3: [("center", np.zeros(7))]
    ex.move = lambda fn, phase, desc, ledger=None: None
    ex._transit = lambda a, b, c=0.0: None
    ex.io = SimpleNamespace(measured=lambda: np.zeros(7), seed=lambda: np.zeros(7), q=np.zeros(7))

    w_obs = WristObservation("wrist_1", t_w1, intr, {m: project_points(c4, t_w1, intr) for m, c4 in ref_corners.items()})
    ex._capture_constellation_view = lambda cam_dev, q, allowed_ids, frames_n: ([w_obs], [ref_corners])

    ex.setup_page({"page": {"kind": "constellation", "constellation": {"profile": "forearm_medium"}}}, touch=False)
    assert set(ex._constellation_ref.overhead_bias) == {414, 415, 444, 445}
    rms = ex.page_record["constellation"].get("reproj_rms_px")
    assert rms is not None and rms < 0.5
    assert rms == pytest.approx(reference_reproj_rms_px(ex._constellation_ref, [w_obs]), abs=1e-4)
    assert any("constellation page ready (forearm_medium" in m and f"rms={rms:.2f}px" in m for _, m in events)


def test_setup_extends_overhead_only_tags_with_bias_and_refits_frame_from_wrist_ref(tmp_path):
    """Overhead-only tags (e.g. 568) outside the wrist FOV are kept via transferred bias, and frame re-fits to ref."""
    from pathlib import Path
    from types import SimpleNamespace

    from tatbot_session.constellation import fit_constellation_frame
    from tatbot_session.executor_page import _PageMixin

    ref_corners = _make_scalp_constellation()
    intr = _make_intrinsics()
    t_w1 = _make_cam_pose((0.31, 0.09, 0.22), tuple(np.mean([c.mean(axis=0) for c in ref_corners.values()], axis=0)))
    overhead_only = ref_corners[415] + [0.008, 0.003, -0.002]

    # When wrist views are empty, overhead_corners fallback keeps overhead-only markers
    ov_with_extra = {414: ref_corners[414], 568: overhead_only}
    pooled_no_wrist = pool_reference_seeds([ov_with_extra], overhead_corners=ov_with_extra, wrist_views=[])
    assert 568 in pooled_no_wrist

    # When wrist views succeed, wrist-triangulated markers set the bias and overhead-only 568 is kept with
    # transferred mean bias (6c91b66e4), while the frame re-fits to the full constellation instead of {414, 568}
    ex = state.bare(_PageMixin)
    ex.repo = Path(__file__).resolve().parents[3]
    ex.arm = "xarm"
    ex.run_dir = tmp_path
    ex.tool_id = "lutin-3rl-bugpin"
    ex.stack = {"page": {"source": "constellation", "locate": {"wrist": True, "camera": "wrist_1"},
                         "height": {"warn_m": 0.003}}}
    ex.clock = SimpleNamespace(now=lambda: 20.0, utc=lambda: 1700000020.0, sleep=lambda s: None)
    ex.sensing = SimpleNamespace(wrist="real")
    ex.wrist_port = None
    ex._cam = object()
    ex._again = False
    ex._afresh = False
    ex._setup_index = 0
    ex.tracker = None
    ex.node = SimpleNamespace(
        wait_constellation_overhead=lambda *a, **k: OverheadObservation(ov_with_extra),
        head_pose=lambda *a, **k: None,
    )
    ex.snag_guard = lambda active: None
    ex._curved = lambda: True
    ex.event = lambda kind, msg: None
    ex._ensure_constellation_camera = lambda: object()
    ex._plan_constellation_view_targets = lambda cam, cfg, max_views=3: [("center", np.zeros(7))]
    ex.move = lambda fn, phase, desc, ledger=None: None
    ex._transit = lambda a, b, c=0.0: None
    ex.io = SimpleNamespace(measured=lambda: np.zeros(7), seed=lambda: np.zeros(7), q=np.zeros(7))

    w_obs = WristObservation("wrist_1", t_w1, intr, {m: project_points(c4, t_w1, intr) for m, c4 in ref_corners.items()})
    ex._capture_constellation_view = lambda cam_dev, q, allowed_ids, frames_n: ([w_obs], [ref_corners])

    ex.setup_page({"page": {"kind": "constellation", "constellation": {"profile": "forearm_medium"}}}, touch=False)
    assert ex._constellation_ref.marker_ids() == [414, 415, 444, 445, 568]
    assert 568 in ex._constellation_ref.overhead_bias
    np.testing.assert_allclose(
        ex._constellation_ref.overhead_bias[568],
        np.broadcast_to(ex._constellation_ref.overhead_bias[414].mean(axis=0), (4, 3)),
        rtol=0,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        ex._constellation_ref.corners_base[568] + ex._constellation_ref.overhead_bias[568],
        overhead_only,
        rtol=0,
        atol=1e-12,
    )
    expected_frame = fit_constellation_frame(ex._constellation_ref.corners_base)
    np.testing.assert_allclose(ex.camera[:3, 3], expected_frame[:3, 3], atol=1e-6)
    # Must NOT be stuck at partial overhead subset {414, 568}'s skewed origin
    assert np.linalg.norm(ex.camera[:3, 3] - fit_constellation_frame(ov_with_extra)[:3, 3]) > 0.010

    # A program that places its page (a frame, no reference) is scanned from over that page and keeps it: stickers
    # in a row on a scalp's flank lie beside the drawing area, and a page fitted to them faces away from the arm
    placed = np.eye(4)
    placed[:3, 3] = [0.30, 0.09, 0.12]
    seen_from = []
    planned = ex._plan_constellation_view_targets
    ex._plan_constellation_view_targets = lambda cam, cfg, max_views=3: seen_from.append(cam.copy()) or planned(cam, cfg, max_views)
    ex.setup_page({"page": {"kind": "constellation", "constellation": {"profile": "forearm_medium", "frame": placed.tolist()}}},
                  touch=False)
    np.testing.assert_allclose(seen_from[-1], placed)
    np.testing.assert_allclose(ex.camera, placed)
    assert ex._constellation_ref.marker_ids() == [414, 415, 444, 445, 568]
    ex._again = True            # a set-up after a move carries the established design-to-sticker geometry
    ex.setup_page({"page": {"kind": "constellation", "constellation": {"profile": "forearm_medium", "frame": placed.tolist()}}},
                  touch=False)
    np.testing.assert_allclose(seen_from[-1][:3, 3], placed[:3, 3], atol=1e-4)
    np.testing.assert_allclose(ex.camera[:3, 3], placed[:3, 3], atol=1e-4)
    # Without an established prior, re-setup falls back to fitting the scanned stickers
    ex._constellation_ref = None
    ex._again = True
    ex.setup_page({"page": {"kind": "constellation", "constellation": {"profile": "forearm_medium", "frame": placed.tolist()}}},
                  touch=False)
    np.testing.assert_allclose(ex.camera[:3, 3], expected_frame[:3, 3], atol=1e-6)
    ex._plan_constellation_view_targets = planned

    # Multi-view scan returns to center view before go_ready so tilted side views do not dip on ready move
    moves = []
    ex.move = lambda fn, phase, desc, ledger=None: moves.append(desc)
    ex._plan_constellation_view_targets = lambda cam, cfg, max_views=3: [
        ("center", np.zeros(7)), ("tilt-0", np.ones(7)), ("tilt-180", -np.ones(7)),
    ]
    ex._constellation_view_ok = lambda q_from, q_t, cam, clear: True
    ex.setup_page({"page": {"kind": "constellation", "constellation": {"profile": "forearm_medium"}}}, touch=False)
    assert moves == ["constellation view 0 (center)", "constellation view 1 (tilt-0)",
                     "constellation view 2 (tilt-180)", "constellation view return"]


def test_triangulate_reference_stop_align_absorbs_wide_swing_fk_drift():
    """Gated pose_group Stop-Align BA absorbs 5-9 mm FK drift on stops 1-2 (<0.5 mm vs Stop 0, <1.0 px RMS)."""
    from tatbot_session.constellation import reference_reproj_rms_px, triangulate_reference_aligned

    intr = _make_intrinsics()
    true_corners: dict[int, np.ndarray] = {}
    for idx in range(10):
        cx = 0.32 + 0.025 * (idx % 5 - 2)
        cy = 0.06 + 0.030 * (idx // 5 - 0.5)
        h = 0.006
        true_corners[460 + idx] = np.array([
            [cx - h, cy - h, 0.05],
            [cx + h, cy - h, 0.05],
            [cx + h, cy + h, 0.05],
            [cx - h, cy + h, 0.05],
        ])
    apex = (0.32, 0.06, 0.05)
    t0_w1 = _make_cam_pose((0.32, 0.02, 0.19), apex)
    t0_w2 = _make_cam_pose((0.32, 0.10, 0.19), apex)
    t1_w1 = _make_cam_pose((0.26, 0.06, 0.18), apex)
    t1_w2 = _make_cam_pose((0.38, 0.06, 0.18), apex)
    t2_w1 = _make_cam_pose((0.35, 0.14, 0.17), apex)
    t2_w2 = _make_cam_pose((0.29, -0.02, 0.17), apex)

    def make_dt(dp: list[float], rvec_deg: list[float]) -> np.ndarray:
        rot = Rotation.from_rotvec(np.radians(rvec_deg)).as_matrix()
        mat = np.eye(4, dtype=float)
        mat[:3, :3] = rot
        mat[:3, 3] = (np.eye(3) - rot) @ np.asarray(apex) + np.asarray(dp)
        return mat

    dt1 = make_dt([0.005, -0.002, 0.001], [0.5, -0.4, 0.3])
    dt2 = make_dt([-0.008, 0.003, -0.003], [-1.0, 0.8, -0.7])
    w2_subset = {460, 461, 462, 465, 466, 467}
    views = [
        WristObservation("wrist_1", t0_w1, intr, {m: project_points(c, t0_w1, intr)
                         for m, c in true_corners.items()}, pose_group=0),
        WristObservation("wrist_2", t0_w2, intr, {m: project_points(c, t0_w2, intr)
                         for m, c in true_corners.items() if m in w2_subset}, pose_group=0),
        WristObservation("wrist_1", dt1 @ t1_w1, intr, {m: project_points(c, t1_w1, intr)
                         for m, c in true_corners.items()}, pose_group=1),
        WristObservation("wrist_2", dt1 @ t1_w2, intr, {m: project_points(c, t1_w2, intr)
                         for m, c in true_corners.items() if m in w2_subset}, pose_group=1),
        WristObservation("wrist_1", dt2 @ t2_w1, intr, {m: project_points(c, t2_w1, intr)
                         for m, c in true_corners.items()}, pose_group=2),
        WristObservation("wrist_2", dt2 @ t2_w2, intr, {m: project_points(c, t2_w2, intr)
                         for m, c in true_corners.items() if m in w2_subset}, pose_group=2),
    ]
    seeds = {m: c + np.array([0.002, -0.001, 0.003]) for m, c in true_corners.items()}

    ref_no_ba = triangulate_reference(seeds, views, marker_sizes_m=0.012, ba_gate_px=None)
    raw_rms = reference_reproj_rms_px(ref_no_ba, views)
    assert raw_rms is not None and raw_rms > 5.0

    ref_ba, aligned_rms = triangulate_reference_aligned(seeds, views, marker_sizes_m=0.012)
    assert aligned_rms is not None and aligned_rms < 1.0
    mean_err_mm = float(np.mean([
        np.linalg.norm(ref_ba.corners_base[m] - true_corners[m], axis=1).mean() for m in true_corners
    ]) * 1000.0)
    assert mean_err_mm < 0.5, f"Stop-Align residual err {mean_err_mm:.3f} mm >= 0.5 mm"

    ref_compat = triangulate_reference(seeds, views, marker_sizes_m=0.012)
    for m in true_corners:
        np.testing.assert_allclose(ref_compat.corners_base[m], ref_ba.corners_base[m], atol=1e-9)


def test_narrow_unilateral_two_marker_noise_damped_while_spread_6dof_preserved():
    """Narrow unilateral 2-marker & collinear corner noise stays <1.8 mm Z / <0.5 deg OOP tilt,
    while in-plane XY+yaw and well-conditioned 3+ marker / overhead / prior 6-DoF motion track accurately."""
    center_base = np.array([0.28, 0.165, -0.14])
    specs = [
        (415, [-0.055, 0.0144, 0.0013], 0.020),
        (458, [-0.0766, -0.0192, -0.0021], 0.012),
        (459, [-0.0782, -0.0061, 0.0006], 0.012),
        (460, [-0.0765, 0.0081, 0.0021], 0.012),
        (461, [-0.0771, 0.0223, -0.0019], 0.012),
        (469, [0.1022, 0.0091, -0.0019], 0.012),
        (470, [0.0911, 0.0001, 0.0002], 0.012),
        (471, [0.0807, -0.0088, 0.0020], 0.012),
    ]
    corners = {
        mid: center_base + np.array(p) + np.array([
            [-0.5 * e, -0.5 * e, 0.0], [0.5 * e, -0.5 * e, 0.0],
            [0.5 * e, 0.5 * e, 0.0], [-0.5 * e, 0.5 * e, 0.0],
        ])
        for mid, p, e in specs
    }
    ref = ConstellationReference(corners, {m: np.zeros((4, 3)) for m in corners})
    intr = _make_intrinsics()
    t_bc = _make_cam_pose(tuple(center_base + [0.02, 0.0, 0.15]), tuple(center_base + [0.04, 0.0, 0.0]))
    n_ref = np.array([0.0, 0.0, 1.0])

    # 1) Single-frame and 20-step sequential 0.8 px noise on narrow [470, 471] (13.7 mm apart at +86 mm)
    seq_trk = ConstellationTracker(ref, profile="forearm_medium")
    for seed in range(20):
        rng = np.random.default_rng(seed)
        w_px = {m: project_points(corners[m], t_bc, intr) + rng.normal(0.0, 0.8, (4, 2)) for m in (470, 471)}
        for wf in (
            ConstellationTracker(ref, profile="forearm_medium").update(wrist=[WristObservation("wrist_1", t_bc, intr, w_px)]),
            seq_trk.update(wrist=[WristObservation("wrist_1", t_bc, intr, w_px)]),
        ):
            assert wf.locked
            p_ctr = wf.apply_point(center_base)
            assert abs(float(p_ctr[2] - center_base[2])) * 1e3 < 1.8
            oop_deg = math.degrees(math.acos(float(np.clip(np.dot(wf.rot @ n_ref, n_ref), -1.0, 1.0))))
            assert oop_deg < 0.5

    # 2) Collinear single-flank [458..461] 0.8 px noise resists unconstrained roll about the column (< 0.3 deg)
    for seed in range(10):
        rng = np.random.default_rng(200 + seed)
        w_col = {m: project_points(corners[m], t_bc, intr) + rng.normal(0.0, 0.8, (4, 2)) for m in (458, 459, 460, 461)}
        wf_col = ConstellationTracker(ref, profile="forearm_medium").update(
            wrist=[WristObservation("wrist_1", t_bc, intr, w_col)]
        )
        assert abs(float(wf_col.apply_point(center_base)[2] - center_base[2])) * 1e3 < 1.8
        roll_x_deg = abs(math.degrees(math.asin(float(np.clip((wf_col.rot @ n_ref)[0], -1.0, 1.0)))))
        assert roll_x_deg < 0.3

    # 3) Genuine in-plane XY + yaw move tracks cleanly even with only [470, 471]
    r_yaw = Rotation.from_euler("z", 5.0, degrees=True).as_matrix()
    t_yaw = np.array([0.008, -0.004, 0.0]) - (r_yaw - np.eye(3)) @ center_base
    w_xy = {m: project_points(corners[m] @ r_yaw.T + t_yaw, t_bc, intr) for m in (470, 471)}
    wf_xy = ConstellationTracker(ref, profile="forearm_medium").update(wrist=[WristObservation("wrist_1", t_bc, intr, w_xy)])
    p_xy_true = r_yaw @ center_base + t_yaw
    assert np.linalg.norm((wf_xy.apply_point(center_base) - p_xy_true)[:2]) * 1e3 < 0.5
    yaw_err = abs(math.degrees(math.atan2(wf_xy.rot[1, 0], wf_xy.rot[0, 0])) - 5.0)
    assert yaw_err < 0.5

    # 4) Genuine 6-DoF rigid move tracks accurately with >= 3 spread markers, or with overhead/prior
    r_6 = Rotation.from_euler("xyz", [3.0, -2.5, 4.0], degrees=True).as_matrix()
    t_6 = np.array([0.006, -0.004, 0.005]) - (r_6 - np.eye(3)) @ center_base
    p_6_true = r_6 @ center_base + t_6

    w_spread = {m: project_points(corners[m] @ r_6.T + t_6, t_bc, intr) for m in (415, 470, 471)}
    wf_spread = ConstellationTracker(ref, profile="forearm_medium").update(
        wrist=[WristObservation("wrist_1", t_bc, intr, w_spread)]
    )
    assert np.linalg.norm(wf_spread.apply_point(center_base) - p_6_true) * 1e3 < 0.3
    assert math.degrees(Rotation.from_matrix(wf_spread.rot @ r_6.T).magnitude()) < 0.2

    ov_spread = OverheadObservation({m: corners[m] @ r_6.T + t_6 for m in (415, 470, 471)})
    w_two = {m: project_points(corners[m] @ r_6.T + t_6, t_bc, intr) for m in (470, 471)}
    wf_ov = ConstellationTracker(ref, profile="forearm_medium").update(
        wrist=[WristObservation("wrist_1", t_bc, intr, w_two)], overhead=ov_spread
    )
    assert np.linalg.norm(wf_ov.apply_point(center_base) - p_6_true) * 1e3 < 0.3
    assert math.degrees(Rotation.from_matrix(wf_ov.rot @ r_6.T).magnitude()) < 0.2

    wf_prior = ConstellationTracker(ref, profile="forearm_medium").update(
        wrist=[WristObservation("wrist_1", t_bc, intr, w_two)],
        priors=[CoarsePosePrior("headd", r_6, t_6, sigma_pos_m=0.003, sigma_rot_rad=0.02, valid=True)],
    )
    assert np.linalg.norm(wf_prior.apply_point(center_base) - p_6_true) * 1e3 < 0.5
    assert math.degrees(Rotation.from_matrix(wf_prior.rot @ r_6.T).magnitude()) < 0.3


def test_page_pose_live_defers_constellation_active_gates_and_stub_peel_fallback():
    """Live-overhead sim2 nodes (page_pose_live=True) defer constellation recovery/mode promotion,
    and update_constellation handles minimal SimpleNamespace stubs without _evaluate_constellation_peel."""
    from types import SimpleNamespace

    from tatbot_session.executor_page import _PageMixin
    from tatbot_session.executor_track import _TrackMixin
    from tatbot_session.track import Tracker

    ex_live = SimpleNamespace(
        stack={"page": {"source": "constellation"}},
        page_record={},
        node=SimpleNamespace(page_pose_live=True),
    )
    ex_ros = SimpleNamespace(
        stack={"page": {"source": "constellation"}},
        page_record={},
        node=SimpleNamespace(page_pose_live=False),
    )
    assert _TrackMixin._is_constellation_active(ex_live) is False
    assert _TrackMixin._is_constellation_active(ex_ros) is True
    assert Tracker._constellation_page_active(ex_live) is False
    assert Tracker._constellation_page_active(ex_ros) is True

    corners = _make_scalp_constellation()
    ref = ConstellationReference(corners, {m: np.zeros((4, 3)) for m in corners})
    tracker = ConstellationTracker(ref, profile="scalp_rigid")
    events = []
    stub = SimpleNamespace(
        _constellation_tracker=tracker,
        slid=np.eye(4),
        overhead=np.eye(4),
        camera=np.eye(4),
        event=lambda kind, msg: events.append((kind, msg)),
    )
    peeled = {m: (c + np.array([0.0, 0.0, 0.012]) if m == 414 else c.copy()) for m, c in corners.items()}
    warp = _PageMixin.update_constellation(stub, 1.0, overhead=OverheadObservation(peeled, sigma_m=0.0005))
    assert warp.locked and 414 in warp.peel_flags
    assert any("constellation sticker peel alert" in msg for _, msg in events)


def test_six_marker_multi_peel_leaves_fewer_than_two_clean_markers():
    """Iterative LOO peel detection flags N-1 peeled markers across a 6-marker forearm constellation."""
    base = np.array([0.46, 0.0, 0.0])
    offsets = [
        (495, [0.0, 0.01, 0.0]),
        (355, [0.04, 0.03, -0.01]),
        (316, [0.02, -0.03, -0.01]),
        (185, [-0.02, 0.03, -0.01]),
        (530, [-0.04, -0.02, -0.01]),
        (250, [0.01, -0.05, -0.02]),
    ]
    sq = np.array([[0.0, 0.0, 0.0], [0.0, -0.02, 0.0], [-0.02, -0.02, 0.0], [-0.02, 0.0, 0.0]])
    corners = {m: base + np.array(off) + sq for m, off in offsets}
    ref = ConstellationReference(corners, {m: np.zeros((4, 3)) for m in corners})
    tracker = ConstellationTracker(ref, profile="forearm_medium")
    ids = [m for m, _ in offsets]
    n_hat = np.array([0.0, 0.0, 1.0])
    multi_obs = {
        m: (pts + (0.012 * ((-1) ** idx) * (1.0 + 0.4 * idx)) * n_hat if m != ids[-1] else pts.copy())
        for idx, (m, pts) in enumerate(corners.items())
    }
    warp = tracker.update(overhead=OverheadObservation(multi_obs, sigma_m=0.0005))
    clean_remaining = [m for m in ids if m not in warp.peel_flags]
    assert len(clean_remaining) < 2


@pytest.mark.parametrize("profile", ["scalp_rigid", "forearm_medium"])
@pytest.mark.parametrize("use_wrist", [True, False], ids=["wrist_and_overhead", "overhead_only"])
def test_three_of_four_outward_peel_triggers_reacquire_instead_of_excluding_clean_marker(profile: str, use_wrist: bool):
    """3-of-4 outward peel (+5, +7, +9 mm) never excludes the sole inward clean marker; _reacquire_move triggers."""
    from types import SimpleNamespace

    from tatbot_session.executor_page import _PageMixin

    rect = _make_rect_16mm_constellation()
    ref = ConstellationReference(rect, {m: np.zeros((4, 3)) for m in rect})
    intr = _make_intrinsics()
    t_bc = _make_cam_pose((0.31, 0.09, 0.22), tuple(ref.centers().mean(axis=0)))
    peeled_obs = {
        414: rect[414] + np.array([0.0, 0.0, 0.005]),
        415: rect[415] + np.array([0.0, 0.0, 0.007]),
        444: rect[444] + np.array([0.0, 0.0, 0.009]),
        445: rect[445].copy(),
    }
    w_obs = ([WristObservation("wrist_1", t_bc, intr, {m: project_points(c, t_bc, intr) for m, c in peeled_obs.items()})]
             if use_wrist else None)
    ov_obs = OverheadObservation(peeled_obs)

    reacq_calls = []
    ex = state.bare(_PageMixin)
    ex.stack = {"page": {"source": "constellation"}}
    ex.clock = SimpleNamespace(now=lambda: 80.0)
    ex._setup_index = 0
    ex.tracker = None
    ex.snag_guard = lambda active: None
    ex.event = lambda *a, **k: None
    ex._reacquire_move = lambda prog, ledg, why, op_id="": reacq_calls.append(why)
    ex.setup_page({"page": {"kind": "constellation",
                            "constellation": {"frame": np.eye(4).tolist(), "reference": ref.to_dict(), "profile": profile}}},
                  touch=False)

    ex.update_constellation(81.0, wrist=w_obs, overhead=ov_obs, program={"ops": []}, ledger="L")
    assert len(reacq_calls) == 1
    assert ex._constellation_tracker.active_marker_ids() == [414, 415, 444, 445]


@pytest.mark.parametrize("profile", ["scalp_rigid", "forearm_medium"])
def test_four_and_six_marker_n_minus_1_alternating_peels_leave_lt_two_clean(profile: str):
    """_loo_peel_flags catches N-1 alternating peels down to len(rem_obs)==3 on 4-marker & dual-wrist 6-marker sites."""
    intr = _make_intrinsics()
    t_w1 = _make_cam_pose((0.31, 0.09, 0.22), (0.31, 0.09, 0.05))
    t_w2 = _make_cam_pose((0.31, 0.16, 0.20), (0.31, 0.09, 0.05))

    # 4-marker rect N-1 alternating peel
    rect = _make_rect_16mm_constellation()
    ids4 = sorted(rect)
    ref4 = ConstellationReference(rect, {m: np.zeros((4, 3)) for m in rect})
    obs4 = {
        m: rect[m] + (np.array([0.0, 0.0, 0.012 * ((-1) ** idx) * (1.0 + 0.3 * idx)]) if idx < 3 else np.zeros(3))
        for idx, m in enumerate(ids4)
    }
    w4 = ConstellationTracker(ref4, profile=profile).update(overhead=OverheadObservation(obs4, sigma_m=0.0005))
    assert len([m for m in ids4 if m not in w4.peel_flags]) < 2

    # 6-marker dual-wrist N-1 alternating peel
    h = 0.008
    sq = np.array([[-h, -h, 0.0], [h, -h, 0.0], [h, h, 0.0], [-h, h, 0.0]])
    corners6 = {
        100 + idx: np.array([
            0.31 + (0.045 if idx % 2 == 0 else 0.035) * math.cos(2.0 * math.pi * idx / 6.0),
            0.09 + (0.045 if idx % 2 == 0 else 0.035) * math.sin(2.0 * math.pi * idx / 6.0),
            0.05,
        ]) + sq
        for idx in range(6)
    }
    ids6 = sorted(corners6)
    ref6 = ConstellationReference(corners6, {m: np.zeros((4, 3)) for m in corners6})
    obs6 = {
        m: corners6[m] + (np.array([0.0, 0.0, 0.012 * ((-1) ** idx) * (1.0 + 0.3 * idx)]) if idx < 5 else np.zeros(3))
        for idx, m in enumerate(ids6)
    }
    w6 = ConstellationTracker(ref6, profile=profile).update(
        wrist=[
            WristObservation("wrist_1", t_w1, intr, {m: project_points(c, t_w1, intr) for m, c in obs6.items()}),
            WristObservation("wrist_2", t_w2, intr, {m: project_points(c, t_w2, intr) for m, c in obs6.items()}),
        ],
        overhead=OverheadObservation(obs6, sigma_m=0.0005),
    )
    assert len([m for m in ids6 if m not in w6.peel_flags]) < 2


def test_constellation_program_with_live_page_routes_layout_and_submit(tmp_path):
    """When stack.page.source=='constellation' and page_pose_live=True, _layout and Tracker._submit
    serve _constellation_layout and constellation_ids."""
    from types import SimpleNamespace

    from tatbot_session.page_filter import PageFilter
    from tatbot_session.track import Tracker

    ref = ConstellationReference(_make_scalp_constellation())
    frame = np.eye(4, dtype=float)
    frame[:3, 3] = [0.31, 0.09, 0.06]
    ex = _constellation_executor(SimpleNamespace(page_pose_live=True))
    ex.stack = {"page": {"source": "constellation", "size_m": [0.06, 0.08], "clear_m": [0.04, 0.06]}}
    ex.run_dir = tmp_path
    ex.used = lambda: frame
    ex._curved = lambda: True
    ex.surface = lambda: None
    ex.skin_tilt = lambda: None
    ex._followed = lambda: np.eye(3)
    ex.kin = SimpleNamespace(fk=lambda q: np.eye(4), frame=lambda q, f: np.eye(4))

    def fake_fixed(program, touch, ledger=None):
        assert ex._layout() == ex._constellation_layout.corners
        ex.camera = ex.overhead = frame.copy()
        ex.overhead_at = 12.0
        ex.page_record = {"setup_index": 0, "source": "measured"}

    ex._setup_fixed_page = fake_fixed
    ex.setup_page({"page": {"kind": "constellation", "size_m": [0.06, 0.08],
                            "constellation": {"frame": frame.tolist(), "reference": ref.to_dict(),
                                              "profile": "scalp_rigid"}}}, touch=False)
    assert ex.page_record["page_source"] == "constellation"
    assert ex._layout() == ex._constellation_layout.corners

    submitted = []

    class DummyPool:
        def submit(self, fn, job):
            submitted.append(job)
            fut = SimpleNamespace(done=lambda: True, result=lambda: {}, add_done_callback=lambda cb: None)
            return fut

    trk = Tracker.__new__(Tracker)
    trk.ex = ex
    trk.pool = DummyPool()
    trk.views = ()
    trk.cam = None
    trk.tip_cam = np.zeros(3)
    trk.cal = {}
    trk.constellation = ex._constellation_tracker
    trk.tracker_modes = {"constellation": "fused"}
    trk.pending = []
    trk.field = PageFilter()
    trk._pending_meta = None
    trk._overhead = lambda used: None
    trk._camera = lambda q: np.eye(4)
    trk.ex.pipeline_trace = None
    trk._submit("s0001-hover", "s0001", np.zeros((4, 4, 3), np.uint8), None, {}, np.zeros(7), keep=False)
    assert len(submitted) == 1
    assert submitted[0].get("constellation_ids") == {414, 415, 444, 445}


def test_aruco_detector_prefers_the_parameters_factory_when_opencv_has_both(monkeypatch):
    """OpenCV 4.6 has DetectorParameters_create() and a bare DetectorParameters() whose object wraps a null
    pointer (setting a field segfaults): the factory first; 4.7+ has only the constructor."""
    import sys
    from types import SimpleNamespace

    from tatbot_session import track

    monkeypatch.setattr(track, "_ARUCO_CACHE", {})
    made = []

    def factory():
        made.append("create")
        return SimpleNamespace()

    def bare():
        pytest.fail("OpenCV 4.6's bare DetectorParameters() is a null pointer")

    seen_old = []
    old = SimpleNamespace(DICT_APRILTAG_36h11=20, CORNER_REFINE_SUBPIX=1, getPredefinedDictionary=lambda d: ("dict", d),
                          DetectorParameters=bare, DetectorParameters_create=factory,
                          detectMarkers=lambda img, dictionary, parameters: seen_old.append(parameters) or ((), None, ()))
    monkeypatch.setitem(sys.modules, "cv2", SimpleNamespace(aruco=old))
    detect = track._aruco_36h11_detector(min_perimeter=0.015)
    assert track._aruco_36h11_detector(min_perimeter=0.015) is detect
    assert made == ["create"] and detect(np.zeros((4, 4), np.uint8)) == ((), None, ())
    assert seen_old[0].minMarkerPerimeterRate == pytest.approx(0.015) and seen_old[0].cornerRefinementMethod == 1
    assert seen_old[0].minDistanceToBorder == 0

    seen_new = []
    new = SimpleNamespace(DICT_APRILTAG_36h11=20, CORNER_REFINE_SUBPIX=1, getPredefinedDictionary=lambda d: ("dict", d),
                          DetectorParameters=lambda: made.append("ctor") or SimpleNamespace(),
                          ArucoDetector=lambda d, p: SimpleNamespace(
                              detectMarkers=lambda img: seen_new.append(p) or ((), None, ())))
    monkeypatch.setitem(sys.modules, "cv2", SimpleNamespace(aruco=new))
    new_detect = track._aruco_36h11_detector(min_perimeter=0.015)
    assert new_detect is not detect
    assert track._aruco_36h11_detector(min_perimeter=0.015) is new_detect
    assert new_detect(np.zeros((4, 4), np.uint8)) == ((), None, ())
    assert made == ["create", "ctor"] and seen_new[0].minMarkerPerimeterRate == pytest.approx(0.015)
    assert seen_new[0].minDistanceToBorder == 0


def test_a_fixed_page_is_set_up_as_fixed_even_for_a_constellation_program():
    """page.source fixed (the simulator's kinematic lane) stands the page where the stack says: a program whose
    page kind is constellation never reaches the sticker set-up, and nothing treats the page as tracked."""
    from types import SimpleNamespace

    from tatbot_session.executor_track import _TrackMixin

    ex = _constellation_executor(SimpleNamespace(page_pose_live=False))
    ex.stack = {"page": {"source": "fixed"}}
    ex._constellation_layout = "stale"
    calls = []
    ex._setup_fixed_page = lambda program, touch, ledger=None: calls.append((touch, ledger))
    ex._setup_constellation_page = lambda *a, **k: pytest.fail("a fixed page reads no stickers")
    program = {"page": {"kind": "constellation", "size_m": [0.06, 0.08]}}
    ex.setup_page(program, touch=True, ledger="ledger")
    assert calls == [(True, "ledger")] and ex._constellation_layout is None
    ex.page_record = {}
    assert _TrackMixin._is_constellation_active(ex, program) is False
    ex.stack = {"page": {"source": "constellation"}}
    assert _TrackMixin._is_constellation_active(ex, program) is True


@pytest.mark.parametrize(
    ("profile", "max_fps"),
    [("forearm_medium", 0), ("scalp_rigid", 1)],
)
def test_monocular_three_marker_noisy_subsets_avoid_false_peels(profile: str, max_fps: int):
    """Monocular LOO subsets on 3-marker observations use _oop_conditioning, suppressing noisy false peels."""
    ref_all = _make_scalp_constellation()
    ref3 = ConstellationReference({m: ref_all[m] for m in (414, 415, 444)})
    intr = _make_intrinsics()
    t_bc = _make_cam_pose((0.31, 0.09, 0.16), tuple(ref3.centers().mean(axis=0)))
    fps = 0
    for seed in range(25):
        rng = np.random.default_rng(seed)
        w_obs = [WristObservation("wrist_1", t_bc, intr, {
            m: project_points(c4, t_bc, intr) + rng.normal(0.0, 1.2, (4, 2))
            for m, c4 in ref3.corners_base.items()
        })]
        if ConstellationTracker(ref3, profile=profile).update(wrist=w_obs).peel_flags:
            fps += 1
    assert fps <= max_fps


def test_constellation_resetup_rejects_disjoint_stray_tags_and_unreachable_single_marker():
    """Re-setup refuses disjoint stray tags (e.g. table tag 312 when prior target was {444, 445}), filters
    mixed overhead detections to overlapping IDs, and refuses single-marker unreachable wrist fallbacks."""
    from types import SimpleNamespace

    from tatbot_session.executor_page import _PageMixin

    scalp = _make_scalp_constellation()
    prior_corners = {444: scalp[444], 445: scalp[445]}
    stray_312 = {312: scalp[444] + np.array([0.0, -0.45, -0.25])}

    ex = state.bare(_PageMixin)
    ex.stack = {"page": {"source": "constellation"}}
    ex.clock = SimpleNamespace(now=lambda: 100.0)
    ex._setup_index = 1
    ex.tracker = None
    ex.event = lambda *a, **k: None
    ex._constellation_ref = ConstellationReference(prior_corners)
    ex._constellation_fiducial_cfg = lambda: (set(range(100, 587)), [0.012, 0.020], 0.012)
    ex._constellation_head_anchor = lambda: None
    ex._constellation_wrist_active = lambda: False

    # 1) Disjoint stray tag {312} on re-setup raises instead of jumping to table height.
    ex._again = True
    ex._capture_constellation_overhead = lambda *a, **k: stray_312
    with pytest.raises(RuntimeError, match="unrelated markers"):
        ex._setup_constellation_page({"page": {"kind": "constellation"}}, touch=False)

    # 2) Mixed {444, 445, 312} on re-setup filters out stray 312 before scanning.
    seen_ov = {}

    def _capture_scan(cam, ov_corners, *a, **k):
        seen_ov.update(ov_corners)
        return ConstellationReference(ov_corners), dict.fromkeys(ov_corners, 0.012)

    ex._again = True
    ex._capture_constellation_overhead = lambda *a, **k: {**prior_corners, **stray_312}
    ex._scan_constellation_views = _capture_scan
    ex._apply_constellation_page = lambda *a, **k: None
    ex._setup_constellation_page({"page": {"kind": "constellation"}}, touch=False)
    assert sorted(seen_ov) == [444, 445]

    # 3) Single-marker unreachable wrist view target raises instead of declaring page ready.
    ex._constellation_wrist_active = lambda: True
    ex._ensure_constellation_camera = lambda: object()
    ex._plan_constellation_view_targets = lambda *a, **k: []
    with pytest.raises(RuntimeError, match="no reachable wrist view targets"):
        _PageMixin._scan_constellation_views(ex, np.eye(4), stray_312, set(range(100, 587)), [0.012], 0.012, {}, None)


def test_live_constellation_resetup_carries_reference_into_shoved_page_frame():
    """When live overhead re-setup shifts self.used() after a 30 mm shove, _sync_live_constellation_ref
    shifts the reference corners into the new page frame so tracker residuals stay ~0 instead of 30 mm."""
    from types import SimpleNamespace

    from tatbot_session.executor_page import _PageMixin

    scalp = _make_scalp_constellation()
    ref0 = ConstellationReference(scalp)
    cam0 = np.eye(4)
    cam0[:3, 3] = [0.31, 0.09, 0.05]
    c, s = np.cos(0.1), np.sin(0.1)
    shove = np.eye(4)
    shove[:3, :3] = [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]
    shove[:3, 3] = [0.030, -0.020, 0.0]
    cam1 = shove @ cam0

    ex = state.bare(_PageMixin)
    ex.stack = {"page": {"source": "constellation", "size_m": [0.08, 0.08]}}
    ex.camera = cam1
    ex.used = lambda: cam1
    ex.overhead_at = 50.0
    ex.page_record = {}
    ex.event = lambda *a, **k: None
    ex.node = SimpleNamespace(page_pose_live=True)
    set_refs = []
    ex.tracker = SimpleNamespace(set_constellation=lambda r, **k: set_refs.append(r))
    ex._setup_fixed_page = lambda *a, **k: None

    program = {
        "page": {
            "kind": "constellation",
            "constellation": {"frame": cam0.tolist(), "reference": ref0.to_dict(), "profile": "rigid"},
        }
    }
    ex._setup_constellation_page(program, touch=False)
    assert len(set_refs) == 1
    expected = {m: pts @ shove[:3, :3].T + shove[:3, 3] for m, pts in scalp.items()}
    for m, pts in expected.items():
        assert np.allclose(set_refs[0].corners_base[m], pts, atol=1e-9)


def _locked_lifted_warp(corners: dict[int, np.ndarray], lift_m: float):
    """A locked rigid warp whose markers all read `lift_m` above the reference: a pre-move lift's lock."""
    ref = ConstellationReference(corners, {m: np.zeros((4, 3)) for m in corners})
    centre = ref.centers().mean(axis=0)
    t_bc = _make_cam_pose(tuple(centre + [0.0, 0.0, 0.13]), tuple(centre))
    lifted = {m: c4 + [0.0, 0.0, lift_m] for m, c4 in corners.items()}
    w_px = {m: project_points(c4, t_bc, _make_intrinsics()) for m, c4 in lifted.items()}
    warp = ConstellationTracker(ref, profile="rigid").update(
        wrist=[WristObservation("wrist_1", t_bc, _make_intrinsics(), w_px)], overhead=OverheadObservation(lifted),
    )
    assert warp.locked and warp.se3[2, 3] == pytest.approx(lift_m, abs=5e-4)
    return warp


def _warp_leak_executor(stack: dict, cam: np.ndarray, warp):
    """An ArmExecutor shell standing on `cam` with a locked `warp` left over from before a move."""
    from types import SimpleNamespace

    from tatbot_session.executor import ArmExecutor

    ex = state.bare(ArmExecutor)
    ex.stack = stack
    ex.node = SimpleNamespace(page_pose_live=True)
    ex.clock = SimpleNamespace(now=lambda: 10.0)
    ex.tracker = None
    ex._printed = {}
    ex.snag_guard = lambda active: None
    ex.event = lambda *a, **k: None
    ex.surface_source, ex.surface_field, ex._surface_chart = None, None, None
    ex.arm = "xarm"
    ex.stack["page"]["trim"] = {"xarm": [0.0, 0.0]}
    ex.camera, ex.correction, ex.slid, ex.overhead_at, ex.page_record = cam.copy(), np.eye(4), np.eye(4), 10.0, {}
    ex._constellation_warp = ex._preplan_warp = warp
    ex._peel_reacquire_why = "a peel read before the move"
    return ex


@pytest.mark.parametrize("shoved", [False, True], ids=["in-place", "shoved"])
def test_live_constellation_resetup_drops_the_pre_move_warp(shoved: bool):
    """A live (fused) constellation re-setup after a move starts from fresh tracking: the lock the old tracker held
    before the move (here the sheet read 6.5 mm higher, as a lift leaves it) is never laid over the freshly set-up
    page, neither while the set-up's holds run nor after it, whether or not the page itself moved."""
    from tatbot_session.executor import ArmExecutor

    scalp = _make_scalp_constellation()
    cam0 = np.eye(4)
    cam0[:3, 3] = [0.31, 0.09, 0.05]
    shove = np.eye(4)
    if shoved:
        c, s = np.cos(0.1), np.sin(0.1)
        shove[:3, :3] = [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]
        shove[:3, 3] = [0.030, -0.020, 0.0]
    cam1 = shove @ cam0
    ex = _warp_leak_executor({"page": {"source": "constellation", "size_m": [0.08, 0.08]}}, cam0,
                             _locked_lifted_warp(scalp, 0.0065))
    stale = ArmExecutor.surface(ex)
    assert stale is not None and stale.surface.base[2, 3] - cam0[2, 3] == pytest.approx(0.0065, abs=5e-4)

    during = []

    def fixed(program, touch, ledger=None):
        during.append((ex._constellation_warp, ArmExecutor.surface(ex)))
        ex.camera, ex.slid, ex.overhead_at, ex.page_record = cam1.copy(), np.eye(4), 12.0, {}

    ex._setup_fixed_page = fixed
    program = {"page": {"kind": "constellation", "constellation": {
        "frame": cam0.tolist(), "reference": ConstellationReference(scalp).to_dict(), "profile": "rigid"}}}
    ex.setup_page(program, touch=False)
    assert during == [(None, None)]
    assert ex._constellation_warp is None and ex._preplan_warp is None and ex._peel_reacquire_why == ""
    assert ArmExecutor.surface(ex) is None
    np.testing.assert_allclose(ArmExecutor.used(ex), cam1)


def test_fixed_page_setup_drops_a_constellation_warp():
    """A fixed page (the simulator's kinematic lane) is never warped by a constellation lock an earlier page held."""
    from tatbot_session.executor import ArmExecutor

    cam = np.eye(4)
    cam[:3, 3] = [0.31, 0.09, 0.05]
    ex = _warp_leak_executor({"page": {"source": "fixed"}}, cam, _locked_lifted_warp(_make_scalp_constellation(), 0.0065))
    ex._setup_fixed_page = lambda program, touch, ledger=None: None
    ex.setup_page({"page": {"size_m": [0.06, 0.08]}}, touch=False)
    assert ex._constellation_warp is None and ex._preplan_warp is None
    assert ArmExecutor.surface(ex) is None


def _nonlive_warp_executor(corners: dict[int, np.ndarray], warp, observed: dict[int, np.ndarray]):
    """An ArmExecutor shell after a move on a non-live (wrist-scanned) constellation page: the overhead reads the
    stickers at `observed`, while the lock the old tracker held before the move (`warp`) is still on it."""
    from types import SimpleNamespace

    from tatbot_session.executor import ArmExecutor

    ex = state.bare(ArmExecutor)
    ex.arm = "xarm"
    ex.stack = {"page": {"source": "constellation", "trim": {"xarm": [0.0, 0.0]}}}
    ex.node = SimpleNamespace()
    ex.clock = SimpleNamespace(now=lambda: 10.0, sleep=lambda s: None)
    ex.io = SimpleNamespace(seed=lambda: None, measured=lambda: None)
    ex.move = lambda *a, **k: None
    ex.tracker = None
    ex.event = lambda *a, **k: None
    ex.snag_guard = lambda active: None
    ex._curved = lambda: True
    ex.page_record = {}
    ex._constellation_ref = ConstellationReference(corners)
    ex._constellation_warp = ex._preplan_warp = warp
    ex._peel_reacquire_why = "a peel read before the move"
    ex.overhead = ex.camera = fit_constellation_frame(corners)
    ex.correction = ex.prior_correction = ex.slid = np.eye(4)
    ex.surface_source = ex.surface_field = ex._surface_chart = None
    ex._constellation_fiducial_cfg = lambda: (set(corners), [0.012, 0.019], 0.012)
    ex._capture_constellation_overhead = lambda *a, **k: observed
    ex._constellation_wrist_active = lambda: True
    ex._ensure_constellation_camera = lambda: None
    return ex


def _clearance_at_view_planning(ex, seen: list, reachable: bool = True):
    """A view planner that reads, as the tucked transit's _no_lower does, a tip 2 mm over the frame it plans for
    against a 7.5 mm floor (a straight move at 12 mm): the clearance must come from that fresh frame alone."""
    from types import SimpleNamespace

    def plan(cam, cfg, max_views=3):
        origin, up = cam[:3, 3], cam[:3, 2]
        way, straight = SimpleNamespace(tip=[origin + up * 0.002]), SimpleNamespace(tip=[origin + up * 0.012])
        seen.append((ex._constellation_warp, ex.lowest_over_page(way), ex._no_lower(way, straight, 0.0075)))
        return [("over_centre", np.zeros(6))] if reachable else []
    return plan


def _stale_lowered_lock():
    """Stickers raised to 60 mm, and a locked warp that read them 6.5 mm lower before the move."""
    corners = _make_scalp_constellation()
    for c4 in corners.values():
        c4[:, 2] = 0.06
    observed = {m: c4 + [0.03, 0.0, 0.01] for m, c4 in corners.items()}
    return corners, observed, _locked_lifted_warp(corners, -0.0065)


def test_nonlive_constellation_resetup_plans_wrist_views_without_the_pre_move_warp():
    """A non-live constellation re-setup after a move plans its wrist views (and their transits) over the frame the
    overhead reads now: the pre-move lock is retired before, not after, the scan, so a tip 2 mm over that frame
    reads 2 mm (not 8.5 mm through a -6.5 mm stale warp) and the tuck that would take it there is refused."""
    corners, observed, stale = _stale_lowered_lock()
    ex = _nonlive_warp_executor(corners, stale, observed)
    seen = []
    ex._plan_constellation_view_targets = _clearance_at_view_planning(ex, seen)
    ex._capture_constellation_view = lambda *a, **k: ([], [])
    ex._again, ex._afresh = True, True
    ex.setup_page({}, touch=False)
    assert len(seen) == 1
    warp, gap, tucked = seen[0]
    assert warp is None
    assert gap == pytest.approx(0.002, abs=1e-6) and not tucked
    assert ex._constellation_warp is None and ex._preplan_warp is None and ex._peel_reacquire_why == ""


def test_check_strokes_clear_of_stickers_flags_overlap_and_allows_clear_skin():
    from tatbot_session.constellation import check_strokes_clear_of_stickers

    corners = _make_scalp_constellation()
    ref = ConstellationReference(corners)
    frame = fit_constellation_frame(corners)
    page_from_base = np.linalg.inv(frame)
    # Center of sticker 414 in page 2D coordinates
    c414_page = (corners[414].mean(axis=0) @ page_from_base[:3, :3].T + page_from_base[:3, 3])[:2]

    # Stroke passing directly across sticker 414 -> refused
    bad_prog = {
        "ops": [
            {"op": "stroke", "id": "s0002", "points_m": [[c414_page[0] - 0.03, c414_page[1]], [c414_page[0] + 0.03, c414_page[1]]]},
        ]
    }
    err = check_strokes_clear_of_stickers(bad_prog, ref, frame)
    assert err is not None
    assert "s0002" in err and "414" in err

    # Stroke in clear bare skin at page origin (0, 0) (all 4 stickers are >25 mm away) -> passes
    good_prog = {
        "ops": [
            {"op": "stroke", "id": "s0002", "points_m": [[-0.005, -0.005], [0.005, 0.005]]},
        ]
    }
    assert check_strokes_clear_of_stickers(good_prog, ref, frame) is None


def test_apply_constellation_page_refuses_stroke_overlapping_sticker():
    corners = _make_scalp_constellation()
    ex = _nonlive_warp_executor(corners, None, corners)
    frame = fit_constellation_frame(corners)
    page_from_base = np.linalg.inv(frame)
    c414_page = (corners[414].mean(axis=0) @ page_from_base[:3, :3].T + page_from_base[:3, 3])[:2]
    bad_prog = {
        "ops": [
            {"op": "stroke", "id": "s0002", "points_m": [[c414_page[0], c414_page[1]], [c414_page[0] + 0.005, c414_page[1]]]},
        ]
    }
    with pytest.raises(RuntimeError, match="constellation placement refused: stroke s0002 overlaps fiducial sticker 414"):
        ex._apply_constellation_page(frame, ConstellationReference(corners), "forearm_medium", {}, again=False, ledger=None, program=bad_prog)


def test_reference_only_constellation_stays_anchored_on_again_and_keeps_page_layout_in_base_frame():
    corners = _make_scalp_constellation()
    ref = ConstellationReference(corners)
    base_frame = fit_constellation_frame(corners)
    shift = np.array([0.04, -0.02, 0.01])
    shifted_ov = {m: c + shift for m, c in corners.items()}

    ex = _nonlive_warp_executor(corners, None, shifted_ov)
    ex._again = True
    ex._afresh = False
    program = {"page": {"kind": "constellation", "constellation": {"profile": "forearm_medium", "reference": ref.to_dict()}}}
    ex._setup_constellation_page(program, touch=False, ledger=None)

    # Kept the anchored reference markers instead of running an ad-hoc rescan
    assert ex._constellation_ref.marker_ids() == ref.marker_ids()
    # Layout corners are in base_frame (invariant under the 40 mm limb shift)
    page_from_base = np.linalg.inv(base_frame)
    for mid, pts in corners.items():
        expected_2d = (pts @ page_from_base[:3, :3].T + page_from_base[:3, 3])[:, :2]
        np.testing.assert_allclose(ex._constellation_layout.corners[mid], expected_2d, atol=1e-6)


def test_apply_constellation_page_clears_stale_hover_skins_from_prior_run():
    corners = _make_scalp_constellation()
    ref = ConstellationReference(corners)
    frame = fit_constellation_frame(corners)
    ex = _nonlive_warp_executor(corners, None, corners)
    ex._skins = [(1.0, np.array([0.0, 0.0]), 0.00157, "s0003")]
    ex._ride = ("s0003", 0.00157)
    ex._ridden = ({"s0003"}, np.zeros((2, 2)), np.array([0.001, 0.001]))
    ex._apply_constellation_page(frame, ref, "forearm_medium", {}, again=False, ledger=None, program=None)
    assert ex._skins == []
    assert ex._ride == ("", 0.0)
    assert ex._ridden is None


def _flat_sticker_ref(center_mm=(0.0, 0.0), side_mm: float = 12.0, yaw_deg: float = 0.0) -> ConstellationReference:
    """One `side_mm` sticker on the page z = 0 of an identity page frame, centred at `center_mm`, turned `yaw_deg`:
    its quiet zone + margin is the half-side * 1.25 + 2 mm (9.5 mm for a 12 mm sticker)."""
    h = side_mm / 2000.0
    c, s = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    local = np.array([[-h, -h], [h, -h], [h, h], [-h, h]]) @ np.array([[c, -s], [s, c]]).T
    corners = np.column_stack([local + np.asarray(center_mm, float) / 1000.0, np.zeros(4)])
    return ConstellationReference({7: corners})


def _stroke_mm(points_mm, *, closed: bool = False, sid: str = "s0001") -> dict:
    return {"ops": [{"op": "stroke", "id": sid, "closed": closed, "points_m": (np.asarray(points_mm, float) / 1000.0).tolist()}]}


def _penetration_mm(err: str) -> float:
    import re

    return float(re.search(r"penetration ([0-9.]+) mm", err).group(1))


def test_sticker_guard_sees_a_closed_strokes_implicit_closing_edge():
    """The planner draws a closed stroke back to its first point: that closing edge, here straight across the
    sticker's centre, is a stroke over the sticker like any listed edge (9.5 mm into its quiet zone + margin)."""
    from tatbot_session.constellation import check_strokes_clear_of_stickers

    ref, frame = _flat_sticker_ref(), np.eye(4)
    path = [(-20, 0), (-20, 20), (20, 20), (20, 0)]
    assert check_strokes_clear_of_stickers(_stroke_mm(path, closed=False), ref, frame) is None
    err = check_strokes_clear_of_stickers(_stroke_mm(path, closed=True), ref, frame)
    assert err is not None and "stroke s0001 overlaps fiducial sticker 7" in err
    assert _penetration_mm(err) == pytest.approx(9.5, abs=0.05)
    explicit = check_strokes_clear_of_stickers(_stroke_mm([*path, path[0]]), ref, frame)
    assert explicit is not None and _penetration_mm(explicit) == pytest.approx(9.5, abs=0.05)


def test_sticker_guard_catches_a_short_diagonal_grazing_the_padded_corner():
    """A 0.7 mm diagonal past the padded box's corner, both ends outside it, passes through (9.45, 9.45) mm,
    0.05 mm inside: the exact segment-box test finds it, where 1 mm point samples (its two ends) did not."""
    from tatbot_session.constellation import _sticker_obb_2d, check_strokes_clear_of_stickers

    ref, frame = _flat_sticker_ref(), np.eye(4)
    err = check_strokes_clear_of_stickers(_stroke_mm([(9.1, 9.8), (9.6, 9.3)]), ref, frame)
    assert err is not None and "sticker 7" in err
    from tatbot_session.constellation import segment_box_penetration

    box = _sticker_obb_2d(ref.corners_base[7][:, :2], quiet_scale=1.25, margin_m=0.002)
    depth, point = segment_box_penetration(np.array([0.0091, 0.0098]), np.array([0.0096, 0.0093]), box)
    assert depth == pytest.approx(0.00005, abs=1e-9)
    np.testing.assert_allclose(point, [0.00945, 0.00945], atol=1e-9)
    # the same diagonal moved 0.1 mm out passes the corner by 0.05 mm
    assert check_strokes_clear_of_stickers(_stroke_mm([(9.2, 9.9), (9.7, 9.4)]), ref, frame) is None


def test_sticker_guard_exact_depth_is_the_deepest_point_along_the_crossing():
    from tatbot_session.constellation import _sticker_obb_2d, segment_box_penetration

    ref = _flat_sticker_ref()
    box = _sticker_obb_2d(ref.corners_base[7][:, :2], quiet_scale=1.25, margin_m=0.002)
    # a chord across the box off its centre line: deepest at x = 0, 3 mm from the centre, 6.5 mm inside
    depth, point = segment_box_penetration(np.array([-0.030, 0.003]), np.array([0.030, 0.003]), box)
    assert depth == pytest.approx(0.0065, abs=1e-12)
    np.testing.assert_allclose(point[1], 0.003, atol=1e-12)
    assert abs(point[0]) <= 0.003 + 1e-12   # min(9.5 - |x|, 6.5) peaks at 6.5 for every |x| <= 3 mm
    # a segment ending inside reaches its deepest at its inner end
    depth, point = segment_box_penetration(np.array([-0.030, 0.0]), np.array([-0.002, 0.0]), box)
    assert depth == pytest.approx(0.0075, abs=1e-12)
    np.testing.assert_allclose(point, [-0.002, 0.0], atol=1e-12)
    assert segment_box_penetration(np.array([-0.030, 0.0096]), np.array([0.030, 0.0096]), box) is None


def test_sticker_guard_single_point_and_clear_strokes():
    """A one-point (or repeated-point) stroke is a dot: refused inside the zone, passed outside; open and closed
    strokes that keep out of every zone, a closed square ringing the sticker included, pass."""
    from tatbot_session.constellation import check_strokes_clear_of_stickers

    ref, frame = _flat_sticker_ref(), np.eye(4)
    dot = check_strokes_clear_of_stickers(_stroke_mm([(1.0, 1.0)]), ref, frame)
    assert dot is not None and _penetration_mm(dot) == pytest.approx(8.5, abs=0.05)
    rep = check_strokes_clear_of_stickers(_stroke_mm([(1.0, 1.0), (1.0, 1.0)], closed=True), ref, frame)
    assert rep is not None and _penetration_mm(rep) == pytest.approx(8.5, abs=0.05)
    assert check_strokes_clear_of_stickers(_stroke_mm([(12.0, 12.0)]), ref, frame) is None
    ring = [(-12, -12), (12, -12), (12, 12), (-12, 12)]
    assert check_strokes_clear_of_stickers(_stroke_mm(ring, closed=True), ref, frame) is None
    assert check_strokes_clear_of_stickers(_stroke_mm([(-30, 10), (30, 10), (30, 30)]), ref, frame) is None


def test_sticker_guard_tests_the_turned_box_not_its_axis_aligned_bounds():
    """A sticker turned 45 deg: a stroke through the axis-aligned bounds' corner but outside the turned zone passes,
    one across its edge is refused."""
    from tatbot_session.constellation import check_strokes_clear_of_stickers

    ref, frame = _flat_sticker_ref(yaw_deg=45.0), np.eye(4)
    # the zone's corners lie on the axes at 9.5 * sqrt(2) = 13.4 mm; its edges cross x = y at 6.7 mm
    assert check_strokes_clear_of_stickers(_stroke_mm([(8.0, 12.0), (12.0, 8.0)]), ref, frame) is None
    err = check_strokes_clear_of_stickers(_stroke_mm([(4.0, 8.0), (8.0, 4.0)]), ref, frame)
    assert err is not None and _penetration_mm(err) == pytest.approx(9.5 - 6.0 * math.sqrt(2.0), abs=0.05)


def _live_constellation_program(points_mm, trim_xy=(0.0, 0.0)):
    """A live (overhead-followed) constellation executor stub and a program over `_make_scalp_constellation`'s
    stickers on their fitted frame, with page.trim `trim_xy`; the stub's fresh page moved the sheet 20 mm."""
    from types import SimpleNamespace

    corners = _make_scalp_constellation()
    ref = ConstellationReference(corners)
    frame = fit_constellation_frame(corners)
    moved = frame.copy()
    moved[:3, 3] += [0.02, 0.0, 0.0]
    ex = _constellation_executor(SimpleNamespace(page_pose_live=True))
    ex.arm = "xarm"
    ex.stack["page"]["trim"] = {"xarm": list(trim_xy)}
    calls = []

    def fixed(program, touch, ledger=None):
        calls.append(touch)
        ex.camera = ex.overhead = moved.copy()
        ex.correction = np.eye(4)
        ex.overhead_at = 12.0
        ex.page_record = {"setup_index": 1, "source": "measured"}

    ex._setup_fixed_page = fixed
    stroke = {"op": "stroke", "id": "s0003", "closed": False,
              "points_m": (np.asarray(points_mm, float) / 1000.0).tolist()}
    program = {"ops": [stroke], "page": {"size_m": [0.08, 0.08], "constellation": {
        "frame": frame.tolist(), "reference": ref.to_dict(), "profile": "scalp_rigid"}}}
    page_from_base = np.linalg.inv(frame)
    c414 = (corners[414].mean(axis=0) @ page_from_base[:3, :3].T + page_from_base[:3, 3])[:2] * 1000.0
    return ex, program, calls, c414


def test_live_constellation_page_refuses_a_stroke_over_a_sticker_before_it_moves():
    """The overhead-followed set-up runs the same sticker guard as the measured one, from the configured frame and
    reference, before the fixed page's touches move the arm."""
    ex, program, calls, c414 = _live_constellation_program([[0.0, 0.0]])
    program["ops"][0]["points_m"] = [[(c414[0] - 30.0) / 1000.0, c414[1] / 1000.0],
                                     [(c414[0] + 30.0) / 1000.0, c414[1] / 1000.0]]
    with pytest.raises(RuntimeError, match="constellation placement refused: stroke s0003 overlaps fiducial sticker 414"):
        ex.setup_page(program, touch=True, ledger="ledger")
    assert calls == []


def test_live_constellation_page_accepts_a_clear_stroke():
    ex, program, calls, _ = _live_constellation_program([[-5.0, -5.0], [5.0, 5.0]])
    ex.setup_page(program, touch=True, ledger="ledger")
    assert calls == [True] and ex.page_record["page_source"] == "constellation"


def test_sticker_guard_checks_strokes_where_page_trim_draws_them():
    """used() draws the program on the page set up moved by page.trim, and the stickers ride with the page set up:
    a stroke clear of a sticker on the nominal page is refused when the trim carries it onto the sticker."""
    from tatbot_session.constellation import check_strokes_clear_of_stickers

    corners = _make_scalp_constellation()
    frame = fit_constellation_frame(corners)
    page_from_base = np.linalg.inv(frame)
    c414 = (corners[414].mean(axis=0) @ page_from_base[:3, :3].T + page_from_base[:3, 3])[:2]
    # a dot 16 mm along page x from sticker 414: clear of its quiet zone + margin (14.1 mm along x for its 19 mm side)
    dot = [[float(c414[0] + 0.016), float(c414[1])]]
    program = {"ops": [{"op": "stroke", "id": "s0004", "points_m": dot}]}
    assert check_strokes_clear_of_stickers(program, ConstellationReference(corners), frame) is None
    trim = [-0.010, 0.0]

    ex = _nonlive_warp_executor(corners, None, corners)
    ex.stack["page"]["trim"] = {"xarm": trim}
    with pytest.raises(RuntimeError, match="constellation placement refused: stroke s0004 overlaps fiducial sticker 414"):
        ex._apply_constellation_page(frame, ConstellationReference(corners), "forearm_medium", {}, again=False,
                                     ledger=None, program=program)

    ex, live_program, calls, _ = _live_constellation_program(np.asarray(dot) * 1000.0, trim_xy=trim)
    live_program["ops"][0]["id"] = "s0004"
    with pytest.raises(RuntimeError, match="constellation placement refused: stroke s0004 overlaps fiducial sticker 414"):
        ex.setup_page(live_program, touch=True, ledger="ledger")
    assert calls == []


def test_sticker_guard_boundary_touch_is_refused_in_both_directions():
    """A stroke whose end lies exactly on a turned sticker's padded boundary touches it whichever way it is drawn:
    floating-point roundoff in the clip (the entry parameter computing 1 + 9e-16 one way) must not drop the touch.
    The same stroke moved 0.01 mm out along the box's axis is clear both ways."""
    from tatbot_session.constellation import (
        _sticker_obb_2d,
        check_strokes_clear_of_stickers,
        segment_box_penetration,
    )

    corners = np.column_stack([np.array([(-1.2, -8.4), (8.4, -1.2), (1.2, 8.4), (-8.4, 1.2)]) / 1000.0, np.zeros(4)])
    ref, frame = ConstellationReference({414: corners}), np.eye(4)
    box = _sticker_obb_2d(corners[:, :2], quiet_scale=1.25, margin_m=0.002)
    touch = np.array([(10.7, 2.0), (10.6, 1.7)])   # (10.6, 1.7) mm is 9.5 mm along the box's u = (0.8, 0.6)
    for path in (touch, touch[::-1]):
        err = check_strokes_clear_of_stickers(_stroke_mm(path), ref, frame)
        assert err is not None and "sticker 414" in err and _penetration_mm(err) == pytest.approx(0.0, abs=1e-9)
        depth, point = segment_box_penetration(path[0] / 1000.0, path[1] / 1000.0, box)
        assert depth == pytest.approx(0.0, abs=1e-9)
        np.testing.assert_allclose(point, [0.0106, 0.0017], atol=1e-9)
    clear = touch + 0.01 * np.array([0.8, 0.6])
    for path in (clear, clear[::-1]):
        assert check_strokes_clear_of_stickers(_stroke_mm(path), ref, frame) is None
        assert segment_box_penetration(path[0] / 1000.0, path[1] / 1000.0, box) is None


def test_sticker_guard_keeps_an_edge_on_sticker_by_its_surviving_edge():
    """A 12 mm sticker turned 90 deg about page y projects its first edge to a point, but its other edge still spans
    12 mm: its box is that edge's (9.5 mm along it, the 2 mm margin across it), as at 89 deg, not dropped."""
    from tatbot_session.constellation import check_strokes_clear_of_stickers

    flat = np.array([[-0.006, -0.006, 0.0], [0.006, -0.006, 0.0], [0.006, 0.006, 0.0], [-0.006, 0.006, 0.0]])
    along = _stroke_mm([(0.0, -3.0), (0.0, 3.0)])
    for deg in (89.0, 90.0):
        ref = ConstellationReference({414: Rotation.from_euler("y", deg, degrees=True).apply(flat)})
        err = check_strokes_clear_of_stickers(along, ref, np.eye(4))
        assert err is not None and "sticker 414" in err and _penetration_mm(err) >= 2.0 - 0.05, deg
    edge_on = ConstellationReference({414: Rotation.from_euler("y", 90.0, degrees=True).apply(flat)})
    err = check_strokes_clear_of_stickers(_stroke_mm([(-3.0, 9.0), (3.0, 9.0)]), edge_on, np.eye(4))
    assert err is not None and _penetration_mm(err) == pytest.approx(0.5, abs=0.05)   # 9.5 mm along its edge
    assert check_strokes_clear_of_stickers(_stroke_mm([(2.5, -20.0), (2.5, 20.0)]), edge_on, np.eye(4)) is None


def test_sticker_guard_keeps_a_sticker_whose_corners_coincide_as_its_margin():
    """A sticker whose four projected corners coincide still keeps its 2 mm margin around that point."""
    from tatbot_session.constellation import _sticker_obb_2d, check_strokes_clear_of_stickers

    point = np.tile([0.005, 0.005, 0.0], (4, 1))
    ref = ConstellationReference({414: point})
    box = _sticker_obb_2d(point[:, :2], quiet_scale=1.25, margin_m=0.002)
    assert box is not None
    np.testing.assert_allclose(box[0], [0.005, 0.005])
    assert (box[3], box[4]) == (pytest.approx(0.002), pytest.approx(0.002))
    err = check_strokes_clear_of_stickers(_stroke_mm([(6.5, 5.0)]), ref, np.eye(4))
    assert err is not None and _penetration_mm(err) == pytest.approx(0.5, abs=0.05)
    assert check_strokes_clear_of_stickers(_stroke_mm([(7.5, 0.0), (7.5, 10.0)]), ref, np.eye(4)) is None


def test_live_constellation_trimmed_page_tracker_agrees_with_the_sticker_guard():
    """With a nonzero page.trim the live set-up's guard checks the strokes on frame · T(trim). The stickers ride with
    the page set up (camera · correction), not with the trim: on a stationary page the reference stays where it was
    configured, a stationary fused rigid reading locks at identity, and its print frame is used() itself, so the
    tracker draws the strokes where the guard cleared them (a +1 mm trim once moved the reference +1 mm, the
    tracker locked at -1 mm, and a stroke cleared at x = 10 mm was drawn at 9 mm, 0.5 mm inside the zone). A page
    the set-up finds shoved carries the reference by the shove alone."""
    from types import SimpleNamespace

    from tatbot_session import track
    from tatbot_session.constellation import check_strokes_clear_of_stickers
    from tatbot_session.executor import ArmExecutor

    sq = np.array([[-6, -6, 0], [6, -6, 0], [6, 6, 0], [-6, 6, 0]], float) / 1000.0
    corners = {414: sq, 415: sq + [0.045, 0, 0], 444: sq + [0, 0.045, 0], 445: sq + [0.045, 0.045, 0]}
    ref = ConstellationReference(corners, {m: np.zeros((4, 3)) for m in corners})

    def live(found: np.ndarray):
        ex = state.bare(ArmExecutor)
        ex.arm, ex.tracker = "xarm", None
        ex.stack = {"page": {"source": "constellation", "trim": {"xarm": [0.001, 0.0]}}}
        ex.node = SimpleNamespace(page_pose_live=True)
        ex.snag_guard = ex.event = lambda *a, **k: None

        def fixed(*args, **kwargs):
            ex.camera, ex.correction, ex.slid = found.copy(), np.eye(4), np.eye(4)
            ex.page_record, ex.overhead_at = {}, 0.0

        ex._setup_fixed_page = fixed
        return ex

    cfg = {"frame": np.eye(4).tolist(), "reference": ref.to_dict(), "profile": "rigid"}
    program = {"ops": [{"id": "s0001", "op": "stroke", "closed": False, "points_m": [[0.009, -0.001], [0.009, 0.001]]}],
               "page": {"size_m": [0.12, 0.12], "constellation": cfg}}
    ex = live(np.eye(4))
    ex.setup_page(program, False)   # cleared at x = 9 + 1 mm, 0.5 mm outside 414's 9.5 mm zone
    for m, c4 in corners.items():
        np.testing.assert_allclose(ex._constellation_ref.corners_base[m], c4, atol=1e-12)
    tr = track.Tracker.__new__(track.Tracker)
    tr.ex = ex
    tr.set_constellation(ex._constellation_ref, profile="rigid")
    warp = tr.constellation.update(overhead=OverheadObservation(corners, captured_at=0.0))
    assert warp.locked
    np.testing.assert_allclose(warp.trans, 0.0, atol=1e-9)
    fused = warp.se3 @ tr._constellation_ref_frame()
    np.testing.assert_allclose(fused, ex.used(), atol=1e-9)
    np.testing.assert_allclose(fused[:3, 3], [0.001, 0.0, 0.0], atol=1e-9)
    assert check_strokes_clear_of_stickers(program, ConstellationReference(corners), fused) is None

    shove = np.eye(4)
    shove[:3, 3] = [0.030, -0.020, 0.0]
    ex = live(shove)
    ex.setup_page(program, False)
    for m, c4 in corners.items():
        np.testing.assert_allclose(ex._constellation_ref.corners_base[m], c4 + shove[:3, 3], atol=1e-12)


def test_sticker_guard_classifies_the_touch_tolerance_edge_the_same_both_ways():
    """A turned stroke whose end lies 0.99999999965 nm outside the padded box (the touch stroke moved 1 nm out
    along the box's u, as stored in binary64) is inside the 1 nm touch tolerance: refused at 0 depth whichever way
    it is drawn. The end's own projection decides it, not the clip's parameter recomputed from the other end."""
    from tatbot_session.constellation import (
        _sticker_obb_2d,
        check_strokes_clear_of_stickers,
        segment_box_penetration,
    )

    corners = np.column_stack([np.array([(-1.2, -8.4), (8.4, -1.2), (1.2, 8.4), (-8.4, 1.2)]) / 1000.0, np.zeros(4)])
    ref = ConstellationReference({414: corners})
    box = _sticker_obb_2d(corners[:, :2], quiet_scale=1.25, margin_m=0.002)
    edge = np.array([(10.7, 2.0), (10.6, 1.7)]) / 1000.0 + 1e-9 * box[1]
    for path in (edge, edge[::-1]):
        err = check_strokes_clear_of_stickers({"ops": [{"id": "s0001", "op": "stroke", "points_m": path.tolist()}]},
                                              ref, np.eye(4))
        assert err is not None and "sticker 414" in err and _penetration_mm(err) == 0.0
        depth, _ = segment_box_penetration(path[0], path[1], box)
        assert depth == 0.0


@pytest.mark.parametrize(
    ("configured", "found", "correction", "trim", "design_x"),
    [
        pytest.param(((0, 0, 0), (0, 0, 0)), ((-0.8e-6, 0, 0), (0, 0, 0)), ((0, 0, 0), (0, 0, 0)), (0.001, 0.0),
                     0.0085004, id="submicron"),
        pytest.param(((0.2, -0.06, 0.1), (3, 5, 33)), ((0.23, -0.08, 0.105), (14, -21, 79)),
                     ((0.001, -0.001, 0.002), (2, 1, -12)), (0.001, -0.002), 0.009, id="moved_rotated"),
    ],
)
def test_live_constellation_sync_carries_every_found_shift_into_the_accepted_tracker_row(
    configured, found, correction, trim, design_x,
):
    """The live set-up carries the reference by any shift it finds, however small: a page found 0.8 um off its
    configured frame once kept the configured reference (a 1 um "unchanged" tolerance), the rigid tracker then
    read the 0.8 um shift on top of a print frame that already held it, and drew a stroke the guard cleared
    0.4 um outside sticker 414's zone 0.4 um inside it. Through the real set-up and the tracker's accepted row
    the fused print frame is the set-up's used(), the lock is identity and the guard clears the strokes there,
    for a sub-micron shift and for a translated, tilted page with a correction and an off-axis trim."""
    from types import SimpleNamespace

    from tatbot_session import geometry, track
    from tatbot_session.constellation import check_strokes_clear_of_stickers
    from tatbot_session.executor import ArmExecutor

    def pose(xyz, deg):
        t = geometry.translation(list(xyz))
        t[:3, :3] = Rotation.from_euler("xyz", deg, degrees=True).as_matrix()
        return t

    def apply(t, pts):
        return pts @ t[:3, :3].T + t[:3, 3]

    cam, found, corr = pose(*configured), pose(*found), pose(*correction)
    page = found @ corr
    sq = np.array([[-6, -6, 0], [6, -6, 0], [6, 6, 0], [-6, 6, 0]], float) / 1000.0
    local = {414: sq, 415: sq + [0.045, 0, 0], 444: sq + [0, 0.045, 0], 445: sq + [0.045, 0.045, 0]}
    seen = {m: apply(page, c) for m, c in local.items()}
    ref = ConstellationReference({m: apply(cam, c) for m, c in local.items()}, {m: np.zeros((4, 3)) for m in local})

    ex = state.bare(ArmExecutor)
    tr = track.Tracker.__new__(track.Tracker)
    ex.tracker, tr.ex = tr, ex
    tr._record = lambda *a, **k: None
    ex.surface = lambda: None
    ex.arm = "xarm"
    ex.stack = {"page": {"source": "constellation", "trim": {"xarm": list(trim)}}}
    ex.node = SimpleNamespace(page_pose_live=True)
    ex.snag_guard = ex.event = lambda *a, **k: None

    def fixed(*args, **kwargs):
        ex.camera, ex.correction, ex.slid = found.copy(), corr.copy(), np.eye(4)
        ex.page_record, ex.overhead_at = {}, 0.0

    ex._setup_fixed_page = fixed
    pts = np.array([[design_x, -0.001, 0.0], [design_x, 0.001, 0.0]])
    cfg = {"frame": cam.tolist(), "reference": ref.to_dict(), "profile": "rigid"}
    program = {"ops": [{"id": "s0001", "op": "stroke", "closed": False, "points_m": pts[:, :2].tolist()}],
               "page": {"size_m": [0.12, 0.12], "constellation": cfg}}
    ex.setup_page(program, False)
    for m in local:
        np.testing.assert_allclose(ex._constellation_ref.corners_base[m], seen[m], rtol=0, atol=1e-12)

    obs = OverheadObservation(seen, captured_at=0.0)
    warp = tr.constellation.update(overhead=obs)
    row = {}
    tr._constellation_project_row(0.0, warp, [], obs, [], row, np.eye(4), None, [design_x, 0.0], False)
    assert warp.locked and row["accepted"] and row["inliers"] == 4
    np.testing.assert_allclose(warp.trans, 0.0, atol=1e-12)
    fused = np.asarray(row["cam_from_print"])
    np.testing.assert_allclose(fused, page @ geometry.translation([trim[0], trim[1]]), rtol=0, atol=1e-12)
    np.testing.assert_allclose(fused, ex.used(), rtol=0, atol=1e-12)
    drawn_x = apply(np.linalg.inv(page), apply(fused, pts))[:, 0]
    assert np.all(drawn_x > 0.0095)   # 414's quiet zone + margin ends 9.5 mm from its centre
    assert check_strokes_clear_of_stickers(program, ConstellationReference(seen), fused) is None


def test_prebuilt_constellation_frame_aligns_to_live_overhead_before_go_ready():
    """With a live overhead source, a program carrying a baked-in constellation frame + reference must
    align that frame to the live overhead markers BEFORE go_ready moves (never diving to a stale pose)."""
    from types import SimpleNamespace

    corners = _make_scalp_constellation()
    ref = ConstellationReference(corners)
    # Custom shifted frame (e.g. offset into bare skin on the table)
    base_frame = fit_constellation_frame(corners)
    base_frame = base_frame.copy()
    base_frame[:3, 3] += np.array([0.0, -0.050, 0.0])

    # Raise the limb +150 mm in Z (e.g. onto a foam/cork block) and shift +20 mm in X
    raise_shift = np.array([0.020, 0.010, 0.150])
    raised_ov = {m: c + raise_shift for m, c in corners.items()}

    ex = _nonlive_warp_executor(corners, None, raised_ov)
    ex.node = SimpleNamespace(
        wait_constellation_overhead=lambda *a, **k: OverheadObservation(raised_ov),
        head_pose=lambda *a, **k: None,
    )
    ready_z: list[float] = []
    ex.go_ready = lambda ledger=None: ready_z.append(float(ex.camera[2, 3]))
    program = {
        "page": {
            "kind": "constellation",
            "constellation": {
                "profile": "forearm_medium",
                "frame": base_frame.tolist(),
                "reference": ref.to_dict(),
            },
        },
        "ops": [],
    }
    ex._setup_constellation_page(program, touch=False, ledger=object())

    assert len(ready_z) == 1
    expected_origin = base_frame[:3, 3] + raise_shift
    np.testing.assert_allclose(ex.camera[:3, 3], expected_origin, atol=1e-4)
    np.testing.assert_allclose(ready_z[0], expected_origin[2], atol=1e-4)
    np.testing.assert_allclose(ex.overhead, base_frame, atol=1e-6)


def test_prebuilt_constellation_frame_refuses_when_live_overhead_cannot_lock():
    """When live overhead sees no matching reference markers, refuse instead of moving to a stale frame."""
    from types import SimpleNamespace

    corners = _make_scalp_constellation()
    ref = ConstellationReference(corners)
    base_frame = fit_constellation_frame(corners)

    ex = _nonlive_warp_executor(corners, None, {})
    ex.node = SimpleNamespace(
        wait_constellation_overhead=lambda *a, **k: OverheadObservation({}),
        head_pose=lambda *a, **k: None,
    )
    moved = []
    ex.go_ready = lambda ledger=None: moved.append(True)
    program = {
        "page": {
            "kind": "constellation",
            "constellation": {
                "profile": "forearm_medium",
                "frame": base_frame.tolist(),
                "reference": ref.to_dict(),
            },
        },
        "ops": [],
    }
    with pytest.raises(RuntimeError, match="refusing to move to a stale pose"):
        ex._setup_constellation_page(program, touch=False, ledger=object())
    assert moved == []


def test_constellation_resetup_preserves_configured_frame_offset():
    """On again/afresh rescan, preserve the program's configured frame-to-reference offset (e.g. +73 mm onto bare skin)
    instead of re-centering the design on the sticker centroid."""
    from types import SimpleNamespace

    corners = _make_scalp_constellation()
    ref = ConstellationReference(corners)
    base_frame = fit_constellation_frame(corners).copy()
    # Custom bare-skin offset +73 mm along page Y
    base_frame[:3, 3] = base_frame[:3, 3] + 0.073 * base_frame[:3, 1]

    # Limb shifts +15 mm in X and -8 mm in Y before rescan
    shift = np.array([0.015, -0.008, 0.004])
    moved_corners = {m: c + shift for m, c in corners.items()}
    moved_ref = ConstellationReference(moved_corners)

    ex = _nonlive_warp_executor(corners, None, moved_corners)
    ex.node = SimpleNamespace(
        wait_constellation_overhead=lambda *a, **k: OverheadObservation(moved_corners),
        head_pose=lambda *a, **k: None,
    )
    ex._scan_constellation_views = lambda *a, **k: (moved_ref, dict.fromkeys(moved_corners, 0.02))
    ex._again = True
    ex._afresh = True
    program = {
        "page": {
            "kind": "constellation",
            "constellation": {
                "profile": "forearm_medium",
                "frame": base_frame.tolist(),
                "reference": ref.to_dict(),
            },
        },
        "ops": [],
    }
    ex._setup_constellation_page(program, touch=False, ledger=None)

    expected_origin = base_frame[:3, 3] + shift
    np.testing.assert_allclose(ex.camera[:3, 3], expected_origin, atol=1e-4)


def test_apply_constellation_page_refuses_strokes_on_stickers_even_on_resetup():
    """The sticker-overlap safety guard must run on again=True re-setups, not only on initial setup."""
    corners = _make_scalp_constellation()
    ref = ConstellationReference(corners)
    frame = fit_constellation_frame(corners)
    # Place a stroke directly over the first sticker's center in `frame`
    first_pts = next(iter(corners.values()))
    inv_frame = np.linalg.inv(frame)
    ctr_local = (inv_frame @ np.append(first_pts.mean(0), 1.0))[:2]
    bad_prog = {
        "ops": [{
            "id": "s0001",
            "op": "stroke",
            "closed": False,
            "points_m": [[float(ctr_local[0]) - 0.002, float(ctr_local[1])],
                         [float(ctr_local[0]) + 0.002, float(ctr_local[1])]],
        }],
    }
    ex = _nonlive_warp_executor(corners, None, corners)
    with pytest.raises(RuntimeError, match="constellation placement refused"):
        ex._apply_constellation_page(frame, ref, "forearm_medium", {}, again=True, ledger=None, program=bad_prog)


def test_follow_filter_constellation_baselines_static_seed_sheet():
    """Static tool-to-print offset captured at setup seed does not consume stop_m; real shifts beyond it still retract."""
    from types import SimpleNamespace

    from tatbot_session import curved

    corners = _make_scalp_constellation()
    ex = _nonlive_warp_executor(corners, None, corners)
    ex.stack["page"]["track"] = {"stop_m": 0.006, "fold_m": 0.003}
    ex._setup_slid = np.eye(4)
    ex._stood = []

    def _sheet_mat(dx_m: float, dy_m: float) -> np.ndarray:
        m = np.eye(3)
        m[0, 2], m[1, 2] = dx_m, dy_m
        return m

    ex._constellation_seed_sheet = curved.in_plane(_sheet_mat(-0.0054, -0.0009))
    reacquired = []
    ex._reacquire_move = lambda program, ledger, why, op_id: reacquired.append((op_id, why))
    prog = {"ops": [{"op": "stroke", "id": "s0002", "points_m": [[0.0, 0.0], [0.01, 0.0]]}]}

    # 0.5 mm jitter beyond the -5.4 mm static offset -> stays under stop_m, no retract
    ex.tracker = SimpleNamespace(
        field=SimpleNamespace(sheet=lambda: _sheet_mat(-0.0059, -0.0009)),
        last_hover_markers=2,
    )
    assert ex._follow_filter(prog, None, "s0002") is False
    assert reacquired == []

    # Real 8.0 mm shift beyond the -5.4 mm static offset -> exceeds stop_m, retracts
    ex.tracker = SimpleNamespace(
        field=SimpleNamespace(sheet=lambda: _sheet_mat(0.0026, -0.0009)),
        last_hover_markers=2,
    )
    assert ex._follow_filter(prog, None, "s0002") is True
    assert len(reacquired) == 1


def test_follow_filter_constellation_ignores_single_marker_hover_retract():
    """A 1-marker constellation hover past stop_m logs an advisory and keeps the page; >=2 markers still retracts."""
    from types import SimpleNamespace

    corners = _make_scalp_constellation()
    ex = _nonlive_warp_executor(corners, None, corners)
    ex.stack["page"]["track"] = {"stop_m": 0.006, "fold_m": 0.003}
    ex._setup_slid = np.eye(4)
    ex._constellation_seed_sheet = None
    ex._stood = []
    events, reacquired = [], []
    ex.event = lambda kind, msg, op_id="": events.append((op_id, msg))
    ex._reacquire_move = lambda program, ledger, why, op_id: reacquired.append((op_id, why))
    prog = {"ops": [{"op": "stroke", "id": "s0002", "points_m": [[0.0, 0.0], [0.01, 0.0]]}]}

    sheet_7mm = np.eye(3)
    sheet_7mm[0, 2] = 0.007

    # 1-marker hover -> advisory only, no retract
    ex.tracker = SimpleNamespace(field=SimpleNamespace(sheet=lambda: sheet_7mm), last_hover_markers=1)
    assert ex._follow_filter(prog, None, "s0002") is False
    assert reacquired == []
    assert any("1-marker constellation hover" in msg for _, msg in events)

    # 2-marker hover -> retracts normally
    ex.tracker = SimpleNamespace(field=SimpleNamespace(sheet=lambda: sheet_7mm), last_hover_markers=2)
    assert ex._follow_filter(prog, None, "s0002") is True
    assert len(reacquired) == 1


def test_still_constellation_moves_accepts_partial_overlap_with_extra_marker_and_rejects_strays():
    """_still_constellation_moves falls back to >=2 markers overlapping ref by >=1 (e.g. {415, 445} vs ref {414, 415})
    while still rejecting completely unrelated stray markers {901, 902}."""
    corners = _make_scalp_constellation()
    ref_ids = sorted(corners)[:2]
    extra_id = sorted(corners)[2]
    ref_corners = {m: corners[m] for m in ref_ids}
    partial_corners = {ref_ids[1]: corners[ref_ids[1]], extra_id: corners[extra_id]}
    stray_corners = {901: corners[ref_ids[0]] + [0.2, 0.0, 0.0], 902: corners[ref_ids[1]] + [0.2, 0.0, 0.0]}

    ex = _nonlive_warp_executor(ref_corners, None, partial_corners)
    pts = np.array([[0.0, 0.0], [0.01, 0.01]])

    # Partial overlap: 1 marker in ref + 1 other forearm marker -> resolves stillness
    ex._fresh_constellation_obs = lambda since: [
        (since + 0.1 * (i + 1), OverheadObservation(partial_corners)) for i in range(ex.RETRACK_POSES)
    ]
    res = ex._still_constellation_moves(pts, 10.0)
    assert res is not None
    poses, first_t = res
    assert len(poses) == ex.RETRACK_POSES and first_t == pytest.approx(10.1)

    # Disjoint stray markers: 0 overlap with ref -> rejected
    ex._fresh_constellation_obs = lambda since: [
        (since + 0.1 * (i + 1), OverheadObservation(stray_corners)) for i in range(ex.RETRACK_POSES)
    ]
    assert ex._still_constellation_moves(pts, 10.0) is None


def test_search_heading_filters_headings_through_guard_pose_clear(monkeypatch):
    """_search_heading tries guard.pose_clear with extra_margin_m=0.015 first, then 0.0, rejecting headings
    whose poses violate workspace keep-outs (e.g. end_effector_1 near camera_pole_mast)."""
    from types import SimpleNamespace

    from tatbot_session import ready
    from tatbot_session.executor import ArmExecutor

    ex = state.bare(ArmExecutor)
    ex.arm = "xarm"
    ex._heading_deg = None
    ex._dip_heading = lambda: None
    ex._heading_lean = lambda: 0.35
    ex.kin = object()
    ex.stack = {"page": {"clear_m": [0.06, 0.08]}}
    ex.motion = {"approach": {"standoff_m": 0.015}}

    checked_extras: list[float] = []

    class _FakeGuard:
        def pose_clear(self, arm: str, q, *, check_tool: bool = False, extra_margin_m: float = 0.0) -> bool:
            assert arm == "xarm"
            checked_extras.append(extra_margin_m)
            # Only headings cleared at extra_margin_m == 0.0 pass; 0.015 is rejected to test fallback
            return extra_margin_m == 0.0 and float(q[0]) > 0.0

    ex.node = SimpleNamespace(base_from_world=lambda arm: None, guard=_FakeGuard())

    def _fake_pen_heading(*args, pose_ok=None, **kwargs):
        assert pose_ok is not None
        for q0 in (-1.0, 1.0):
            if pose_ok(np.array([q0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])):
                return np.eye(4) * q0
        return None

    monkeypatch.setattr(ready, "pen_heading", _fake_pen_heading)
    heading = ex._search_heading(np.eye(4), np.zeros(7))
    assert heading is not None
    assert 0.015 in checked_extras and 0.0 in checked_extras


def test_curved_kdtree_skin_along_lent_off_and_ridden_match_exact():
    """cKDTree-accelerated _skin_at_over, lent_off, and Ridden.at return exact nearest-neighbor / ball results."""
    from types import SimpleNamespace

    from tatbot_session import curved

    rng = np.random.default_rng(7)
    base = np.eye(4)
    surface = SimpleNamespace(
        base=base,
        flat=False,
        chart=SimpleNamespace(to_plane=lambda uv: np.asarray(uv, float)),
        heights_over=lambda pts: np.asarray(pts, float)[:, 2],
    )
    # 500 skin points with height z = 0.002 m over a 40x40 mm patch
    xy = rng.uniform(-0.02, 0.02, size=(500, 2))
    own = np.column_stack([xy, np.full(len(xy), 0.002)])
    lent = np.column_stack([xy, np.full(len(xy), 0.0024)])
    query = np.array([[0.0, 0.0], [0.01, -0.01], [0.10, 0.10]])

    along = curved.skin_along(surface, own, query, 0.008)
    assert along[0] == pytest.approx(0.002, abs=1e-6)
    assert along[1] == pytest.approx(0.002, abs=1e-6)
    assert np.isnan(along[2])

    off = curved.lent_off(surface, own, lent, 0.008)
    assert off == pytest.approx(0.0004, abs=1e-6)

    path = np.array([[0.0, 0.0], [0.01, 0.0], [0.02, 0.0]])
    extra = np.array([0.001, 0.003, 0.005])
    ridden = curved.Ridden(surface, path, extra)
    np.testing.assert_allclose(ridden.at([[0.001, 0.0], [0.011, 0.0], [0.019, 0.0]]), [0.001, 0.003, 0.005])


def test_prime_station_uses_fast_shot_count_for_zero_dip_programs(monkeypatch):
    """prime_station uses 2 shots for 0-dip programs (avoiding 5s of 24-shot polling) and 8 shots when dipping."""
    from types import SimpleNamespace

    from tatbot_session import cap

    seen_shots: list[int] = []

    def _fake_read_station(ex, where, *, allow_cached=False, read=None, prime=False):
        return read(ex, where)

    def _fake_overhead_fix(ex, directory, *, shots=8):
        seen_shots.append(shots)
        return ({"pose": np.eye(4)}, None, None)

    monkeypatch.setattr(cap, "_station_to_prime", lambda ex, dips: True)
    monkeypatch.setattr(cap, "read_station", _fake_read_station)
    monkeypatch.setattr(cap, "overhead_fix", _fake_overhead_fix)

    ex = SimpleNamespace(run_dir=None, station_reader=object(), event=lambda *a, **k: None)
    cap.prime_station(ex, {"ops": [{"op": "stroke", "id": "s0001"}]})
    cap.prime_station(ex, {"ops": [{"op": "dip", "id": "d0001"}]})
    assert seen_shots == [2, 8]


def test_pace_presets_apply_and_restore_without_mutating_needle_speed():
    """pace.apply adjusts non-interlock motion/sensing knobs for fast/balanced, keeps strict a no-op,
    boosts press-mode strokes only (never needle ride strokes), and _with_pace restores state on exit."""
    from tatbot_contracts.ros_program import with_pace
    from tatbot_session import pace
    from tatbot_session.executor import ArmExecutor

    stack = {"page": {"track": {"look_m": 0.015, "replan_m": 0.0005}, "surface": {"rigid": {"hover_frames": 3}}}}
    motion = {
        "tip_speed": {"pen_down_max_m_s": 0.020, "pen_up_max_m_s": 0.120},
        "approach": {"final_m_s": 0.003, "descend_m_s": 0.030, "lift_m_s": 0.030},
        "draw": {"ease_s": 0.5, "fly": {"ease_s": 1.0}},
        "pen": {"press": {"settle_s": 1.0}},
    }
    program = {
        "draw_speed_m_s": 0.0035,
        "resources": [
            {"id": "marker", "pen_mode": "press"},
            {"id": "needle", "pen_mode": "ride"},
        ],
        "ops": [
            {"op": "stroke", "id": "s1", "resource_id": "marker"},
            {"op": "stroke", "id": "s2", "resource_id": "needle", "speed_m_s": 0.0035},
        ],
    }

    # strict / None -> untouched
    st_s, mo_s, pr_s, step_s = pace.apply(stack, motion, program, "strict")
    assert st_s is stack and mo_s is motion and pr_s is program and step_s is None

    # fast -> skips look, shortens settle, boosts marker speed, leaves needle speed untouched
    st_f, mo_f, pr_f, step_f = pace.apply(stack, motion, program, "fast")
    assert st_f["page"]["track"]["look_m"] == 0.0
    assert st_f["page"]["track"]["stop_m"] == pytest.approx(0.025)
    assert st_f["page"]["track"]["hover_every_s"] == pytest.approx(60.0)
    assert st_f["page"]["track"]["watch"]["off_m"] == pytest.approx(0.025)
    assert st_f["page"]["track"]["skip_second_view_on_skin"] is True
    assert st_f["page"]["surface"]["rigid"]["hover_frames"] == 1
    assert st_f["page"]["surface"]["rigid"]["skin_stop_m"] == pytest.approx(0.006)
    assert mo_f["pen"]["press"]["settle_s"] == pytest.approx(0.10)
    assert mo_f["touch"]["settle_s"] == pytest.approx(0.10)
    assert step_f == pytest.approx(0.025)
    assert pr_f["ops"][0]["speed_m_s"] == pytest.approx(0.006)
    assert pr_f["ops"][1]["speed_m_s"] == pytest.approx(0.0035)

    # contract helper rejects invalid pace
    with pytest.raises(ValueError, match="draw_pace"):
        with_pace(program, "turbo")
    # balanced preset adjusts speeds/settle without altering needle strokes
    st_b, mo_b, pr_b, step_b = pace.apply(stack, motion, program, "balanced")
    assert st_b["page"]["track"]["replan_m"] == pytest.approx(0.004)
    assert st_b["page"]["surface"]["warmup_holds"] == 4
    assert st_b["page"]["track"]["stop_m"] == pytest.approx(0.025)
    assert mo_b["pen"]["press"]["settle_s"] == pytest.approx(0.15)
    assert step_b == pytest.approx(0.025)
    assert pr_b["ops"][0]["speed_m_s"] == pytest.approx(0.0045)
    assert pr_b["ops"][1]["speed_m_s"] == pytest.approx(0.0035)
    # a pen that is no needle goes up with skin that reads over the field; a program with a needle keeps its plan
    assert "skin_follow_m" not in st_b["page"]["surface"]["rigid"]
    markers = {**program, "resources": program["resources"][:1], "ops": program["ops"][:1]}
    assert pace.apply(stack, motion, markers, "balanced")[0]["page"]["surface"]["rigid"]["skin_follow_m"] == 0.001
    kept = {"page": {"surface": {"rigid": {"skin_follow_m": 0.002}}}}
    assert pace.apply(kept, motion, markers, "fast")[0]["page"]["surface"]["rigid"]["skin_follow_m"] == 0.002

    # _with_pace restores stack, motion, and HOLD_STEP_M even on exception
    ex = state.bare(ArmExecutor)
    ex.stack, ex.motion = stack, motion
    ex.event = lambda *a, **k: None
    orig_step, orig_tilt, orig_moved, orig_height, orig_spread, orig_rise = (
        ex.HOLD_STEP_M, ex.SKIN_TILT_RAD, ex.MOVED_RAD, ex.HOLD_HEIGHT_M, ex.MOVED_SPREAD_M, ex.WATCH_RISE_M,
    )
    with pytest.raises(RuntimeError, match="boom"), ex._with_pace({**program, "draw_pace": "fast"}) as active:
        assert pytest.approx(0.025) == ex.HOLD_STEP_M
        assert pytest.approx(np.radians(35.0)) == ex.SKIN_TILT_RAD
        assert pytest.approx(np.radians(18.0)) == ex.MOVED_RAD
        assert pytest.approx(0.004) == ex.HOLD_HEIGHT_M
        assert pytest.approx(0.0025) == ex.MOVED_SPREAD_M
        assert pytest.approx(0.020) == ex.WATCH_RISE_M
        assert pytest.approx(0.035) == ex.HOLD_SHARE_M
        assert pytest.approx(np.radians(15.0)) == ex.HOLD_OVERLAP_TILT_RAD
        assert pytest.approx(0.012) == ex.MOVED_SKIN_M
        assert ex.UNREAD_STOP == 8
        assert ex.stack["page"]["height"]["gauge_spread_m"] == pytest.approx(0.0010)
        marker_only = {**program, "resources": [{"id": "marker", "pen_mode": "press"}]}
        st_m, _, _, _ = pace.apply(stack, motion, marker_only, "balanced")
        assert st_m["page"]["height"]["gauge_spread_m"] == pytest.approx(0.0018)
        assert st_m["page"]["height"]["hold_high_accept_m"] == pytest.approx(0.030)
        assert st_m["page"]["track"]["skip_gauge_seed"] is True
        assert st_m["page"]["surface"]["min_stiffness"] == pytest.approx(10.0)
        assert st_m["page"]["surface"]["rigid"]["skin_stop_frames"] == 2
        # Debounce: lone single-frame moving spike is ignored when skin_stop_frames == 2,
        # duplicate readings of the same exposure (within 2e-6 m) do not double-count,
        # while two distinct consecutive over-threshold frames stop immediately.
        cfg_deb = {"skin_stop_m": 0.006, "skin_stop_under_m": 0.006, "skin_stop_frames": 2}
        assert ex._gap_reason(cfg_deb, "s0001", [0.0124], 0.0) is None
        assert ex._gap_reason(cfg_deb, "s0001", [0.0124], 0.0) is None  # duplicate exposure from second reader
        assert ex._gap_reason(cfg_deb, "s0001", [-0.00095], 0.0) is None
        assert ex._gap_reason(cfg_deb, "s0001", [0.0124], 0.0) is None
        assert "11.8 mm over the field" in (ex._gap_reason(cfg_deb, "s0001", [0.0118], 0.0) or "")
        assert ex._gap_reason(cfg_deb, "s0001", [-0.012335], 0.0) is None
        assert ex._gap_reason(cfg_deb, "s0001", [-0.012335], 0.0) is None  # same exposure under-stop duplicate
        assert "11.9 mm under the field" in (ex._gap_reason(cfg_deb, "s0001", [-0.0119], 0.0) or "")
        # Tilt debounce: lone over-threshold moving tilt frame does not stop when skin_stop_frames == 2,
        # while two distinct over-threshold timestamps confirm immediately.
        ex_m = state.bare(ArmExecutor)
        ex_m.stack = st_m
        ex_m.SKIN_TILT_RAD = np.radians(35.0)
        assert ex_m._tilt_confirmed("s0001", (1.0, np.radians(56.0))) is False
        assert ex_m._tilt_confirmed("s0001", (1.0, np.radians(56.0))) is False  # same timestamp
        assert ex_m._tilt_confirmed("s0001", (1.2, np.radians(54.0))) is True
        # High noisy hold (> 16 mm, spread 3.1 mm) steps down instead of aborting, and 1-frame negative caps jump at 6 mm.
        ex_m.MOVED_SPREAD_M = 0.0025
        ex_m.HOLD_HEIGHT_M = 0.004
        ex_m.event = lambda *a, **k: None
        ex_m._curved = lambda: True
        high_read = {"touch": 2, "height_m": 0.0235, "heights_m": [0.0220, 0.0235, 0.0251], "spread_m": 0.0031}
        assert ex_m._high_noisy_hold(high_read, 0.010) is True
        assert ex_m._step(high_read, 0.010, None, 0.025) == pytest.approx(0.0120)
        neg_1f = {"touch": 3, "height_m": -0.00467, "heights_m": [-0.00467], "spread_m": 0.0}
        assert ex_m._step(neg_1f, 0.010, None, 0.025) == pytest.approx(-0.006)
        # Collar reflection guard: consecutive negative reads whose measured point rises with the tip
        # (like 9de6 touch 1: -6.92 mm -> +17.1 mm lift -> -3.15 mm, z -25.9 -> -18.8 mm) are rejected.
        prior_eye = np.eye(4)
        p0 = {"height_m": -0.00692, "point": [0.3786, 0.1138, -0.0259]}
        p1_refl = {"height_m": -0.00315, "point": [0.3790, 0.1144, -0.0188]}
        p1_real = {"height_m": 0.0101, "point": [0.3786, 0.1138, -0.0259]}
        assert ex_m._is_collar_reflection(p0, p1_refl, prior_eye, 0.0171) is True
        assert ex_m._is_collar_reflection(p0, p1_real, prior_eye, 0.0171) is False
        # Trim #1: firm tier-1 hold at 20.6 mm (0.90 mm spread) is accepted without a redundant tier-2 z-lower,
        # and _hold_low records actual skin depth (h - stand = -4.43 mm), NOT above - stand (-15 mm)!
        firm_high = {"touch": 0, "height_m": 0.02057, "heights_m": [0.0200, 0.02057, 0.0209], "spread_m": 0.0009}
        assert ex_m._step(firm_high, 0.010, None, 0.025) == 0.0
        ex_m._hold_low = 0.0
        ex_m._gauge_try_hold = lambda *a, **k: firm_high
        _, out_stand = ex_m._gauge_try(0, [0.0, 0.0], 0.025, 0.010, prior_eye, np.eye(4))
        assert out_stand == pytest.approx(0.025)
        assert ex_m._hold_low == pytest.approx(0.02057 - 0.025)
        # Trim #2: noisy gauge spread returns None (try flank) instead of raising SheetMoved when overhead is still
        ex_m._is_constellation_active = lambda: True
        ex_m._constellation_overhead_vouches = lambda pts, since: True
        assert ex_m._overhead_still_for_hold([0.0, 0.0]) is True
        # Trim #4: _prewarm_camera opens wrist camera safely in background and hands it to take_camera()
        import time
        from types import SimpleNamespace

        opened = []
        ex_m._cam = None
        ex_m._sensing = SimpleNamespace(wrist="real")
        ex_m.wrist_camera = lambda serial: opened.append(serial) or "fake_cam"
        ex_m._prewarm_camera()
        deadline = time.monotonic() + 2.0
        while ex_m._cam is None and time.monotonic() < deadline:
            time.sleep(0.01)
        assert ex_m.take_camera() == "fake_cam" and opened == [""]
        assert ex.stack["page"]["heading_step_deg"] == pytest.approx(45.0)
        assert ex.stack["page"]["heading_lean_rad"] == pytest.approx(0.0)
        assert ex.stack["page"]["constellation"]["peel_sigma_gate"] == pytest.approx(8.0)
        assert ex.stack["page"]["locate"]["cameras"] == []
        # 4.24 sigma paired forearm twist passes under balanced/fast peel_sigma_gate=8.0, while 9.5 sigma still gates
        from types import SimpleNamespace

        fake_warp = SimpleNamespace(peel_flags={417: 4.24, 421: 4.24})
        fake_tracker = SimpleNamespace(
            profile=SimpleNamespace(peel_sigma_gate=4.0, peel_extreme_sigma_gate=24.0),
            active_marker_ids=lambda: [416, 417, 420, 421],
        )
        got, why = ex._evaluate_constellation_peel(fake_tracker, fake_warp)
        assert got is fake_warp and why == ""
        peeled_warp = SimpleNamespace(peel_flags={417: 9.5, 421: 9.5})
        got2, why2 = ex._evaluate_constellation_peel(fake_tracker, peeled_warp)
        assert got2 is None and "peel gate" in why2
        assert active["ops"][0]["speed_m_s"] == pytest.approx(0.006)
        ex._hold_low, ex._start, ex._patches = 0.002, None, {}
        ex._skin_near = lambda *a, **k: None
        ex._skin_over = lambda *a, **k: None
        assert ex._hold_start(np.eye(4), [0.0, 0.0], 0.010, True, 1) == pytest.approx(0.013)
        raise RuntimeError("boom")
    assert (ex.stack is stack and ex.motion is motion and orig_step == ex.HOLD_STEP_M
            and orig_tilt == ex.SKIN_TILT_RAD and orig_moved == ex.MOVED_RAD
            and orig_height == ex.HOLD_HEIGHT_M and orig_spread == ex.MOVED_SPREAD_M
            and orig_rise == ex.WATCH_RISE_M)


def test_pace_min_stiffness_floors_non_needle_at_10_and_leaves_needle_unchanged():
    """Balanced/fast pace floors curved `min_stiffness` at 10.0 for all-non-needle programs only, preserving
    higher explicit floors and leaving needle/mixed/strict runs untouched."""
    from tatbot_session import pace

    base_stack = {"page": {"surface": {}, "track": {}, "height": {}}}
    base_motion = {"tip_speed": {}, "corners": {}, "approach": {}, "touch": {}, "draw": {"fly": {}}, "pen": {"press": {}}}

    for pen_mode in ("press", "hover"):
        prog = {"resources": [{"id": "r1", "pen_mode": pen_mode}], "ops": []}
        for mode in ("balanced", "fast"):
            st, _, _, _ = pace.apply(base_stack, base_motion, prog, mode)
            assert st["page"]["surface"]["min_stiffness"] == pytest.approx(10.0)
        # Higher explicit floor is preserved.
        high_stack = {"page": {"surface": {"min_stiffness": 250.0}, "track": {}, "height": {}}}
        st_hi, _, _, _ = pace.apply(high_stack, base_motion, prog, "balanced")
        assert st_hi["page"]["surface"]["min_stiffness"] == pytest.approx(250.0)
        # Strict / None leaves stack untouched.
        st_strict, _, _, _ = pace.apply(base_stack, base_motion, prog, "strict")
        assert "min_stiffness" not in st_strict["page"]["surface"]
        st_none, _, _, _ = pace.apply(base_stack, base_motion, prog, None)
        assert "min_stiffness" not in st_none["page"]["surface"]

    # Needle-only and mixed needle+marker runs stay untouched (min_stiffness not floored).
    for resources in (
        [{"id": "n1", "pen_mode": "ride"}],
        [{"id": "m1", "pen_mode": "press"}, {"id": "n1", "pen_mode": "ride"}],
    ):
        prog = {"resources": resources, "ops": []}
        for mode in ("balanced", "fast"):
            st, _, _, _ = pace.apply(base_stack, base_motion, prog, mode)
            assert "min_stiffness" not in st["page"]["surface"]


def test_pace_uses_authoritative_pen_mode_over_stale_nested_pen_mode():
    """Authoritative top-level `pen_mode='ride'` wins over stale nested `pen={'mode': 'hover'}` on a validated
    program, keeping needle `min_stiffness` and stroke speeds untouched, while legacy dicts without `pen_mode` still
    fall back to nested `pen.mode`."""
    import json
    from pathlib import Path

    from tatbot_contracts.ros_program import validate_for_execution
    from tatbot_session import pace

    repo = Path(__file__).resolve().parents[3]
    program = json.loads((repo / "config/sim2/designs/triskele-50mm-cut.json").read_text())
    program["draw_pace"] = "balanced"
    assert program["resources"][0]["pen_mode"] == "ride"
    program["resources"][0]["pen"] = {"mode": "hover"}
    validate_for_execution(program)

    for mode in ("balanced", "fast", "strict"):
        st_empty, _, pr_out, _ = pace.apply({}, {}, program, mode)
        assert "min_stiffness" not in st_empty.get("page", {}).get("surface", {})
        assert pr_out == program
        st_explicit, _, _, _ = pace.apply({"page": {"surface": {"min_stiffness": 1000.0}}}, {}, program, mode)
        assert st_explicit["page"]["surface"]["min_stiffness"] == pytest.approx(1000.0)

    # Legacy shorthand resource dict omitting top-level `pen_mode` still resolves nested `pen.mode`.
    legacy = {"resources": [{"id": "m1", "pen": {"mode": "press"}}], "ops": []}
    for mode in ("balanced", "fast"):
        st_legacy, _, _, _ = pace.apply({}, {}, legacy, mode)
        assert st_legacy["page"]["surface"]["min_stiffness"] == pytest.approx(10.0)
    st_strict, _, _, _ = pace.apply({}, {}, legacy, "strict")
    assert "min_stiffness" not in st_strict.get("page", {}).get("surface", {})


def test_constellation_hover_skin_stays_prevents_bare_skin_loop_but_allows_real_leave(monkeypatch):
    """On a constellation bare-skin hover (<2 stickers in wrist view) with occluded overhead, wrist-gauge skin
    within stop bounds keeps the page; missing skin or an overhead-confirmed move past reach still retracts."""
    from types import SimpleNamespace

    from tatbot_session import curved

    corners = _make_scalp_constellation()
    ex = _nonlive_warp_executor(corners, None, corners)
    ex.stack["page"]["surface"] = {"mode": "fitted", "rigid": {"skin_stop_m": 0.0025, "skin_stop_under_m": 0.0025}}
    ex.stack["page"]["track"] = {"mode": "correct", "reach_m": 0.010, "reach_rad": 0.05}
    ex._corrects = lambda: True
    ex._unseen_since = lambda: 0.0
    ex.page_overhead = lambda: ex.overhead
    ex.surface = lambda: SimpleNamespace(base=ex.overhead)
    events = []
    ex.event = lambda kind, msg, op_id="": events.append((op_id, msg))
    op = {"id": "s0002"}
    prog = {"page": {"kind": "constellation"}}

    # 1) Bare-skin hover, overhead occluded, wrist gauge reads skin +0.5 mm -> stays
    ex._constellation_overhead_poses = lambda since: []
    ex.tracker = SimpleNamespace(skin=np.zeros((10, 3)))
    monkeypatch.setattr(curved, "skin_gap", lambda surf, pts: 0.0005)
    assert ex._constellation_hover_skin_stays(prog, op) is True
    assert any("bare skin" in m for _, m in events)

    # 2) Limb pulled out (no skin read) -> does NOT stay (will retract)
    ex.tracker = SimpleNamespace(skin=None)
    assert ex._constellation_hover_skin_stays(prog, op) is False

    # 3) Skin present locally, but overhead sees limb moved 25 mm past reach -> does NOT stay (will retract)
    shift = np.eye(4)
    shift[0, 3] = 0.025
    ex.tracker = SimpleNamespace(skin=np.zeros((10, 3)))
    ex._constellation_overhead_poses = lambda since: [(1.0, shift), (2.0, shift), (3.0, shift)]
    assert ex._constellation_hover_skin_stays(prog, op) is False


def test_set_constellation_requires_two_markers_to_open_filter_and_heading_caches_clearance(monkeypatch):
    """Tracker.set_constellation sets field.move_markers >= 2 so 1-marker readings never open the filter,
    and _search_heading caches pose_clearance_m across the (0.015, 0.0) passes."""
    from types import SimpleNamespace

    from tatbot_session import ready, track
    from tatbot_session.executor import ArmExecutor
    from tatbot_session.page_filter import PageFilter

    tr = track.Tracker.__new__(track.Tracker)
    tr.field = PageFilter((0.0, 0.0), move_markers=1)
    tr.ex = None
    tr.set_constellation(ConstellationReference(_make_scalp_constellation()), profile="forearm_medium")
    assert tr.field.move_markers == 2

    # Regression: a 1-marker outlier muted by move_markers=2 leaves field.jump == 0
    # and must NOT trigger _held_off reacquire or a pointless _second_look; a 2-marker held outlier still does.
    ex_h = state.bare(ArmExecutor)
    ex_h.stack = {"page": {"track": {"stop_m": 0.012}}}
    ex_h._curved = lambda: True
    ex_h._jump_seen = 0.0
    ex_h.tracker = SimpleNamespace(field=tr.field)
    reacquires = []
    ex_h._reacquire = lambda prog, ledger, why, op_id: reacquires.append((op_id, why))
    # Seed filter so subsequent outlier is past gate
    tr.field.add(1.0, np.array([0.0, 0.0]), np.array([0.0, 0.0]), rms=0.0002, markers=3)
    tr.field.add(2.0, np.array([0.005, 0.0]), np.array([0.0, 0.0]), rms=0.0002, markers=3)
    # 1-marker outlier -> muted ("held" verdict, jump == 0.0) -> NO reacquire, NO second look
    assert tr.field.add(3.0, np.array([0.0, 0.0]), np.array([0.012, 0.0]), rms=0.0002, markers=1) == "held"
    assert tr.field.jump(0.0) == 0.0
    assert ex_h._held_off({}, {"id": "s0003"}, "held", None) is False
    assert reacquires == []
    # 2-marker outlier -> real held (jump > 0.0) -> triggers _held_off reacquire
    assert tr.field.add(4.0, np.array([0.0, 0.0]), np.array([0.012, 0.0]), rms=0.0002, markers=2) == "held"
    assert tr.field.jump(0.0) > 0.010
    assert ex_h._held_off({}, {"id": "s0003"}, "held", None) is True
    assert len(reacquires) == 1

    ex = state.bare(ArmExecutor)
    ex.arm = "xarm"
    ex._heading_deg = None
    ex._dip_heading = lambda: None
    ex._heading_lean = lambda: 0.35
    ex.kin = object()
    ex.stack = {"page": {"clear_m": [0.06, 0.08]}}
    ex.motion = {"approach": {"standoff_m": 0.015}}

    calls = 0

    class _CachedGuard:
        def pose_clearance_m(self, arm: str, q, *, check_tool: bool = False) -> float:
            nonlocal calls
            calls += 1
            return 0.005  # clears 0.0 but not 0.015

    ex.node = SimpleNamespace(base_from_world=lambda arm: None, guard=_CachedGuard())
    q_probe = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7])
    monkeypatch.setattr(ready, "pen_heading", lambda *a, pose_ok=None, **k: np.eye(4) if pose_ok(q_probe) else None)
    assert ex._search_heading(np.eye(4), np.zeros(7)) is not None
    assert calls == 1  # Pass 2 (0.0) reused Pass 1's cached clearance without re-querying coal


def test_read_moved_skips_surface_tilt_and_gap_watch_before_curved_field_is_fitted():
    """On a curved constellation page before any curved surface_field is fitted,
    _read_moved must not reject initial gauge holds against an unfitted flat WarpedSurface plane."""
    from types import SimpleNamespace

    from tatbot_session import curved

    corners = _make_scalp_constellation()
    ex = _nonlive_warp_executor(corners, _locked_lifted_warp(corners, 0.002), corners)
    ex.surface_field = None
    ex._curved = lambda: True
    ex._patches = {1: np.zeros((20, 3))}
    ex._settle = lambda: None
    ex._watch_pts = None
    ex.skin_tilt = lambda: np.zeros(2)
    ex._skin_tilted = lambda skin, read: "tilted 26.9 deg off the field"
    ex._skin_gap_moved = lambda gap, where: "5.1 mm under the field"
    read = {"touch": 1, "height_m": 0.010, "heights_m": [0.010, 0.010, 0.010], "spread_m": 0.0, "frames": 3}

    # No surface_field fitted yet -> does NOT compare against unfitted flat WarpedSurface
    assert ex._read_moved(read, None) == ""

    # A fitted non-WarpedSurface (e.g. from surface_source) still runs the watch when surface_field is None
    ex.surface = lambda: SimpleNamespace(base=ex.overhead)
    assert "tilted 26.9 deg" in ex._read_moved(read, None)

    # Once surface_field IS fitted -> tilt/gap watch runs normally even on a WarpedSurface
    ex.surface_field = SimpleNamespace()
    ex.surface = lambda: curved.WarpedSurface(SimpleNamespace(base=ex.overhead), ex._constellation_warp)
    assert "tilted 26.9 deg" in ex._read_moved(read, None)


def test_setup_constellation_page_afresh_waits_for_reference_overhead_lock_when_wait_enabled(tmp_path):
    """On mid-run afresh re-setup with live overhead and wait_for_entry_s > 0, _setup_constellation_page
    waits with waiting_sheet=True for a fresh reference lock instead of crashing on 1.2 s capture."""
    from pathlib import Path
    from types import SimpleNamespace

    from tatbot_session.executor_page import _PageMixin

    corners = _make_scalp_constellation()
    shifted = {mid: pts + np.array([0.02, -0.01, 0.0]) for mid, pts in corners.items()}
    calls = {"n": 0, "since": [], "waiting": []}
    applied = {}

    class _Clock:
        def __init__(self):
            self.t = 100.0

        def now(self):
            return self.t

        def sleep(self, dt):
            self.t += dt

    ex = state.bare(_PageMixin)
    ex.repo = Path(__file__).resolve().parents[3]
    ex.arm = "xarm"
    ex.run_dir = tmp_path
    ex.stack = {"page": {"source": "constellation", "constellation": {"wait_for_entry_s": 30.0}}}
    ex.clock = _Clock()
    ex.stopping = lambda: False
    ex.waiting_sheet = False
    ex.event = lambda *a, **k: None
    ex._drop_constellation_lock = lambda: None
    ex._constellation_fiducial_cfg = lambda: (set(corners), [0.01], 0.01)
    ex.node = SimpleNamespace(wait_constellation_overhead=lambda *a, **k: None)

    def fake_capture(_allowed, _edges, *, since=None, **_kw):
        calls["n"] += 1
        calls["since"].append(since)
        calls["waiting"].append(ex.waiting_sheet)
        if calls["n"] < 3:
            return {}
        if calls["n"] == 3:  # mid-air entry pose (50 mm away) must not lock before settling
            return {mid: pts + np.array([0.07, -0.01, 0.0]) for mid, pts in corners.items()}
        return shifted

    ex._capture_constellation_overhead = fake_capture
    ex._apply_constellation_page = lambda cam, ref, profile, sizes, **kw: applied.update(cam=cam, **kw)

    base_frame = np.eye(4, dtype=float)
    program = {"page": {"constellation": {
        "frame": base_frame.tolist(),
        "reference": ConstellationReference(corners).to_dict(),
        "profile": "forearm_medium",
    }}}
    ex._again = True
    ex._afresh = True
    ex._setup_constellation_page(program, touch=True, ledger=None)

    assert calls["n"] == 5
    assert all(s == 100.0 for s in calls["since"])
    assert calls["waiting"] == [False, True, True, True, True]
    assert ex.waiting_sheet is False
    assert applied["again"] is True
    np.testing.assert_allclose(applied["cam"][:3, 3], [0.02, -0.01, 0.0], atol=1e-4)



# --- a page is placed on a still sheet read by two stickers, and the arm goes only to one still there ----------------
def _sticker(cx: float, cy: float, cz: float, edge: float = 0.020) -> np.ndarray:
    h = 0.5 * edge
    return np.array([[cx - h, cy - h, cz], [cx + h, cy - h, cz], [cx + h, cy + h, cz], [cx - h, cy + h, cz]])


# a forearm's stickers as the overhead reads them at rest: two by the elbow 22 mm apart, one by the wrist
_FOREARM = {417: _sticker(0.440, 0.141, -0.039), 421: _sticker(0.441, 0.163, -0.036, 0.012),
            416: _sticker(0.420, -0.014, -0.068)}


def _exposure(t: float, ids, shift=(0.0, 0.0, 0.0)) -> tuple[float, OverheadObservation]:
    return t, OverheadObservation({m: _FOREARM[m] + np.asarray(shift, float) for m in ids})


def test_still_overhead_corners_take_two_stickers_read_still():
    """Neither the first exposure of a limb coming into view (one sticker, in mid-air), nor the exposures of it
    sliding into place, nor the one sticker a limb taken out of the work still shows, places a page: five exposures
    that all show the same two stickers, still, do. A sticker some of them show is left out."""
    from tatbot_session.constellation import still_overhead_corners

    wanted = {416, 417, 420, 421}
    entering = [_exposure(4.4, [417], (0.032, 0.044, 0.028)),
                _exposure(5.5, [417, 421], (0.012, -0.004, 0.002)), _exposure(5.8, [417, 421], (0.011, 0.001, 0.0)),
                _exposure(6.4, [417, 421], (0.008, 0.0, 0.0)), _exposure(7.0, [417, 421], (0.003, -0.002, 0.0)),
                _exposure(7.4, [417, 421], (0.009, 0.0, 0.0))]
    for upto in range(1, len(entering) + 1):
        assert still_overhead_corners(entering[:upto], wanted) == {}
    resting = [_exposure(8.0 + 0.2 * i, [416, 417, 421] if i == 2 else [417, 421], (0.0003 * (i % 2), 0.0, 0.0))
               for i in range(5)]
    assert still_overhead_corners(entering + resting[:4], wanted) == {}   # the fifth newest is still on its way in
    still = still_overhead_corners(entering + resting, wanted)
    assert sorted(still) == [417, 421]                                    # 416, read once of the five, is left out
    for m, corners in still.items():
        assert np.linalg.norm(corners.mean(axis=0) - _FOREARM[m].mean(axis=0)) < 0.0005
    # the elbow pair in four, the wrist's sticker and one of the pair in the fifth: no two stickers in all five
    flicker = resting[:4] + [_exposure(8.8, [416, 417])]
    assert still_overhead_corners(flicker, wanted) == {}
    assert sorted(still_overhead_corners(flicker + [_exposure(9.0 + 0.2 * i, [417, 421]) for i in range(5)],
                                         wanted)) == [417, 421]
    # a limb taken out: one sticker a quarter metre off in exposure after exposure, two of them in one
    lap = [_exposure(34.6 + 0.2 * i, [416, 417] if i == 9 else [417], (-0.130, 0.191, -0.274)) for i in range(11)]
    assert still_overhead_corners(lap, wanted) == {}
    assert sorted(still_overhead_corners(lap, {417}, need=1)) == [417]     # a page of one sticker is placed by it
    # one sticker moved 3 mm within the five: not still
    twitch = [_exposure(50.0 + 0.2 * i, [417, 421]) for i in range(4)] + [
        (50.8, OverheadObservation({417: _FOREARM[417], 421: _FOREARM[421] + [0.003, 0.0, 0.0]}))]
    assert still_overhead_corners(twitch, wanted) == {}
    assert sorted(still_overhead_corners(twitch, wanted, tol_m=0.004)) == [417, 421]


# the forearm's elbow pair calibrated, its wrist sticker and one more beside it not
_CAL_PAIR = {417, 421}
_UNCAL = {416: _FOREARM[416], 420: _sticker(0.405, 0.020, -0.060)}


def _cal_exposure(t: float, ids, jitter: dict[int, float] | None = None) -> tuple[float, OverheadObservation]:
    stickers = {**_FOREARM, **_UNCAL}
    return t, OverheadObservation({m: stickers[m] + [(jitter or {}).get(m, 0.0), 0.0, 0.0] for m in ids})


def test_still_overhead_corners_read_a_reference_by_its_calibrated_pair():
    """A reference holding its overhead bias for two stickers is read by exposures showing both: a partial sighting
    of one of them with an uncalibrated sticker neither drops the other nor dates the reading, one showing only
    uncalibrated stickers is not read, and an uncalibrated sticker straying is left out where a calibrated one
    straying is a sheet moving. One calibrated sticker reads the sheet only while none of the pair is in view."""
    from tatbot_session.constellation import still_overhead_corners

    wanted, full = {416, 417, 420, 421}, [416, 417, 421]
    forming = [_cal_exposure(float(t), full) for t in (1, 2, 3, 4)] + [_cal_exposure(4.5, [416, 417])]
    assert still_overhead_corners(forming, wanted, calibrated=_CAL_PAIR) == {}      # the pair is still coming in
    still = still_overhead_corners(forming + [_cal_exposure(5.0, full)], wanted, calibrated=_CAL_PAIR)
    assert sorted(still) == [416, 417, 421]                     # 421 kept, the uncalibrated 416 comes with the pair
    for m, corners in still.items():
        np.testing.assert_allclose(corners, {**_FOREARM, **_UNCAL}[m], atol=1e-12)
    blind = forming[:4] + [_cal_exposure(4.5, [416, 420]), _cal_exposure(5.0, full)]
    assert sorted(still_overhead_corners(blind, wanted, calibrated=_CAL_PAIR)) == [416, 417, 421]
    # an uncalibrated sticker 3 mm off in one of the five is left out; a calibrated one is a sheet moving
    jitter = [_cal_exposure(float(t), full, {416: 0.003} if t == 3 else None) for t in range(1, 6)]
    assert sorted(still_overhead_corners(jitter, wanted, calibrated=_CAL_PAIR)) == [417, 421]
    moving = [_cal_exposure(float(t), full, {421: 0.003} if t == 3 else None) for t in range(1, 6)]
    assert still_overhead_corners(moving, wanted, calibrated=_CAL_PAIR) == {}
    three = [_cal_exposure(float(t), [416, 417, 420, 421], {420: 0.003} if t == 3 else None) for t in range(1, 6)]
    assert still_overhead_corners(three, wanted, calibrated={417, 420, 421}) == {}
    # no calibrated pair in view: one calibrated sticker with an uncalibrated one reads it, uncalibrated ones never
    lone = [_cal_exposure(float(t), [416, 417]) for t in range(1, 6)]
    assert sorted(still_overhead_corners(lone, wanted, calibrated=_CAL_PAIR)) == [416, 417]
    assert sorted(still_overhead_corners(lone, wanted, calibrated={417})) == [416, 417]
    assert sorted(still_overhead_corners(lone + [_cal_exposure(6.0, [416, 420])], wanted,
                                         calibrated=_CAL_PAIR)) == [416, 417]   # not read, so not a newer reading
    assert still_overhead_corners(lone[1:] + [_cal_exposure(6.0, full)], wanted, calibrated=_CAL_PAIR) == {}
    uncal = [_cal_exposure(float(t), [416, 420]) for t in range(1, 6)]
    assert still_overhead_corners(uncal, wanted, calibrated=_CAL_PAIR) == {}
    swapping = [_cal_exposure(float(t), [416, 420, 417 if t % 2 else 421]) for t in range(1, 6)]
    assert still_overhead_corners(swapping, wanted, calibrated=_CAL_PAIR) == {}


def _lock_on(frames, bias_ids=_CAL_PAIR):
    """`_try_reference_overhead_lock` of the forearm's reference (overhead bias held for `bias_ids`) on a node that
    keeps `frames`, its clock running while it waits for a still read."""
    from types import SimpleNamespace

    from tatbot_session.executor import ArmExecutor

    stickers = {**_FOREARM, **_UNCAL}
    ref = ConstellationReference(stickers, {m: np.zeros((4, 3)) for m in bias_ids})
    clock = SimpleNamespace(t=10.0)
    clock.now = lambda: clock.t
    clock.sleep = lambda s: setattr(clock, "t", clock.t + s)
    ex = state.bare(ArmExecutor)
    ex.clock, ex.stopping = clock, lambda: False
    ex.node = SimpleNamespace(measured_constellations=lambda *_: frames)
    ex._fresh_constellation_obs = lambda _since: list(frames)
    return ex._try_reference_overhead_lock(ref, set(stickers), [0.020]), ex


def test_reference_lock_is_read_by_its_calibrated_pair_through_partial_and_jittering_sightings():
    """The set-up's still read: a partial sighting of one calibrated sticker neither shrinks the lock nor locks a
    pair still coming into view, one of uncalibrated stickers only cannot refuse a still calibrated pair, nor can an
    uncalibrated sticker's jitter; one calibrated sticker with an uncalibrated one locks while the pair is out of
    view, uncalibrated stickers alone never do."""
    full = [416, 417, 421]
    first = [_cal_exposure(float(t), full) for t in (1, 2, 3, 4)]
    aligned, ex = _lock_on(first + [_cal_exposure(4.5, [416, 417])])
    assert aligned is None                                                    # no partial sighting dates a lock
    aligned, ex = _lock_on(first + [_cal_exposure(4.5, [416, 417]), _cal_exposure(5.0, full)])
    assert aligned is not None and sorted(ex._constellation_setup_seen) == [416, 417, 421]
    np.testing.assert_allclose(aligned[0], np.eye(3), atol=1e-9)
    np.testing.assert_allclose(aligned[1], np.zeros(3), atol=1e-9)
    aligned, ex = _lock_on(first + [_cal_exposure(4.5, [416, 420]), _cal_exposure(5.0, full)])
    assert aligned is not None and sorted(ex._constellation_setup_seen) == [416, 417, 421]
    aligned, ex = _lock_on([_cal_exposure(float(t), full, {416: 0.003} if t == 3 else None) for t in range(1, 6)])
    assert aligned is not None and sorted(ex._constellation_setup_seen) == [417, 421]
    aligned, ex = _lock_on([_cal_exposure(float(t), [416, 417]) for t in range(1, 6)])
    assert aligned is not None and sorted(ex._constellation_setup_seen) == [416, 417]
    np.testing.assert_allclose(aligned[1], np.zeros(3), atol=1e-9)
    assert _lock_on([_cal_exposure(float(t), [416, 420]) for t in range(1, 6)])[0] is None


def test_align_reference_to_overhead_asks_two_stickers_of_a_reference_that_holds_them():
    from tatbot_session.constellation import align_reference_to_overhead, overhead_markers

    corners = _make_scalp_constellation()
    ref = ConstellationReference(corners)
    one, two = {414: corners[414]}, {414: corners[414], 415: corners[415]}
    assert align_reference_to_overhead(ref, one) is not None               # whoever asks for one still has it
    assert align_reference_to_overhead(ref, one, min_markers=2) is None
    assert align_reference_to_overhead(ref, two, min_markers=2) is not None
    lone = ConstellationReference({414: corners[414]})
    assert align_reference_to_overhead(lone, one, min_markers=2) is not None   # a reference of one sticker
    by_one = ConstellationReference(corners, {414: np.zeros((4, 3))})          # the overhead places it by 414 alone
    assert overhead_markers(by_one) == [414] and overhead_markers(ref) == [414, 415, 444, 445]
    assert align_reference_to_overhead(by_one, two, min_markers=2) is not None


class _RunningClock:
    def __init__(self, t: float):
        self.t = t

    def now(self) -> float:
        return self.t

    def sleep(self, dt: float) -> None:
        self.t += dt


def test_setup_locks_the_reference_where_the_limb_comes_to_rest(tmp_path):
    """A limb comes into the overhead's view while the set-up waits for it: its first exposure shows one sticker
    28 mm over and 55 mm from where it comes to rest, the next ones the limb sliding into place. The page is laid
    on none of those, and on its two stickers once five exposures have them still."""
    from pathlib import Path
    from types import SimpleNamespace

    from tatbot_session.executor_page import _PageMixin

    corners = _make_scalp_constellation()
    rest = np.array([0.020, -0.010, 0.0])

    def seen(t, ids, shift):
        return t, OverheadObservation({m: corners[m] + rest + np.asarray(shift, float) for m in ids})

    frames = [seen(104.4, [414], (0.032, 0.044, 0.028)),
              *[seen(105.5 + 0.3 * i, [414, 415], (0.012 - 0.002 * i, 0.003 * (i % 2), 0.0)) for i in range(5)],
              *[seen(108.0 + 0.2 * i, [414, 415], (0.0002 * (i % 2), 0.0, 0.0)) for i in range(40)]]
    clock, events, applied, waiting = _RunningClock(100.0), [], {}, []

    def history(arm, since):
        waiting.append(ex.waiting_sheet)
        return [(t, obs) for t, obs in frames if since < t <= clock.t]

    ex = state.bare(_PageMixin)
    ex.repo = Path(__file__).resolve().parents[3]
    ex.arm, ex.run_dir, ex.clock = "xarm", tmp_path, clock
    ex.stack = {"page": {"source": "constellation", "constellation": {"wait_for_entry_s": 30.0}}}
    ex.stopping = lambda: False
    ex.waiting_sheet = False
    ex.event = lambda kind, text: events.append(text)
    ex._drop_constellation_lock = lambda: None
    ex._constellation_fiducial_cfg = lambda: (set(corners), [0.01], 0.01)
    ex._capture_constellation_overhead = lambda *a, **k: pytest.fail("a node that keeps its exposures is read by them")
    ex.node = SimpleNamespace(wait_constellation_overhead=lambda *a, **k: None, measured_constellations=history)
    ex._apply_constellation_page = lambda cam, ref, profile, sizes, **kw: applied.update(cam=cam, at=clock.t, **kw)
    program = {"page": {"constellation": {"frame": np.eye(4).tolist(), "profile": "forearm_medium",
                                          "reference": ConstellationReference(corners).to_dict()}}}
    ex._setup_constellation_page(program, touch=True, ledger=None)

    assert 108.8 <= applied["at"] < 110.0                     # its fifth exposure at rest, not its first in the air
    np.testing.assert_allclose(applied["cam"][:3, 3], rest, atol=3e-4)
    np.testing.assert_allclose(applied["cam"][:3, :3], np.eye(3), atol=1e-6)
    assert any("searching for fiducials" in text for text in events) and True in waiting and ex.waiting_sheet is False

    # a limb that never shows two of its stickers is waited for, then refused, and the wait says what is read
    frames[:] = [seen(100.0 + 0.2 * i, [414], (-0.130, 0.191, -0.274)) for i in range(400)]
    clock.t, applied["at"] = 100.0, None
    events.clear()
    with pytest.raises(RuntimeError, match="could not lock configured reference markers"):
        ex._setup_constellation_page(program, touch=True, ledger=None)
    assert applied["at"] is None
    assert any("the overhead reads [414], and the page is placed on two lying still" in text for text in events)


def test_a_goals_first_setup_moves_nothing_before_it_reads_the_overhead_with_the_arm_away_from_rest(tmp_path):
    """A goal's first set-up (no again, no afresh) with no page camera and the arm away from rest asks for no motion
    before it reads the overhead: clear_view would lift by a page height it does not have (no camera: no lift, no
    page-floor check) and then swing to rest, a pen that may be in the skin with it. It reads the overhead where the
    arm stands, and a view without the stickers refuses the set-up with nothing moved."""
    from pathlib import Path
    from types import SimpleNamespace

    from tatbot_session.executor import ArmExecutor

    corners = _make_scalp_constellation()
    clock, order, applied = _RunningClock(100.0), [], {}
    rest = np.zeros(7)
    away = rest + np.array([0.6, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])   # a resume after a cancelled draw: where it stopped
    seen = {"ids": [414]}   # the wrist hides all but one sticker

    def history(arm, since):
        order.append("read")
        return [(t, OverheadObservation({i: corners[i] for i in seen["ids"]})) for t in np.arange(100.0, clock.t, 0.2)
                if since < t <= clock.t]

    def moved(what):
        return lambda *a, **k: order.append(what)

    ex = state.bare(ArmExecutor)
    ex.repo = Path(__file__).resolve().parents[3]
    ex.arm, ex.run_dir, ex.clock, ex.camera = "xarm", tmp_path, clock, None
    ex.stack = {"page": {"source": "constellation", "constellation": {"wait_for_entry_s": 3.0}}}
    ex.stopping = lambda: False
    ex.waiting_sheet = False
    ex.event = lambda kind, text: order.append(text)
    ex.io = SimpleNamespace(measured=lambda *a, **k: away.copy(), write=moved("write"))
    ex.kin = SimpleNamespace(revolute=np.arange(7))
    ex.motion = {"approach": {"standoff_m": 0.006}}
    ex._rest = lambda: rest.copy()
    for name in ("lift_off", "lift", "snag_guard", "move", "_land_now"):   # the real clear_view's motion requests
        setattr(ex, name, moved(name))
    ex._drop_constellation_lock = lambda: None
    ex._constellation_fiducial_cfg = lambda: (set(corners), [0.01], 0.01)
    ex._capture_constellation_overhead = lambda *a, **k: pytest.fail("a node that keeps its exposures is read by them")
    ex.node = SimpleNamespace(wait_constellation_overhead=lambda *a, **k: None, measured_constellations=history)
    ex._apply_constellation_page = lambda cam, ref, profile, sizes, **kw: applied.update(cam=cam, at=clock.t, **kw)
    program = {"page": {"constellation": {"frame": np.eye(4).tolist(), "profile": "forearm_medium",
                                          "reference": ConstellationReference(corners).to_dict()}}}

    with pytest.raises(RuntimeError, match="could not lock configured reference markers"):
        ex._setup_constellation_page(program, touch=False, ledger=object())
    assert order[0] == "read" and "read" in order and not applied
    assert not {"write", "lift_off", "lift", "snag_guard", "move", "_land_now"} & set(order)
    assert any("could not lock reference markers" in text for text in order if text != "read")

    # the stickers in view: the page locks where the arm stands, still with nothing moved
    seen["ids"], clock.t = sorted(corners), 200.0
    order.clear()
    ex._setup_constellation_page(program, touch=False, ledger=object())
    assert not {"write", "lift_off", "lift", "snag_guard", "move", "_land_now"} & set(order) and order[0] == "read"
    assert applied["again"] is False
    np.testing.assert_allclose(applied["cam"], np.eye(4), atol=1e-6)


def _watched_setup(track: dict, frames: list, clock: _RunningClock):
    """An executor's page and tracking halves inside a draw's watched set-up, the overhead's exposures `frames`."""
    from types import SimpleNamespace

    from tatbot_session.executor_page import _PageMixin
    from tatbot_session.executor_track import _TrackMixin

    ex = state.bare(type("_WatchedSetup", (_PageMixin, _TrackMixin), {}))
    ex.arm, ex.clock = "xarm", clock
    ex.stack = {"page": {"source": "constellation", "track": track}}
    ex.node = SimpleNamespace(
        measured_constellations=lambda arm, since: [(t, obs) for t, obs in frames if since < t <= clock.t])
    ex._stands_clear = lambda: True
    ex._watching = True
    return ex


def test_stickers_left_reads_a_sheet_gone_or_moved_since_the_setup_read_it():
    seen = {m: _FOREARM[m] for m in (417, 421)}
    frames = [_exposure(100.0 + 0.2 * i, [417, 421]) for i in range(80)]          # at rest until 116 s
    clock = _RunningClock(116.0)
    ex = _watched_setup({"stop_m": 0.005, "away": {"retreat_s": 4.0}}, frames, clock)
    assert ex._stickers_left(seen) == ""
    clock.t = 129.0   # taken out at 116 s: nothing for 13 s when the arm is about to go
    assert ex._stickers_left(seen) == "the overhead has read no two of the sheet's stickers [417, 421] for 4 s"
    ex._stands_clear = lambda: False
    assert ex._stickers_left(seen) == ""                                          # an arm over the page hides them
    ex._stands_clear = lambda: True
    ex.stack["page"]["track"]["away"] = {}
    assert ex._stickers_left(seen) == ""                                          # no away handling configured
    # the one sticker a limb at its owner's side still shows: no page there, and that sticker far from its reading
    frames += [_exposure(125.0 + 0.2 * i, [417], (-0.130, 0.191, -0.274)) for i in range(20)]
    assert ex._stickers_left(seen) == "the overhead reads the sheet 358.4 mm from where the set-up read it"
    ex.stack["page"]["track"]["away"] = {"retreat_s": 4.0}
    assert "has read no two" in ex._stickers_left(seen)
    # the page's other stickers count as the page read, and are held against nothing: 421 hidden, 416 shown
    frames[:] = [_exposure(100.0 + 0.2 * i, [416, 417] if i >= 40 else [417, 421]) for i in range(145)]
    assert "has read no two" in ex._stickers_left(seen)
    assert ex._stickers_left(seen, page_ids=[416, 417, 420, 421]) == ""

    moved = [_exposure(100.0 + 0.2 * i, [417, 421], (0.0, 0.007, 0.0) if i >= 78 else (0.0, 0.0, 0.0))
             for i in range(80)]
    ex = _watched_setup({"stop_m": 0.005, "away": {"retreat_s": 4.0}}, moved, _RunningClock(116.0))
    assert ex._stickers_left(seen) == "the overhead reads the sheet 7.0 mm from where the set-up read it"
    ex.stack["page"]["track"]["stop_m"] = 0.025                                   # a pace that follows that far
    assert ex._stickers_left(seen) == ""
    moved[-1] = _exposure(115.8, [417, 421])                                      # one exposure off, the next back
    ex.stack["page"]["track"]["stop_m"] = 0.005
    assert ex._stickers_left(seen) == ""
    ex.node = object()                                                            # a port that keeps no exposures
    assert ex._stickers_left(seen) == ""


def _retired_setup(exposures):
    """A just-retired overhead history. Planning the next wrist view takes no clock time."""
    clock = _RunningClock(100.0)
    seen = {m: _FOREARM[m] for m in (417, 421)}
    frames = [_exposure(clock.t, seen), *exposures]
    ex = _watched_setup({"stop_m": 0.005, "away": {"retreat_s": 4.0}}, frames, clock)
    retired = -math.inf

    def retire():
        nonlocal retired
        retired = clock.now()

    ex.node.retire_constellation = retire
    ex.node.first_constellation_after_retirement = lambda: next(
        (t for t, _ in frames if retired < t <= clock.now()), math.inf)
    ex.stopping = lambda: False
    ex._plan_constellation_view_targets = lambda *args, **kwargs: [("center", np.zeros(7))]
    ex._retire_markers()
    return ex, seen


def test_stickers_left_waits_for_a_fresh_pair_after_retirement():
    ex, seen = _retired_setup([_exposure(100.5, [417]), _exposure(101.0, [417, 421])])
    assert ex._stickers_left(seen) == ""
    assert 101.0 <= ex.clock.now() < 101.2


@pytest.mark.parametrize("ids", [[], [417], [417, 416]])  # silent, one sticker, unrelated second sticker
@pytest.mark.parametrize("planned_s", [0.0, 2.5, 5.0])
def test_scan_stays_clear_for_a_blind_window_after_retirement(ids, planned_s):
    from tatbot_session.executor_common import SheetMoved

    ex, seen = _retired_setup([_exposure(100.0 + t, ids) for t in range(1, 6)] if ids else [])
    ex.clock.sleep(planned_s)
    with pytest.raises(SheetMoved, match="has read no two.*for 4 s"):
        ex._scan_targets(np.eye(4), {}, seen)
    assert ex.clock.now() == pytest.approx(100.0 + max(4.0, planned_s))


def test_blind_window_ends_on_the_session_clock_tick():
    from tatbot_session.executor_common import SheetMoved

    ex, seen = _retired_setup([])
    ex.clock.t = 124.040
    ex._retire_markers()
    ex.clock.t = 128.040
    ex.clock.sleep = lambda dt: pytest.fail(f"the clock cannot advance by {dt} seconds")
    with pytest.raises(SheetMoved, match="has read no two.*for 4 s"):
        ex._scan_targets(np.eye(4), {}, seen)


def test_a_single_setup_sticker_cannot_vouch_for_the_page_after_retirement():
    from tatbot_session.executor_common import SheetMoved

    ex, seen = _retired_setup([_exposure(100.0 + t, [417]) for t in range(1, 5)])
    with pytest.raises(SheetMoved, match="has read no two.*for 4 s"):
        ex._scan_targets(np.eye(4), {}, {417: seen[417]})
    assert ex.clock.now() == pytest.approx(104.0)


@pytest.mark.parametrize("weight, left", [(0.1, False), (0.0, True)])
def test_a_sticker_only_the_curved_model_reads_vouches_for_the_page(weight, left):
    """The detector lost one end's sticker, the model reads it: the sheet is there, at any weight but none."""
    def exposure(t):
        at, obs = _exposure(t, [417, 421])
        return at, dataclasses.replace(obs, corners_base={417: obs.corners_base[417]},
                                       curved_base={421: obs.corners_base[421]})

    ex, seen = _retired_setup([exposure(100.0 + t) for t in range(1, 5)])
    ex.stack["page"]["track"]["curved_weight"] = weight
    assert bool(ex._stickers_left({m: seen[m] for m in (417, 421)})) is left


@pytest.mark.parametrize("ids", [[417], [417, 421]])
def test_ready_move_refuses_a_shift_during_the_first_exposure_window(ids):
    from tatbot_session.executor_common import SheetMoved

    ex, seen = _retired_setup([_exposure(101.0, ids, (0.007, 0, 0))])
    with pytest.raises(SheetMoved, match="7.0 mm from where the set-up read it"):
        ex._ready_guard(seen, ConstellationReference(seen))()
    assert 101.0 <= ex.clock.now() < 101.2


def test_stickers_left_cancels_while_waiting_after_retirement():
    from tatbot_session.executor_common import Cancelled

    ex, seen = _retired_setup([])
    ex.stopping = lambda: ex.clock.now() >= 100.5
    with pytest.raises(Cancelled):
        ex._stickers_left(seen)
    assert ex.clock.now() < 101.0


def test_scan_apart_holds_the_wrist_views_against_the_overhead():
    ex = _watched_setup({}, [], _RunningClock(0.0))
    seen = {m: _FOREARM[m] for m in (417, 421)}
    still = ConstellationReference(seen, {417: np.full((4, 3), [-0.003, 0.0001, -0.0069]),
                                          421: np.full((4, 3), [-0.0003, -0.0009, -0.0053])})
    assert ex._scan_apart(still) == ""
    taken = ConstellationReference({417: seen[417]}, {417: np.full((4, 3), [-0.0016, -0.0986, 0.0737])})
    assert ex._scan_apart(taken) == ("the wrist's views put sticker [417] 123 mm from where the overhead read it as "
                                     "the set-up began")


def test_a_watched_scan_does_not_go_in_for_a_sheet_that_left_while_it_planned(tmp_path):
    """A forearm is taken out 16 s after the wait read it still, while the wrist views are planned (29 s). The arm
    is not sent in for them. Unwatched (a page touch), the scan goes as it did."""
    from types import SimpleNamespace

    from tatbot_session.executor_common import SheetMoved

    seed = {m: _FOREARM[m] for m in (417, 421)}
    frames = [_exposure(100.0 + 0.2 * i, [417, 421]) for i in range(80)]          # read until 116 s
    clock, moves = _RunningClock(100.0), []
    ex = _watched_setup({"stop_m": 0.005, "away": {"retreat_s": 4.0}}, frames, clock)
    ex._constellation_wrist_active = lambda: True
    ex._ensure_constellation_camera = lambda: object()

    def plan(cam, cfg, max_views=3):
        clock.sleep(29.0)
        return [("center", np.zeros(7))]

    ex._plan_constellation_view_targets = plan
    events = []
    ex.event = lambda kind, text: events.append(text)
    ex.move = lambda make, phase, what, ledger=None: moves.append(what)
    ex._transit = lambda a, b, c=0.0: None
    ex.io = SimpleNamespace(measured=lambda: np.zeros(7), seed=lambda: np.zeros(7))
    ex._capture_constellation_view = lambda cam_dev, q, allowed, frames_n: ([], [])
    scan = (np.eye(4), seed, set(seed), [0.012, 0.020], 0.012, {"settle_s": 0.0}, None)
    with pytest.raises(SheetMoved, match="has read no two of the sheet's stickers"):
        ex._scan_constellation_views(*scan)
    assert moves == []
    clock.t, ex._watching = 100.0, False
    ref, _ = ex._scan_constellation_views(*scan)
    assert moves == ["constellation view 0 (center)"] and ref.marker_ids() == [417, 421]
    assert events[-1] == "scan wrist-supported=[] overhead-only=[417, 421]"


def test_a_watched_scan_stops_when_its_views_and_the_overhead_read_two_sheets(tmp_path):
    """The limb leaves as the arm goes in: the wrist's views find one of its stickers 123 mm from where the overhead
    read it, tilted. That is no page: the set-up stops as a move stops it."""
    from types import SimpleNamespace

    from tatbot_session.executor_common import SheetMoved

    seed = {m: _FOREARM[m] for m in (417, 421)}
    frames = [_exposure(100.0 + 0.2 * i, [417, 421]) for i in range(400)]
    ex = _watched_setup({"stop_m": 0.005, "away": {"retreat_s": 4.0}}, frames, _RunningClock(110.0))
    ex._constellation_wrist_active = lambda: True
    ex._ensure_constellation_camera = lambda: object()
    ex._plan_constellation_view_targets = lambda cam, cfg, max_views=3: [("center", np.zeros(7))]
    ex.move = lambda make, phase, what, ledger=None: None
    ex._transit = lambda a, b, c=0.0: None
    ex.io = SimpleNamespace(measured=lambda: np.zeros(7), seed=lambda: np.zeros(7))
    ex.event = lambda kind, text: None
    tilt = Rotation.from_euler("x", 64.0, degrees=True).as_matrix()
    centre = seed[417].mean(axis=0)
    withdrawn = (seed[417] - centre) @ tilt.T + centre + [0.0016, 0.0986, -0.0737]
    intr = _make_intrinsics()
    t_wrist = _make_cam_pose((0.472, 0.199, 0.134), tuple(withdrawn.mean(axis=0)))
    view = WristObservation("wrist_1", t_wrist, intr, {417: project_points(withdrawn, t_wrist, intr)})
    ex._capture_constellation_view = lambda cam_dev, q, allowed, frames_n: ([view], [{417: withdrawn}])
    scan = (np.eye(4), seed, set(seed), [0.012, 0.020], 0.012, {"settle_s": 0.0}, None)
    with pytest.raises(SheetMoved, match=r"the wrist's views put sticker \[417\] 12\d mm from where the overhead"):
        ex._scan_constellation_views(*scan)
    ex._capture_constellation_view = lambda cam_dev, q, allowed, frames_n: (
        [WristObservation("wrist_1", t_wrist, intr, {m: project_points(c, t_wrist, intr) for m, c in seed.items()})],
        [seed])
    ref, _ = ex._scan_constellation_views(*scan)                                 # the same sheet in both: it stands
    assert ref.marker_ids() == [417, 421]


def test_a_scan_whose_views_read_only_another_sheets_sticker_keeps_the_overheads():
    """A silicone scalp's stickers sat in a row on its far flank (ros-draw run ad62, 2026-12-13): the first wrist view
    read none of the five the overhead had selected, the second read sticker 414 of something else on the table, and
    the page was set up on 414 alone. Views that read none of the overhead's stickers read another sheet: the
    overhead's place this one, as when no view can be reached. One overhead sticker is no page."""
    from types import SimpleNamespace

    seed = {m: _FOREARM[m] for m in (417, 421)}
    ex = _watched_setup({}, [], _RunningClock(0.0))
    ex._watching = False
    ex._constellation_wrist_active = lambda: True
    ex._ensure_constellation_camera = lambda: object()
    ex._plan_constellation_view_targets = lambda cam, cfg, max_views=3: [("center", np.zeros(7)), ("tilt-90", np.zeros(7))]
    ex._constellation_view_ok = lambda q_from, q_t, cam, clear: True
    ex.move = lambda make, phase, what, ledger=None: None
    ex._transit = lambda a, b, c=0.0: None
    ex.io = SimpleNamespace(measured=lambda: np.zeros(7), seed=lambda: np.zeros(7))
    events = []
    ex.event = lambda kind, text: events.append(text)
    stray = seed[417] + [0.30, 0.10, -0.02]
    intr = _make_intrinsics()
    t_wrist = _make_cam_pose((0.772, 0.299, 0.134), tuple(stray.mean(axis=0)))
    views = iter([([], []), ([WristObservation("wrist_1", t_wrist, intr, {414: project_points(stray, t_wrist, intr)})],
                             [{414: stray}])])
    ex._capture_constellation_view = lambda cam_dev, q, allowed, frames_n: next(views)
    scan = (np.eye(4), seed, set(seed) | {414}, [0.012, 0.020], 0.012, {"settle_s": 0.0}, None)
    ref, _ = ex._scan_constellation_views(*scan)
    assert ref.marker_ids() == [417, 421] and all(np.allclose(ref.corners_base[m], seed[m]) for m in seed)
    assert events[-2:] == ["scan: the wrist views read [414], none of the overhead's [417, 421]: another sheet's "
                           "stickers, left out", "scan wrist-supported=[] overhead-only=[417, 421]"]
    views = iter([([], []), ([WristObservation("wrist_1", t_wrist, intr, {414: project_points(stray, t_wrist, intr)})],
                             [{414: stray}])])
    with pytest.raises(RuntimeError, match=r"read \[414\], not the overhead's only marker \[417\]"):
        ex._scan_constellation_views(np.eye(4), {417: seed[417]}, *scan[2:])


_OVERHEAD_EYE = np.array([0.766, 0.217, 0.382])   # where the rig's registration put the overhead D555 on 2026-12-17


def _seen_at(centre, edge: float, angle_deg: float, eye=_OVERHEAD_EYE) -> np.ndarray:
    """A square sticker at `centre` whose face turns `angle_deg` from the overhead at `eye`, its corners in the order
    a camera reads them (they turn into the sticker)."""
    centre = np.asarray(centre, float)
    to = (eye - centre) / np.linalg.norm(eye - centre)
    side = np.cross(to, [0.0, 0.0, 1.0])
    side /= np.linalg.norm(side)
    face = Rotation.from_rotvec(np.radians(angle_deg) * side).apply(to)
    u = np.cross(face, [1.0, 0.0, 0.0] if abs(face[0]) < 0.9 else [0.0, 1.0, 0.0])
    u /= np.linalg.norm(u)
    v = np.cross(face, u)
    h = 0.5 * edge
    return np.array([centre - h * u + h * v, centre + h * u + h * v, centre + h * u - h * v, centre - h * u - h * v])


def _views_of(ids_by_view) -> list:
    """Wrist views that read `ids_by_view` (one set a view); only which stickers each read matters here."""
    intr = _make_intrinsics()
    return [WristObservation("wrist_1", np.eye(4), intr, {m: np.zeros((4, 2)) for m in ids}, pose_group=i)
            for i, ids in enumerate(ids_by_view)]


# The 2026-12-17 forearm set-up of ros-draw run 3f24, as the overhead stood to it: (centre m,
# edge m, the angle its face turned from the overhead, deg). The overhead read 197, 198 and 199, the wrist all eight.
_FOREARM_3F24 = {
    197: ((0.4610, 0.1091, 0.0095), 0.015, 36.8), 198: ((0.3411, -0.0203, 0.0006), 0.015, 59.4),
    199: ((0.4395, 0.1217, 0.0228), 0.015, 40.9), 270: ((0.4566, 0.0900, 0.0004), 0.009, 47.4),
    271: ((0.3754, -0.0137, -0.0083), 0.009, 57.7), 273: ((0.3613, -0.0210, -0.0008), 0.009, 48.9),
    274: ((0.4425, 0.0977, 0.0170), 0.009, 36.2), 300: ((0.3875, 0.0330, 0.0100), 0.020, 52.1),
}


def test_the_overhead_would_have_read_the_sticker_the_wrist_alone_read_on_the_forearm():
    """The mannequin forearm in sunlight, 2026-12-17: the wrist read the old marker ink between its two sticker
    patches as sticker 300. It would have stood 22 mrad to the overhead, which read 198 at 12 mrad and never 300, so it
    is no sticker. The 9 mm stickers only the wrist read stand smaller than any the overhead reads, and stay."""
    from tatbot_session.constellation import apparent_size, missed_by_overhead

    stickers = {m: _seen_at(c, e, a) for m, (c, e, a) in _FOREARM_3F24.items()}
    sizes = {m: e for m, (_, e, _) in _FOREARM_3F24.items()}
    read = {m: stickers[m] for m in (197, 198, 199)}
    ref = ConstellationReference(stickers)
    assert apparent_size(stickers[198], 0.015, _OVERHEAD_EYE) == pytest.approx(0.0124, abs=2e-4)
    assert apparent_size(stickers[300], 0.020, _OVERHEAD_EYE) == pytest.approx(0.0218, abs=2e-4)
    missed = missed_by_overhead(ref, read, sizes, _views_of([stickers, stickers]), _OVERHEAD_EYE, np.array([0, 0, 1.0]))
    assert list(missed) == [300]
    size, smallest, floor = missed[300]
    assert smallest == 198 and size == pytest.approx(0.0218, abs=2e-4) and floor == pytest.approx(0.0124, abs=2e-4)
    # Three minutes later one view read 300, its tilt unfixed (77 deg off the page): laid on the page, it stands as large.
    edge_on = {**stickers, 300: _seen_at(_FOREARM_3F24[300][0], 0.020, 85.0)}
    one_view = _views_of([edge_on, {m: c for m, c in edge_on.items() if m != 300}])
    page_normal = np.array([0.143, -0.225, 0.964])
    assert list(missed_by_overhead(ConstellationReference(edge_on), read, sizes, one_view, _OVERHEAD_EYE,
                                   page_normal)) == [300]
    # A sticker the overhead would read faced away from it: its back is all it shows, and it stays.
    away = {**stickers, 300: _seen_at(_FOREARM_3F24[300][0], 0.020, 100.0)}
    assert missed_by_overhead(ConstellationReference(away), read, sizes, _views_of([away, away]), _OVERHEAD_EYE,
                              page_normal) == {}
    # One the limb's record holds, the overhead read while it learnt the limb: a miss now leaves it in.
    assert missed_by_overhead(ref, read, sizes, _views_of([stickers, stickers]), _OVERHEAD_EYE, page_normal,
                              {"300": {"edge_m": 0.020, "seen": 6}}) == {}


def test_the_scalp_stickers_the_overhead_missed_stay():
    """The 2026-12-14 silicone scalp (ros-draw run 0d98): the overhead read its 12 mm stickers 420
    to 423 and 426, from 12 to 46 deg off their faces, and missed 425 at 66 deg and 424 edge-on. Both stand smaller
    to it than 1.5 times the smallest it read: real stickers on the far flank, kept."""
    from tatbot_session.constellation import missed_by_overhead

    toward = np.array([0.31, 0.09, 0.06]) - _OVERHEAD_EYE
    toward /= np.linalg.norm(toward)
    scalp = {420: (0.526, 0.0117, 45.6), 421: (0.508, 0.0116, 12.4), 422: (0.519, 0.0118, 35.4),
             423: (0.509, 0.0119, 16.2), 424: (0.580, 0.0119, 88.9), 425: (0.544, 0.0118, 65.9),
             426: (0.517, 0.0121, 35.4)}
    stickers = {m: _seen_at(_OVERHEAD_EYE + d * toward, e, a) for m, (d, e, a) in scalp.items()}
    sizes = {m: e for m, (_, e, _) in scalp.items()}
    read = {m: stickers[m] for m in (420, 421, 422, 423, 426)}
    assert missed_by_overhead(ConstellationReference(stickers), read, sizes, _views_of([stickers, stickers]),
                              _OVERHEAD_EYE, np.array([0, 0, 1.0])) == {}


def test_a_scan_leaves_out_a_sticker_the_overhead_would_have_read(tmp_path):
    """On an enrolled limb, the set-up's scan triangulates what two wrist views read and leaves out the sticker the
    overhead, looking at the page with the arm clear of it, would have read and did not; the 9 mm sticker only the
    wrist read stays. With no limb record, or no registration to say where the overhead stands, it keeps every
    sticker as before."""
    import json
    from types import SimpleNamespace

    stickers = {m: _seen_at(*_FOREARM_3F24[m]) for m in (197, 198, 274, 300)}
    ov_corners = {m: stickers[m] for m in (197, 198)}
    intr = _make_intrinsics()
    centre = (0.40, 0.04, 0.0)
    poses = [_make_cam_pose((0.40, 0.04, 0.24), centre), _make_cam_pose((0.45, 0.09, 0.22), centre)]
    views = [([WristObservation("wrist_1", t, intr, {m: project_points(c, t, intr) for m, c in stickers.items()})],
              [stickers]) for t in poses]
    reg = tmp_path / "arm-registration-xarm-current.json"
    world_from_base = np.eye(4)
    world_from_base[:3, 3] = -_OVERHEAD_EYE
    reg.write_text(json.dumps({"world_from_arm_base": world_from_base.tolist()}))

    record = {"stickers": {"197": {"edge_m": 0.015, "seen": 6}, "198": {"edge_m": 0.015, "seen": 5}}}

    def scan(registration, enrolled=record):
        ex = _watched_setup({}, [], _RunningClock(0.0))
        ex._watching = False
        if registration:
            ex.stack["registration"] = {"xarm": str(registration)}
        ex._constellation_wrist_active = lambda: True
        ex._ensure_constellation_camera = lambda: object()
        ex._plan_constellation_view_targets = lambda cam, cfg, max_views=3: [("center", np.zeros(7)),
                                                                              ("tilt-0", np.ones(7))]
        ex._constellation_view_ok = lambda q_from, q_t, cam, clear: True
        ex.move = lambda make, phase, what, ledger=None: None
        ex._transit = lambda a, b, c=0.0: None
        ex.io = SimpleNamespace(measured=lambda: np.zeros(7), seed=lambda: np.zeros(7))
        events = []
        ex.event = lambda kind, text: events.append(text)
        shown = iter(views)
        ex._capture_constellation_view = lambda cam_dev, q, allowed, frames_n: next(shown)
        ref, sizes = ex._scan_constellation_views(np.eye(4), ov_corners, set(range(100, 587)),
                                                  [0.009, 0.012, 0.015, 0.020], 0.012, {"settle_s": 0.0}, None,
                                                  enrolled=enrolled)
        return ref, sizes, events

    ref, sizes, events = scan(reg)
    assert ref.marker_ids() == [197, 198, 274] and 300 not in sizes
    assert events[-2:] == ["scan: the wrist alone read 300, 22 mrad to the overhead, which read 198 at 12 and not it: "
                           "no sticker, left out", "scan wrist-supported=[197, 198, 274] overhead-only=[]"]
    for kept in (scan(None), scan(reg, None)):
        assert kept[0].marker_ids() == [197, 198, 274, 300] and kept[1][300] == pytest.approx(0.020)


def test_align_lays_the_reference_the_same_by_whichever_stickers_are_shown():
    """A forearm lies 12 deg from where its reference was taken. Whichever of its stickers an exposure shows (one,
    the elbow's two 22 mm apart, the elbow's and the wrist's), the reference is laid the same and the page's centre
    lands in one place: one sticker's corners no longer give it a tilt, nor two close ones no turn."""
    from tatbot_session.constellation import align_reference_to_overhead

    ref = ConstellationReference({417: _sticker(0.457, 0.199, -0.046), 421: _sticker(0.459, 0.221, -0.046, 0.012),
                                  416: _sticker(0.389, 0.037, -0.046), 420: _sticker(0.411, 0.056, -0.046, 0.012)})
    page = np.array([0.428, 0.127, -0.046])                      # the page's centre, 78 mm from the elbow's stickers
    turn = Rotation.from_euler("z", 12.0, degrees=True).as_matrix()
    about, slide = ref.corners_base[417].mean(axis=0), np.array([0.020, -0.010, 0.004])
    now = {m: (c - about) @ turn.T + about + slide for m, c in ref.corners_base.items()}
    truth = (page - about) @ turn.T + about + slide
    for shown in ([417], [421], [417, 421], [416, 417], [416, 417, 421], [416, 417, 420, 421]):
        rot, trans = align_reference_to_overhead(ref, {m: now[m] for m in shown})
        assert np.linalg.norm(rot @ page + trans - truth) < 1e-6, shown
        assert np.degrees(Rotation.from_matrix(rot).magnitude()) == pytest.approx(12.0, abs=1e-4), shown

    # the overhead's depth across one 20 mm sticker, 1.5 mm up one edge and down the other: no tilt of the sheet
    edge_on = now[417] + np.array([[0.0, 0.0, 0.0015], [0.0, 0.0, 0.0015], [0.0, 0.0, -0.0015], [0.0, 0.0, -0.0015]])
    for seen in ({417: edge_on}, {417: edge_on, 421: now[421]}):
        rot, trans = align_reference_to_overhead(ref, seen)
        assert np.linalg.norm(rot @ page + trans - truth) < 0.0005
        assert abs(np.degrees(Rotation.from_matrix(rot).magnitude()) - 12.0) < 0.2

    # a sticker on a slope of the limb turns about the reference stickers' normal, not the base's z
    lean = Rotation.from_euler("x", 20.0, degrees=True).as_matrix()
    sloped = ConstellationReference({m: (c - about) @ lean.T + about for m, c in ref.corners_base.items()})
    normal = lean @ [0.0, 0.0, 1.0]
    swing = Rotation.from_rotvec(np.radians(12.0) * normal).as_matrix()
    rot, _ = align_reference_to_overhead(sloped, {417: (sloped.corners_base[417] - about) @ swing.T + about})
    np.testing.assert_allclose(rot, swing, atol=1e-9)


def test_constellation_project_row_rejects_single_marker_when_overhead_uncalibrated():
    """An uncalibrated overhead_obs (empty overhead_bias) contributes no markers to fusion and must not let a
    single-marker wrist PnP bypass the >=2 sticker support gate."""
    from types import SimpleNamespace

    from tatbot_session.constellation import ConstellationTracker, OverheadObservation, WristObservation
    from tatbot_session.track import Tracker

    ref = ConstellationReference({416: _sticker(0.37, -0.04, -0.05), 417: _sticker(0.37, 0.08, -0.05)})
    tr = object.__new__(Tracker)
    tr.constellation = ConstellationTracker(ref, profile="forearm_medium")
    tr._constellation_t0 = 0.0
    tr._record = lambda *a, **k: None
    tr._constellation_ref_frame = lambda: np.eye(4)
    tr.tcp_on_print = lambda *a, **k: np.zeros(2)
    tr.ex = SimpleNamespace(
        stack={"page": {"constellation": {"max_rms_px": 5.0}}},
        used=lambda: np.eye(4),
        surface=lambda: None,
    )
    intr = SimpleNamespace(k=np.array([[600.0, 0.0, 320.0], [0.0, 600.0, 240.0], [0.0, 0.0, 1.0]]))
    wrist_1 = [WristObservation(camera_id="wrist_1", intrinsics=intr, base_from_cam=np.eye(4),
                                corners_px={417: np.zeros((4, 2))})]
    ov_uncal = OverheadObservation(corners_base={416: ref.corners_base[416], 417: ref.corners_base[417]},
                                   captured_at=1.0)
    warp = SimpleNamespace(se3=np.eye(4), reproj_rms_px=1.0, locked=True, peel_flags={})

    row_uncal = {}
    tr._constellation_project_row(1.0, warp, wrist_1, ov_uncal, [], row_uncal, np.eye(4), np.eye(4), np.zeros(2), False)
    assert row_uncal["inliers"] == 1
    assert row_uncal["accepted"] is False

    # A coarse prior (sigma_pos_m = 12 mm) must also NOT bypass the >=2 sticker gate.
    coarse_prior = [SimpleNamespace(sigma_pos_m=0.012)]
    row_coarse = {}
    tr._constellation_project_row(1.0, warp, wrist_1, None, coarse_prior, row_coarse, np.eye(4), np.eye(4), np.zeros(2), False)
    assert row_coarse["inliers"] == 1
    assert row_coarse["accepted"] is False
    assert not hasattr(tr.ex, "_sticker_warp")   # what a probe's touches are timed by: two stickers or nothing

    # Once overhead_bias is calibrated, overhead markers join seen_ids and >=2 markers is accepted.
    ref_cal = ConstellationReference(ref.corners_base, overhead_bias={416: np.zeros((4, 3)), 417: np.zeros((4, 3))})
    tr.constellation = ConstellationTracker(ref_cal, profile="forearm_medium")
    row_cal = {}
    tr._constellation_project_row(1.0, warp, wrist_1, ov_uncal, [], row_cal, np.eye(4), np.eye(4), np.zeros(2), False)
    assert row_cal["inliers"] == 2
    assert row_cal["accepted"] is True
    tr._constellation_project_row(2.0, warp, [], ov_uncal, [], {}, np.eye(4), np.eye(4), np.zeros(2), False)
    assert tr.ex._sticker_warp == (1.0, warp)   # by the overhead's own clock, not the frame's
    wrist_2 = [WristObservation(camera_id="wrist_1", intrinsics=intr, base_from_cam=np.eye(4),
                                corners_px={416: np.zeros((4, 2)), 417: np.zeros((4, 2))})]
    tr._constellation_project_row(2.0, warp, wrist_2, ov_uncal, [], {}, np.eye(4), np.eye(4), np.zeros(2), False)
    assert tr.ex._sticker_warp == (2.0, warp)
    tr._constellation_project_row(2.1, warp, [], ov_uncal, [], {}, np.eye(4), np.eye(4), np.zeros(2), False)
    assert tr.ex._sticker_warp == (2.0, warp)   # the overhead's older frame does not replace the wrist's
    untimed = OverheadObservation(corners_base=ov_uncal.corners_base)
    tr._constellation_project_row(3.0, warp, wrist_1, untimed, [], {}, np.eye(4), np.eye(4), np.zeros(2), False)
    assert tr.ex._sticker_warp == (2.0, warp)   # one sticker, and an overhead frame of no known time

    # A rejected tight prior cannot supply the missing support for an old overhead-only reading.
    corners = _make_scalp_constellation()
    ref = ConstellationReference(corners, {m: np.zeros((4, 3)) for m in corners})
    tr.constellation = ConstellationTracker(ref, profile="rigid")
    old_overhead = OverheadObservation(corners, captured_at=0.0)
    wrong = CoarsePosePrior("headd", np.eye(3), np.array([0.06, 0.0, 0.0]), 0.001, 0.02)
    warp = tr.constellation.update(overhead=old_overhead, priors=[wrong])
    assert warp.modalities_used == ("overhead",)
    row = {}
    tr._constellation_project_row(3.0, warp, [], old_overhead, [wrong], row, None, None, np.zeros(2), False)
    assert row["accepted"] is False


def test_constellation_curved_page_plane_preserves_constellation_normal():
    """On a curved constellation page, _page_plane keeps the constellation's rigid 2D frame normal (pure Z offset)
    instead of re-tilting the page frame to each color's gauge holds on a curved limb."""
    from tatbot_session.executor import ArmExecutor

    ex = state.bare(ArmExecutor)
    ex._constellation_ref = ConstellationReference({416: _sticker(0.37, -0.04, -0.05), 417: _sticker(0.37, 0.08, -0.05)})
    ex._curved = lambda: True
    ex.stack = {"page": {"height": {}}, "touch": {"fit_tilt": True}}
    ex.event = lambda *a, **k: None
    ex.page_record = {
        "touches": [{"method": "wrist gauge"} for _ in range(3)],
        "gauge": [{"touch": i, "normal": [0.34, 0.0, 0.94], "normal_spread_deg": 0.5} for i in range(3)],
    }
    cam = np.eye(4)
    cam[:3, 3] = [0.37, 0.05, -0.05]
    # 3 flank contacts lying on a 20-deg tilted plane +8 mm above cam
    tilt = np.radians(20.0)
    contacts = [
        cam[:3, 3] + np.array([x, y, 0.008 + x * np.tan(tilt)])
        for x, y in ((-0.015, -0.02), (0.015, 0.0), (0.0, 0.02))
    ]
    measured = {}
    normal, d = ex._page_plane(contacts, cam, [("overhead", 0.0, 0.002)], {}, 0.003, measured)
    np.testing.assert_allclose(normal, cam[:3, 2], atol=1e-12)
    assert -(float(normal @ cam[:3, 3]) + d) == pytest.approx(0.006, abs=0.002)
    # A scan has no second colour to keep that frame for: its page stands square to the skin under its holds.
    normal, _ = ex._page_plane(contacts, cam, [("overhead", 0.0, 0.002)], {}, 0.003, measured, to_skin=True)
    np.testing.assert_allclose(normal, np.array([0.34, 0.0, 0.94]) / np.hypot(0.34, 0.94), atol=1e-9)


def test_extend_reference_with_overhead_transfers_mean_bias():
    """Overhead-only stickers outside the wrist scan FOV are kept in the constellation with their
    corners shifted into the wrist-calibrated frame using the mean overhead-to-wrist bias."""
    from tatbot_session.constellation import extend_reference_with_overhead

    bias_vec = np.array([0.0005, 0.0015, -0.0085])
    c421 = _sticker(0.37, 0.08, -0.05)
    c445 = _sticker(0.37, -0.04, -0.05)
    c416 = _sticker(0.33, 0.04, -0.05)
    ov = {421: c421 + bias_vec, 445: c445 + bias_vec, 416: c416 + bias_vec}
    ref_wrist = ConstellationReference(
        corners_base={421: c421, 445: c445},
        overhead_bias={421: np.broadcast_to(bias_vec, (4, 3)).copy(),
                       445: np.broadcast_to(bias_vec, (4, 3)).copy()},
    )
    extended = extend_reference_with_overhead(ref_wrist, ov)
    assert extended.marker_ids() == [416, 421, 445]
    assert set(extended.overhead_bias) == {416, 421, 445}
    np.testing.assert_allclose(extended.corners_base[416], c416, atol=1e-12)
    np.testing.assert_allclose(ov[416] - extended.overhead_bias[416], extended.corners_base[416], atol=1e-12)


def test_sample_skips_moving_travel_and_lift_phases_and_uses_setup_surface():
    """Moving frames during PHASE_TRAVEL / PHASE_LIFT must not feed PageFilter.add(), while PHASE_DRAW and
    stationary frames still do; _constellation_project_row moves setup_surface() rather than a warped surface()."""
    from types import SimpleNamespace

    from tatbot_session.constellation import ConstellationTracker
    from tatbot_session.track import Phase, Tracker

    added = []
    tr = object.__new__(Tracker)
    tr.tracker_modes = {"constellation": "fused"}
    tr._feed = lambda t: None
    tr._viewing = False
    tr.field = SimpleNamespace(
        add=lambda *a, **k: added.append((a, k)) or "added",
        last_turned=False,
    )
    base_row = {"fit": "constellation", "rms_m": 0.0002, "inliers": 2, "yaw_rad": 0.0}
    assert tr._sample(1.0, np.zeros(2), np.array([-0.006, -0.005]),
                      {**base_row, "moving": True, "phase": Phase.PHASE_TRAVEL}, None, True) is None
    assert tr._sample(2.0, np.zeros(2), np.array([0.005, -0.005]),
                      {**base_row, "moving": True, "phase": Phase.PHASE_LIFT}, None, True) is None
    assert added == []
    assert tr._sample(3.0, np.zeros(2), np.array([0.0002, 0.0001]),
                      {**base_row, "moving": True, "phase": Phase.PHASE_DRAW}, None, True) == "added"
    assert tr._sample(4.0, np.zeros(2), np.array([0.0001, 0.0001]),
                      {**base_row, "moving": False, "phase": Phase.PHASE_LIFT}, None, True) == "added"
    assert len(added) == 2

    # _constellation_project_row prefers setup_surface() over an already-warped surface()
    used_setup = []
    fake_setup = SimpleNamespace(moved=lambda pose: used_setup.append("setup") or None)
    fake_warped = SimpleNamespace(moved=lambda pose: used_setup.append("warped") or None)
    ref = ConstellationReference({416: _sticker(0.37, -0.04, -0.05), 417: _sticker(0.37, 0.08, -0.05)})
    tr.constellation = ConstellationTracker(ref, profile="forearm_medium")
    tr._constellation_t0 = 0.0
    tr._record = lambda *a, **k: None
    tr._constellation_ref_frame = lambda: np.eye(4)
    tr.tcp_on_print = lambda *a, **k: np.zeros(2)
    tr.ex = SimpleNamespace(
        stack={"page": {"constellation": {"max_rms_px": 5.0}}},
        used=lambda: np.eye(4),
        setup_surface=lambda: fake_setup,
        surface=lambda: fake_warped,
    )
    warp = SimpleNamespace(se3=np.eye(4), reproj_rms_px=1.0, locked=True, peel_flags={})
    tr._constellation_project_row(1.0, warp, [], None, [], {}, np.eye(4), np.eye(4), np.zeros(2), False)
    assert used_setup == ["setup"]


def test_step_drops_lone_low_outlier_and_rehead_forwards_extra_yaw():
    """A lone low glitch frame (e.g. [1.2, 15.5, 18.0] mm) must not step UP into a collar reflection,
    while >=2 low frames still step up; _rehead_to_clear forwards extra_yaw and tries +-135 deg."""
    from types import SimpleNamespace

    from tatbot_session.executor import ArmExecutor

    ex = state.bare(ArmExecutor)
    ex.MOVED_SPREAD_M = 0.0025
    ex.HOLD_HEIGHT_M = 0.004
    ex.stack = {"page": {"height": {}}}
    ex.event = lambda *a, **k: None
    ex._curved = lambda: True
    # Lone low outlier (1.2 mm) with 2 agreeing frames far above target (15.5, 18.0 mm): must NOT step UP
    read_glitch = {"touch": 2, "height_m": 0.01554, "heights_m": [0.0012, 0.01554, 0.01804], "spread_m": 0.01684}
    assert ex._step(read_glitch, 0.010, None, 0.025) >= 0.0
    # Two genuinely low frames (1.2, 1.5 mm) MUST still step UP away from the skin
    read_close = {"touch": 2, "height_m": 0.0015, "heights_m": [0.0012, 0.0015, 0.01804], "spread_m": 0.01684}
    assert ex._step(read_close, 0.010, None, 0.025) < 0.0

    # _rehead_to_clear forwards extra_yaw and tries +-135 deg offsets
    seen_calls = []
    ex.arm = "xarm"
    ex.page_record = {"ready": {"yaw_rad": 0.0}}
    ex.knots = lambda x: x
    ex.io = SimpleNamespace(
        clearance=lambda arm, q: None if q == "ok_135" else "9 mm from camera_pole_mast",
    )

    def fake_plan_op(op, **kw):
        seen_calls.append((round(np.degrees(kw["heading_rad"])), kw.get("free_yaw_fallback")))
        if round(np.degrees(kw["heading_rad"])) == 135 and kw.get("free_yaw_fallback") is True:
            return SimpleNamespace(q="ok_135")
        return SimpleNamespace(q="bad")

    out = ex._rehead_to_clear({"id": "s0010"}, SimpleNamespace(q="bad"), {}, False, fake_plan_op, RuntimeError,
                              extra_yaw={"free_yaw_fallback": True})
    assert out.q == "ok_135"
    assert all(fy is True for _, fy in seen_calls)
    assert any(deg == 135 for deg, _ in seen_calls)

    # _rehead_to_clear checks clearance on the trimmed trajectory when a non-zero trim is active
    ex.resource = {"id": "felt_blue"}
    ex.motion = {"pen": {"trim": {"limit_m": 0.004}}}
    ex.trim_end = 0.00375
    ex._plan_trim = lambda tr: 0.00375
    ex.trimmed = lambda tr, start_m: SimpleNamespace(q=f"{tr.q}_trimmed")
    ex.io = SimpleNamespace(
        clearance=lambda arm, q: None if q == "ok_m90_trimmed" else "9 mm from camera_pole_mast",
    )

    def fake_plan_trim(op, **kw):
        deg = round(np.degrees(kw["heading_rad"]))
        return SimpleNamespace(q="ok_p90" if deg == 90 else ("ok_m90" if deg == -90 else "bad"))

    out2 = ex._rehead_to_clear({"id": "s0011"}, SimpleNamespace(q="bad"), {}, False, fake_plan_trim, RuntimeError)
    assert out2.q == "ok_m90"


def test_collar_reflection_catches_positive_near_tip_and_purges_failed_patch():
    """Positive near-tip collar reflections (<= 3 mm, e.g. 2291's +0.46 -> +0.48 mm rising 9.4 mm with tip)
    are detected, trigger below-hover recovery, and failed holds purge their stale depth patches."""
    from tatbot_session.executor import ArmExecutor

    ex = state.bare(ArmExecutor)
    prior = np.eye(4)
    p0 = {"height_m": 0.00046, "point": [0.3643, 0.1204, -0.0279]}
    p1_refl = {"height_m": 0.00048, "point": [0.3656, 0.1217, -0.0185]}
    p1_skin = {"height_m": 0.00048, "point": [0.3643, 0.1204, -0.0279]}
    assert ex._is_collar_reflection(p0, p1_refl, prior, 0.0096) is True
    assert ex._is_collar_reflection(p0, p1_skin, prior, 0.0096) is False

    # Failed hold after collar reflection purges _patches[0] and marks gauge record unused=True
    ex.MOVED_SPREAD_M = 0.0025
    ex.HOLD_HEIGHT_M = 0.004
    ex.HOLD_STEP_M = 0.010
    ex.HOLD_DOWN_STEPS = 1
    ex.stack = {"page": {"height": {}}}
    ex.event = lambda *a, **k: None
    ex._curved = lambda: True
    ex._patches = {0: np.zeros((10, 3))}
    ex.page_record = {"gauge": [{"touch": 0, "height_m": 0.00046}]}
    stands = []

    def fake_try_hold(i, at, stand, above, prior_, heading, ledger, **kw):
        stands.append(round(stand, 4))
        if len(stands) == 1:
            return {"touch": 0, "height_m": 0.00046, "heights_m": [0.00046, 0.0004, 0.0005], "spread_m": 0.0001}
        return None

    ex._gauge_try_hold = fake_try_hold
    read, _ = ex._gauge_try(0, [0.0, 0.0], 0.025, 0.010, prior, np.eye(4))
    assert read is None
    assert 0 not in ex._patches
    assert ex.page_record["gauge"][0]["unused"] is True
    # Must have stepped below initial hover (0.025 - 0.008 = 0.017) on recovery
    assert 0.017 in stands


def test_forearm_scan_keeps_both_ends_when_small_tags_are_optional():
    from tatbot_session.constellation import scan_cluster
    from tatbot_session.executor_page import _PageMixin

    square = np.array([[-1, -1, 0], [-1, 1, 0], [1, 1, 0], [1, -1, 0]])
    ends = {1: square * .010, 2: square * .010 + [.215, 0, 0]}
    tags = {**ends, 3: square * .006 + [.022, 0, 0], 4: square * .006 + [.5, 0, 0]}

    def select(data, profile="forearm_medium", span=.254, anchor=None):
        return scan_cluster(data, profile, [.128, span], [.012, .020], anchor)

    for data, expected in ((ends, {1, 2}), (tags, {1, 2, 3})):
        clustered, pair = select(data)
        assert set(clustered) == expected and pair == (1, 2)
        cam = fit_constellation_frame({m: clustered[m] for m in pair})
        assert np.allclose(cam[:3, 3], [.1075, 0, 0])
        ref = ConstellationReference(clustered)
        frame = _PageMixin._carry_configured_constellation_frame({}, ref, None, pair)
        assert np.allclose(frame, fit_constellation_frame(clustered))
    assert set(select(tags, "scalp_rigid")[0]) == {1, 3}
    assert select(tags, span=.20)[1] == (1, 2)    # the stickers bracket the page from beyond its ends
    assert select({1: ends[1], 2: square * .010 + [.33, 0, 0]})[1] == ()   # past a forearm's length
    assert select(tags, anchor=np.zeros(3))[1] == ()
    assert select({**tags, 5: square * .010 + [.12, 0, 0]})[1] == ()

    # Forearm with 15 mm + 9 mm tags (smaller than inventory max 20 mm) and a 2+1 split across 175 mm
    split_15 = {
        200: square * .0075,
        202: square * .0075 + [0, .025, 0],
        201: square * .0075 + [.175, 0, 0],
        278: square * .0045 + [-.015, .012, 0],
    }
    clustered15, pair15 = scan_cluster(split_15, "forearm_medium", [.16, .22], [.009, .012, .015, .020], None)
    assert set(clustered15) == {200, 201, 202, 278}
    assert len(pair15) == 2 and 201 in pair15


def test_a_forearm_with_a_sticker_patch_at_each_end_is_scanned_whole():
    """2026-12-16, the owner's forearm (the overhead's corners from the refused run's bag): two patches 176-178 mm
    apart around a 172 mm page; the scan used one and the design landed inside it."""
    from tatbot_session.constellation import scan_cluster

    def tag(center_mm, side_mm):
        half = side_mm / 2000.0
        square = np.array([[-half, -half, 0], [-half, half, 0], [half, half, 0], [half, -half, 0]])
        return square + np.asarray(center_mm, float) / 1000.0

    patches = {197: tag([309.8, 64.7, 8.4], 13.9), 199: tag([309.9, 39.7, 22.0], 14.7),
               270: tag([300.4, 72.4, 6.0], 8.9), 274: tag([319.6, 47.6, 10.0], 8.8),
               198: tag([484.7, 30.9, 0.1], 14.6), 273: tag([473.2, 47.9, -3.8], 9.1)}
    clustered, pair = scan_cluster(patches, "forearm_medium", [.128, .172], [.009, .012, .015, .020], None)
    assert pair == (197, 198) and set(clustered) == set(patches)
    middle = fit_constellation_frame({m: clustered[m] for m in pair})[:3, 3] * 1000.0
    assert np.allclose(middle[:2], [397.3, 47.8], atol=0.5)    # midway between the patches, clear of both
    assert scan_cluster(patches, "scalp_rigid", [.128, .172], [.009, .012, .015, .020], None)[1] == ()


def test_every_limb_pairs_its_end_patches_and_waits_for_a_missing_one():
    """The owner, 2026-12-16: \"this will be the case for all limbs\". A thigh's compliance profile is abdomen_spongy,
    so a limb is told by its site; and with one patch in view, setup waits for the other instead of covering it."""
    from tatbot_session.constellation import scan_cluster
    from tatbot_session.executor_page import _PageMixin

    def tag(center_mm, side_mm):
        half = side_mm / 2000.0
        square = np.array([[-half, -half, 0], [-half, half, 0], [half, half, 0], [half, -half, 0]])
        return square + np.asarray(center_mm, float) / 1000.0

    near = {197: tag([309.8, 64.7, 8.4], 13.9), 199: tag([309.9, 39.7, 22.0], 14.7),
            270: tag([300.4, 72.4, 6.0], 8.9), 274: tag([319.6, 47.6, 10.0], 8.8)}
    both = {**near, 198: tag([484.7, 30.9, 0.1], 14.6), 273: tag([473.2, 47.9, -3.8], 9.1)}
    sizes = [.009, .012, .015, .020]
    assert scan_cluster(both, "abdomen_spongy", [.128, .172], sizes, None, limb=True)[1] == (197, 198)
    assert scan_cluster(both, "abdomen_spongy", [.128, .172], sizes, None)[1] == ()
    assert scan_cluster(both, "forearm_medium", [.128, .172], sizes, None, limb=False)[1] == ()

    ring = [[0.0175 * np.cos(a), 0.0175 * np.sin(a)] for a in np.linspace(0, 2 * np.pi, 24)]
    program = {"ops": [{"op": "stroke", "id": "s0001", "points_m": ring, "closed": True}]}
    views = iter([near, near, both])
    said: list[str] = []

    class Setup:
        LIMB_PATCH_WAIT_S = 60.0
        stack = {"page": {}}
        clock = type("Clock", (), {"t": 0.0, "now": lambda self: self.t})()
        event = staticmethod(lambda kind, text, *a: said.append(text))
        stopping = staticmethod(lambda: False)

        def _capture_constellation_overhead(self, *_a, **_k):
            self.clock.t += 1.2
            return next(views)

    setup = Setup()
    corners, clustered, pair = _PageMixin._wait_for_limb_patches(
        setup, program, {}, "forearm_medium", [.128, .172], sizes, None, set(both), near, near)
    assert pair == (197, 198) and set(clustered) == set(both) and corners is not near
    assert said[0].startswith("waiting for the limb's other sticker patch: the overhead sees one (197, 199, 270, 274)")
    assert said[-1].startswith("sticker patches in view: 197, 198, 199, 270, 273, 274, the page between 197 and 198")

    setup.clock.t, said[:] = 0.0, []
    views = iter([near] * 100)
    with pytest.raises(RuntimeError, match="saw one sticker patch of the limb .* turn the limb"):
        _PageMixin._wait_for_limb_patches(setup, program, {"limb_patch_wait_s": 5.0}, "forearm_medium",
                                          [.128, .172], sizes, None, set(both), near, near)
    clear = {m: c + np.array([0.06, 0.0, 0.0]) * (1 if m in (270, 274) else -1) for m, c in near.items()}
    assert _PageMixin._wait_for_limb_patches(setup, program, {}, "forearm_medium", [.128, .172], sizes, None,
                                             set(clear), clear, clear)[2] == ()   # a patch round a clear spot: no wait


def _make_seven_marker_constellation() -> dict[int, np.ndarray]:
    """Seven 3D fiducial squares arranged across a forearm/scalp patch (markers 420..426)."""
    specs = [
        (420, np.array([0.275, 0.045, 0.052]), 0.018),
        (421, np.array([0.345, 0.045, 0.050]), 0.018),
        (422, np.array([0.265, 0.095, 0.062]), 0.014),
        (423, np.array([0.310, 0.092, 0.068]), 0.014),
        (424, np.array([0.355, 0.095, 0.060]), 0.014),
        (425, np.array([0.280, 0.140, 0.050]), 0.018),
        (426, np.array([0.340, 0.140, 0.048]), 0.018),
    ]
    out: dict[int, np.ndarray] = {}
    for mid, ctr, edge in specs:
        h = 0.5 * edge
        local = np.array([[-h, -h, 0.0], [h, -h, 0.0], [h, h, 0.0], [-h, h, 0.0]])
        out[mid] = ctr[None, :] + local
    return out


def test_clean_frame_skips_loo_l2o_and_stays_under_budget(monkeypatch):
    """A clean 7-marker forearm_medium frame runs exactly 1 _solve_subset call (no LOO/L2O) under 25 ms on x86."""
    import platform
    import time

    corners = _make_seven_marker_constellation()
    intr = _make_intrinsics()
    ref = ConstellationReference(corners, {m: np.zeros((4, 3)) for m in corners})
    center = ref.centers().mean(axis=0)
    t_bc = _make_cam_pose((0.31, 0.04, 0.22), tuple(center))

    r_true = Rotation.from_euler("xyz", [1.2, -0.8, 1.5], degrees=True).as_matrix()
    t_true = np.array([0.002, -0.001, 0.001]) - (r_true - np.eye(3)) @ center
    rng = np.random.default_rng(7)
    w_px = {
        m: project_points(corners[m] @ r_true.T + t_true, t_bc, intr) + rng.normal(0.0, 0.8, (4, 2))
        for m in sorted(corners)[:6]
    }
    ov_cur = {
        m: corners[m] @ r_true.T + t_true + rng.normal(0.0, 0.0005, (4, 3))
        for m in sorted(corners)
    }
    w_obs = [WristObservation("wrist_1", t_bc, intr, w_px, sigma_px=0.8)]
    ov_obs = OverheadObservation(ov_cur, sigma_m=0.0012)

    tracker = ConstellationTracker(ref, profile="forearm_medium")
    orig_solve = tracker._solve_subset
    calls = 0

    def counted_solve(*args, **kwargs):
        nonlocal calls
        calls += 1
        return orig_solve(*args, **kwargs)

    monkeypatch.setattr(tracker, "_solve_subset", counted_solve)
    t0 = time.perf_counter()
    wf = tracker.update(wrist=w_obs, overhead=ov_obs)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    assert wf.locked and not wf.peel_flags
    assert calls == 1, f"expected clean frame to skip LOO/L2O (1 solve), got {calls}"
    budget_ms = 25.0 if platform.machine() in ("x86_64", "AMD64") else 150.0
    assert elapsed_ms < budget_ms, f"clean 7-marker update took {elapsed_ms:.2f} ms (budget < {budget_ms:.0f} ms)"


def _fd_full_solve_reference(trk, active_w, active_ov, active_priors, sig_ov, use_warp):
    """Reference finite-difference full-space solver matching pre-fastpath `_solve_subset`."""
    from scipy.optimize import least_squares
    from tatbot_session.constellation import _vec_to_se3

    mids = trk._active_mids
    n_sub = len(mids)
    mid_idx = trk._mid_idx
    oop_dirs, ray_dir, obs_centroid = trk._oop_conditioning(active_w, active_ov, active_priors, mids)
    n_anchor = trk._anchor_rot @ trk._ref_normal
    c_seed = None if obs_centroid is None else (trk._last_rot @ obs_centroid + trk._last_trans)
    use_sw = use_warp and trk._l_gp_inv is not None and n_sub > 0
    dx0 = np.zeros(6 + 3 * n_sub, dtype=float) if use_sw else np.zeros(6, dtype=float)

    def res(dx):
        drot, dtrans = _vec_to_se3(dx[:6])
        rot, trans = drot @ trk._last_rot, trk._last_trans + dtrans
        w_mat = dx[6:].reshape(n_sub, 3) if use_sw else np.zeros((n_sub, 3))
        parts = trk._wrist_residuals(active_w, rot, trans, w_mat, mid_idx)
        parts.extend(trk._overhead_residuals(active_ov, sig_ov, rot, trans, w_mat, mid_idx))
        for pr in active_priors:
            parts.append(Rotation.from_matrix(rot @ pr.rot.T).as_rotvec() / pr.sigma_rot_rad)
            parts.append(((rot - pr.rot) @ trk._prior_centre() + trans - pr.trans) / pr.sigma_pos_m)
        if oop_dirs:
            n_in_ref = rot.T @ n_anchor
            parts.append(np.array([float(d @ n_in_ref) for d in oop_dirs]) / trk.OOP_SIGMA_RAD)
        if ray_dir is not None and obs_centroid is not None and c_seed is not None:
            dc = (rot @ obs_centroid + trans) - c_seed
            parts.append(np.array([float(dc @ ray_dir) / trk.NARROW_RAY_SIGMA_M]))
        if use_sw:
            parts.append((trk._l_gp_inv @ w_mat).ravel())
        return np.concatenate(parts)

    sol = least_squares(res, dx0, loss="huber", f_scale=trk.huber_scale, max_nfev=trk.max_nfev)
    drot_h, dtrans_h = _vec_to_se3(sol.x[:6])
    return drot_h @ trk._last_rot, trk._last_trans + dtrans_h, (
        sol.x[6:].reshape(n_sub, 3) if use_sw else np.zeros((n_sub, 3))
    ), float(sol.cost)


def _assert_jacobian_matches_fd(res_fn, jac_fn, dx_eval, label: str) -> None:
    j_ana = jac_fn(dx_eval)
    j_fd = np.empty_like(j_ana)
    eps = 1e-7
    for k in range(len(dx_eval)):
        step = np.zeros_like(dx_eval)
        step[k] = eps
        j_fd[:, k] = (res_fn(dx_eval + step) - res_fn(dx_eval - step)) / (2.0 * eps)
    rel_err = float(np.linalg.norm(j_ana - j_fd) / max(np.linalg.norm(j_fd), 1.0))
    assert rel_err < 1e-6, f"{label}: analytical vs FD Jacobian rel_err={rel_err:.2e}"


def test_analytical_jacobian_matches_fd_and_full_solve():
    """Analytical Jacobian matches central finite differences (< 1e-6) and full-space FD solutions (< 1e-5)."""
    corners = _make_seven_marker_constellation()
    intr = _make_intrinsics()
    ref = ConstellationReference(corners, {m: np.zeros((4, 3)) for m in corners})
    center = ref.centers().mean(axis=0)
    t_bc = _make_cam_pose((0.31, 0.04, 0.22), tuple(center))

    r_true = Rotation.from_euler("xyz", [4.0, -3.0, 5.0], degrees=True).as_matrix()
    t_true = np.array([0.004, -0.003, 0.002]) - (r_true - np.eye(3)) @ center
    pts_moved = {m: c @ r_true.T + t_true for m, c in corners.items()}
    prior = CoarsePosePrior(
        source="headd",
        rot=Rotation.from_euler("xyz", [2.0, -1.0, 3.0], degrees=True).as_matrix(),
        trans=t_true + np.array([0.002, -0.001, 0.001]),
        sigma_pos_m=0.005,
        sigma_rot_rad=0.04,
        valid=True,
    )

    # 1. Central finite-difference check of analytical Jacobian at dx=0 and nonzero random dx
    rng = np.random.default_rng(123)
    jac_cases = [
        (
            "fused_with_unobs_and_prior",
            [WristObservation("wrist_1", t_bc, intr, {m: project_points(pts_moved[m], t_bc, intr) for m in (420, 421, 423, 425)})],
            OverheadObservation({m: pts_moved[m] for m in (420, 421, 422, 423)}),
            [prior],
            True,
        ),
        (
            "narrow_wrist_only_oop_and_ray",
            [WristObservation("wrist_1", t_bc, intr, {423: project_points(pts_moved[423], t_bc, intr)})],
            None,
            [],
            True,
        ),
        (
            "overhead_only_rigid",
            [],
            OverheadObservation({m: pts_moved[m] for m in (420, 421, 425, 426)}),
            [],
            False,
        ),
    ]
    for label, w_list, ov_obs, priors_list, use_warp in jac_cases:
        trk = ConstellationTracker(ref, profile="forearm_medium" if use_warp else "rigid")
        dx0, res_fn, jac_fn, _, _ = trk._build_subset_problem(
            w_list, ov_obs, priors_list, trk._last_rot, trk._last_trans, 0.0012, use_warp,
        )
        dx_rand = np.zeros_like(dx0)
        dx_rand[:3] = rng.normal(0.0, 0.15, 3)
        dx_rand[3:6] = rng.normal(0.0, 0.01, 3)
        if len(dx0) > 6:
            dx_rand[6:] = rng.normal(0.0, 0.002, len(dx0) - 6)
        _assert_jacobian_matches_fd(res_fn, jac_fn, dx0, f"{label} (zero)")
        _assert_jacobian_matches_fd(res_fn, jac_fn, dx_rand, f"{label} (nonzero)")

    # 2. Solution equivalence against full-space FD across clean, 1-peel, 2-peel, wrist-only, overhead-only, prior
    pts_1peel = {m: pts_moved[m] + (np.array([0.0, 0.0, 0.010]) if m == 420 else 0.0) for m in corners}
    pts_2peel = {m: pts_moved[m] + (np.array([0.0, 0.0, 0.012]) if m in (420, 421) else 0.0) for m in corners}
    solve_cases = [
        ("clean_partial_obs", [WristObservation("wrist_1", t_bc, intr, {m: project_points(pts_moved[m], t_bc, intr) for m in (420, 421, 422, 423, 425)})],
         OverheadObservation({m: pts_moved[m] for m in (420, 421, 423, 424)}), []),
        ("one_peel", [WristObservation("wrist_1", t_bc, intr, {m: project_points(pts_1peel[m], t_bc, intr) for m in corners})],
         OverheadObservation(pts_1peel), []),
        ("two_peel", [WristObservation("wrist_1", t_bc, intr, {m: project_points(pts_2peel[m], t_bc, intr) for m in corners})],
         OverheadObservation(pts_2peel), []),
        ("wrist_only", [WristObservation("wrist_1", t_bc, intr, {m: project_points(pts_moved[m], t_bc, intr) for m in (420, 421, 425, 426)})],
         None, []),
        ("overhead_only", [], OverheadObservation({m: pts_moved[m] for m in (420, 421, 425, 426)}), []),
        ("prior_assisted", [WristObservation("wrist_1", t_bc, intr, {m: project_points(pts_moved[m], t_bc, intr) for m in (420, 421, 425)})],
         None, [prior]),
    ]
    for label, w_list, ov_obs, priors_list in solve_cases:
        trk = ConstellationTracker(ref, profile="forearm_medium")
        r_a, t_a, w_a, c_a = trk._solve_subset(w_list, ov_obs, priors_list, trk._last_rot, trk._last_trans, 0.0012, True)
        r_f, t_f, w_f, c_f = _fd_full_solve_reference(trk, w_list, ov_obs, priors_list, 0.0012, True)
        rot_err = float(Rotation.from_matrix(r_a @ r_f.T).magnitude())
        trans_err = float(np.linalg.norm(t_a - t_f))
        warp_err = float(np.max(np.linalg.norm(w_a - w_f, axis=1)))
        cost_err = abs(c_a - c_f) / max(1.0, abs(c_f))
        assert rot_err < 1e-5, f"{label}: rot_err={rot_err:.2e}"
        assert trans_err < 1e-5, f"{label}: trans_err={trans_err:.2e}"
        assert warp_err < 1e-5, f"{label}: warp_err={warp_err:.2e}"
        assert cost_err < 1e-5, f"{label}: cost_err={cost_err:.2e}"


# A wrist frame over a still silicone scalp: five stickers of the seven in the reference, and the head pose the
# overhead read as the arm hid the face: 15.8 deg from the pose the stickers had, stated to 3.8 deg and 3.3 mm.
_HIDDEN_HEAD_REF = {
    420: [[0.4150, 0.01864, 0.05121], [0.41041, 0.0081, 0.04941], [0.40273, 0.01009, 0.05802], [0.40665, 0.02093, 0.05912]],
    421: [[0.40443, 0.08597, 0.04812], [0.41292, 0.08543, 0.04014], [0.4165, 0.07551, 0.04494], [0.40771, 0.07578, 0.05244]],
    422: [[0.43143, 0.03124, 0.03434], [0.42857, 0.01989, 0.03421], [0.42227, 0.02136, 0.04414], [0.42508, 0.03274, 0.04424]],
    423: [[0.43246, 0.0535, 0.03146], [0.42611, 0.05631, 0.04126], [0.42529, 0.06732, 0.03746], [0.43161, 0.06454, 0.02758]],
    424: [[0.38492, -0.0258, 0.01998], [0.37352, -0.02906, 0.01962], [0.37258, -0.02528, 0.03087], [0.38397, -0.0221, 0.03132]],
    425: [[0.41246, -0.00019, 0.0399], [0.41921, -0.00069, 0.03], [0.41279, -0.00951, 0.02593], [0.40597, -0.00891, 0.03578]],
    426: [[0.40519, 0.10344, 0.02581], [0.41224, 0.10184, 0.01642], [0.41832, 0.09346, 0.02271], [0.41173, 0.0948, 0.03235]],
}
_HIDDEN_HEAD_PX = {
    420: [[438.02, 200.35], [442.61, 149.75], [496.53, 155.11], [492.95, 206.92]],
    421: [[500.85, 468.96], [453.86, 474.48], [450.1, 445.01], [499.35, 439.51]],
    422: [[334.44, 269.78], [336.66, 214.35], [391.31, 217.28], [389.33, 272.75]],
    423: [[341.76, 370.11], [394.68, 378.43], [395.04, 421.19], [344.11, 413.2]],
    425: [[400.88, 114.76], [346.87, 116.43], [354.68, 78.95], [406.92, 77.8]],
}
_HIDDEN_HEAD_CAM = np.array([[-0.544919, 0.247446, -0.801146, 0.512342], [0.066159, 0.965173, 0.253108, 0.021002],
                             [0.835875, 0.08492, -0.542312, 0.162768], [0.0, 0.0, 0.0, 1.0]])
_HIDDEN_HEAD_INTR = CameraIntrinsics(
    np.array([[652.429, 0.0, 632.627], [0.0, 651.495, 356.72], [0.0, 0.0, 1.0]]),
    np.array([-0.0542798, 0.0588753, -0.0002863, 0.0009889, -0.0193275]),
)
_HIDDEN_HEAD_SEED = np.array([[0.997746, 0.028103, -0.06094, 0.003972], [-0.029253, 0.999409, -0.018051, 0.0172],
                              [0.060397, 0.019793, 0.997978, -0.029122]])


def _hidden_head_prior() -> CoarsePosePrior:
    return CoarsePosePrior(
        "headd",
        np.array([[0.954742, 0.269855, -0.125085], [-0.282651, 0.954093, -0.099067], [0.092609, 0.129939, 0.987188]]),
        np.array([0.013647, 0.087836, -0.107078]), sigma_pos_m=0.003294, sigma_rot_rad=0.06588,
    )


def _hidden_head_read(px: dict, priors: list, gate: float):
    """The frame's solve and the peel policy's answer to it, at the gate the pace sets: (solve, kept, why, tracker)."""
    from tatbot_session.executor_page import _PageMixin

    ref = ConstellationReference({m: np.array(c) for m, c in _HIDDEN_HEAD_REF.items()})
    tracker = ConstellationTracker(ref, profile="forearm_medium")
    tracker.set_seed_pose(_HIDDEN_HEAD_SEED[:, :3], _HIDDEN_HEAD_SEED[:, 3])
    wrist = [WristObservation("wrist_1", _HIDDEN_HEAD_CAM, _HIDDEN_HEAD_INTR, {m: np.array(v) for m, v in px.items()})]
    warp = tracker.update(wrist=wrist, priors=priors)
    ex = state.bare(_PageMixin)
    ex.stack = {"page": {"constellation": {"peel_sigma_gate": gate}}}
    kept, why = ex._evaluate_constellation_peel(tracker, warp, wrist=wrist, priors=priors, commit=False)
    return warp, kept, why, tracker


def _hidden_head_lifted(lift_m: dict[int, float], only=None) -> dict[int, np.ndarray]:
    """The same view with stickers lifted off the skin along their own normals, towards the camera."""
    clean = _hidden_head_read(_HIDDEN_HEAD_PX, [], 8.0)[0]
    px = {}
    for m in only or _HIDDEN_HEAD_PX:
        pts = np.array(_HIDDEN_HEAD_REF[m]) @ clean.rot.T + clean.trans
        normal = np.cross(pts[1] - pts[0], pts[2] - pts[0])
        normal *= np.sign(normal @ (_HIDDEN_HEAD_CAM[:3, 3] - pts.mean(axis=0))) / np.linalg.norm(normal)
        px[m] = project_points(pts + lift_m.get(m, 0.0) * normal, _HIDDEN_HEAD_CAM, _HIDDEN_HEAD_INTR)
    return px


@pytest.mark.parametrize("gate", [4.0, 8.0], ids=["strict", "balanced"])
def test_head_pose_read_behind_the_arm_peels_no_still_sticker(gate: float):
    """Still stickers and a wrong head pose: no peel, no stop, and the pose the stickers alone give."""
    alone = _hidden_head_read(_HIDDEN_HEAD_PX, [], gate)[0]
    warp, kept, why, _ = _hidden_head_read(_HIDDEN_HEAD_PX, [_hidden_head_prior()], gate)
    assert not warp.peel_flags and why == "" and kept is warp
    assert warp.modalities_used == ("wrist_1",)
    np.testing.assert_array_equal(warp.se3, alone.se3)


def test_head_pose_read_behind_the_arm_excludes_no_clean_sticker():
    """With four stickers in view the wrong head pose had a clean one excluded and the page turned on the others."""
    still = _hidden_head_lifted({}, only=(420, 421, 422, 423))
    _, kept, why, tracker = _hidden_head_read(still, [_hidden_head_prior()], 8.0)
    assert why == "" and kept is not None and not kept.excluded_markers
    assert tracker.active_marker_ids() == sorted(_HIDDEN_HEAD_REF)


@pytest.mark.parametrize("gate", [4.0, 8.0], ids=["strict", "balanced"])
@pytest.mark.parametrize("prior", ["none", "wrong", "right"])
def test_lifted_sticker_is_still_caught_whatever_the_head_pose(prior: str, gate: float):
    """One sticker 12 mm up is the one excluded, two stop the stroke: with no head pose, a wrong one or a right one."""
    clean = _hidden_head_read(_HIDDEN_HEAD_PX, [], gate)[0]
    priors = {"none": [], "wrong": [_hidden_head_prior()],
              "right": [CoarsePosePrior("headd", clean.rot, clean.trans, sigma_pos_m=0.0033, sigma_rot_rad=0.066)]}[prior]
    for peeled in (420, 425):
        warp, kept, why, _ = _hidden_head_read(_hidden_head_lifted({peeled: 0.012}), priors, gate)
        assert peeled in warp.peel_flags
        assert why == "" and kept.excluded_markers == (peeled,)
    _, kept, why, _ = _hidden_head_read(_hidden_head_lifted({420: 0.012, 425: 0.012}), priors, gate)
    assert kept is None and "peel" in why


def test_head_pose_is_fused_where_it_agrees_or_the_stickers_leave_a_tilt_free():
    """Two stickers or three nearly collinear stickers leave a tilt for the head prior to resolve."""
    clean = _hidden_head_read(_HIDDEN_HEAD_PX, [], 8.0)[0]
    right = CoarsePosePrior("headd", clean.rot, clean.trans, sigma_pos_m=0.0033, sigma_rot_rad=0.066)
    assert _hidden_head_read(_HIDDEN_HEAD_PX, [right], 8.0)[0].modalities_used == ("wrist_1", "headd")
    for narrow in ((420, 422), (421, 422, 423)):
        px = {m: _HIDDEN_HEAD_PX[m] for m in narrow}
        assert _hidden_head_read(px, [_hidden_head_prior()], 8.0)[0].modalities_used == ("wrist_1", "headd")


def test_a_head_pose_a_few_degrees_out_does_not_move_still_stickers():
    """A prior turned about the head carries a large shift at the arm's base, a lever away: it is compared at the head.
    Compared at the base it moved the page of a still scalp 8 mm (2.1 mm with every sticker in view)."""
    ref = ConstellationReference({m: np.array(c) for m, c in _HIDDEN_HEAD_REF.items()},
                                 {m: np.zeros((4, 3)) for m in _HIDDEN_HEAD_REF})
    centre = np.mean([np.mean(c, axis=0) for c in _HIDDEN_HEAD_REF.values()], axis=0)
    turn = Rotation.from_rotvec(np.radians([4.0, -3.0, 2.0])).as_matrix()
    prior = CoarsePosePrior("headd", turn, centre - turn @ centre, sigma_pos_m=0.008, sigma_rot_rad=0.16)
    tracker = ConstellationTracker(ref, profile="forearm_medium")
    seen = OverheadObservation({m: np.array(c) for m, c in _HIDDEN_HEAD_REF.items()}, sigma_m=0.0015)
    for _ in range(3):
        warp = tracker.update(overhead=seen, priors=[prior])
    assert "headd" in warp.modalities_used
    pen = centre + [-0.06, -0.04, 0.02]   # where a scalp's drawing is, away from the stickers
    assert np.linalg.norm(warp.rot @ pen + warp.trans - pen) < 0.0008


def test_excluded_marker_relock_uncertainty_uses_priors_from_the_subset_solve():
    ref = ConstellationReference({m: np.array(c) for m, c in _HIDDEN_HEAD_REF.items()})
    tracker = ConstellationTracker(ref, profile="forearm_medium")
    tracker.set_seed_pose(_HIDDEN_HEAD_SEED[:, :3], _HIDDEN_HEAD_SEED[:, 3])
    tracker.exclude_markers([425])
    wrist = [WristObservation("wrist_1", _HIDDEN_HEAD_CAM, _HIDDEN_HEAD_INTR, _hidden_head_lifted({425: 0.012}))]
    priors = [_hidden_head_prior()]
    warp = tracker.update(wrist=wrist, priors=priors)
    assert warp.modalities_used == ("wrist_1",)
    alone = tracker.marker_relock_residual(425, warp, wrist, None)
    assert alone[0] > 0
    assert tracker.marker_relock_residual(425, warp, wrist, None, priors) == alone


@pytest.mark.parametrize("peeled", [420, 421])
def test_rejected_head_prior_stays_out_after_peel_leaves_three_nearly_collinear_stickers(peeled):
    px = _hidden_head_lifted({peeled: 0.012}, only=(420, 421, 422, 423))
    warp, kept, why, _ = _hidden_head_read(px, [_hidden_head_prior()], 4.0)
    assert warp.modalities_used == ("wrist_1",)
    assert why == ""
    assert kept.excluded_markers == (peeled,)
    assert kept.modalities_used == warp.modalities_used
    clean = _hidden_head_read(_HIDDEN_HEAD_PX, [], 4.0)[0]
    tip_ref = clean.rot.T @ (np.array([0.387, 0.058, 0.0605]) - clean.trans)
    assert np.linalg.norm((kept.rot - clean.rot) @ tip_ref + kept.trans - clean.trans) < 0.002


@pytest.mark.parametrize("add_agreeing_prior", [False, True], ids=["rejected", "one-of-two-from-same-source"])
def test_two_sticker_peel_checks_tilt_against_surviving_prior_or_seed(add_agreeing_prior):
    from unittest.mock import patch

    from tatbot_session.executor_page import _PageMixin

    clean = _hidden_head_read(_HIDDEN_HEAD_PX, [], 4.0)[0]
    a, b = (clean.rot @ np.mean(_HIDDEN_HEAD_REF[m], axis=0) + clean.trans for m in (420, 421))
    turn = Rotation.from_rotvec(np.radians(15.0) * (b - a) / np.linalg.norm(b - a)).as_matrix()
    priors = [CoarsePosePrior("headd", turn @ clean.rot, a + turn @ (clean.trans - a), 0.0015, 0.03)]
    if add_agreeing_prior:
        priors.append(CoarsePosePrior("headd", clean.rot, clean.trans, 0.0033, 0.066))
    px = _hidden_head_lifted({423: 0.012}, only=(420, 421, 423))
    with patch.object(_PageMixin, "_two_marker_tilt_why", wraps=_PageMixin._two_marker_tilt_why) as tilt:
        warp, kept, why, _ = _hidden_head_read(px, priors, 4.0)
    assert why == ""
    assert kept.excluded_markers == (423,)
    expected = ("wrist_1", "headd") if add_agreeing_prior else ("wrist_1",)
    assert warp.modalities_used == kept.modalities_used == expected
    tilt.assert_called_once()
    pre_rot = tilt.call_args.args[3]
    np.testing.assert_array_equal(pre_rot, clean.rot if add_agreeing_prior else _HIDDEN_HEAD_SEED[:, :3])
    assert np.degrees(Rotation.from_matrix(kept.rot @ clean.rot.T).magnitude()) < 2.0

def _rotated_forearm_fixture():
    """Anonymized 5-sticker curved-forearm geometry (wrist cluster + elbow cluster, partial overhead bias on the
    wrist cluster only) observed before and after a ~28 deg yaw, ~8.5 deg tilt, ~34 mm shift."""
    ref_frame = np.array([
        [0.05098, -0.99333, 0.10347, 0.39089],
        [0.96838, 0.0745, 0.23809, 0.03042],
        [-0.24421, 0.08806, 0.96572, 0.00952],
        [0.0, 0.0, 0.0, 1.0],
    ])
    ref_corners = {
        416: np.array([[0.48669, 0.0195, 0.00349], [0.5059, 0.01756, 0.0053],
                       [0.50293, -0.0011, 0.00413], [0.48441, 0.0005, 0.00358]]),
        417: np.array([[0.27293, 0.01862, 0.02738], [0.27517, 0.03771, 0.02402],
                       [0.29464, 0.03684, 0.02288], [0.29266, 0.01787, 0.02665]]),
        420: np.array([[0.47779, 0.02167, 0.00163], [0.46649, 0.02263, 0.00188],
                       [0.46746, 0.03311, -0.00216], [0.47867, 0.03232, -0.00191]]),
        421: np.array([[0.3151, 0.03281, 0.01961], [0.30304, 0.03322, 0.02036],
                       [0.30492, 0.04365, 0.01484], [0.31684, 0.0435, 0.01431]]),
        444: np.array([[0.49981, 0.02904, 0.00199], [0.48871, 0.02712, 0.00051],
                       [0.48793, 0.03756, -0.00369], [0.49906, 0.03922, -0.0027]]),
    }
    ref_bias = {
        416: np.array([[-0.00133, 0.00058, -0.0088], [-0.0016, -0.00026, -0.00917],
                       [-0.00145, 0.00119, -0.00807], [-0.00007, 0.00168, -0.00738]]),
        420: np.array([[-0.00101, 0.00138, -0.00826], [-0.00051, 0.00223, -0.00738],
                       [-0.00377, 0.00065, -0.01099], [-0.00254, 0.00087, -0.00994]]),
        444: np.array([[-0.00108, 0.00093, -0.00846], [-0.00097, 0.00168, -0.00791],
                       [-0.00293, 0.00048, -0.01053], [-0.00132, 0.00093, -0.00898]]),
    }
    ov_now = {
        416: np.array([[0.46921, 0.02343, -0.00524], [0.48513, 0.01267, -0.00339],
                       [0.47484, -0.00244, -0.00318], [0.45997, 0.00896, -0.00358]]),
        417: np.array([[0.28325, 0.12459, 0.02115], [0.28928, 0.1394, 0.0158],
                       [0.30558, 0.12972, 0.01461], [0.29685, 0.11399, 0.01885]]),
        420: np.array([[0.46328, 0.03015, -0.00594], [0.45265, 0.03584, -0.00688],
                       [0.4574, 0.04453, -0.01181], [0.46737, 0.03861, -0.01127]]),
        421: np.array([[0.32471, 0.11774, 0.01294], [0.31526, 0.12392, 0.0145],
                       [0.31969, 0.13247, 0.00817], [0.3288, 0.12635, 0.00653]]),
        444: np.array([[0.48554, 0.02566, -0.00632], [0.47533, 0.03003, -0.00734],
                       [0.47775, 0.03883, -0.01329], [0.48918, 0.03515, -0.01149]]),
    }
    wrist_now = {
        416: np.array([[0.46991, 0.0179, 0.001], [0.48583, 0.00714, 0.00285],
                       [0.47554, -0.00797, 0.00306], [0.46067, 0.00343, 0.00267]]),
        417: np.array([[0.28091, 0.11679, 0.02614], [0.29043, 0.13328, 0.02268],
                       [0.30679, 0.12355, 0.0211], [0.29766, 0.10717, 0.02534]]),
        420: np.array([[0.46318, 0.02725, -0.00031], [0.45353, 0.03343, 0.00031],
                       [0.45892, 0.04236, -0.00441], [0.46875, 0.03642, -0.00419]]),
        421: np.array([[0.32619, 0.11185, 0.01955], [0.31605, 0.11749, 0.02046],
                       [0.32094, 0.12606, 0.0145], [0.33111, 0.12054, 0.01386]]),
        444: np.array([[0.48624, 0.02013, -0.00007], [0.47603, 0.0245, -0.00109],
                       [0.47846, 0.03329, -0.00704], [0.48988, 0.02962, -0.00525]]),
    }
    return ref_frame, ConstellationReference(ref_corners, ref_bias), ov_now, wrist_now


def _calibrated_view(ref, rot, trans):
    """What an overhead whose bias is `ref`'s calibration reads of `ref` moved by (rot, trans): each calibrated
    sticker offset by its own per-corner bias, an uncalibrated one by the calibrated stickers' mean."""
    mean_b = np.mean([b.mean(axis=0) for b in ref.overhead_bias.values()], axis=0)
    return {m: c @ rot.T + trans + ref.overhead_bias.get(m, np.broadcast_to(mean_b, (4, 3)))
            for m, c in ref.corners_base.items()}


def test_align_reference_to_overhead_fits_3d_tilt_and_height_with_partial_bias_across_large_yaw():
    """Stored-reference re-registration with transfer_bias=True fits full 3D tilt + height + yaw across all observed
    stickers (even when overhead_bias is only populated on the wrist cluster), without letting unrotated per-corner
    bias skew the pose across large yaws."""
    from tatbot_session.constellation import align_reference_to_overhead, kabsch_se3

    ref_frame, ref, ov_now, wrist_now = _rotated_forearm_fixture()

    # 1) Synthetic exact 3D move: 28 deg yaw + 8.5 deg pitch/roll + 34 mm shift, the overhead biased as calibrated
    r_syn = Rotation.from_euler("zyx", [28.0, 7.0, -5.0], degrees=True).as_matrix()
    t_syn = np.array([-0.018, 0.026, 0.012])
    ov_syn = _calibrated_view(ref, r_syn, t_syn)
    aligned_syn = align_reference_to_overhead(ref, ov_syn, min_markers=2, transfer_bias=True)
    assert aligned_syn is not None
    rot_s, trans_s = aligned_syn
    t_mat = np.eye(4)
    t_mat[:3, :3], t_mat[:3, 3] = rot_s, trans_s
    t_true = np.eye(4)
    t_true[:3, :3], t_true[:3, 3] = r_syn, t_syn
    f_got, f_true = t_mat @ ref_frame, t_true @ ref_frame
    for pt_local in ([0.0, 0.0, 0.0, 1.0], [-0.024, -0.034, 0.0, 1.0]):
        assert np.linalg.norm((f_got @ pt_local)[:3] - (f_true @ pt_local)[:3]) < 5e-4
    assert np.degrees(Rotation.from_matrix(f_got[:3, :3].T @ f_true[:3, :3]).magnitude()) < 0.2

    # Coherent +-1.5 mm corner tilt perturbation on all 5 tags stays tightly bounded (< 1.0 deg, < 0.5 mm)
    corner_noise = np.array([[0.0, 0.0, 0.0015], [0.0, 0.0, 0.0015], [0.0, 0.0, -0.0015], [0.0, 0.0, -0.0015]])
    ov_noisy = {m: c + corner_noise for m, c in ov_syn.items()}
    aligned_noisy = align_reference_to_overhead(ref, ov_noisy, min_markers=2, transfer_bias=True)
    assert aligned_noisy is not None
    t_noisy = np.eye(4)
    t_noisy[:3, :3], t_noisy[:3, 3] = aligned_noisy
    f_noisy = t_noisy @ ref_frame
    for pt_local in ([0.0, 0.0, 0.0, 1.0], [-0.024, -0.034, 0.0, 1.0]):
        assert np.linalg.norm((f_noisy @ pt_local)[:3] - (f_true @ pt_local)[:3]) < 5e-4
    assert np.degrees(Rotation.from_matrix(f_noisy[:3, :3].T @ f_true[:3, :3]).magnitude()) < 1.0

    # 90 deg yaw: the per-corner calibration of the wrist stickers carries the 3D fit
    r_90 = Rotation.from_euler("zyx", [90.0, 6.0, -4.0], degrees=True).as_matrix()
    ov_90 = _calibrated_view(ref, r_90, t_syn)
    aligned_90 = align_reference_to_overhead(ref, ov_90, min_markers=2, transfer_bias=True)
    assert aligned_90 is not None
    assert np.degrees(Rotation.from_matrix(aligned_90[0].T @ r_90).magnitude()) < 0.2

    # 2) Anonymized recorded forearm fixture (span1 = 20.21 mm >= 20 mm): compare against 5-ID & 3-wrist proxies
    shared = sorted(ref.corners_base)
    r_ref, t_ref = kabsch_se3(
        np.vstack([ref.corners_base[m] for m in shared]),
        np.vstack([wrist_now[m] for m in shared]),
    )
    t_ref_mat = np.eye(4)
    t_ref_mat[:3, :3], t_ref_mat[:3, 3] = r_ref, t_ref
    f_truth = t_ref_mat @ ref_frame

    aligned_rec = align_reference_to_overhead(ref, ov_now, min_markers=2, transfer_bias=True)
    assert aligned_rec is not None
    t_rec = np.eye(4)
    t_rec[:3, :3], t_rec[:3, 3] = aligned_rec
    f_rec = t_rec @ ref_frame
    normal_err_deg = float(np.degrees(np.arccos(np.clip(f_rec[:3, 2] @ f_truth[:3, 2], -1.0, 1.0))))
    total_rot_deg = float(np.degrees(Rotation.from_matrix(f_rec[:3, :3].T @ f_truth[:3, :3]).magnitude()))
    assert normal_err_deg <= 1.5
    assert total_rot_deg <= 1.5
    wrist_ids = [417, 420, 421]
    r_w, t_w = kabsch_se3(
        np.vstack([ref.corners_base[m] for m in wrist_ids]),
        np.vstack([wrist_now[m] for m in wrist_ids]),
    )
    t_w_mat = np.eye(4)
    t_w_mat[:3, :3], t_w_mat[:3, 3] = r_w, t_w
    f_w = t_w_mat @ ref_frame
    assert float(np.degrees(np.arccos(np.clip(f_rec[:3, 2] @ f_w[:3, 2], -1.0, 1.0)))) <= 2.2


def test_setup_constellation_stored_reference_reanchors_bias_and_keeps_move_watch_consistent(tmp_path):
    """Re-registering a stored reference with partial overhead_bias onto a rotated/tilted limb fits 3D tilt+height
    across all observed stickers, re-anchors bias, and keeps post-setup move watch free of false stops across subsets."""
    from pathlib import Path
    from types import SimpleNamespace

    from tatbot_session.executor import ArmExecutor

    ref_frame, ref, _, _ = _rotated_forearm_fixture()
    r_syn = Rotation.from_euler("zyx", [28.0, 7.0, -5.0], degrees=True).as_matrix()
    t_syn = np.array([-0.018, 0.026, 0.012])
    ov_moved = _calibrated_view(ref, r_syn, t_syn)
    t_true = np.eye(4)
    t_true[:3, :3], t_true[:3, 3] = r_syn, t_syn
    f_true = t_true @ ref_frame

    clock = _RunningClock(100.0)
    frames = [(98.0 + 0.2 * i, OverheadObservation(ov_moved)) for i in range(10)]
    ex = state.bare(ArmExecutor)
    ex.repo = Path(__file__).resolve().parents[3]
    ex.arm, ex.run_dir, ex.clock = "xarm", tmp_path, clock
    ex._sensing = SimpleNamespace(wrist="none")
    ex._cap_for = lambda *a: None
    ex.stack = {"page": {"source": "constellation", "size_m": [0.06, 0.14],
                         "constellation": {"wait_for_entry_s": 0.0},
                         "track": {"stop_m": 0.005}}}
    ex.stopping = lambda: False
    ex.waiting_sheet = False
    ex.event = lambda *a, **k: None
    ex._constellation_fiducial_cfg = lambda: (set(ref.corners_base), [0.012, 0.020], 0.012)
    ex.node = SimpleNamespace(
        wait_constellation_overhead=lambda *a, **k: OverheadObservation(ov_moved),
        measured_constellations=lambda arm, since: [(t, obs) for t, obs in frames if since < t <= clock.t],
        head_pose=lambda *a, **k: None,
    )
    program = {"page": {"constellation": {
        "frame": ref_frame.tolist(),
        "overhead": ref_frame.tolist(),
        "profile": "forearm_medium",
        "reference": ref.to_dict(),
    }}, "ops": []}

    ex._setup_constellation_page(program, touch=False, ledger=None)

    # Centre and low-corner frame alignment must match 3D truth
    for pt_local in ([0.0, 0.0, 0.0, 1.0], [-0.024, -0.034, 0.0, 1.0]):
        assert np.linalg.norm((ex.camera @ pt_local)[:3] - (f_true @ pt_local)[:3]) < 5e-4
    assert np.degrees(Rotation.from_matrix(ex.camera[:3, :3].T @ f_true[:3, :3]).magnitude()) < 0.2
    # Re-anchored reference now covers all 5 observed stickers in overhead_bias
    assert sorted(ex._constellation_ref.overhead_bias) == [416, 417, 420, 421, 444]

    # Post-setup move watch on the still limb must stay silent across occluded subsets (no false move stop!)
    ex.used = lambda corr=None: ex.camera @ (np.eye(4) if corr is None else corr)
    ex._slid_overhead = lambda: ex._setup_slid
    ex.MOVED_RAD = np.radians(5.0)
    ex.WATCH_RISE_M = 0.005
    ex.WATCH_POSES = 3
    ex._wrist_led = 0.0
    ex._still_from = 0.0
    draw_pts = np.array([[-0.024, -0.034], [0.0, 0.0], [0.010, 0.020]])
    for subset in ([416, 417, 420, 421, 444], [416, 420, 444], [417, 421], [416, 417]):
        clock.t += 1.0
        frames[:] = [(clock.t - 0.1 * k, OverheadObservation({m: ov_moved[m] for m in subset})) for k in range(3, 0, -1)]
        assert ex._moved_by_constellation(draw_pts) == "", subset

    # A real +12 mm shift after setup is still caught cleanly
    clock.t += 1.0
    ov_shifted = {m: c + np.array([0.012, 0.0, 0.0]) for m, c in ov_moved.items()}
    frames[:] = [(clock.t - 0.1 * k, OverheadObservation(ov_shifted)) for k in range(3, 0, -1)]
    assert "constellation overhead reads the sheet" in ex._moved_by_constellation(draw_pts)


def test_carry_configured_constellation_frame_strips_overhead_bias_on_wrist_scan():
    """_carry_configured_constellation_frame aligns wrist-triangulated corners directly without subtracting
    overhead_bias or dropping elbow stickers lacking overhead_bias."""
    from tatbot_session.constellation import kabsch_se3
    from tatbot_session.executor_page import _PageMixin

    ref_frame, cfg_ref, ov_now, wrist_now = _rotated_forearm_fixture()
    cfg = {"frame": ref_frame.tolist(), "overhead": ref_frame.tolist(), "reference": cfg_ref.to_dict()}
    shared = sorted(cfg_ref.corners_base)

    # 20-corner wrist-to-wrist Kabsch is the exact wrist-to-wrist carry
    r_20, t_20 = kabsch_se3(
        np.vstack([cfg_ref.corners_base[m] for m in shared]),
        np.vstack([wrist_now[m] for m in shared]),
    )
    t_20_mat = np.eye(4)
    t_20_mat[:3, :3], t_20_mat[:3, 3] = r_20, t_20
    expected_20 = t_20_mat @ ref_frame

    r_ctr, t_ctr = kabsch_se3(
        np.array([cfg_ref.corners_base[m].mean(axis=0) for m in shared]),
        np.array([wrist_now[m].mean(axis=0) for m in shared]),
    )
    t_ctr_mat = np.eye(4)
    t_ctr_mat[:3, :3], t_ctr_mat[:3, 3] = r_ctr, t_ctr
    expected_ctr = t_ctr_mat @ ref_frame

    for scanned in (
        ConstellationReference(wrist_now),
        ConstellationReference(wrist_now, {m: ov_now[m] - wrist_now[m] for m in shared}),
    ):
        carried = _PageMixin._carry_configured_constellation_frame(cfg, scanned, anchor=None)
        assert np.linalg.norm(carried[:3, 3] - expected_20[:3, 3]) < 1e-6
        assert np.degrees(Rotation.from_matrix(carried[:3, :3].T @ expected_20[:3, :3]).magnitude()) < 1e-4
        assert np.linalg.norm(carried[:3, 3] - expected_ctr[:3, 3]) < 1.0e-3
        assert np.degrees(Rotation.from_matrix(carried[:3, :3].T @ expected_ctr[:3, :3]).magnitude()) < 2.0


def test_carry_configured_constellation_frame_preserves_bias_on_raw_overhead_fallback():
    """When _scan_constellation_views falls back to raw overhead D555 corners (no wrist, no supported wrist view,
    or disjoint wrist views discarded), _carry_configured_constellation_frame preserves cfg_ref's overhead bias."""
    from tatbot_session.constellation import triangulate_reference_aligned
    from tatbot_session.executor import ArmExecutor
    from tatbot_session.executor_page import _PageMixin

    sq = np.array([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]], float) * 0.010
    grid = {m: sq + [x, y, 0.0] for m, (x, y) in enumerate([(-0.05, -0.05), (-0.05, 0.05), (0.05, -0.05), (0.05, 0.05)])}
    bias = {m: np.tile([0.0, 0.0, -0.009], (4, 1)) for m in grid}
    cfg_ref = ConstellationReference(grid, bias)
    ov = {m: p + bias[m] for m, p in grid.items()}
    cfg = {"frame": np.eye(4).tolist(), "reference": cfg_ref.to_dict()}

    # 1) No-wrist fallback via _scan_constellation_views
    ex = state.bare(ArmExecutor)
    ex._constellation_wrist_active = lambda: False
    fresh, _ = ex._scan_constellation_views(np.eye(4), ov, set(grid), [0.012, 0.020], 0.020, {}, None)
    assert ex._constellation_setup_rms_px is None
    for kw in ({}, {"overhead_only": True}):
        carried = _PageMixin._carry_configured_constellation_frame(cfg, fresh, anchor=None, **kw)
        assert np.linalg.norm(carried[:3, 3]) < 1e-9

    # 2) Empty / disjoint wrist views discarded before triangulation (returns raw overhead seed + rms=None)
    fresh_empty, rms = triangulate_reference_aligned(ov, [], overhead_corners=ov, marker_sizes_m=0.020)
    assert rms is None
    carried_empty = _PageMixin._carry_configured_constellation_frame(cfg, fresh_empty, anchor=None)
    assert np.linalg.norm(carried_empty[:3, 3]) < 1e-9

    # 3) Explicit wrist-reconstructed scan with zero overhead bias still strips cfg_ref bias
    zero_bias_wrist = ConstellationReference(grid, {m: np.zeros((4, 3)) for m in grid})
    carried_wrist = _PageMixin._carry_configured_constellation_frame(
        cfg, zero_bias_wrist, anchor=None, overhead_only=False,
    )
    assert np.linalg.norm(carried_wrist[:3, 3]) < 1e-9


def test_reanchor_reference_bias_preserves_pre_setup_peel_stop_and_still_limb_watch(tmp_path):
    """Re-anchoring setup bias must never absorb pre-setup sticker peel residuals (preserving peel stop), while
    a rotated stored-reference setup on a still recorded limb keeps live move-watch silent across subsets."""
    from pathlib import Path
    from types import SimpleNamespace

    from tatbot_session.constellation import (
        ConstellationTracker,
        align_reference_to_overhead,
        reanchor_reference_bias,
    )
    from tatbot_session.executor import ArmExecutor

    # 1) Pre-setup peel on 4-sticker scalp fixture (+15 mm on 414, +22.5 mm on 415) must still trigger peel stop
    corners = _make_scalp_constellation()
    ref_scalp = ConstellationReference(corners, {m: np.zeros((4, 3)) for m in corners})
    peeled = {m: p + [0.0, 0.0, {414: 0.015, 415: 0.0225}.get(m, 0.0)] for m, p in corners.items()}
    rt = align_reference_to_overhead(ref_scalp, peeled, transfer_bias=True)
    assert rt is not None
    active = reanchor_reference_bias(ref_scalp, peeled)
    trk = ConstellationTracker(active, profile="scalp_rigid")
    trk.set_seed_pose(*rt)
    obs = OverheadObservation(peeled, captured_at=1.0)
    warp = trk.update(overhead=obs)
    assert warp.locked
    assert warp.peel_flags and max(warp.peel_flags.values()) > 24.0
    ex_peel = state.bare(ArmExecutor)
    clean_warp, reason = ex_peel._evaluate_constellation_peel(trk, warp, overhead=obs, commit=False)
    assert clean_warp is None
    assert "constellation sticker peel gate" in reason

    # 2) Recorded rotated forearm setup keeps move-watch silent across all occluded subsets (incl. elbow-only [417, 421])
    ref_frame, ref_arm, ov_now, _ = _rotated_forearm_fixture()
    clock = _RunningClock(200.0)
    frames = [(198.0 + 0.2 * i, OverheadObservation(ov_now)) for i in range(10)]
    ex = state.bare(ArmExecutor)
    ex.repo = Path(__file__).resolve().parents[3]
    ex.arm, ex.run_dir, ex.clock = "xarm", tmp_path, clock
    ex._sensing = SimpleNamespace(wrist="none")
    ex._cap_for = lambda *a: None
    ex.stack = {"page": {"source": "constellation", "size_m": [0.06, 0.14],
                         "constellation": {"wait_for_entry_s": 0.0},
                         "track": {"stop_m": 0.005}}}
    ex.stopping = lambda: False
    ex.waiting_sheet = False
    ex.event = lambda *a, **k: None
    ex._constellation_fiducial_cfg = lambda: (set(ref_arm.corners_base), [0.012, 0.020], 0.012)
    ex.node = SimpleNamespace(
        wait_constellation_overhead=lambda *a, **k: OverheadObservation(ov_now),
        measured_constellations=lambda arm, since: [(t, o) for t, o in frames if since < t <= clock.t],
        head_pose=lambda *a, **k: None,
    )
    program = {"page": {"constellation": {
        "frame": ref_frame.tolist(),
        "overhead": ref_frame.tolist(),
        "profile": "forearm_medium",
        "reference": ref_arm.to_dict(),
    }}, "ops": []}
    ex._setup_constellation_page(program, touch=False, ledger=None)
    ex.used = lambda corr=None: ex.camera @ (np.eye(4) if corr is None else corr)
    ex._slid_overhead = lambda: ex._setup_slid
    ex.MOVED_RAD = np.radians(5.0)
    ex.WATCH_RISE_M = 0.005
    ex.WATCH_POSES = 3
    ex._wrist_led = 0.0
    ex._still_from = 0.0
    draw_pts = np.array([[-0.024, -0.034], [0.0, 0.0], [0.010, 0.020]])
    for subset in ([416, 417, 420, 421, 444], [416, 420, 444], [417, 421], [416, 417], [416, 444]):
        clock.t += 1.0
        frames[:] = [(clock.t - 0.1 * k, OverheadObservation({m: ov_now[m] for m in subset})) for k in range(3, 0, -1)]
        assert ex._moved_by_constellation(draw_pts) == "", subset
    clock.t += 1.0
    shifted = {m: c + np.array([0.012, 0.0, 0.0]) for m, c in ov_now.items()}
    frames[:] = [(clock.t - 0.1 * k, OverheadObservation(shifted)) for k in range(3, 0, -1)]
    assert "constellation overhead reads the sheet" in ex._moved_by_constellation(draw_pts)


def test_live_move_watch_preserves_per_corner_bias_and_trips_on_real_rotation():
    """Default live path (transfer_bias=False) preserves full (4, 3) per-corner overhead bias so a stationary
    calibrated sheet reads 0 deg / 0 mm RMS and a real 5.5 deg yaw trips the 5 deg move-watch threshold."""
    from tatbot_session.executor import ArmExecutor

    sq = np.array([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]], float) * 0.010
    corners = {i: sq + [x, 0.0, 0.0] for i, x in enumerate([-0.012, 0.012])}
    slip = Rotation.from_euler("z", -2.0, degrees=True).as_matrix()
    bias = dict.fromkeys(corners, sq @ slip.T - sq)
    ref = ConstellationReference(corners, bias)
    ex = state.bare(ArmExecutor)
    ex._constellation_ref = ref
    ex.camera = np.eye(4)
    ex.used = lambda: ex.camera
    ex.stack = {"page": {"track": {"stop_m": 0.005}}}
    pts = np.array([[0.0, 0.0], [0.020, 0.0]])

    for turn_deg, expect_trip in ((0.0, False), (5.5, True)):
        rot = Rotation.from_euler("z", turn_deg, degrees=True).as_matrix()
        raw = {m: p @ rot.T + bias[m] for m, p in corners.items()}
        ex._fresh_constellation_obs = lambda _, r=raw: [(k, OverheadObservation(r)) for k in range(1, 6)]
        pose = ex._constellation_overhead_poses(0)[-1][1]
        est_deg = float(np.degrees(Rotation.from_matrix(pose[:3, :3]).magnitude()))
        diffs = np.vstack([corners[m] @ pose[:3, :3].T + pose[:3, 3] - (raw[m] - bias[m]) for m in corners])
        rmse_mm = float(1000.0 * np.sqrt(np.mean(np.sum(diffs ** 2, axis=1))))
        assert est_deg == pytest.approx(turn_deg, abs=1e-4)
        assert rmse_mm < 1e-9
        why = ex._moved_by_constellation(pts)
        assert bool(why) is expect_trip
        if expect_trip:
            assert "5.5 deg" in why


def test_align_reference_to_overhead_transfer_bias_requires_observed_support_and_consistency():
    """Bias transfer requires at least one observed calibrated marker, excludes absent outliers from the transferred
    mean, rejects self-inconsistent per-marker second passes, and stays continuous on static calibrated triples."""
    from types import SimpleNamespace

    from tatbot_session.constellation import align_reference_to_overhead, still_overhead_corners
    from tatbot_session.executor import ArmExecutor

    sq = np.array([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]], float) * 0.010
    grid = {m: sq + [x, y, 0.0] for m, (x, y) in enumerate([(-0.05, -0.05), (-0.05, 0.05), (0.05, -0.05), (0.05, 0.05)])}

    # 1) Absent calibrated sticker (+16 mm) with only uncalibrated stickers visible -> lock refused
    ref_disjoint = ConstellationReference(grid, {0: np.tile([0.0, 0.0, 0.016], (4, 1))})
    ov_uncal = {m: grid[m] for m in (2, 3)}
    ex = state.bare(ArmExecutor)
    ex.clock = object()
    ex.node = SimpleNamespace(measured_constellations=lambda *_: [])
    ex._fresh_constellation_obs = lambda _: [(k, OverheadObservation(ov_uncal)) for k in range(5)]
    ex._still_constellation_overhead = lambda wanted, since, need, calibrated=None: still_overhead_corners(
        ex._fresh_constellation_obs(0), wanted, need=need, calibrated=calibrated,
    )
    assert ex._try_reference_overhead_lock(ref_disjoint, set(grid), [0.020]) is None

    # 2) Two visible calibrated stickers agree + one uncalibrated visible + absent +24 mm outlier -> 0 mm shift
    ref_outlier = ConstellationReference(
        grid, {0: np.zeros((4, 3)), 1: np.zeros((4, 3)), 2: np.tile([0.0, 0.0, 0.024], (4, 1))},
    )
    rt_out = align_reference_to_overhead(ref_outlier, {m: grid[m] for m in (0, 1, 3)}, min_markers=2, transfer_bias=True)
    assert rt_out is not None
    assert np.linalg.norm(rt_out[1]) < 1e-9

    # 3) Per-marker calibration is kept, never swapped for a uniform offset that fits better: biases encoding a
    #    12 deg turn read an unchanged grid 12 deg turned, as the live watch reads it, and continuously so
    rot12 = Rotation.from_euler("x", 12.0, degrees=True).as_matrix()
    turns = []
    for um in (0.0, 1.0, 200.0):
        b12 = {m: np.tile(p.mean(axis=0) - p.mean(axis=0) @ rot12.T + [0.0, 0.0, um * 1e-6 * (-1) ** m], (4, 1))
               for m, p in grid.items()}
        rt_12 = align_reference_to_overhead(ConstellationReference(grid, b12), grid, transfer_bias=True)
        assert rt_12 is not None
        turns.append(float(np.degrees(Rotation.from_matrix(rt_12[0]).magnitude())))
    assert min(turns) > 10.0 and max(turns) - min(turns) < 0.5

    # 4) Static calibrated narrow triangle stays at 0 deg across dz = 1.8, 2.0, 3.0 mm (both span1=17.5 & 20.5 mm)
    for span1 in (0.0175, 0.0205):
        tri = {i: sq * 0.6 + c for i, c in enumerate([(-0.05, 0.0, 0.0), (0.05, 0.0, 0.0), (0.0, span1 * np.sqrt(1.5), 0.0)])}
        for dz in (0.0018, 0.0020, 0.0030):
            b_tri = {m: np.tile([0.0, 0.0, dz if m == 2 else 0.0], (4, 1)) for m in tri}
            obs_tri = {m: p + b_tri[m] for m, p in tri.items()}
            rt_tri = align_reference_to_overhead(ConstellationReference(tri, b_tri), obs_tri, transfer_bias=True)
            assert rt_tri is not None
            assert float(np.degrees(Rotation.from_matrix(rt_tri[0]).magnitude())) < 1e-6

    # 5) Genuine large rigid move (12 deg + 40 mm) on distant calibrated grid is preserved accurately
    far = {m: p + [0.4, 0.0, 0.0] for m, p in grid.items()}
    pivot = np.vstack(list(far.values())).mean(axis=0)
    r_big = Rotation.from_euler("zyx", [12.0, -4.0, 3.0], degrees=True).as_matrix()
    t_big = pivot - r_big @ pivot + np.array([0.040, -0.015, 0.010])
    mean_b = np.array([0.002, -0.003, -0.008])
    b_far = {m: np.tile(mean_b, (4, 1)) for m in far}
    ov_big = {m: p @ r_big.T + t_big + mean_b for m, p in far.items()}
    rt_big = align_reference_to_overhead(ConstellationReference(far, b_far), ov_big, transfer_bias=True)
    assert rt_big is not None
    assert float(np.degrees(Rotation.from_matrix(rt_big[0].T @ r_big).magnitude())) < 1e-4
    assert float(np.linalg.norm(rt_big[0] @ pivot + rt_big[1] - (r_big @ pivot + t_big))) < 1e-6


def test_align_reference_to_overhead_rejects_upside_down_narrow_triple_and_bounds_depth_noise():
    """Narrow 3-marker layouts must reject upside-down centroid Kabsch poses that contradict upright decoded tag
    normals/corners, and keep 2 mm depth noise below 5 deg across the narrow span1 band."""
    from tatbot_session.constellation import align_reference_to_overhead

    sq = np.array([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]], float) * 0.006
    for span1 in (0.0, 0.01699, 0.01701, 0.02001):
        tri = {i: sq + c for i, c in enumerate([(-0.05, 0.0, 0.0), (0.05, 0.0, 0.0), (0.0, span1 * np.sqrt(1.5), 0.0)])}
        ref = ConstellationReference(tri)
        # Mirrored 3rd centre across baseline while all decoded tag corners/normals remain upright -> never 180 deg
        reflected = {m: p + ([0.0, -2.0 * tri[2].mean(axis=0)[1], 0.0] if m == 2 else 0.0) for m, p in tri.items()}
        for tb in (False, True):
            rt_ref = align_reference_to_overhead(ref, reflected, transfer_bias=tb)
            assert rt_ref is not None
            assert np.linalg.det(rt_ref[0]) == pytest.approx(1.0, abs=1e-6)
            assert float(np.degrees(Rotation.from_matrix(rt_ref[0]).magnitude())) < 1.0
        # 2 mm depth perturbation on 3rd marker: 0 deg at span1 <= 17.01 mm, < 5 deg at 20.01 mm
        noisy = {m: p + ([0.0, 0.0, 0.002] if m == 2 else 0.0) for m, p in tri.items()}
        for tb in (False, True):
            rt_n = align_reference_to_overhead(ref, noisy, transfer_bias=tb)
            assert rt_n is not None
            ang = float(np.degrees(Rotation.from_matrix(rt_n[0]).magnitude()))
            if span1 <= 0.01701:
                assert ang < 1e-6
            else:
                assert ang < 5.0


def test_still_constellation_moves_accepts_changing_subsets_after_rotated_setup(tmp_path):
    """Post-stop stillness wait (_still_constellation_moves) accepts a stationary recorded forearm sheet across
    alternating marker subsets ([all 5] and elbow-only [417, 421]), including after a post-stop rigid move and
    for disjoint subsets via the slid watch frame, while still rejecting a moving sheet."""
    from pathlib import Path
    from types import SimpleNamespace

    from tatbot_session.constellation import align_reference_to_overhead, reanchor_reference_bias
    from tatbot_session.executor import ArmExecutor

    ref_frame, ref, ov_now, _ = _rotated_forearm_fixture()
    rt = align_reference_to_overhead(ref, ov_now, min_markers=2, transfer_bias=True)
    assert rt is not None
    anchored = reanchor_reference_bias(ref, ov_now)
    slid = np.eye(4)
    slid[:3, :3], slid[:3, 3] = rt
    common = sorted(ov_now)
    seq = [common, [417, 421], common, [417, 421], common]
    pts = np.array([[0.0, 0.0], [-0.024, -0.034]])

    ex = state.bare(ArmExecutor)
    ex.overhead = ref_frame
    ex.slid = slid
    ex._setup_slid = slid.copy()
    ex.camera = slid @ ref_frame
    ex.used = lambda: ex.camera
    ex._constellation_ref = anchored

    # 1) Stationary alternating subsets at setup pose -> accepted cleanly
    obs_still = [(i + 1.0, OverheadObservation({m: ov_now[m] for m in g})) for i, g in enumerate(seq)]
    ex._fresh_constellation_obs = lambda _: obs_still
    res = ex._still_constellation_moves(pts, 0.0)
    assert res is not None and res[1] == pytest.approx(1.0)

    # 2) Stationary alternating subsets after a further 20 deg + 30 mm post-stop move -> still accepted
    r_post = Rotation.from_euler("zyx", [20.0, -5.0, 4.0], degrees=True).as_matrix()
    t_post = np.array([0.030, -0.020, 0.015])
    ov_post = {m: p @ r_post.T + t_post for m, p in ov_now.items()}
    obs_post = [(i + 1.0, OverheadObservation({m: ov_post[m] for m in g})) for i, g in enumerate(seq)]
    ex._fresh_constellation_obs = lambda _: obs_post
    assert ex._still_constellation_moves(pts, 0.0) is not None

    # 3) Moving sheet (+6 mm per exposure) on alternating subsets -> rejected
    obs_moving = [
        (i + 1.0, OverheadObservation({m: ov_now[m] + [0.006 * i, 0.0, 0.0] for m in g}))
        for i, g in enumerate(seq)
    ]
    ex._fresh_constellation_obs = lambda _: obs_moving
    assert ex._still_constellation_moves(pts, 0.0) is None

    # 4) Disjoint alternating subsets ([416, 420, 444] vs [417, 421]) after full setup -> watch frame fallback accepts
    clock = _RunningClock(300.0)
    frames = [(298.0 + 0.2 * i, OverheadObservation(ov_now)) for i in range(10)]
    ex2 = state.bare(ArmExecutor)
    ex2.repo = Path(__file__).resolve().parents[3]
    ex2.arm, ex2.run_dir, ex2.clock = "xarm", tmp_path, clock
    ex2._sensing = SimpleNamespace(wrist="none")
    ex2._cap_for = lambda *a: None
    ex2.stack = {"page": {"source": "constellation", "size_m": [0.06, 0.14],
                          "constellation": {"wait_for_entry_s": 0.0},
                          "track": {"stop_m": 0.005}}}
    ex2.stopping = lambda: False
    ex2.waiting_sheet = False
    ex2.event = lambda *a, **k: None
    ex2._constellation_fiducial_cfg = lambda: (set(ref.corners_base), [0.012, 0.020], 0.012)
    ex2.node = SimpleNamespace(
        wait_constellation_overhead=lambda *a, **k: OverheadObservation(ov_now),
        measured_constellations=lambda arm, since: [(t, o) for t, o in frames if since < t <= clock.t],
        head_pose=lambda *a, **k: None,
    )
    prog = {"page": {"constellation": {
        "frame": ref_frame.tolist(), "overhead": ref_frame.tolist(),
        "profile": "forearm_medium", "reference": ref.to_dict(),
    }}, "ops": []}
    ex2._setup_constellation_page(prog, touch=False, ledger=None)
    ex2.used = lambda: ex2.camera
    disjoint_seq = [[416, 420, 444], [417, 421], [416, 420, 444], [417, 421], [416, 420, 444]]
    clock.t += 5.0
    frames[:] = [
        (clock.t - 0.1 * (5 - i), OverheadObservation({m: ov_now[m] for m in g}))
        for i, g in enumerate(disjoint_seq)
    ]
    assert ex2._still_constellation_moves(pts, clock.t - 1.0) is not None


def _setup_shifted_watch_executor(ref, raw, setup_ids, *, frame=None):
    """Build a real ArmExecutor laid via _setup_constellation_page on `setup_ids` of `raw`."""
    from pathlib import Path
    from types import SimpleNamespace

    from tatbot_session.executor import ArmExecutor

    frame_m = np.eye(4) if frame is None else np.asarray(frame, float)
    clock = _RunningClock(100.0)
    frames = [(98.0 + 0.2 * i, OverheadObservation({m: raw[m] for m in setup_ids})) for i in range(10)]
    ex = state.bare(ArmExecutor)
    ex.arm, ex.clock = "xarm", clock
    ex.repo, ex.run_dir = Path(__file__).resolve().parents[3], None
    ex._sensing = SimpleNamespace(wrist="none")
    ex._cap_for = lambda *a: None
    ex.stack = {"page": {"source": "constellation", "size_m": [0.06, 0.14],
                         "constellation": {"wait_for_entry_s": 0.0},
                         "track": {"stop_m": 0.005}}}
    ex.stopping = lambda: False
    ex.waiting_sheet = False
    ex.event = lambda *a, **k: None
    ex._constellation_fiducial_cfg = lambda: (set(ref.corners_base), [0.012, 0.020], 0.012)
    ex.node = SimpleNamespace(
        wait_constellation_overhead=lambda *a, **k: OverheadObservation(raw),
        measured_constellations=lambda arm, since: [(t, o) for t, o in frames if since < t <= clock.t],
        head_pose=lambda *a, **k: None,
    )
    prog = {"page": {"constellation": {
        "frame": frame_m.tolist(), "overhead": frame_m.tolist(),
        "reference": ref.to_dict(), "profile": "scalp_rigid",
    }}, "ops": []}
    ex._setup_constellation_page(prog)
    return ex, frames, clock


def test_move_watch_resolves_non_setup_calibrated_markers_and_rejects_stale_vouch():
    """Exposures showing active calibrated stickers unseen at setup still align and trip the move watch,
    and a newer unalignable exposure never lets an older stationary pose vouch."""
    sq = 0.006 * np.array([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]], float)
    ids = [416, 417, 420, 421, 444]
    coords = [(-0.05, -0.05), (-0.05, 0.05), (0.05, -0.05), (0.05, 0.05), (0.0, 0.0)]
    grid = {m: sq + [x, y, 0.0] for m, (x, y) in zip(ids, coords, strict=True)}
    raw = {m: p + [0.025, 0.006, 0.0] for m, p in grid.items()}
    ref = ConstellationReference(grid, {m: np.zeros((4, 3)) for m in grid})
    pts = np.array([[0.0, 0.0], [0.02, 0.01]])

    ex, frames, clock = _setup_shifted_watch_executor(ref, raw, [416, 417, 420])
    moved = {m: p + [0.012, 0.0, 0.0] for m, p in raw.items()}

    # Prior stationary [416, 417] followed by 5 moved [416, 421] (or completely disjoint [421, 444])
    for draw_ids in ([416, 421], [421, 444]):
        clock.t += 2.0
        obs_seq = [OverheadObservation({m: raw[m] for m in (416, 417)})] + [
            OverheadObservation({m: moved[m] for m in draw_ids}) for _ in range(5)
        ]
        frames[:] = [(clock.t - 0.12 * (len(obs_seq) - 1 - i), o) for i, o in enumerate(obs_seq)]
        since = frames[0][0] - 0.001
        ex.overhead_at = since
        poses = ex._constellation_overhead_poses(since)
        assert len(poses) == 6
        assert "12.0 mm" in ex._moved_by_constellation(pts)
        assert ex._constellation_overhead_vouches(pts, since) is False

    # Newer unalignable exposure (1 marker only, or >30 mm non-rigid deformation) blocks stale vouch
    for bad_obs in (
        OverheadObservation({416: raw[416]}),
        OverheadObservation({416: raw[416], 417: raw[417] + [0.0, 0.0, 0.090]}),
    ):
        clock.t += 2.0
        frames[:] = [
            (clock.t - 0.24, OverheadObservation({m: raw[m] for m in (416, 417)})),
            (clock.t - 0.12, bad_obs),
        ]
        since = frames[0][0] - 0.001
        ex.overhead_at = since
        assert ex._constellation_overhead_vouches(pts, since) is False

    # N3: uncalibrated marker does not satisfy calibrated min_markers=2
    ref_part = ConstellationReference(grid, {416: np.zeros((4, 3)), 417: np.zeros((4, 3))})
    ex._constellation_ref = ref_part
    ex._constellation_watch_corners = None
    clock.t += 2.0
    frames[:] = [(clock.t - 0.1, OverheadObservation({416: raw[416], 421: raw[421]}))]
    assert ex._constellation_overhead_poses(frames[0][0] - 0.001) == []


def test_shifted_setup_move_watch_preserves_calibration_and_avoids_identity_switch():
    """Shifted-setup watch retains calibrated per-corner bias for accurate 5.5 deg yaw detection, and selects
    the setup watch baseline by setup provenance rather than whether current slid happens to equal identity."""
    sq10 = 0.010 * np.array([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]], float)
    x_pair = {0: sq10 + [-0.012, 0.0, 0.0], 1: sq10 + [0.012, 0.0, 0.0]}
    bias = {0: np.tile([-0.003, 0.0, 0.0], (4, 1)), 1: np.tile([0.003, 0.0, 0.0], (4, 1))}
    pts = np.array([[0.0, 0.0], [0.02, 0.01]])

    for shift in (0.0, 0.002):
        raw = {m: p + [shift, 0.0, 0.0] + bias[m] for m, p in x_pair.items()}
        ex, frames, clock = _setup_shifted_watch_executor(ConstellationReference(x_pair, bias), raw, [0, 1])
        r55 = Rotation.from_euler("z", 5.5, degrees=True).as_matrix()
        piv = np.array([shift, 0.0, 0.0])
        now = {m: (p + piv - piv) @ r55.T + piv + bias[m] for m, p in x_pair.items()}
        clock.t += 2.0
        frames[:] = [(clock.t - 0.12 * (4 - i), OverheadObservation(now)) for i in range(5)]
        ex.overhead_at = frames[0][0] - 0.01
        est = ex._constellation_overhead_poses(ex.overhead_at)[-1][1]
        _, _, theta = ex._constellation_delta(est, pts)
        assert float(np.degrees(theta)) == pytest.approx(5.5, abs=1e-4)
        assert "5.5 deg" in ex._moved_by_constellation(pts)

    # Identity-switch provenance check: followed slide returning slid to 10 nm vs exact 0.0 nm stays continuous
    sq6 = 0.006 * np.array([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]], float)
    g4 = {i: sq6 + [u, v, 0.0] for i, (u, v) in enumerate([(-0.05, -0.05), (-0.05, 0.05), (0.05, -0.05), (0.05, 0.05)])}
    ov = {m: p + [0.002 + (0.006 if m >= 2 else -0.006), 0.0, 0.0] for m, p in g4.items()}
    ex, frames, clock = _setup_shifted_watch_executor(ConstellationReference(g4), ov, [0, 1, 2, 3])
    for resid in (1e-8, 0.0):
        h_mat = np.eye(4)
        h_mat[:3, 3] = [resid - 0.002, 0.0, 0.0]
        ex.slid = h_mat @ ex._setup_slid
        ex.correction = np.linalg.inv(ex.camera) @ h_mat @ ex.camera
        clock.t += 2.0
        frames[:] = [
            (clock.t - 0.12 * (4 - i), OverheadObservation({m: ov[m] + h_mat[:3, 3] for m in (2, 3)}))
            for i in range(5)
        ]
        ex.overhead_at = frames[0][0] - 0.01
        t_est = ex._constellation_overhead_poses(ex.overhead_at)[-1][1]
        assert ex._constellation_delta(t_est, pts)[0] < 1e-9
        assert ex._moved_by_constellation(pts) == ""


def test_persistent_nonuniform_calibration_preserves_multi_peel_stop_after_translation():
    """On a 30 mm translated sheet with persistent nonuniform camera bias and two lifted stickers (10 & 15 mm,
    and 15 & 22.5 mm), re-anchoring preserves independent calibration so peel stop still fires."""
    corners = _make_scalp_constellation()
    for lift, offset in ((15.0, 2.0), (15.0, 6.0), (22.5, 11.25)):
        dz = {m: {414: 2.0 * lift / 3.0, 415: lift}.get(m, 0.0) * 0.001 for m in corners}
        bias = {m: np.tile([0.0, 0.0, -dz[m] * offset / lift], (4, 1)) for m in corners}
        ov = {m: p + bias[m] + [0.03, 0.0, dz[m]] for m, p in corners.items()}
        ex, _, _ = _setup_shifted_watch_executor(ConstellationReference(corners, bias), ov, sorted(corners))
        warp = ex.update_constellation(101.0, overhead=OverheadObservation(ov, captured_at=101.0))
        assert warp.locked
        assert "constellation sticker peel gate" in ex._peel_reacquire_why
        assert {414, 415}.issubset(warp.peel_flags)
        assert sorted(ex._constellation_tracker._excluded) == []


def test_transfer_bias_supports_partial_calibration_smooth_boundaries_and_consistent_reanchor():
    """Partial calibration participates in per-marker fitting, small/large translation & yaw boundaries stay
    continuous (no 15 mm / 5 deg cliff or 1 um tie flip), and re-anchoring keeps each sticker's calibration."""
    from tatbot_session.constellation import (
        ConstellationTracker,
        align_reference_to_overhead,
        reanchor_reference_bias,
    )

    sq6 = 0.006 * np.array([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]], float)
    nar = {i: sq6 + [u * 0.04, v * 0.00855, 0.0] for i, (u, v) in enumerate([(-1, -1), (-1, 1), (1, -1), (1, 1)])}
    bias = {m: np.tile([0.0, 0.0, -0.008 + (0.0018 if m % 2 else -0.0018)], (4, 1)) for m in nar}
    bias[3][:, 2] = float(np.mean([bias[m][0, 2] for m in (0, 1, 2)]))
    obs = {m: p + bias[m] for m, p in nar.items()}

    # 1) Partial calibration (3 calibrated + 4th uncalibrated whose true bias equals mean) -> exact 0 deg
    ref_part = ConstellationReference(nar, {m: bias[m] for m in (0, 1, 2)})
    rt_part = align_reference_to_overhead(ref_part, obs, transfer_bias=True)
    assert rt_part is not None
    assert float(np.degrees(Rotation.from_matrix(rt_part[0]).magnitude())) < 1e-6

    # 2) Smooth across former 15 mm translation and 5 deg yaw boundaries (no 8 deg cliff)
    ref_full = ConstellationReference(nar, bias)
    for shift in (0.014999, 0.015, 0.015001, 0.025):
        rt_t = align_reference_to_overhead(ref_full, {m: p + [shift, 0.0, 0.0] for m, p in obs.items()}, transfer_bias=True)
        assert rt_t is not None
        assert float(np.degrees(Rotation.from_matrix(rt_t[0]).magnitude())) < 1e-6
    for yaw in (4.9999, 5.0, 5.0001, 12.0):
        q = Rotation.from_euler("z", yaw, degrees=True).as_matrix()
        rt_y = align_reference_to_overhead(ref_full, {m: p @ q.T + bias[m] for m, p in nar.items()}, transfer_bias=True)
        assert rt_y is not None
        assert float(np.degrees(Rotation.from_matrix(rt_y[0].T @ q).magnitude())) < 1e-6

    # 3) No fragile 1 um tie flip on ambiguous checkerboard bias
    g4 = {i: sq6 + [u, v, 0.0] for i, (u, v) in enumerate([(-0.05, -0.05), (-0.05, 0.05), (0.05, -0.05), (0.05, 0.05)])}
    r48 = Rotation.from_euler("x", 4.8, degrees=True).as_matrix()
    angles = []
    for um in (0.0, 0.9, 1.1):
        err = np.array([[0.0, 0.0, k * um * 1e-6] for k in (1, -1, 1, -1)])
        b_amb = {m: p - p @ r48.T + err for m, p in g4.items()}
        rt_amb = align_reference_to_overhead(ConstellationReference(g4, b_amb), g4, transfer_bias=True)
        assert rt_amb is not None
        angles.append(float(np.degrees(Rotation.from_matrix(rt_amb[0]).magnitude())))
    assert max(angles) - min(angles) < 1e-4

    # 4) Re-anchoring keeps every calibrated sticker's own bias: a sticker reading 12.5 mm from its calibration
    #    against the rest raises peel flags, never absorbed by a uniform offset that would fit the set-up exposure
    g5 = {**g4, 4: sq6.copy()}
    b_stale = {m: np.tile([0.0, 0.0, 0.010 * (1.0 if m == 4 else -0.25)], (4, 1)) for m in g5}
    ov_clean = {m: p + [0.002, 0.0, 0.0] for m, p in g5.items()}
    ref_stale = ConstellationReference(g5, b_stale)
    rt_clean = align_reference_to_overhead(ref_stale, ov_clean, transfer_bias=True)
    assert rt_clean is not None
    active = reanchor_reference_bias(ref_stale, ov_clean)
    assert all(np.array_equal(active.overhead_bias[m], b_stale[m]) for m in g5)
    trk = ConstellationTracker(active, profile="scalp_rigid")
    trk.set_seed_pose(*rt_clean)
    assert trk.update(overhead=OverheadObservation(ov_clean)).peel_flags


def test_align_validates_fallback_orientation_and_bounds_narrow_four_tag_noise():
    """Fallback alignment validates decoded tag orientation (never accepting an upside-down normal on a 180 deg
    yaw with a corrupt centroid, and refusing majority-reversed/reflected layouts) while keeping narrow 4-tag
    noise below 5 deg."""
    from tatbot_session.constellation import align_reference_to_overhead

    sq6 = 0.006 * np.array([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]], float)
    for s1 in (0.0171, 0.0201):
        x = {i: sq6 + [a, b, 0.0] for i, (a, b) in enumerate([(-0.06, 0.0), (0.06, 0.0), (0.0, 0.0), (0.0, 2.0 * s1 / math.sqrt(3.0))])}
        for yaw in (179.9, 180.0):
            true_r = Rotation.from_euler("xyz", [0.0, 0.5, yaw], degrees=True).as_matrix()
            obs = {m: p @ true_r.T for m, p in x.items()}
            obs[3] = obs[3] + true_r @ np.array([0.0, -x[3].mean(axis=0)[1] - 0.001, 0.0])
            rt = align_reference_to_overhead(ConstellationReference(x), obs, transfer_bias=True)
            assert rt is not None
            assert float(rt[0][:, 2] @ true_r[:, 2]) > 0.999
            assert float(np.degrees(Rotation.from_matrix(true_r.T @ rt[0]).magnitude())) < 1.0

    # Reflected long-axis layout & majority-reversed decoded tags are refused rather than flipped upside down
    nar = {i: sq6 + [u * 0.04, v * 0.00855, 0.0] for i, (u, v) in enumerate([(-1, -1), (-1, 1), (1, -1), (1, 1)])}
    reflected_x = {}
    for m, p in nar.items():
        ctr = p.mean(axis=0)
        shift = ctr.copy()
        shift[0] *= -1.0
        shift[2] += math.sin(math.radians(0.5)) * ctr[0]
        reflected_x[m] = (p - ctr) + shift
    assert align_reference_to_overhead(ConstellationReference(nar), reflected_x, transfer_bias=True) is None

    q = Rotation.from_euler("xyz", [12.0, -4.0, 28.0], degrees=True).as_matrix()
    rev2 = {
        m: (((p - p.mean(axis=0)) @ (Rotation.from_euler("x", 180.0, degrees=True).as_matrix().T if m < 2 else np.eye(3)))
            + p.mean(axis=0)) @ q.T
        for m, p in nar.items()
    }
    assert align_reference_to_overhead(ConstellationReference(nar), rev2, transfer_bias=True) is None

    # Narrow 4-tag layout (span1=17.1 mm) with +2 mm Z noise on 4th tag stays level (no 5.78 deg tilt)
    x_tri4 = {i: sq6 + [a, b, 0.0] for i, (a, b) in enumerate([(-0.05, 0.0), (0.05, 0.0), (0.0, 0.0), (0.0, 0.0171 * 2.0 / math.sqrt(3.0))])}
    obs_noisy = {m: p + ([0.0, 0.0, 0.002] if m == 3 else 0.0) for m, p in x_tri4.items()}
    rt_n = align_reference_to_overhead(ConstellationReference(x_tri4), obs_noisy, transfer_bias=True)
    assert rt_n is not None
    assert float(np.degrees(Rotation.from_matrix(rt_n[0]).magnitude())) < 1.0


def test_still_constellation_moves_evaluates_drawing_anchor_and_isolates_foreign_tags():
    """Post-stop stillness rejects rotation producing >2 mm excursion at the drawing center and rejects motion
    of an active page sticker even alongside stationary foreign tags, while still settling a noisy close pair
    and disjoint active subsets."""
    sq6 = 0.006 * np.array([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]], float)
    pts = np.array([[0.0, 0.0]])

    # 1) Rotation +/-1.7 deg about right-hand pair 100 mm from drawing center -> 2.97 mm excursion -> rejected
    ref_wide = {i: sq6 + [x, y, 0.0] for i, (x, y) in enumerate([(-0.10, -0.025), (-0.10, 0.025), (0.10, -0.025), (0.10, 0.025)])}
    ex, frames, clock = _setup_shifted_watch_executor(ConstellationReference(ref_wide), ref_wide, [0, 1, 2, 3])
    pivot = np.array([0.10, 0.0, 0.0])
    obs_rot = []
    for yaw in (-1.7, -1.0, 0.0, 1.0, 1.7):
        r = Rotation.from_euler("z", yaw, degrees=True).as_matrix()
        t = pivot - r @ pivot
        obs_rot.append(OverheadObservation({m: ref_wide[m] @ r.T + t for m in (2, 3)}))
    clock.t += 2.0
    frames[:] = [(clock.t - 0.12 * (4 - i), o) for i, o in enumerate(obs_rot)]
    assert ex._still_constellation_moves(pts, frames[0][0] - 0.01) is None

    # 2) One active sticker moving 12 mm alongside 4 stationary foreign tags -> rejected
    ids = [416, 417, 420, 421, 444]
    coords = [(-0.05, -0.05), (-0.05, 0.05), (0.05, -0.05), (0.05, 0.05), (0.0, 0.0)]
    grid = {m: sq6 + [x, y, 0.0] for m, (x, y) in zip(ids, coords, strict=True)}
    raw = {m: p + [0.025, 0.0, 0.0] for m, p in grid.items()}
    ex2, frames2, clock2 = _setup_shifted_watch_executor(
        ConstellationReference(grid, {m: np.zeros((4, 3)) for m in grid}), raw, [416, 417, 420],
    )
    foreign = {450 + i: raw[ids[i]].copy() for i in range(4)}
    clock2.t += 2.0
    frames2[:] = [
        (clock2.t - 0.12 * (4 - k), OverheadObservation({444: raw[444] + [0.003 * (k - 2), 0.0, 0.0], **foreign}))
        for k in range(5)
    ]
    assert ex2._still_constellation_moves(pts, frames2[0][0] - 0.01) is None

    # 3) Disjoint known active subsets ([416, 417] / [421, 444]) after partial-setup shift -> settles cleanly
    clock2.t += 2.0
    disjoint = [[416, 417], [421, 444], [416, 417], [421, 444], [416, 417]]
    frames2[:] = [(clock2.t - 0.12 * (4 - k), OverheadObservation({m: raw[m] for m in g})) for k, g in enumerate(disjoint)]
    assert ex2._still_constellation_moves(pts, frames2[0][0] - 0.01) is not None

    # 4) Stationary close pair (24 mm) with +/-2.1 deg local corner roll noise -> settles cleanly
    pair = {0: sq6 * 0.9 + [-0.012, 0.0, 0.0], 1: sq6 * 0.9 + [0.012, 0.0, 0.0]}
    ex3, frames3, clock3 = _setup_shifted_watch_executor(ConstellationReference(pair), pair, [0, 1])
    clock3.t += 2.0
    rolls = [-2.0, -2.0, 0.0, 2.0, 2.1]
    frames3[:] = [
        (clock3.t - 0.12 * (4 - k), OverheadObservation({
            m: (p - p.mean(axis=0)) @ Rotation.from_euler("x", deg, degrees=True).as_matrix().T + p.mean(axis=0)
            for m, p in pair.items()
        }))
        for k, deg in enumerate(rolls)
    ]
    assert ex3._still_constellation_moves(pts, frames3[0][0] - 0.01) is not None


# --- review 3 of the stale-constellation alignment: the five reproductions it named --------------------------------
_R3_IDS = [416, 417, 420, 421]
_R3_SQ = 0.006 * np.array([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]], float)
_R3_LAYOUT = {m: _R3_SQ + [x, y, 0.0] for m, (x, y) in zip(_R3_IDS, [(-.05, -.05), (-.05, .05), (.05, -.05), (.05, .05)],
                                                             strict=True)}


def _r3_moved(points_by_id, ids, rot=None, pivot=(0.0, 0.0, 0.0), trans=(0.0, 0.0, 0.0)):
    """`ids` of `points_by_id` turned by `rot` about `pivot`, then shifted by `trans`."""
    r = np.eye(3) if rot is None else rot
    p = np.asarray(pivot, float)
    return OverheadObservation({m: (points_by_id[m] - p) @ r.T + p + np.asarray(trans, float) for m in ids})


def _r3_window(frames, clock, observations):
    """Replace the node's history with `observations`, 0.12 s apart, ending just before now."""
    clock.t += len(observations) * 0.12 + 0.1
    frames[:] = [(clock.t - 0.12 * (len(observations) - 1 - i), o) for i, o in enumerate(observations)]
    return frames[0][0] - 0.01


@pytest.mark.parametrize("shift", [0.0, 0.025])
def test_move_watch_two_setup_stickers_never_shadow_more_calibrated_stickers_on_the_exposure(shift):
    """Set up on two stickers of a 100 mm square, then roll the whole sheet 8 deg about their baseline: the other two
    calibrated stickers on the same exposure show it, and the watch must read it, not the pair's 0 deg."""
    raw = {m: p + [shift, 0.0, 0.0] for m, p in _R3_LAYOUT.items()}
    ref = ConstellationReference(_R3_LAYOUT, {m: np.zeros((4, 3)) for m in _R3_IDS})
    ex, frames, clock = _setup_shifted_watch_executor(ref, raw, [416, 417])
    pts = np.array([[0.0, 0.0]])
    roll = Rotation.from_euler("y", 8.0, degrees=True).as_matrix()
    for visible, moved in ((_R3_IDS, True), ([416, 420, 421], True), ([416, 417], False)):
        since = _r3_window(frames, clock, [_r3_moved(raw, visible, roll, (shift - .05, 0.0, 0.0))] * 5)
        ex.overhead_at = since
        reason = ex._moved_by_constellation(pts)
        assert ("8.0 deg" in reason) is moved, (visible, reason)
        assert ex._constellation_overhead_vouches(pts, since) is not moved, visible
    # Stationary: the setup pair, and all four, read the sheet where it was set up
    for visible in ([416, 417], _R3_IDS):
        since = _r3_window(frames, clock, [_r3_moved(raw, visible)] * 5)
        ex.overhead_at = since
        assert ex._moved_by_constellation(pts) == "", visible
        assert ex._constellation_overhead_vouches(pts, since) is True, visible


def test_vouch_refuses_a_loss_or_newer_reading_the_history_snapshot_does_not_hold():
    """The node's `lost` keeps no history row: its latest reading, gone, must refuse the vouch that the older
    stationary row would give. A newer reading than the history read refuses as well; a fresh one restores it."""
    raw = dict(_R3_LAYOUT)
    ref = ConstellationReference(_R3_LAYOUT, {m: np.zeros((4, 3)) for m in _R3_IDS})
    ex, frames, clock = _setup_shifted_watch_executor(ref, raw, _R3_IDS)
    pts = np.array([[0.0, 0.0], [0.02, 0.01]])
    since = _r3_window(frames, clock, [_r3_moved(raw, _R3_IDS)])
    stamp = frames[-1][0]
    latest = [OverheadObservation(dict(raw), captured_at=stamp)]
    ex.node.constellation_overhead = lambda arm, **kw: latest[0]
    assert ex._constellation_overhead_vouches(pts, since) is True
    latest[0] = None   # source="lost" after the stationary exposure
    assert ex._constellation_overhead_vouches(pts, since) is False
    latest[0] = OverheadObservation(dict(raw), captured_at=stamp + 1.0)   # arrived after the history was read
    assert ex._constellation_overhead_vouches(pts, since) is False
    # Two exposures at the newest stamp: one moved decides against, whatever its order
    moved = _r3_moved(raw, _R3_IDS, trans=(0.012, 0.0, 0.0))
    for pair in ((_r3_moved(raw, _R3_IDS), moved), (moved, _r3_moved(raw, _R3_IDS))):
        frames[:] = [(stamp + 2.0, pair[0]), (stamp + 2.0, pair[1])]
        clock.t = stamp + 2.5
        latest[0] = OverheadObservation(dict(raw), captured_at=stamp + 2.0)
        assert ex._constellation_overhead_vouches(pts, stamp + 1.5) is False
    frames[:] = [(stamp + 3.0, _r3_moved(raw, _R3_IDS))]
    clock.t = stamp + 3.5
    latest[0] = OverheadObservation(dict(raw), captured_at=stamp + 3.0)
    assert ex._constellation_overhead_vouches(pts, stamp + 2.5) is True


def test_setup_on_two_stickers_keeps_unseen_calibration_so_their_later_lift_still_stops():
    """Set up on 444/445 alone, their old opposite 1 mm offsets gone: 414/415, unseen, keep their -2/-3 mm
    calibration, and lifting them 10/15 mm later raises the peel-reacquisition stop. All four seen at set-up with
    persistent offsets of two thirds of a later lift: that lift stops as well."""
    x = _make_scalp_constellation()
    bias = {m: np.tile(np.array(v) * .001, (4, 1))
            for m, v in {414: [0, 0, -2], 415: [0, 0, -3], 444: [1, 0, 0], 445: [-1, 0, 0]}.items()}
    now = {m: p + [.03, 0.0, 0.0] + (bias[m] if m in (414, 415) else 0.0) for m, p in x.items()}
    ex, _, _ = _setup_shifted_watch_executor(ConstellationReference(x, bias), now, [444, 445])
    for m in x:
        assert np.array_equal(ex._constellation_ref.overhead_bias[m], bias[m]), m
    lifted = {m: p + [0.0, 0.0, {414: .010, 415: .015}.get(m, 0.0)] for m, p in now.items()}
    w = ex.update_constellation(101.0, overhead=OverheadObservation(lifted, captured_at=101.0))
    assert {414, 415} <= set(w.peel_flags)
    assert "peel" in ex._peel_reacquire_why

    dz = {414: .010, 415: .015}
    held = {m: np.tile([0.0, 0.0, -dz.get(m, 0.0) * 2 / 3], (4, 1)) for m in x}
    seen = {m: p + held[m] + [.03, 0.0, dz.get(m, 0.0)] for m, p in x.items()}
    ex, _, _ = _setup_shifted_watch_executor(ConstellationReference(x, held), seen, sorted(x))
    ex.update_constellation(101.0, overhead=OverheadObservation(seen, captured_at=101.0))
    assert "peel" in ex._peel_reacquire_why


def test_set_up_page_moves_with_the_sheet_where_two_bias_models_both_fit():
    """A calibration encoding a 4.8 deg turn, and a sheet turned so that a uniform offset fits it exactly too: a
    0.0002 deg turn of the sheet moves the placed page by about as much, never by millimetres."""
    from tatbot_session.constellation import align_reference_to_overhead

    g4 = dict(list(_R3_LAYOUT.items()))
    r48 = Rotation.from_euler("x", 4.8, degrees=True).as_matrix()
    ref = ConstellationReference(g4, {m: p - p @ r48.T for m, p in g4.items()})
    placed = []
    for roll in (2.04137, 2.04157):
        q = Rotation.from_euler("x", roll, degrees=True).as_matrix()
        ex, _, _ = _setup_shifted_watch_executor(ref, {m: p @ q.T for m, p in g4.items()}, sorted(g4))
        placed.append(ex.camera @ np.array([0.0, 0.034, 0.0, 1.0]))
    assert np.linalg.norm(placed[1] - placed[0]) < 1e-5
    turns = []
    for um in (0.9, 1.1, 149.0, 151.0):
        err = np.array([[0.0, 0.0, k * um * 1e-6] for k in (1, -1, 1, -1)])
        rt = align_reference_to_overhead(ConstellationReference(g4, {m: b + err for m, b in ref.overhead_bias.items()}),
                                         g4, transfer_bias=True)
        turns.append(float(np.degrees(Rotation.from_matrix(rt[0]).magnitude())))
    assert max(turns) - min(turns) < 0.05


def test_still_wait_reads_a_rocking_sheet_on_two_stickers_by_their_relative_height():
    """Only two calibrated stickers 100 mm apart in view, the sheet rocking +-5 deg about a line square to their
    baseline: their relative height swings 8.7 mm and the wait must not call that still. The same pair, still,
    settles."""
    ref = ConstellationReference(_R3_LAYOUT, {m: np.zeros((4, 3)) for m in _R3_IDS})
    ex, frames, clock = _setup_shifted_watch_executor(ref, dict(_R3_LAYOUT), _R3_IDS)
    pts = np.array([[0.028, 0.0]])
    rocking = [_r3_moved(_R3_LAYOUT, [416, 420], Rotation.from_euler("y", a, degrees=True).as_matrix())
               for a in (-5.0, -2.5, 0.0, 2.5, 5.0)]
    assert ex._still_constellation_moves(pts, _r3_window(frames, clock, rocking)) is None
    still = [_r3_moved(_R3_LAYOUT, [416, 420])] * 5
    assert ex._still_constellation_moves(pts, _r3_window(frames, clock, still)) is not None


def test_still_wait_reads_a_rocking_sheet_whose_two_visible_stickers_change_between_exposures():
    """The same +-5 deg rock, but no one pair is in every exposure: the pairs alternate, or one exposure shows another
    pair. Laid on the set-up reference instead, each pair is still read in 3D, so the wait does not call it still.
    The same windows of a still sheet settle, and so do two close stickers' noisy corners."""
    ref = ConstellationReference(_R3_LAYOUT, {m: np.zeros((4, 3)) for m in _R3_IDS})
    ex, frames, clock = _setup_shifted_watch_executor(ref, dict(_R3_LAYOUT), _R3_IDS)
    pts = np.array([[0.028, 0.0]])
    alternating = [[416, 420], [417, 421]] * 2 + [[416, 420]]
    flicker = [[416, 420], [416, 420], [416, 417], [416, 420], [416, 420]]
    for pairs in (alternating, flicker):
        rocking = [_r3_moved(_R3_LAYOUT, ids, Rotation.from_euler("y", a, degrees=True).as_matrix())
                   for ids, a in zip(pairs, (-5.0, -2.5, 0.0, 2.5, 5.0), strict=True)]
        assert ex._still_constellation_moves(pts, _r3_window(frames, clock, rocking)) is None, pairs
        still = [_r3_moved(_R3_LAYOUT, ids) for ids in pairs]
        assert ex._still_constellation_moves(pts, _r3_window(frames, clock, still)) is not None, pairs

    sq = 0.006 * np.array([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]], float)
    close = {m: sq + [x, y, 0.0] for m, (x, y) in zip(_R3_IDS, [(-.009, 0), (.009, 0), (-.009, .08), (.009, .08)],
                                                       strict=True)}
    exc, framesc, clockc = _setup_shifted_watch_executor(
        ConstellationReference(close, {m: np.zeros((4, 3)) for m in close}), close, _R3_IDS)
    noisy = [OverheadObservation({m: close[m] + np.array([[0, 0, dz]] * 2 + [[0, 0, -dz]] * 2) for m in ids})
             for ids, dz in zip(alternating, (-0.0012, 0.0010, -0.0008, 0.0012, -0.0005), strict=True)]
    assert exc._still_constellation_moves(pts, _r3_window(framesc, clockc, noisy)) is not None


def test_move_watch_refused_setup_stickers_leave_the_exposure_unplaced_when_the_reference_has_no_more():
    """Set up on two stickers 85 mm apart of a 100 mm reference, then stretched to 146 mm: placed by the set-up pair
    the stretch is 30.5 mm a sticker, past the alignment's limit. The reference, on those same two stickers, would
    place it 23 mm off and read nothing moved; it must not speak for the refused set-up pair."""
    from tatbot_session.executor import ArmExecutor

    pair = {416: _R3_SQ + [-0.05, 0.0, 0.0], 417: _R3_SQ + [0.05, 0.0, 0.0]}
    ref = ConstellationReference(pair, {m: np.zeros((4, 3)) for m in pair})
    setup = {416: _R3_SQ + [-0.0425, 0.0, 0.0], 417: _R3_SQ + [0.0425, 0.0, 0.0]}
    stretched = OverheadObservation({416: _R3_SQ + [-0.073, 0.0, 0.0], 417: _R3_SQ + [0.073, 0.0, 0.0]})
    watch_refs = [(ConstellationReference(setup, ref.overhead_bias), np.eye(4)), (ref, None)]
    assert ArmExecutor._align_constellation_exposure(watch_refs, stretched, None) is None
    assert ArmExecutor._align_constellation_exposure(watch_refs[1:], stretched, None) is not None

    ex, frames, clock = _setup_shifted_watch_executor(ref, setup, [416, 417])
    since = _r3_window(frames, clock, [stretched])
    assert ex._constellation_overhead_vouches(np.array([[0.0, 0.0], [0.02, 0.01]]), since) is False


def test_move_watch_counts_only_calibrated_stickers_when_choosing_who_places_the_exposure():
    """Set up on 416/417, calibrated; the reference also holds 420, uncalibrated. An exposure of all three is placed
    by two calibrated stickers either way, so the set-up pair, first among equals, decides: 420 cannot make the
    reference look larger than it is and shadow the set-up pair's slide."""
    from tatbot_session.executor import ArmExecutor

    full = ConstellationReference(dict(_R3_LAYOUT), {m: np.zeros((4, 3)) for m in (416, 417)})
    watch = ConstellationReference({m: _R3_LAYOUT[m] for m in (416, 417)}, full.overhead_bias)
    slide = np.eye(4)
    slide[:3, 3] = [0.010, 0.0, 0.0]
    obs = OverheadObservation({m: _R3_LAYOUT[m] for m in (416, 417, 420)})
    placed = ArmExecutor._align_constellation_exposure([(watch, slide), (full, None)], obs, None)
    np.testing.assert_allclose(placed, slide, atol=1e-9)


def _flank_scalp_resetup_fixture():
    """Flank-mounted scalp stickers (normal pointing +X toward camera mast) paired with a crown `placed` frame
    (normal pointing +Z), plus systematic overhead extrinsic bias and a 6-DoF rigid head move."""
    # 4 stickers on the +X flank of a scalp dome (x ~= 0.40, y in [-0.04, 0.04], z in [0.10, 0.16]),
    # all facing +X so fit_constellation_frame(stickers) has its normal along +X instead of +Z!
    h = 0.008
    sq_yz = np.array([[0.0, -h, -h], [0.0, h, -h], [0.0, h, h], [0.0, -h, h]], dtype=float)
    true_corners = {
        414: sq_yz + [0.400, -0.035, 0.110],
        415: sq_yz + [0.405, 0.035, 0.112],
        444: sq_yz + [0.392, -0.030, 0.160],
        445: sq_yz + [0.396, 0.032, 0.162],
    }
    # Crown design frame ~90 mm from flank centroid, normal pointing +Z (up out of scalp dome)
    placed = np.eye(4, dtype=float)
    placed[:3, 3] = [0.320, 0.000, 0.185]
    # Systematic overhead D555 bias (~11.5 mm) in arm base
    ov_bias = {m: np.tile([0.006, -0.004, -0.009], (4, 1)) for m in true_corners}
    # Rigid 6-DoF move (translation + 3D rotation)
    r_move = Rotation.from_euler("zyx", [28.0, 12.0, -8.0], degrees=True).as_matrix()
    t_move = np.eye(4, dtype=float)
    t_move[:3, :3] = r_move
    t_move[:3, 3] = [0.022, -0.018, 0.009]
    # Rotate around placed origin so the moved scalp stays in workspace
    pivot = np.eye(4, dtype=float)
    pivot[:3, 3] = placed[:3, 3]
    t_rigid = pivot @ t_move @ np.linalg.inv(pivot)
    moved_true = {m: c @ t_rigid[:3, :3].T + t_rigid[:3, 3] for m, c in true_corners.items()}
    return true_corners, placed, ov_bias, t_rigid, moved_true


def _make_resetup_scan_executor(tmp_path, ov_getter, view_getter, *, wrist_active: bool = True):
    from pathlib import Path
    from types import SimpleNamespace

    from tatbot_session.executor_page import _PageMixin

    ex = state.bare(_PageMixin)
    ex.repo = Path(__file__).resolve().parents[3]
    ex.arm = "xarm"
    ex.run_dir = tmp_path
    ex.tool_id = "lutin-3rl-bugpin"
    ex.stack = {
        "page": {
            "source": "constellation",
            "locate": {"wrist": wrist_active, "camera": "wrist_1"},
            "height": {"warn_m": 0.003},
        }
    }
    ex.clock = SimpleNamespace(now=lambda: 20.0, utc=lambda: 1700000020.0, sleep=lambda s: None)
    ex.sensing = SimpleNamespace(wrist="real")
    ex.wrist_port = None
    ex._cam = object() if wrist_active else None
    ex._again = False
    ex._afresh = False
    ex._setup_index = -1
    ex.tracker = None
    ex.node = SimpleNamespace(
        wait_constellation_overhead=lambda *a, **k: OverheadObservation(ov_getter()),
        head_pose=lambda *a, **k: None,
    )
    ex.snag_guard = lambda active: None
    ex._curved = lambda: True
    ex.event = lambda kind, msg: None
    ex._ensure_constellation_camera = lambda: object()
    ex._constellation_wrist_active = lambda: wrist_active
    ex._plan_constellation_view_targets = lambda cam, cfg, max_views=3: [("center", np.zeros(7))]
    ex.move = lambda fn, phase, desc, ledger=None: None
    ex._transit = lambda a, b, c=0.0: None
    ex.io = SimpleNamespace(measured=lambda: np.zeros(7), seed=lambda: np.zeros(7), q=np.zeros(7))
    ex._capture_constellation_view = lambda cam_dev, q, allowed_ids, frames_n: view_getter()
    return ex


@pytest.mark.parametrize("flags", [(True, False), (False, True), (True, True)], ids=["again", "afresh", "both"])
@pytest.mark.parametrize("wrist_rescan", [True, False], ids=["wrist-triangulated", "overhead-fallback"])
def test_placed_frame_scalp_resetup_carries_design_frame_and_anchors_prescan(tmp_path, flags, wrist_rescan):
    """A placed-frame scalp program ('frame' without 'reference') establishes (prior_ref, placed) on first setup;
    on translated + rotated re-setup (again/afresh), both pre-scan view cam and post-scan applied frame stay anchored
    to T_move @ placed under wrist triangulation AND overhead-only fallback."""
    true0, placed, ov_bias, t_rigid, true1 = _flank_scalp_resetup_fixture()
    intr = _make_intrinsics()
    t_cam0 = _make_cam_pose((0.58, 0.0, 0.14), tuple(np.mean([c.mean(axis=0) for c in true0.values()], axis=0)))
    t_cam1 = t_rigid @ t_cam0
    ov0 = {m: c + ov_bias[m] for m, c in true0.items()}
    ov1 = {m: c + ov_bias[m] for m, c in true1.items()}
    obs0 = WristObservation("wrist_1", t_cam0, intr, {m: project_points(c, t_cam0, intr) for m, c in true0.items()})
    obs1 = WristObservation("wrist_1", t_cam1, intr, {m: project_points(c, t_cam1, intr) for m, c in true1.items()})

    cur_ov = [ov0]
    cur_view = [([obs0], [true0])]
    ex = _make_resetup_scan_executor(tmp_path, lambda: cur_ov[0], lambda: cur_view[0], wrist_active=True)

    seen_prescan: list[np.ndarray] = []
    ex._plan_constellation_view_targets = (
        lambda cam, cfg, max_views=3: seen_prescan.append(cam.copy()) or [("center", np.zeros(7))]
    )
    prog = {"page": {"kind": "constellation", "constellation": {"profile": "scalp_rigid", "frame": placed.tolist()}}}

    # First setup: keeps raw placed and scans from over it
    ex.setup_page(prog, touch=False)
    np.testing.assert_allclose(seen_prescan[-1], placed, atol=1e-9)
    np.testing.assert_allclose(ex.camera, placed, atol=1e-9)
    np.testing.assert_allclose(ex.overhead, placed, atol=1e-9)
    assert ex._constellation_ref.overhead_bias

    # Move the scalp rigidly and trigger re-setup
    cur_ov[0] = ov1
    cur_view[0] = ([obs1], [true1])
    ex._constellation_wrist_active = lambda: wrist_rescan
    # Simulate non-fused live warp moving ex.camera away from ex.overhead before move stop:
    # carry must anchor to ex.overhead (the frame paired with _constellation_ref), not drifted ex.camera
    drift = np.eye(4, dtype=float)
    drift[:3, 3] = [0.018, -0.014, 0.011]
    ex.camera = drift @ ex.overhead
    ex.surface_field = object()
    ex._again, ex._afresh = flags
    ex.setup_page(prog, touch=False)

    expected = t_rigid @ placed
    # Pre-scan view cam (when wrist scan runs) must be anchored over moved dome, not facing flank +X
    if wrist_rescan:
        assert np.linalg.norm(seen_prescan[-1][:3, 3] - expected[:3, 3]) < 1.0e-3
        prescan_angle_deg = float(np.degrees(Rotation.from_matrix(seen_prescan[-1][:3, :3].T @ expected[:3, :3]).magnitude()))
        assert prescan_angle_deg < 0.5
        # Confirm it did NOT fit the flank stickers (whose normal points sideways, ~90 deg off dome crown)
        flank_fit = fit_constellation_frame(ov1)
        assert np.linalg.norm(seen_prescan[-1][:3, 3] - flank_fit[:3, 3]) > 0.050

    # Post-scan applied page frame must match T_rigid @ placed to sub-mm (bias stripped on wrist, preserved on overhead)
    assert np.linalg.norm(ex.camera[:3, 3] - expected[:3, 3]) < 1.0e-3
    post_angle_deg = float(np.degrees(Rotation.from_matrix(ex.camera[:3, :3].T @ expected[:3, :3]).magnitude()))
    assert post_angle_deg < 0.2
    np.testing.assert_allclose(ex.overhead, ex.camera, atol=1e-9)
    # Fresh surface acquisition preserved
    assert ex.surface_field is None
    assert ex.page_record["touches"] == []
    assert ex._constellation_warp is None


@pytest.mark.parametrize("flags", [(True, False), (False, True)], ids=["again", "afresh"])
def test_live_scanned_resetup_preserves_origin_and_heading_even_on_subset(tmp_path, flags):
    """A live-scanned session (neither 'frame' nor 'reference' in cfg) carries its initial origin and heading across
    translated + rotated re-setup even when rotated 40 deg and observing only a 3-sticker subset."""
    sq20 = np.array([[-0.01, -0.01, 0.0], [0.01, -0.01, 0.0], [0.01, 0.01, 0.0], [-0.01, 0.01, 0.0]], dtype=float)
    true0 = {
        414: sq20 + [0.295, 0.050, 0.060],
        415: sq20 + [0.355, 0.055, 0.064],
        444: sq20 + [0.290, 0.120, 0.068],
        445: sq20 + [0.360, 0.125, 0.062],
    }
    intr = _make_intrinsics()
    ov_bias = {m: np.tile([0.005, -0.003, -0.007], (4, 1)) for m in true0}
    ctr0 = tuple(np.mean([c.mean(axis=0) for c in true0.values()], axis=0))
    t_cam0_a = _make_cam_pose((0.31, 0.09, 0.22), ctr0)
    t_cam0_b = _make_cam_pose((0.26, 0.14, 0.21), ctr0)
    pivot = np.eye(4, dtype=float)
    pivot[:3, 3] = fit_constellation_frame(true0)[:3, 3]
    r_move = Rotation.from_euler("zyx", [40.0, 10.0, -6.0], degrees=True).as_matrix()
    t_move = np.eye(4, dtype=float)
    t_move[:3, :3], t_move[:3, 3] = r_move, [0.025, -0.020, 0.010]
    t_rigid = pivot @ t_move @ np.linalg.inv(pivot)

    subset_ids = sorted(true0)[:3]
    true1_sub = {m: true0[m] @ t_rigid[:3, :3].T + t_rigid[:3, 3] for m in subset_ids}
    t_cam1_a, t_cam1_b = t_rigid @ t_cam0_a, t_rigid @ t_cam0_b
    ov0 = {m: c + ov_bias[m] for m, c in true0.items()}
    ov1 = {m: c + ov_bias[m] for m, c in true1_sub.items()}
    obs0 = [
        WristObservation("wrist_1", t_cam0_a, intr, {m: project_points(c, t_cam0_a, intr) for m, c in true0.items()}, pose_group=0),
        WristObservation("wrist_2", t_cam0_b, intr, {m: project_points(c, t_cam0_b, intr) for m, c in true0.items()}, pose_group=1),
    ]
    obs1 = [
        WristObservation("wrist_1", t_cam1_a, intr, {m: project_points(c, t_cam1_a, intr) for m, c in true1_sub.items()}, pose_group=0),
        WristObservation("wrist_2", t_cam1_b, intr, {m: project_points(c, t_cam1_b, intr) for m, c in true1_sub.items()}, pose_group=1),
    ]

    cur_ov = [ov0]
    cur_view = [(obs0, [true0])]
    ex = _make_resetup_scan_executor(tmp_path, lambda: cur_ov[0], lambda: cur_view[0], wrist_active=True)
    seen_prescan: list[np.ndarray] = []
    ex._plan_constellation_view_targets = (
        lambda cam, cfg, max_views=3: seen_prescan.append(cam.copy()) or [("center", np.zeros(7))]
    )
    prog = {"page": {"kind": "constellation", "constellation": {"profile": "scalp_rigid"}}}

    ex.setup_page(prog, touch=False)
    frame0 = ex.camera.copy()

    cur_ov[0] = ov1
    cur_view[0] = (obs1, [true1_sub])
    ex._again, ex._afresh = flags
    ex.setup_page(prog, touch=False)

    expected = t_rigid @ frame0
    refit = fit_constellation_frame(true1_sub)
    # Verify refitting from scratch would have jumped origin AND heading significantly
    assert np.linalg.norm(refit[:3, 3] - expected[:3, 3]) > 0.005
    assert float(np.degrees(Rotation.from_matrix(refit[:3, :3].T @ expected[:3, :3]).magnitude())) > 15.0
    # Both pre-scan view cam and post-scan applied frame match T_rigid @ frame0 tightly
    assert np.linalg.norm(seen_prescan[-1][:3, 3] - expected[:3, 3]) < 1.0e-4
    assert float(np.degrees(Rotation.from_matrix(seen_prescan[-1][:3, :3].T @ expected[:3, :3]).magnitude())) < 0.05
    assert np.linalg.norm(ex.camera[:3, 3] - expected[:3, 3]) < 1.0e-4
    assert float(np.degrees(Rotation.from_matrix(ex.camera[:3, :3].T @ expected[:3, :3]).magnitude())) < 0.05


def test_resetup_carry_excludes_peeled_marker_and_survives_failed_partial_resetup(tmp_path):
    """Excluded peeled stickers are omitted from prior_ref alignment, and failed partial re-setups (SheetMoved in
    wrist views or go_ready) leave the established prior intact for the retry."""
    from tatbot_session.executor_common import SheetMoved

    true0, placed, ov_bias, t_rigid, true1 = _flank_scalp_resetup_fixture()
    intr = _make_intrinsics()
    t_cam0 = _make_cam_pose((0.58, 0.0, 0.14), tuple(np.mean([c.mean(axis=0) for c in true0.values()], axis=0)))
    t_cam1 = t_rigid @ t_cam0
    ov0 = {m: c + ov_bias[m] for m, c in true0.items()}
    # Sticker 445 peels +18 mm outward after move
    true1_peeled = {m: (c + np.array([0.018, 0.0, 0.0]) if m == 445 else c) for m, c in true1.items()}
    ov1_peeled = {m: c + ov_bias[m] for m, c in true1_peeled.items()}
    obs0 = WristObservation("wrist_1", t_cam0, intr, {m: project_points(c, t_cam0, intr) for m, c in true0.items()})
    obs1 = WristObservation(
        "wrist_1", t_cam1, intr, {m: project_points(c, t_cam1, intr) for m, c in true1_peeled.items()}
    )

    cur_ov = [ov0]
    cur_view = [([obs0], [true0])]
    ex = _make_resetup_scan_executor(tmp_path, lambda: cur_ov[0], lambda: cur_view[0], wrist_active=True)
    prog = {"page": {"kind": "constellation", "constellation": {"profile": "scalp_rigid", "frame": placed.tolist()}}}
    ex.setup_page(prog, touch=False)

    # Simulate peel isolation excluding 445 before move
    ex._constellation_tracker.exclude_markers([445])
    ex.page_record["excluded_markers"] = [445]
    ref0 = ex._constellation_ref

    # Failed partial re-setup #1: SheetMoved inside _scan_constellation_views
    cur_ov[0] = ov1_peeled
    cur_view[0] = ([obs1], [true1_peeled])
    orig_scan = ex._scan_constellation_views
    ex._scan_constellation_views = lambda *a, **k: (_ for _ in ()).throw(SheetMoved("moved mid-scan"))
    ex._again = ex._afresh = True
    with pytest.raises(SheetMoved, match="moved mid-scan"):
        ex.setup_page(prog, touch=False)
    assert ex._constellation_ref is ref0
    np.testing.assert_allclose(ex.overhead, placed, atol=1e-9)

    # Failed partial re-setup #2: SheetMoved inside go_ready (after _apply_constellation_page mutates state)
    ex._scan_constellation_views = orig_scan
    watch_before = {m: c.copy() for m, c in ex._constellation_watch_corners.items()}
    ex.go_ready = lambda *a, **k: (_ for _ in ()).throw(SheetMoved("moved before ready"))
    ex._prewarm_camera = lambda: None
    ex._again = ex._afresh = True
    with pytest.raises(SheetMoved, match="moved before ready"):
        ex.setup_page(prog, touch=False, ledger=object())
    assert sorted(ex._constellation_ref.marker_ids()) == [414, 415, 444]
    np.testing.assert_allclose(ex.overhead, placed, atol=1e-9)
    assert sorted(ex._constellation_watch_corners) == sorted(watch_before)
    for m in watch_before:
        np.testing.assert_allclose(ex._constellation_watch_corners[m], watch_before[m], atol=1e-9)

    # Retry succeeds and carries exact moved frame using only clean markers {414, 415, 444}
    ex.go_ready = lambda *a, **k: None
    ex._again = ex._afresh = True
    ex.setup_page(prog, touch=False, ledger=object())
    expected = t_rigid @ placed
    assert np.linalg.norm(ex.camera[:3, 3] - expected[:3, 3]) < 1.0e-3
    assert float(np.degrees(Rotation.from_matrix(ex.camera[:3, :3].T @ expected[:3, :3]).magnitude())) < 0.2


def test_resetup_carry_clean_fallbacks_and_stored_or_first_setup_guards(tmp_path):
    """Verify clean fallbacks (no prior, disjoint markers, deformed/unalignable markers, >0.25 m sanity radius,
    NaN frame, uncalibrated-only overhead overlap) and guards keeping stored-reference & first-setup placed unchanged."""
    from tatbot_session.executor_common import SheetMoved
    from tatbot_session.executor_page import _PageMixin

    true0, placed, ov_bias, t_rigid, true1 = _flank_scalp_resetup_fixture()
    prior_ref = ConstellationReference(true0, ov_bias)
    moved_ref = ConstellationReference(true1, ov_bias)
    expected_fallback = fit_constellation_frame(true1)

    # 1) No prior -> fallback
    np.testing.assert_allclose(
        _PageMixin._carry_configured_constellation_frame({}, moved_ref, anchor=None, prior_ref=None, prior_frame=None),
        expected_fallback,
        atol=1e-9,
    )
    assert _PageMixin._pre_scan_constellation_frame({}, true1, prior_ref=None, prior_frame=None) is None

    # 2) Disjoint marker IDs -> fallback
    disjoint = {m + 100: c for m, c in true1.items()}
    disjoint_ref = ConstellationReference(disjoint)
    np.testing.assert_allclose(
        _PageMixin._carry_configured_constellation_frame(
            {}, disjoint_ref, anchor=None, overhead_only=False, prior_ref=prior_ref, prior_frame=placed,
        ),
        fit_constellation_frame(disjoint),
        atol=1e-9,
    )
    assert _PageMixin._pre_scan_constellation_frame({}, disjoint, prior_ref=prior_ref, prior_frame=placed) is None

    # 3) Severely deformed constellation (> 30 mm RMSE) -> alignment rejects -> fallback
    deformed = {m: c + (np.array([0.08, -0.06, 0.05]) if m == 414 else np.zeros(3)) for m, c in true1.items()}
    deformed_ref = ConstellationReference(deformed)
    np.testing.assert_allclose(
        _PageMixin._carry_configured_constellation_frame(
            {}, deformed_ref, anchor=None, overhead_only=False, prior_ref=prior_ref, prior_frame=placed,
        ),
        fit_constellation_frame(deformed),
        atol=1e-9,
    )
    assert _PageMixin._pre_scan_constellation_frame({}, deformed, prior_ref=prior_ref, prior_frame=placed) is None

    # 4) Prior frame outside 0.25 m sanity radius (or NaN) -> rejected -> fallback; 0.24 m accepted
    far_frame = placed.copy()
    far_frame[:3, 3] = fit_constellation_frame(true0)[:3, 3] + np.array([0.26, 0.0, 0.0])
    np.testing.assert_allclose(
        _PageMixin._carry_configured_constellation_frame(
            {}, moved_ref, anchor=None, overhead_only=False, prior_ref=prior_ref, prior_frame=far_frame,
        ),
        expected_fallback,
        atol=1e-9,
    )
    assert _PageMixin._pre_scan_constellation_frame({}, true1, prior_ref=prior_ref, prior_frame=far_frame) is None

    nan_frame = placed.copy()
    nan_frame[0, 3] = np.nan
    assert _PageMixin._pre_scan_constellation_frame({}, true1, prior_ref=prior_ref, prior_frame=nan_frame) is None

    near_frame = placed.copy()
    near_frame[:3, 3] = fit_constellation_frame(true0)[:3, 3] + np.array([0.24, 0.0, 0.0])
    carried_near = _PageMixin._carry_configured_constellation_frame(
        {}, moved_ref, anchor=None, overhead_only=False, prior_ref=prior_ref, prior_frame=near_frame,
    )
    np.testing.assert_allclose(carried_near, t_rigid @ near_frame, atol=1e-6)

    # 5) Uncalibrated-only overlap against biased prior_ref: rejected on raw overhead, accepted on wrist-to-wrist;
    #    1 calibrated + 2 uncalibrated on raw overhead uses transfer_bias=True for full 3D alignment
    partial_bias_ref = ConstellationReference(true0, {414: ov_bias[414]})
    uncal_ids = (415, 444, 445)
    uncal_ov = {m: true1[m] + ov_bias[m] for m in uncal_ids}
    assert _PageMixin._pre_scan_constellation_frame({}, uncal_ov, prior_ref=partial_bias_ref, prior_frame=placed) is None
    mixed_ov = {m: true1[m] + ov_bias[m] for m in (414, 415, 444)}
    carried_mixed_pre = _PageMixin._pre_scan_constellation_frame(
        {}, mixed_ov, prior_ref=partial_bias_ref, prior_frame=placed,
    )
    assert carried_mixed_pre is not None
    assert np.linalg.norm(carried_mixed_pre[:3, 3] - (t_rigid @ placed)[:3, 3]) < 1.0e-3
    assert float(np.degrees(Rotation.from_matrix(carried_mixed_pre[:3, :3].T @ (t_rigid @ placed)[:3, :3]).magnitude())) < 0.2
    uncal_wrist_ref = ConstellationReference({m: true1[m] for m in uncal_ids})
    carried_uncal_wrist = _PageMixin._carry_configured_constellation_frame(
        {}, uncal_wrist_ref, anchor=None, overhead_only=False, prior_ref=partial_bias_ref, prior_frame=placed,
    )
    assert np.linalg.norm(carried_uncal_wrist[:3, 3] - (t_rigid @ placed)[:3, 3]) < 1.0e-3

    # 5b) When ex.overhead is None, _prior_constellation_anchor falls back to ex.camera cleanly
    ex_cam_only = _make_resetup_scan_executor(tmp_path, lambda: {}, lambda: ([], []), wrist_active=False)
    ex_cam_only._constellation_ref = prior_ref
    ex_cam_only.overhead = None
    ex_cam_only.camera = placed.copy()
    p_ref, p_frame = ex_cam_only._prior_constellation_anchor({}, again=True, afresh=False)
    assert p_ref is prior_ref
    np.testing.assert_allclose(p_frame, placed, atol=1e-9)
    assert ex_cam_only._prior_constellation_anchor({"reference": prior_ref.to_dict()}, again=True, afresh=False) == (None, None)

    # 6) Stored-reference ('frame' + 'reference') stays authoritative and never leaks prior_frame
    alt_frame = placed.copy()
    alt_frame[:3, 3] += [0.015, 0.020, -0.010]
    stored_cfg = {"frame": alt_frame.tolist(), "reference": prior_ref.to_dict()}
    carried_stored = _PageMixin._carry_configured_constellation_frame(
        stored_cfg, moved_ref, anchor=None, overhead_only=False, prior_ref=prior_ref, prior_frame=placed,
    )
    np.testing.assert_allclose(carried_stored, t_rigid @ alt_frame, atol=1e-6)
    # Even when stored cfg frame exceeds 0.25 m, it falls back rather than leaking prior_frame
    bad_stored_cfg = {"frame": far_frame.tolist(), "reference": prior_ref.to_dict()}
    np.testing.assert_allclose(
        _PageMixin._carry_configured_constellation_frame(
            bad_stored_cfg, moved_ref, anchor=None, overhead_only=False, prior_ref=prior_ref, prior_frame=placed,
        ),
        expected_fallback,
        atol=1e-9,
    )

    # 7) New goal first setup (again=False, afresh=False) failing mid-scan does NOT leak stale prior to retry
    ov0 = {m: c + ov_bias[m] for m, c in true0.items()}
    ov1 = {m: c + ov_bias[m] for m, c in true1.items()}
    ex = _make_resetup_scan_executor(tmp_path, lambda: ov1, lambda: ([], []), wrist_active=False)
    ex._constellation_ref = prior_ref
    ex.overhead = placed.copy()
    orig_scan = ex._scan_constellation_views
    ex._scan_constellation_views = lambda *a, **k: (_ for _ in ()).throw(SheetMoved("moved on goal 2 setup 0"))
    ex._again = ex._afresh = False
    with pytest.raises(SheetMoved, match="moved on goal 2 setup 0"):
        ex.setup_page({"page": {"kind": "constellation", "constellation": {"profile": "scalp_rigid"}}}, touch=False)
    assert ex._constellation_ref is None
    ex._scan_constellation_views = orig_scan
    ex._again = ex._afresh = True
    ex.setup_page({"page": {"kind": "constellation", "constellation": {"profile": "scalp_rigid"}}}, touch=False)
    np.testing.assert_allclose(ex.camera, fit_constellation_frame(ov1), atol=1e-9)
    # First setup with placed frame still keeps placed verbatim even after prior existed
    ex._constellation_ref = prior_ref
    ex.overhead = alt_frame.copy()
    ex._again = ex._afresh = False
    ex.setup_page(
        {"page": {"kind": "constellation", "constellation": {"profile": "scalp_rigid", "frame": placed.tolist()}}},
        touch=False,
    )
    np.testing.assert_allclose(ex.camera, placed, atol=1e-9)
    assert ov0  # keep linter happy


def _collinear_row_fixture(n_stickers: int, *, roll_deg: float = 20.0, offset_x_m: float = -0.090):
    """1, 2, or 3 collinear 12 mm stickers along Y (span1 = 0 < 0.020 m) on a scalp flank,
    rolled `roll_deg` about the sticker line plus translated, with an optional placed frame `offset_x_m` away."""
    h = 0.006  # 12 mm sticker
    sq = np.array([[-h, -h, 0.0], [h, -h, 0.0], [h, h, 0.0], [-h, h, 0.0]], dtype=float)
    ys = [0.0] if n_stickers == 1 else ([-0.015, 0.015] if n_stickers == 2 else [-0.030, 0.0, 0.030])
    mids = [420 + i for i in range(n_stickers)]
    true0 = {m: sq + [0.400, y, 0.140] for m, y in zip(mids, ys, strict=True)}
    ov_bias = {m: np.tile([0.006, -0.004, -0.009], (4, 1)) for m in mids}
    placed = np.eye(4, dtype=float)
    placed[:3, 3] = [0.400 + offset_x_m, 0.0, 0.140]
    pivot = np.eye(4, dtype=float)
    pivot[:3, 3] = [0.400, 0.0, 0.140]
    r_move = Rotation.from_euler("y", roll_deg, degrees=True).as_matrix()
    t_move = np.eye(4, dtype=float)
    t_move[:3, :3], t_move[:3, 3] = r_move, [0.012, -0.010, 0.008]
    t_rigid = pivot @ t_move @ np.linalg.inv(pivot)
    true1 = {m: c @ t_rigid[:3, :3].T + t_rigid[:3, 3] for m, c in true0.items()}
    return true0, placed, ov_bias, t_rigid, true1


def _stereo_wrist_views(corners: dict[int, np.ndarray], intr: CameraIntrinsics, t_rigid: np.ndarray | None = None):
    """Two wrist views looking at the centroid of `corners` so triangulation is exact."""
    ctr0 = np.array([0.400, 0.0, 0.140])
    t_a = _make_cam_pose((0.36, -0.04, 0.28), tuple(ctr0))
    t_b = _make_cam_pose((0.44, 0.04, 0.28), tuple(ctr0))
    if t_rigid is not None:
        t_a, t_b = t_rigid @ t_a, t_rigid @ t_b
    return [
        WristObservation("wrist_1", t_a, intr, {m: project_points(c, t_a, intr) for m, c in corners.items()}, pose_group=0),
        WristObservation("wrist_2", t_b, intr, {m: project_points(c, t_b, intr) for m, c in corners.items()}, pose_group=1),
    ]


@pytest.mark.parametrize("mode", ["live_scanned", "placed_frame"])
@pytest.mark.parametrize("n_stickers", [1, 2, 3], ids=["1-sticker", "2-stickers", "3-collinear"])
def test_wrist_resetup_carry_tracks_roll_for_two_and_collinear_stickers_and_falls_back_on_one(
    tmp_path, mode, n_stickers,
):
    """Real setup_page re-setup with a 20 deg roll about a 1-, 2-, or 3-sticker collinear line:
    - 2 and 3 collinear wrist stickers recover exact 3D roll (0 deg / 0 mm error, no stale pre-move tilt);
    - 1 shared sticker falls back cleanly to fit_constellation_frame (0 deg tilt vs fresh tag, no stale tilt or
      single-sticker lever-arm amplification)."""
    true0, placed, ov_bias, t_rigid, true1 = _collinear_row_fixture(n_stickers, roll_deg=20.0, offset_x_m=-0.090)
    intr = _make_intrinsics()
    ov0 = {m: c + ov_bias[m] for m, c in true0.items()}
    ov1 = {m: c + ov_bias[m] for m, c in true1.items()}
    views0 = _stereo_wrist_views(true0, intr)
    views1 = _stereo_wrist_views(true1, intr, t_rigid)

    cur_ov = [ov0]
    cur_view = [(views0, [true0])]
    ex = _make_resetup_scan_executor(tmp_path, lambda: cur_ov[0], lambda: cur_view[0], wrist_active=True)
    cfg = {"profile": "scalp_rigid"}
    if mode == "placed_frame":
        cfg["frame"] = placed.tolist()
    prog = {"page": {"kind": "constellation", "constellation": cfg}}

    ex.setup_page(prog, touch=False)
    frame0 = ex.camera.copy()

    cur_ov[0] = ov1
    cur_view[0] = (views1, [true1])
    ex._again, ex._afresh = True, True
    ex.setup_page(prog, touch=False)

    expected = t_rigid @ frame0
    if n_stickers >= 2:
        tilt_err_deg = float(np.degrees(np.arccos(np.clip(ex.camera[:3, 2] @ expected[:3, 2], -1.0, 1.0))))
        rot_err_deg = float(np.degrees(Rotation.from_matrix(ex.camera[:3, :3].T @ expected[:3, :3]).magnitude()))
        origin_err_mm = float(np.linalg.norm(ex.camera[:3, 3] - expected[:3, 3]) * 1000.0)
        assert tilt_err_deg < 0.1, f"{mode}/{n_stickers}: tilt_err={tilt_err_deg:.2f} deg"
        assert rot_err_deg < 0.2, f"{mode}/{n_stickers}: rot_err={rot_err_deg:.2f} deg"
        assert origin_err_mm < 0.5, f"{mode}/{n_stickers}: origin_err={origin_err_mm:.2f} mm"
    else:
        fresh_fit = fit_constellation_frame(ex._constellation_ref.corners_base)
        np.testing.assert_allclose(ex.camera, fresh_fit, atol=1e-6)
        # Fresh tag normal matches the true 20 deg rolled normal (zero stale pre-move tilt)
        tilt_err_deg = float(np.degrees(np.arccos(np.clip(ex.camera[:3, 2] @ expected[:3, 2], -1.0, 1.0))))
        assert tilt_err_deg < 0.1, f"{mode}/1-sticker carried stale tilt: {tilt_err_deg:.2f} deg"
        if mode == "live_scanned":
            assert float(np.linalg.norm(ex.camera[:3, 3] - expected[:3, 3]) * 1000.0) < 0.5


def test_wrist_carry_prefers_wrist_triangulated_over_overhead_extended_stickers():
    """Overhead-only extended stickers (from extend_reference_with_overhead) carry noisy overhead tilt and must not
    corrupt wrist-to-wrist 3D SE(3) carry when >= 2 wrist-triangulated stickers overlap; a spread >= 3 fallback
    still works when < 2 wrist-shared stickers exist, while collinear overhead-only pairs fail closed."""
    from tatbot_session.constellation import extend_reference_with_overhead
    from tatbot_session.executor_page import _PageMixin

    true0, placed, ov_bias, t_rigid, true1 = _collinear_row_fixture(3, roll_deg=20.0, offset_x_m=-0.090)
    expected = t_rigid @ placed
    # Corrupt sticker 422 in overhead observations with 12 deg tilt + 8 mm Z error
    r_bad = Rotation.from_euler("xy", [12.0, -7.0], degrees=True).as_matrix()

    def corrupt_tag(c: np.ndarray) -> np.ndarray:
        mu = c.mean(axis=0)
        return (c - mu) @ r_bad.T + mu + np.array([0.0, 0.0, 0.008])

    # Case A: src_ref has wrist {420, 421} + overhead-extended noisy {422}; dst_ref has wrist {420, 421, 422}
    ov0_corrupt = {m: (corrupt_tag(true0[m]) if m == 422 else true0[m]) + ov_bias[m] for m in true0}
    src_wrist = ConstellationReference(
        {m: true0[m] for m in (420, 421)},
        {m: ov_bias[m] for m in (420, 421)},
    )
    src_ext = extend_reference_with_overhead(src_wrist, ov0_corrupt)
    assert 422 in src_ext.overhead_only
    dst_all_wrist = ConstellationReference(true1, ov_bias)
    carried_a = _PageMixin._carry_configured_constellation_frame(
        {}, dst_all_wrist, anchor=None, overhead_only=False, prior_ref=src_ext, prior_frame=placed,
    )
    assert float(np.degrees(Rotation.from_matrix(carried_a[:3, :3].T @ expected[:3, :3]).magnitude())) < 0.1
    assert float(np.linalg.norm(carried_a[:3, 3] - expected[:3, 3]) * 1000.0) < 0.2

    # Case B: src_ref has wrist {420, 421, 422}; dst_ref has wrist {420, 421} + overhead-extended noisy {422}
    ov1_corrupt = {m: (corrupt_tag(true1[m]) if m == 422 else true1[m]) + ov_bias[m] for m in true1}
    src_all_wrist = ConstellationReference(true0, ov_bias)
    dst_wrist = ConstellationReference(
        {m: true1[m] for m in (420, 421)},
        {m: ov_bias[m] for m in (420, 421)},
    )
    dst_ext = extend_reference_with_overhead(dst_wrist, ov1_corrupt)
    assert 422 in dst_ext.overhead_only
    carried_b = _PageMixin._carry_configured_constellation_frame(
        {}, dst_ext, anchor=None, overhead_only=False, prior_ref=src_all_wrist, prior_frame=placed,
    )
    assert float(np.degrees(Rotation.from_matrix(carried_b[:3, :3].T @ expected[:3, :3]).magnitude())) < 0.1
    assert float(np.linalg.norm(carried_b[:3, 3] - expected[:3, 3]) * 1000.0) < 0.2

    # Case C: overhead-only prior with >= 3 2D-spread markers -> wrist re-setup with same 4 spread markers succeeds
    sp_true0, sp_placed, sp_bias, sp_rigid, sp_true1 = _flank_scalp_resetup_fixture()
    sp_src_ov = triangulate_reference(sp_true0, [], overhead_corners=sp_true0)
    assert sp_src_ov.overhead_only == frozenset(sp_true0)
    sp_dst_wrist = ConstellationReference(sp_true1, sp_bias)
    carried_c = _PageMixin._carry_configured_constellation_frame(
        {}, sp_dst_wrist, anchor=None, overhead_only=False, prior_ref=sp_src_ov, prior_frame=sp_placed,
    )
    np.testing.assert_allclose(carried_c, sp_rigid @ sp_placed, atol=1e-6)

    # Case D: 1 wrist-shared + 2 collinear overhead-only markers (span1 < 0.020 m) -> falls back cleanly
    src_one_wrist = ConstellationReference({420: true0[420]}, {420: ov_bias[420]})
    src_one_ext = extend_reference_with_overhead(src_one_wrist, ov0_corrupt)
    assert src_one_ext.overhead_only == frozenset({421, 422})
    carried_d = _PageMixin._carry_configured_constellation_frame(
        {}, dst_all_wrist, anchor=None, overhead_only=False, prior_ref=src_one_ext, prior_frame=placed,
    )
    np.testing.assert_allclose(carried_d, fit_constellation_frame(true1), atol=1e-9)

    # Case E: _active_constellation_ref preserves overhead_only on remaining markers after peel exclusion
    ex_act = state.bare(_PageMixin)
    ex_act._constellation_ref = src_ext
    ex_act.page_record = {"excluded_markers": [420]}
    active_ref = ex_act._active_constellation_ref()
    assert active_ref.marker_ids() == [421, 422]
    assert active_ref.overhead_only == frozenset({422})


def test_align_wrist_references_rejects_inverted_normal_flipped_corners_and_large_rmse():
    """align_wrist_references rejects inverted tag normals, 180-deg flipped corner orders, >30 mm RMSE,
    non-finite corners, and <2 wrist markers on non-spread sets."""
    from tatbot_session.constellation import align_wrist_references

    true0, _, _, t_rigid, true1 = _collinear_row_fixture(2, roll_deg=20.0)
    src_ref = ConstellationReference(true0)

    # Baseline valid 2-sticker alignment succeeds
    aligned = align_wrist_references(src_ref, ConstellationReference(true1))
    assert aligned is not None
    np.testing.assert_allclose(aligned[0], t_rigid[:3, :3], atol=1e-6)
    np.testing.assert_allclose(aligned[1], t_rigid[:3, 3], atol=1e-6)

    # Inverted tag normal (swap corners 1 and 3 -> flipped normal / winding) -> rejected
    inverted = {m: c[[0, 3, 2, 1]] for m, c in true1.items()}
    assert align_wrist_references(src_ref, ConstellationReference(inverted)) is None

    # 180 deg flipped corner ordering on a 2-sticker line -> centroids match, corners disagree -> rejected
    flipped = {m: c[[2, 3, 0, 1]] for m, c in true1.items()}
    assert align_wrist_references(src_ref, ConstellationReference(flipped)) is None

    # > 30 mm RMSE (stretch spacing by 90 mm -> 45 mm per marker) -> rejected; 20 mm -> accepted
    stretched_bad = {420: true1[420], 421: true1[421] + np.array([0.0, 0.090, 0.0])}
    assert align_wrist_references(src_ref, ConstellationReference(stretched_bad)) is None
    stretched_ok = {420: true1[420], 421: true1[421] + np.array([0.0, 0.040, 0.0])}
    assert align_wrist_references(src_ref, ConstellationReference(stretched_ok)) is not None

    # Non-finite corners -> rejected
    nan_dst = {420: true1[420].copy(), 421: true1[421].copy()}
    nan_dst[420][0, 0] = np.nan
    assert align_wrist_references(src_ref, ConstellationReference(nan_dst)) is None

    # Single shared sticker -> rejected under default min_markers=2
    assert align_wrist_references(src_ref, ConstellationReference({420: true1[420]})) is None


def test_stored_reference_wait_zero_fallthrough_anchors_prescan_and_carries_collinear_roll(tmp_path):
    """N1 + B1: When a stored-reference program ('frame' + 'reference') runs with wait_for_entry_s=0 (code default)
    and re-setup falls through to _scan_constellation_page, pre-scan views anchor from the configured reference
    (avoiding a 90 mm jump onto flank stickers) and post-scan wrist carry recovers full 3D roll on collinear rows."""
    true0, placed, ov_bias, t_rigid, true1 = _collinear_row_fixture(3, roll_deg=20.0, offset_x_m=-0.090)
    intr = _make_intrinsics()
    ov1 = {m: c + ov_bias[m] for m, c in true1.items()}
    views1 = _stereo_wrist_views(true1, intr, t_rigid)
    cfg_ref = ConstellationReference(true0, ov_bias)

    ex = _make_resetup_scan_executor(tmp_path, lambda: ov1, lambda: (views1, [true1]), wrist_active=True)
    # Default wait_for_entry_s=0.0 -> re-setup with frame+reference falls through to _scan_constellation_page
    seen_prescan: list[np.ndarray] = []
    ex._plan_constellation_view_targets = (
        lambda cam, cfg, max_views=3: seen_prescan.append(cam.copy()) or [("center", np.zeros(7))]
    )
    prog = {
        "page": {
            "kind": "constellation",
            "constellation": {
                "profile": "scalp_rigid",
                "frame": placed.tolist(),
                "reference": cfg_ref.to_dict(),
            },
        }
    }
    ex._again = True
    ex.setup_page(prog, touch=False)

    # Pre-scan anchored from configured reference (not the 90 mm offset flank stickers)
    flank_origin = fit_constellation_frame(ov1)[:3, 3]
    assert np.linalg.norm(seen_prescan[-1][:3, 3] - flank_origin) > 0.050
    # Post-scan applied page recovers exact 20 deg roll + translation on the 3 collinear stickers
    expected = t_rigid @ placed
    assert float(np.degrees(Rotation.from_matrix(ex.camera[:3, :3].T @ expected[:3, :3]).magnitude())) < 0.2
    assert float(np.linalg.norm(ex.camera[:3, 3] - expected[:3, 3]) * 1000.0) < 0.5


def test_wrist_resetup_anchor_survives_intermediate_overhead_only_detour(tmp_path):
    """Setup 0 establishes a wrist-triangulated 3-collinear-sticker anchor; an intermediate Setup 1 that falls
    back to raw overhead-only on 2 stickers (e.g. while the head is away) must NOT degrade the goal's carry anchor,
    so Setup 2 on the returned 20 deg rolled wrist scan still carries exact 3D pose with zero stale tilt."""
    true0, placed, ov_bias, t_rigid, true2 = _collinear_row_fixture(3, roll_deg=20.0, offset_x_m=-0.090)
    intr = _make_intrinsics()
    ov0 = {m: c + ov_bias[m] for m, c in true0.items()}
    views0 = _stereo_wrist_views(true0, intr)
    # Setup 1: head away (+180 mm), overhead sees only {420, 421}, wrist sees disjoint {422} -> overhead-only fallback
    shift_away = np.array([0.180, 0.0, 0.0])
    ov1_away = {m: true0[m] + shift_away + ov_bias[m] for m in (420, 421)}
    # Setup 2: head returns rolled 20 deg about the collinear hairline row, wrist sees all 3 stickers
    ov2 = {m: c + ov_bias[m] for m, c in true2.items()}
    views2 = _stereo_wrist_views(true2, intr, t_rigid)

    cur_ov = [ov0]
    cur_view = [(views0, [true0])]
    ex = _make_resetup_scan_executor(tmp_path, lambda: cur_ov[0], lambda: cur_view[0], wrist_active=True)
    prog = {"page": {"kind": "constellation", "constellation": {"profile": "scalp_rigid", "frame": placed.tolist()}}}

    # Setup 0: wrist-triangulated 3 collinear stickers, placed frame kept
    ex.setup_page(prog, touch=False)
    np.testing.assert_allclose(ex.camera, placed, atol=1e-9)

    # Setup 1: intermediate raw-overhead-only fallback on 2 stickers while away
    cur_ov[0] = ov1_away
    ex._constellation_wrist_active = lambda: False
    ex._again, ex._afresh = True, True
    ex.setup_page(prog, touch=False)
    assert ex._constellation_ref.overhead_only == frozenset({420, 421})

    # Setup 2: head returned rolled 20 deg, wrist scan triangulates all 3 collinear stickers again
    cur_ov[0] = ov2
    cur_view[0] = (views2, [true2])
    ex._constellation_wrist_active = lambda: True
    ex._again, ex._afresh = True, True
    ex.setup_page(prog, touch=False)

    expected = t_rigid @ placed
    rot_err_deg = float(np.degrees(Rotation.from_matrix(ex.camera[:3, :3].T @ expected[:3, :3]).magnitude()))
    origin_err_mm = float(np.linalg.norm(ex.camera[:3, 3] - expected[:3, 3]) * 1000.0)
    assert rot_err_deg < 0.2, f"Setup 2 after overhead-only detour lost roll: rot_err={rot_err_deg:.2f} deg"
    assert origin_err_mm < 0.5, f"Setup 2 after overhead-only detour lost origin: origin_err={origin_err_mm:.2f} mm"



