"""Tests for tatbot_session.constellation: multi-modal fusion, 3-view triangulation,
and compliance-regularized non-rigid tissue warping.
"""
from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.spatial.transform import Rotation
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
    ex = _PageMixin.__new__(_PageMixin)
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

    ex = _PageMixin.__new__(_PageMixin)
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

    ex = _PageMixin.__new__(_PageMixin)
    ex.repo = Path(__file__).resolve().parents[3]
    allowed_ids, edge_sizes_m, default_edge_m = ex._constellation_fiducial_cfg()
    assert edge_sizes_m == [0.012, 0.020]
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

    ex = _PageMixin.__new__(_PageMixin)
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

    ex = _PageMixin.__new__(_PageMixin)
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
        ex = ArmExecutor.__new__(ArmExecutor)
        ex.repo = repo
        ex.arm = "xarm"
        ex.kin = kin
        ex.motion = motion
        ex.stack = stack
        ex.knot_rate = float(stack["session"]["knot_rate_hz"])
        ex.camera = None
        ex.surface_field = None
        ex._surface_chart = None
        ex.surface_source = None
        ex._tuck_said = None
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

    ex = _PageMixin.__new__(_PageMixin)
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

    # Fast re-lock at the same shifted pose must ALSO stay at expected_cam (no double-shift)
    assert ex._try_fast_relock_constellation(program, ledger=None) is True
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

    ex = _PageMixin.__new__(_PageMixin)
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
    ex2 = _PageMixin.__new__(_PageMixin)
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
    ex = _PageMixin.__new__(_PageMixin)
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
        ex = _PageMixin.__new__(_PageMixin)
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
    ex_ok = _PageMixin.__new__(_PageMixin)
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
            ex = _PageMixin.__new__(_PageMixin)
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
        ex = _PageMixin.__new__(_PageMixin)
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
        ex = _PageMixin.__new__(_PageMixin)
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
    ex = _PageMixin.__new__(_PageMixin)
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
    ex = _PageMixin.__new__(_PageMixin)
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


def test_setup_drops_phantom_overhead_tags_and_refits_frame_from_wrist_ref(tmp_path):
    """Phantom overhead-only tags (e.g. 568) are dropped when wrist views succeed, and frame is re-fit to ref."""
    from pathlib import Path
    from types import SimpleNamespace

    from tatbot_session.constellation import fit_constellation_frame
    from tatbot_session.executor_page import _PageMixin

    ref_corners = _make_scalp_constellation()
    intr = _make_intrinsics()
    t_w1 = _make_cam_pose((0.31, 0.09, 0.22), tuple(np.mean([c.mean(axis=0) for c in ref_corners.values()], axis=0)))
    phantom = ref_corners[415] + [0.008, 0.003, -0.002]

    # When wrist views are empty, overhead_corners fallback keeps overhead-only markers
    ov_with_phantom = {414: ref_corners[414], 568: phantom}
    pooled_no_wrist = pool_reference_seeds([ov_with_phantom], overhead_corners=ov_with_phantom, wrist_views=[])
    assert 568 in pooled_no_wrist

    # When wrist views succeed, phantom overhead-only 568 is dropped and frame re-fits to all wrist-verified markers
    ex = _PageMixin.__new__(_PageMixin)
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
        wait_constellation_overhead=lambda *a, **k: OverheadObservation(ov_with_phantom),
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
    assert ex._constellation_ref.marker_ids() == [414, 415, 444, 445]
    assert 568 not in ex._constellation_ref.corners_base
    expected_frame = fit_constellation_frame(ex._constellation_ref.corners_base)
    np.testing.assert_allclose(ex.camera[:3, 3], expected_frame[:3, 3], atol=1e-6)
    # Must NOT be stuck at partial overhead subset {414, 568}'s skewed origin
    assert np.linalg.norm(ex.camera[:3, 3] - fit_constellation_frame(ov_with_phantom)[:3, 3]) > 0.010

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
    ex = _PageMixin.__new__(_PageMixin)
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
    assert made == ["create"] and detect(np.zeros((4, 4), np.uint8)) == ((), None, ())
    assert seen_old[0].minMarkerPerimeterRate == pytest.approx(0.015) and seen_old[0].cornerRefinementMethod == 1

    new = SimpleNamespace(DICT_APRILTAG_36h11=20, CORNER_REFINE_SUBPIX=1, getPredefinedDictionary=lambda d: ("dict", d),
                          DetectorParameters=lambda: made.append("ctor") or SimpleNamespace(),
                          ArucoDetector=lambda d, p: SimpleNamespace(detectMarkers=lambda img: (p, d)))
    monkeypatch.setitem(sys.modules, "cv2", SimpleNamespace(aruco=new))
    params, _ = track._aruco_36h11_detector(min_perimeter=0.015)(None)
    assert made == ["create", "ctor"] and params.minMarkerPerimeterRate == pytest.approx(0.015)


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

    ex = _PageMixin.__new__(_PageMixin)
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

    ex = _PageMixin.__new__(_PageMixin)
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

    ex = ArmExecutor.__new__(ArmExecutor)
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

    ex = ArmExecutor.__new__(ArmExecutor)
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


@pytest.mark.parametrize("confirmed", [True, False], ids=["relocked", "unconfirmed"])
def test_fast_relock_confirms_without_the_pre_move_warp_and_installs_only_its_own(confirmed: bool):
    """A fast re-lock plans its wrist confirmation over the predicted frame with the pre-move lock already retired
    (the same 2 mm over the frame, refused tuck). Confirmed, it installs the warp it has just solved, the move it
    measured; unconfirmed (no reachable view), it fails with no lock at all for the full set-up that follows."""
    from tatbot_session.executor import ArmExecutor

    corners, observed, stale = _stale_lowered_lock()
    ex = _nonlive_warp_executor(corners, stale, observed)
    seen = []
    ex._plan_constellation_view_targets = _clearance_at_view_planning(ex, seen, reachable=confirmed)
    centre = np.mean([c4.mean(axis=0) for c4 in observed.values()], axis=0)
    t_bc = _make_cam_pose(tuple(centre + [0.0, 0.0, 0.13]), tuple(centre))
    w_px = {m: project_points(c4, t_bc, _make_intrinsics()) for m, c4 in observed.items()}
    ex._capture_constellation_view = lambda *a, **k: ([WristObservation("wrist_1", t_bc, _make_intrinsics(), w_px)], [])
    assert ex._try_fast_relock_constellation({}, None) is confirmed
    assert len(seen) == 1
    warp, gap, tucked = seen[0]
    assert warp is None
    assert gap == pytest.approx(0.002, abs=1e-6) and not tucked
    if not confirmed:
        assert ex._constellation_warp is None and ex._preplan_warp is None and ex._peel_reacquire_why == ""
        return
    fresh = ex._constellation_warp
    assert fresh is not None and fresh is not stale and fresh.locked
    np.testing.assert_allclose(fresh.se3[:3, 3], [0.03, 0.0, 0.01], atol=5e-4)
    np.testing.assert_allclose(ex.camera[:3, 3], ex.overhead[:3, 3] + [0.03, 0.0, 0.01], atol=5e-4)
    np.testing.assert_allclose(ArmExecutor.used(ex), ex.camera, atol=1e-9)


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
