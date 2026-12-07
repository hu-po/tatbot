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

    def stencil(program, touch, ledger=None):   # the stencil flow places the page at the overhead's fresh pose
        calls.append((touch, ledger))
        ex.camera = ex.overhead = moved.copy()
        ex.overhead_at = 12.0
        ex.page_record = {"setup_index": 1, "source": "measured"}

    ex._setup_stencil_page = stencil
    program = {"page": {"size_m": [0.06, 0.08], "constellation": {"frame": frame.tolist(), "reference": ref.to_dict(),
                                                                   "profile": "scalp_rigid"}}}
    ex.setup_page(program, touch=True, ledger="ledger")
    assert calls == [(True, "ledger")]
    np.testing.assert_allclose(ex.camera, moved)
    assert ex.page_record["page_source"] == "constellation" and ex.page_record["markers"] == [414, 415, 444, 445]
    printed = ex._layout()
    assert sorted(printed) == [414, 415, 444, 445] and all(c.shape == (4, 2) for c in printed.values())
    assert ex._print_tile() is ex._constellation_layout
    ex.setup_page(program, touch=False, ledger="ledger")   # a set-up again (after a move): the stencil flow again
    assert calls == [(True, "ledger"), (False, "ledger")]
    np.testing.assert_allclose(ex.camera, moved)


def test_constellation_page_without_a_live_overhead_stands_at_its_frame():
    from types import SimpleNamespace

    ref = ConstellationReference(_make_scalp_constellation())
    frame = np.eye(4, dtype=float)
    frame[:3, 3] = [0.31, 0.09, 0.06]
    ex = _constellation_executor(SimpleNamespace(page_pose_live=False))
    ex._setup_stencil_page = lambda *a, **k: pytest.fail("no overhead follows the page")
    program = {"page": {"constellation": {"frame": frame.tolist(), "reference": ref.to_dict()}}}
    ex.setup_page(program, touch=False)
    np.testing.assert_allclose(ex.camera, frame)
    printed = ex._layout()
    assert sorted(printed) == [414, 415, 444, 445] and all(c.shape == (4, 2) for c in printed.values())
