"""Tests for the overhead constellation observer (`scripts/vision/constellation_observer.py`)."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / 'scripts' / 'vision'), str(REPO / 'scripts' / 'lib')]

import constellation_observer as obs_mod  # noqa: E402


def _make_binding(tmp_path: Path, *, roi=None) -> dict:
    fid_path = obs_mod.fid_config.DEFAULT_INVENTORY_PATH   # the deployment's, or a public checkout's example
    binding = {
        'calibration': {'bundle_id': 'test-bundle'},
        'robot_world': {'frame': 'world', 'world_from_base': np.eye(4).tolist()},
        'fiducials': str(fid_path),
        'observer_epoch': 'test-epoch',
        'evidence_kind': 'live-rgbd',
    }
    if roi is not None:
        binding['roi'] = list(roi)
    return binding


def _draw_tag(img: np.ndarray, tag_id: int, center_xy_m: tuple[float, float], edge_m: float, depth_z: float,
              intr: tuple[float, float, float, float]) -> np.ndarray:
    fx, fy, cx, cy = intr
    half = edge_m / 2.0
    corners_cam = np.array([
        [center_xy_m[0] - half, center_xy_m[1] - half, depth_z],
        [center_xy_m[0] + half, center_xy_m[1] - half, depth_z],
        [center_xy_m[0] + half, center_xy_m[1] + half, depth_z],
        [center_xy_m[0] - half, center_xy_m[1] + half, depth_z],
    ], float)
    dst_px = np.column_stack([
        fx * corners_cam[:, 0] / corners_cam[:, 2] + cx,
        fy * corners_cam[:, 1] / corners_cam[:, 2] + cy,
    ]).astype(np.float32)

    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    marker = cv2.aruco.generateImageMarker(dictionary, tag_id, 64)
    pad = 16
    tile = np.full((64 + 2 * pad, 64 + 2 * pad), 235, dtype=np.uint8)
    tile[pad:pad + 64, pad:pad + 64] = marker
    tile_bgr = cv2.cvtColor(tile, cv2.COLOR_GRAY2BGR)
    src_px = np.array([
        [pad, pad],
        [pad + 64, pad],
        [pad + 64, pad + 64],
        [pad, pad + 64],
    ], dtype=np.float32)
    h_mat = cv2.getPerspectiveTransform(src_px, dst_px)
    warped = cv2.warpPerspective(tile_bgr, h_mat, (img.shape[1], img.shape[0]), flags=cv2.INTER_NEAREST)
    mask = cv2.warpPerspective(np.full(tile.shape, 255, dtype=np.uint8), h_mat,
                               (img.shape[1], img.shape[0]), flags=cv2.INTER_NEAREST)
    img[mask > 0] = warped[mask > 0]
    return corners_cam


def _synthetic_scene(specs: list[tuple[int, tuple[float, float], float]], *, depth_z: float = 0.65,
                     h: int = 720, w: int = 1280):
    intr = (900.0, 900.0, w / 2.0, h / 2.0)
    fx, fy, cx, cy = intr
    img = np.full((h, w, 3), (130, 150, 175), dtype=np.uint8)
    depth_m = np.full((h, w), depth_z, dtype=float)
    us, vs = np.meshgrid(np.arange(w, dtype=float), np.arange(h, dtype=float))
    rays = np.stack(((us - cx) / fx, (vs - cy) / fy, np.ones_like(us)), axis=-1)
    truth_cam = {}
    for idx, (tag_id, xy, edge_m) in enumerate(specs):
        pts = _draw_tag(img, tag_id, xy, edge_m, depth_z, intr)
        truth_cam[tag_id if tag_id not in truth_cam else f'{tag_id}_{idx}'] = pts
    frame = {'image': img, 'depth_m': depth_m, 'timestamp_ns': 12_345_678_900}
    rgbd = {'depth_m': depth_m, 'rays': rays, 'depth_range': (0.03, 2.0)}
    return frame, rgbd, truth_cam


def test_constellation_observer_has_no_scipy_dependency():
    import ast

    tree = ast.parse((REPO / 'scripts' / 'vision' / 'constellation_observer.py').read_text())
    imported = {
        alias.name.split('.')[0] if isinstance(node, ast.Import) else (node.module or '').split('.')[0]
        for node in ast.walk(tree)
        if isinstance(node, (ast.Import, ast.ImportFrom))
        for alias in (node.names if isinstance(node, ast.Import) else [ast.alias(name=node.module or '')])
    }
    assert 'scipy' not in imported
    assert 'rgbd_observer' not in imported


def test_detects_12mm_and_20mm_stickers_and_lifts_3d_corners_accurately(tmp_path, monkeypatch):
    worker = obs_mod.LiveConstellation(_make_binding(tmp_path))
    specs = [(104, (-0.06, -0.02), 0.012), (105, (0.0, 0.01), 0.020), (444, (0.07, 0.03), 0.012)]
    frame, rgbd, truth_cam = _synthetic_scene(specs)
    root_from_cam = np.eye(4)
    root_from_cam[:3, 3] = [0.35, -0.05, 0.65]
    root_from_cam[:3, :3] = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]])
    monkeypatch.setattr(obs_mod, 'rgbd_frame', lambda _f: (rgbd, []))

    result = worker.observe(frame, root_from_cam)
    assert result['source'] == 'measured'
    assert result['capture_ns'] == 12_345_678_900
    assert result['marker_count'] == 3
    assert result['rejected'] == {}
    assert set(result['corners_world']) == {'104', '105', '444'}
    for tag_id, _, _ in specs:
        expected_w = truth_cam[tag_id] @ root_from_cam[:3, :3].T + root_from_cam[:3, 3]
        got_w = np.asarray(result['corners_world'][str(tag_id)], float)
        assert np.max(np.linalg.norm(got_w - expected_w, axis=1)) < 0.002


def test_excludes_rig_targets_while_reporting_constellation_ids(tmp_path, monkeypatch):
    worker = obs_mod.LiveConstellation(_make_binding(tmp_path))
    specs = [
        (0, (-0.18, -0.06), 0.024),
        (1, (-0.12, -0.06), 0.024),
        (4, (-0.06, -0.06), 0.024),
        (5, (0.00, -0.06), 0.024),
        (30, (0.06, -0.06), 0.024),
        (104, (-0.04, 0.04), 0.012),
        (105, (0.04, 0.04), 0.020),
    ]
    frame, rgbd, _ = _synthetic_scene(specs)
    monkeypatch.setattr(obs_mod, 'rgbd_frame', lambda _f: (rgbd, []))

    result = worker.observe(frame, np.eye(4))
    assert result['source'] == 'measured'
    assert set(result['corners_world']) == {'104', '105'}


def test_drops_duplicate_tag_ids_in_frame(tmp_path, monkeypatch):
    worker = obs_mod.LiveConstellation(_make_binding(tmp_path))
    monkeypatch.setattr(obs_mod, 'rgbd_frame', lambda _f: (rgbd_cur, []))

    frame, rgbd_cur, _ = _synthetic_scene([
        (104, (-0.08, 0.0), 0.014),
        (104, (0.08, 0.0), 0.014),
        (105, (0.0, 0.06), 0.016),
    ])
    mixed = worker.observe(frame, np.eye(4))
    assert mixed['source'] == 'measured'
    assert set(mixed['corners_world']) == {'105'}

    frame_only_dup, rgbd_cur, _ = _synthetic_scene([
        (104, (-0.08, 0.0), 0.014),
        (104, (0.08, 0.0), 0.014),
    ])
    only_dup = worker.observe(frame_only_dup, np.eye(4))
    assert only_dup['source'] == 'lost'
    assert only_dup['corners_world'] == {}


def test_explicit_roi_restricts_search_and_auto_track_roi_falls_back(tmp_path, monkeypatch):
    # Explicit ROI far from marker misses it; ROI covering marker finds it.
    worker_pinned = obs_mod.LiveConstellation(_make_binding(tmp_path, roi=(0.0, 0.0, 0.25, 0.25)))
    frame, rgbd, _ = _synthetic_scene([(104, (0.0, 0.0), 0.016)])
    monkeypatch.setattr(obs_mod, 'rgbd_frame', lambda _f: (rgbd, []))
    assert worker_pinned.observe(frame, np.eye(4))['source'] == 'lost'

    worker_auto = obs_mod.LiveConstellation(_make_binding(tmp_path))
    first = worker_auto.observe(frame, np.eye(4))
    assert first['source'] == 'measured' and worker_auto._track_roi is not None

    # Move sticker outside _track_roi; fallback to WORKSPACE_ROIS must reacquire it.
    frame_moved, rgbd, _ = _synthetic_scene([(104, (-0.28, -0.14), 0.016)])
    moved = worker_auto.observe(frame_moved, np.eye(4))
    assert moved['source'] == 'measured' and '104' in moved['corners_world']


def test_rejects_depth_holes_and_depth_edge_spikes(tmp_path, monkeypatch):
    worker = obs_mod.LiveConstellation(_make_binding(tmp_path))
    frame, rgbd, _ = _synthetic_scene([
        (104, (-0.04, 0.0), 0.014), (105, (0.05, 0.0), 0.014), (106, (0.0, 0.065), 0.020),
    ])
    # Depth hole under tag 104 (centred around x=-0.04 -> u=585, v=360)
    rgbd['depth_m'][340:380, 560:610] = 0.0
    # Steep depth spike on one side of tag 105 (around u=709, v=360) -> stretches 3D edge past 40 mm
    rgbd['depth_m'][340:380, 709:740] = 0.85
    # A smaller spike under the top-left corner of 106 leaves plausible edges.
    rgbd['depth_m'][420:450, 610:640] += 0.0067
    monkeypatch.setattr(obs_mod, 'rgbd_frame', lambda _f: (rgbd, []))

    result = worker.observe(frame, np.eye(4))
    assert result['source'] == 'lost'
    assert result['rejected'] == {'no_depth': 1, 'bad_edge': 1, 'nonplanar': 1}


def _lift_quad(half_width_px, right_depth_m, corner_offset_m):
    # Sample each corner well inside its own constant-depth patch.
    y, x = np.indices((80, 80))
    rays = np.stack(((x - 40) / 1200, (y - 40) / 1200, np.ones_like(x)), axis=-1)
    depth = np.full(x.shape, 0.600)
    depth[:, 40:] = right_depth_m
    depth[:40, :40] += corner_offset_m
    left, right = 40 - half_width_px, 40 + half_width_px
    pixels = np.array([[left, 20], [right, 20], [right, 60], [left, 60]])
    return obs_mod._lift_marker(pixels, {'depth_m': depth, 'rays': rays}, np.eye(4), [], (0.0084, 0.028))


def test_keeps_oblique_sticker_with_short_edge():
    # The oblique quad has 0.16 mm peak deviation from its best-fit plane.
    corners, status = _lift_quad(half_width_px=11, right_depth_m=0.615, corner_offset_m=0.001)
    assert status == 'ok'
    assert np.linalg.norm(corners[1] - corners[0]) == pytest.approx(0.0179, abs=0.00001)


def test_keeps_20mm_sticker_at_45_degrees_on_75mm_radius_cylinder():
    radius, front_z = 0.075, 0.600
    focal_px, center_px = 1200, 40
    y, x = np.indices((80, 80))
    rays = np.stack(((x - center_px) / focal_px, (y - center_px) / focal_px, np.ones_like(x)), axis=-1)
    # Sample the visible cylinder arc and project it to obtain the depth at each image column.
    arc = np.linspace(-0.4, 0.4, 401)
    z = front_z + radius * (1 - np.cos(arc))
    depth = np.interp(rays[:, :, 0], radius * np.sin(arc) / z, z)

    # On the unrolled cylinder the 20 mm square is a diamond with one diagonal along the axis.
    half_diag = 0.020 / np.sqrt(2)
    angle = half_diag / radius
    dx = radius * np.sin(angle)
    edge_z = front_z + radius * (1 - np.cos(angle))
    xyz = np.array([[dx, 0, edge_z], [0, half_diag, front_z], [-dx, 0, edge_z], [0, -half_diag, front_z]])
    pixels = center_px + focal_px * xyz[:, :2] / xyz[:, 2:]
    corners, status = obs_mod._lift_marker(pixels, {'depth_m': depth, 'rays': rays}, np.eye(4), [], (0.0084, 0.028))
    assert status == 'ok'
    # By symmetry the fitted plane lies halfway between the two corner depths.
    assert np.ptp(corners[:, 2]) / 2 == pytest.approx(0.000665, abs=0.00001)


@pytest.mark.parametrize('offset_m', [0.0067, -0.0094])
def test_rejects_single_depth_outlier_with_plausible_edges(offset_m):
    # One corner of a 20 mm sticker reads too far or too near. All edges are
    # 20–22 mm, but the peak plane residual is 1.71 or 2.46 mm.
    corners, status = _lift_quad(half_width_px=20, right_depth_m=0.600, corner_offset_m=offset_m)
    assert corners is None
    assert status == 'nonplanar'


def _make_compact_retry_quad_scene(corner0_sticker_z: float = 0.600, fg_z: float = 0.400):
    """80x80 scene with a 20 mm quad at z=0.600 whose corner 0 fails 15x15 due to outer-ring occlusion."""
    y, x = np.indices((80, 80))
    rays = np.stack(((x - 40.0) / 1200.0, (y - 40.0) / 1200.0, np.ones_like(x)), axis=-1)
    depth = np.full((80, 80), 0.600, dtype=np.float64)
    # Corner 0 is at (20.25, 20.25): surround its 8x8 central sticker core [17:25, 17:25]
    # with foreground on top/left and invalid (0.0) on bottom/right inside its 15x15 neighborhood
    # (staying clear of corners 1=(60,20), 2=(60,60), 3=(20,60)).
    depth[10:32, 10:32] = 0.0
    depth[10:17, 10:32] = fg_z
    depth[17:25, 10:17] = fg_z
    depth[17:25, 17:25] = corner0_sticker_z
    pixels = np.array([[20.25, 20.25], [60.25, 20.25], [60.25, 60.25], [20.25, 60.25]], dtype=np.float64)
    return {'depth_m': depth, 'rays': rays}, pixels


def test_lift_marker_compact_retry_recovers_failed_15x15_window():
    rgbd, pixels = _make_compact_retry_quad_scene(corner0_sticker_z=0.600)
    # Primary 15x15 alone fails on corner 0.
    assert obs_mod.skin_read.corner_depth(rgbd['depth_m'], pixels) is None
    corners, status = obs_mod._lift_marker(pixels, rgbd, np.eye(4), [], (0.0084, 0.028))
    assert status == 'ok' and corners is not None
    np.testing.assert_allclose(corners[:, 2], 0.600, atol=1e-6)


def test_lift_marker_compact_retry_preserves_successful_15x15_estimate():
    y, x = np.indices((80, 80))
    rays = np.stack(((x - 40.0) / 1200.0, (y - 40.0) / 1200.0, np.ones_like(x)), axis=-1)
    depth = np.full((80, 80), 0.600, dtype=np.float64)
    # Put a +4 mm inner 7x7 bump under corner 0 while the full 15x15 stays dominated by 0.600.
    depth[17:25, 17:25] = 0.604
    pixels = np.array([[20.25, 20.25], [60.25, 20.25], [60.25, 60.25], [20.25, 60.25]], dtype=np.float64)
    base_z = obs_mod.skin_read.corner_depth(depth, pixels)
    assert base_z is not None
    corners, status = obs_mod._lift_marker(pixels, {'depth_m': depth, 'rays': rays}, np.eye(4), [], (0.0084, 0.028))
    assert status == 'ok' and corners is not None
    np.testing.assert_allclose(corners[:, 2], base_z, rtol=0.0, atol=1e-12)


def test_lift_marker_compact_retry_rejects_insufficient_mirrored_support():
    rgbd, pixels = _make_compact_retry_quad_scene(corner0_sticker_z=0.600)
    # Wipe corner 0's central sticker core to asymmetric support (< 15 mirrored pixels in every 7x7).
    rgbd['depth_m'][17:25, 17:25] = 0.0
    rgbd['depth_m'][17:20, 17:25] = 0.600
    corners, status = obs_mod._lift_marker(pixels, rgbd, np.eye(4), [], (0.0084, 0.028))
    assert corners is None
    assert status == 'no_depth'


def test_lift_marker_compact_retry_keeps_1mm_plane_rejection():
    # Corner 0 fails 15x15 and compact 7x7 recovers an outlier depth +6.7 mm away -> must fail as nonplanar.
    rgbd, pixels = _make_compact_retry_quad_scene(corner0_sticker_z=0.6067)
    assert obs_mod.skin_read.corner_depth(rgbd['depth_m'], pixels) is None
    corners, status = obs_mod._lift_marker(pixels, rgbd, np.eye(4), [], (0.0084, 0.028))
    assert corners is None
    assert status == 'nonplanar'


def test_masks_markers_occluded_by_arm_state(tmp_path, monkeypatch):
    worker = obs_mod.LiveConstellation(_make_binding(tmp_path))
    frame, rgbd, _ = _synthetic_scene([(104, (-0.06, 0.0), 0.016), (105, (0.12, 0.0), 0.016)])
    monkeypatch.setattr(obs_mod, 'rgbd_frame', lambda _f: (rgbd, []))
    worker.arm_states = [{
        'schema': 'tatbot.arm-state/1',
        'stamp': {'wall_ns': frame['timestamp_ns']},
        'payload': {
            'frame': 'world',
            'links': [
                {'frame': 'link0', 'parent': 'world', 'pose': [
                    [1, 0, 0, -0.06], [0, 1, 0, -0.05], [0, 0, 1, 0.65], [0, 0, 0, 1]
                ]},
                {'frame': 'link1', 'parent': 'link0', 'pose': [
                    [1, 0, 0, -0.06], [0, 1, 0, 0.05], [0, 0, 1, 0.65], [0, 0, 0, 1]
                ]},
            ],
        },
    }]
    result = worker.observe(frame, np.eye(4))
    assert result['source'] == 'measured'
    assert set(result['corners_world']) == {'105'}
    assert result['on_arm_count'] == 1
    assert result['rejected'] == {'on_arm': 1}


def test_subprocess_stdio_worker_handshake_and_malformed_request(tmp_path):
    binding_path = tmp_path / 'binding.json'
    binding_path.write_text(json.dumps(_make_binding(tmp_path)))
    proc = subprocess.Popen(
        [sys.executable, str(REPO / 'scripts/vision/constellation_observer.py'), str(binding_path)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        ready = json.loads(proc.stdout.readline())
        assert ready == {'ready': True}
        proc.stdin.write(json.dumps({'captures': {'overhead': str(tmp_path / 'missing.json')}, 'errors': {}}) + '\n')
        proc.stdin.flush()
        reply = json.loads(proc.stdout.readline())
        assert reply['schema'] == obs_mod.SCHEMA
        assert reply['motion_authority'] is False
        assert reply['constellation']['source'] == 'lost'

        proc.stdin.write('not-json\n')
        proc.stdin.flush()
        bad_reply = json.loads(proc.stdout.readline())
        assert bad_reply['schema'] == obs_mod.SCHEMA
        assert bad_reply['motion_authority'] is False
        assert bad_reply['constellation']['source'] == 'lost'
        proc.stdin.close()
        assert proc.wait(timeout=5) == 0
    finally:
        if proc.poll() is None:
            proc.kill()


def test_arm_segments_handles_null_wall_ns_in_arm_state(tmp_path, monkeypatch):
    states = [{
        'schema': 'tatbot.arm-state/1',
        'stamp': {'wall_ns': None},
        'payload': {
            'frame': 'world',
            'links': [
                {'frame': 'link0', 'parent': 'world', 'pose': np.eye(4).tolist()},
                {'frame': 'link1', 'parent': 'link0', 'pose': np.eye(4).tolist()},
            ],
        },
    }]
    assert obs_mod._arm_segments(states, np.eye(4), 12_345_678_900) == []

    arm_path = tmp_path / 'arm-state.json'
    arm_path.write_text(json.dumps(states))
    worker = obs_mod.LiveConstellation(_make_binding(tmp_path))
    frame, rgbd, _ = _synthetic_scene([(104, (0.0, 0.0), 0.016)])
    monkeypatch.setattr(obs_mod, 'rgbd_frame', lambda _f: (rgbd, []))
    worker.capture_reader = lambda _p, _c, _r: {'overhead': (frame, np.eye(4))}

    reply = worker.request({'captures': {'overhead': 'unused.json'}, 'errors': {}, 'arm_state': str(arm_path)})
    assert reply['errors'] == {}
    assert reply['constellation']['source'] == 'measured'
    assert set(reply['constellation']['corners_world']) == {'104'}


def test_rejects_oversized_undersized_and_stretched_quads(tmp_path, monkeypatch):
    worker = obs_mod.LiveConstellation(_make_binding(tmp_path))
    # 7 mm and 34 mm quads fall outside tightened 8.4..28 mm bounds; 12 mm and 20 mm pass.
    frame, rgbd, _ = _synthetic_scene([
        (104, (-0.08, 0.0), 0.012),
        (105, (0.0, 0.0), 0.020),
        (106, (0.09, 0.0), 0.034),
        (107, (-0.14, 0.04), 0.007),
    ])
    monkeypatch.setattr(obs_mod, 'rgbd_frame', lambda _f: (rgbd, []))
    res = worker.observe(frame, np.eye(4))
    assert res['source'] == 'measured'
    assert set(res['corners_world']) == {'104', '105'}


def test_suppresses_single_frame_bitflip_ghosts_and_confirms_real_new_tags_in_two_frames(tmp_path, monkeypatch):
    worker = obs_mod.LiveConstellation(_make_binding(tmp_path))
    cur_rgbd = {}
    monkeypatch.setattr(obs_mod, 'rgbd_frame', lambda _f: (cur_rgbd['v'], []))

    # Frame 1 (cold start): establishes #415 and #469 immediately.
    f1, rgbd1, _ = _synthetic_scene([(415, (-0.06, 0.0), 0.020), (469, (0.08, 0.0), 0.012)])
    cur_rgbd['v'] = rgbd1
    r1 = worker.observe(f1, np.eye(4))
    assert set(r1['corners_world']) == {'415', '469'}

    # Frame 2: #469 blinks out and bit-flip ghost #116 flashes once at the exact same spot,
    # alongside a stray 1-frame noise ID #210 elsewhere -> both must be suppressed.
    f2, rgbd2, _ = _synthetic_scene([
        (415, (-0.06, 0.0), 0.020),
        (116, (0.08, 0.0), 0.012),
        (210, (0.0, 0.06), 0.012),
    ])
    cur_rgbd['v'] = rgbd2
    r2 = worker.observe(f2, np.eye(4))
    assert set(r2['corners_world']) == {'415'}

    # Frame 3: confirmed #469 returns -> emitted immediately; real new sticker #460 appears (pending).
    f3, rgbd3, _ = _synthetic_scene([
        (415, (-0.06, 0.0), 0.020),
        (469, (0.08, 0.0), 0.012),
        (460, (-0.04, 0.03), 0.012),
    ])
    cur_rgbd['v'] = rgbd3
    r3 = worker.observe(f3, np.eye(4))
    assert set(r3['corners_world']) == {'415', '469'}

    # Frame 4: real new sticker #460 seen a 2nd time at same location -> confirmed and emitted!
    r4 = worker.observe(f3, np.eye(4))
    assert set(r4['corners_world']) == {'415', '460', '469'}


def test_track_roi_rediscovers_occluded_proximal_cluster_without_lock_in(tmp_path, monkeypatch):
    worker = obs_mod.LiveConstellation(_make_binding(tmp_path))
    cur_rgbd = {}
    monkeypatch.setattr(obs_mod, 'rgbd_frame', lambda _f: (cur_rgbd['v'], []))

    # Start with only the distal cluster so _track_roi locks tightly on the left (-0.18 m).
    f_dist, rgbd_dist, _ = _synthetic_scene([
        (415, (-0.18, 0.0), 0.020),
        (460, (-0.15, 0.02), 0.012),
    ])
    cur_rgbd['v'] = rgbd_dist
    r0 = worker.observe(f_dist, np.eye(4))
    assert set(r0['corners_world']) == {'415', '460'}
    assert worker._track_roi is not None

    # Now proximal sticker #469 appears far outside _track_roi (+0.18 m). Periodic workspace scan
    # must rediscover and confirm it within REDISCOVER_INTERVAL + 2 frames.
    f_both, rgbd_both, _ = _synthetic_scene([
        (415, (-0.18, 0.0), 0.020),
        (460, (-0.15, 0.02), 0.012),
        (469, (0.18, 0.0), 0.012),
    ])
    cur_rgbd['v'] = rgbd_both
    found_prox = False
    for _ in range(obs_mod.REDISCOVER_INTERVAL * 2 + 2):
        res = worker.observe(f_both, np.eye(4))
        if '469' in res['corners_world']:
            found_prox = True
            break
    assert found_prox, 'proximal tag outside tight _track_roi was never rediscovered'


def test_tight_roi_skips_gamma_pass_when_pass1_sees_all_confirmed_markers(tmp_path):
    from types import SimpleNamespace

    worker = obs_mod.LiveConstellation(_make_binding(tmp_path))
    worker._confirmed = {104: (np.array([50.0, 50.0]), 5), 105: (np.array([60.0, 50.0]), 5)}
    gamma_calls = 0

    class StubDet:
        def __init__(self, ids, on_call=None):
            self.ids, self.on_call = ids, on_call

        def detect(self, *_a, **_k):
            if self.on_call:
                self.on_call()
            return [SimpleNamespace(tag_id=tid, corners_px=np.full((4, 2), float(tid) * 20.0)) for tid in self.ids]

    def bump():
        nonlocal gamma_calls
        gamma_calls += 1

    worker._track_det = StubDet([104, 105])
    worker._track_gamma_det = StubDet([105], on_call=bump)
    img = np.zeros((100, 100, 3), np.uint8)
    tight_roi = (0.2, 0.2, 0.5, 0.5)

    # Regular turn with all confirmed markers found in pass 1: gamma pass skipped.
    worker._turn = 7
    worker._detect_in_roi(img, 0, tight_roi)
    assert gamma_calls == 0

    # Missing confirmed marker in pass 1: gamma pass runs.
    worker._track_det = StubDet([104])
    worker._detect_in_roi(img, 0, tight_roi)
    assert gamma_calls == 1

    # Rediscovery interval turn: gamma pass runs even when pass 1 sees all confirmed markers.
    worker._track_det = StubDet([104, 105])
    worker._turn = obs_mod.REDISCOVER_INTERVAL
    worker._detect_in_roi(img, 0, tight_roi)
    assert gamma_calls == 2


def _shadow_frame(recorder, image, t_s, *, detected=None, missed=None):
    recorder.observe_frame(image=image, depth_m=None, intrinsic=(600.0, 600.0, 160.0, 90.0), capture_ns=int(t_s * 1e9),
                           detected_px=detected or {}, kept_px=detected or {}, missed_priors=missed)


SHADOW_CORNERS = np.array([[100.0, 60.0], [112.0, 60.0], [112.0, 72.0], [100.0, 72.0]], np.float32)


def test_shadow_recorder_saves_what_moves_and_one_a_minute_when_nothing_does(tmp_path):
    rec = obs_mod._ShadowCropRecorder(tmp_path / 'run', sample_every=1, still_s=60.0)
    image = np.full((180, 320, 3), 90, np.uint8)

    def saved():
        return len(list(tmp_path.rglob('frame_*.npz')))

    for t_s in range(60):   # a still scene, the sticker jittering less than STILL_PX
        _shadow_frame(rec, image, t_s, detected={210: SHADOW_CORNERS + (t_s % 2)})
    assert saved() == 1
    _shadow_frame(rec, image, 61, detected={210: SHADOW_CORNERS})
    assert saved() == 2, 'a still scene is still sampled once a still_s'
    _shadow_frame(rec, image, 62, detected={210: SHADOW_CORNERS + 6.0})
    assert saved() == 3, 'a sticker moved'
    _shadow_frame(rec, image, 63, detected={210: SHADOW_CORNERS + 6.0, 211: SHADOW_CORNERS + 40.0})
    assert saved() == 4, 'a sticker appeared'
    hand = image.copy()
    hand[20:60, 200:260] = 200
    _shadow_frame(rec, hand, 64, detected={210: SHADOW_CORNERS + 6.0})
    assert saved() == 5, 'the picture changed where no sticker is'
    _shadow_frame(rec, hand, 65)
    assert saved() == 5, 'nothing to crop'


def test_shadow_recorder_deletes_the_oldest_captures_past_its_budget(tmp_path):
    image = np.random.default_rng(0).integers(0, 255, (180, 320, 3), np.uint8)

    def fill(run, count, max_bytes):
        rec = obs_mod._ShadowCropRecorder(tmp_path / run, keep_root=tmp_path, sample_every=1, still_s=0.0, max_bytes=max_bytes)
        for t_s in range(count):
            _shadow_frame(rec, image, t_s, detected={210: SHADOW_CORNERS})

    def names():
        return [str(p.relative_to(tmp_path)) for p in sorted(tmp_path.rglob('frame_*.npz'))]

    fill('20260101T000000Z-1', 3, 10**9)
    assert len(names()) == 3
    size = max(p.stat().st_size for p in tmp_path.rglob('frame_*.npz'))
    note = tmp_path / '20260101T000000Z-1' / 'notes.txt'
    note.write_text('not a capture')
    fill('20260102T000000Z-1', 4, int(size * 5.5))   # a later start of the service counts the earlier one's
    assert names() == [f'20260101T000000Z-1/frame_{2:06d}.npz'] + [f'20260102T000000Z-1/frame_{i:06d}.npz' for i in range(4)]
    assert note.exists()


def test_shadow_recorder_looks_for_a_lost_sticker_in_a_region_its_own_size(tmp_path):
    rec = obs_mod._ShadowCropRecorder(tmp_path, sample_every=1)
    _shadow_frame(rec, np.full((180, 320, 3), 90, np.uint8), 0, missed={211: SHADOW_CORNERS})
    with np.load(next(tmp_path.glob('frame_*.npz'))) as z:
        assert list(z['source']) == ['missed_prior']
        x0, y0, x1, y1 = z['bbox_xyxy'][0]
    assert np.allclose([(x0 + x1) / 2, (y0 + y1) / 2], [106.0, 66.0])
    assert np.allclose([x1 - x0, y1 - y0], 12.0 * obs_mod.LOST_REGION_SCALE)
