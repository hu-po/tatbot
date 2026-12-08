"""Tests for the overhead constellation observer (`scripts/vision/constellation_observer.py`)."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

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
    frame, rgbd, _ = _synthetic_scene([(104, (-0.04, 0.0), 0.014), (105, (0.05, 0.0), 0.014)])
    # Depth hole under tag 104 (centred around x=-0.04 -> u=585, v=360)
    rgbd['depth_m'][340:380, 560:610] = 0.0
    # Steep depth spike on one side of tag 105 (around u=709, v=360) -> stretches 3D edge past 40 mm
    rgbd['depth_m'][340:380, 709:740] = 0.85
    monkeypatch.setattr(obs_mod, 'rgbd_frame', lambda _f: (rgbd, []))

    result = worker.observe(frame, np.eye(4))
    assert result['source'] == 'lost'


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
