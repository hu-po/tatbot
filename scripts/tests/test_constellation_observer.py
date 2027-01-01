"""Tests for the overhead constellation observer (`scripts/vision/constellation_observer.py`)."""
from __future__ import annotations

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


def _sticker_at_the_edge_scene(past_the_edge_m: float, *, tilt: float = 0.0, rim_px: float = 1.5):
    """A 20 mm quad seen at 0.6 m whose outer corner (2) is `rim_px` from the edge of what it is on. Past the edge the
    depth is `past_the_edge_m` (0 is none). `tilt` leans the surface, in metres of depth a pixel."""
    y, x = np.indices((80, 80))
    rays = np.stack(((x - 40.0) / 1200.0, (y - 40.0) / 1200.0, np.ones_like(x)), axis=-1)
    surface = 0.600 + tilt * ((x - 40.0) + (y - 40.0))
    pixels = np.array([[20.25, 20.25], [60.25, 20.25], [60.25, 60.25], [20.25, 60.25]], dtype=np.float64)
    on = (x <= 60.25 + rim_px) & (y <= 60.25 + rim_px)
    return {'depth_m': np.where(on, surface, past_the_edge_m), 'rays': rays}, pixels, surface


@pytest.mark.parametrize('past_the_edge_m', [0.0, 1.1])
@pytest.mark.parametrize('tilt', [0.0, 0.0002])
def test_a_sticker_at_the_edge_of_a_block_is_read_from_its_own_pixels(past_the_edge_m, tilt):
    rgbd, pixels, _ = _sticker_at_the_edge_scene(past_the_edge_m, tilt=tilt)
    corners, status = obs_mod._lift_marker(pixels, rgbd, np.eye(4), [], (0.0084, 0.028))
    assert status == 'ok'
    want = 0.600 + tilt * (pixels - 40.0).sum(axis=1)
    np.testing.assert_allclose(corners[:, 2], want, atol=5e-4)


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
