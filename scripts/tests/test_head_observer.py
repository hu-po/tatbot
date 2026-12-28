"""Tests for the overhead head-pose observer (`scripts/vision/head_observer.py`)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / 'scripts' / 'vision'), str(REPO / 'scripts' / 'lib')]

import head_observer  # noqa: E402


def _synthetic_face_3d() -> dict[int, np.ndarray]:
    """Synthetic skull/face landmarks in camera frame (~0.75 m depth)."""
    rng = np.random.default_rng(42)
    pts: dict[int, np.ndarray] = {}
    for lid in head_observer.RIGID_IDS:
        x = rng.uniform(-0.04, 0.04)
        y = rng.uniform(-0.04, 0.04)
        if lid in (33, 133, 50):
            x = -0.035 + rng.uniform(-0.005, 0.005)
        elif lid in (263, 362, 280):
            x = 0.035 + rng.uniform(-0.005, 0.005)
        if lid in (10, 151, 9, 8):
            y = -0.045 + rng.uniform(-0.005, 0.005)
        elif lid in (1, 4, 5, 195):
            y = 0.020 + rng.uniform(-0.005, 0.005)
        pts[lid] = np.array([x, y, 0.75 - 0.015 * (1.0 - min(1.0, (x * x + y * y) / 0.004))], float)
    return pts


def test_unrotate_pixels_roundtrip_all_four_orientations():
    crop_h, crop_w = 120, 180
    origin = (40, 25)
    for code in head_observer.ROTATIONS:
        img = np.zeros((crop_h, crop_w), np.uint8)
        cx, cy = 37, 81
        img[cy, cx] = 255
        rot = head_observer.rotate_image(img, code)
        vy, vx = np.argwhere(rot == 255)[0]
        recovered = head_observer.unrotate_pixels(np.array([[vx, vy]], float), code, (crop_h, crop_w), origin)
        assert recovered[0] == pytest.approx([origin[0] + cx, origin[1] + cy], abs=1e-6)


def test_anatomical_head_frame_is_proper_se3():
    pts = _synthetic_face_3d()
    pose = head_observer.anatomical_head_frame(pts)
    assert pose.shape == (4, 4)
    assert np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1e-6)
    assert np.linalg.det(pose[:3, :3]) == pytest.approx(1.0, abs=1e-6)


def test_live_head_tracks_rigid_displacement_and_masks_arm():
    h, w = 120, 160
    fx, fy, cx, cy = 400.0, 400.0, 80.0, 60.0
    us, vs = np.meshgrid(np.arange(w, dtype=float), np.arange(h, dtype=float))
    rays = np.stack(((us - cx) / fx, (vs - cy) / fy), axis=-1)

    pts0 = _synthetic_face_3d()

    def project(pts_dict):
        return np.array([[fx * pts_dict[lid][0] / pts_dict[lid][2] + cx,
                          fy * pts_dict[lid][1] / pts_dict[lid][2] + cy] for lid in head_observer.RIGID_IDS])

    uv0 = project(pts0)

    class StubDetector:
        def __init__(self, uv):
            self.uv = uv

        def detect(self, bgr):
            return self.uv.copy() if bgr.shape[:2] == (h, w) else None

    binding = {
        'calibration': {'bundle_id': 'test-bundle'},
        'robot_world': {'frame': 'world', 'world_from_base': np.eye(4).tolist()},
        'observer_epoch': 'test-epoch',
        'evidence_kind': 'live-rgbd',
    }
    worker = head_observer.LiveHead(binding, detector=StubDetector(uv0))
    worker._last_rot = None
    worker.smooth = head_observer.rgbd_observer.PoseSmoother(alpha_t=1.0, alpha_r=1.0)

    depth0 = np.full((h, w), 0.75, float)
    for pt in pts0.values():
        u, v = int(round(fx * pt[0] / pt[2] + cx)), int(round(fy * pt[1] / pt[2] + cy))
        depth0[max(0, v - 3):v + 4, max(0, u - 3):u + 4] = pt[2]

    frame = {
        'image': np.zeros((h, w, 3), np.uint8),
        'depth_m': depth0,
        'timestamp_ns': 10_000_000_000,
    }
    monkey_rgbd = ({'depth_m': depth0, 'rays': rays, 'depth_range': (0.03, 2.0)}, [])
    orig_rgbd = head_observer.rgbd_frame
    try:
        head_observer.rgbd_frame = lambda _f: monkey_rgbd
        r0 = worker.head(frame, np.eye(4))
        assert r0['source'] == 'measured'
        assert r0['landmark_count'] == len(head_observer.RIGID_IDS)
        assert r0['fit_rms_m'] == 0.0

        # Apply known rigid shift (+12 mm X, +5 deg Z)
        rot = Rotation.from_euler('z', 5.0, degrees=True).as_matrix()
        shift = np.array([0.012, -0.006, 0.0])
        pts1 = {lid: rot @ pt + shift for lid, pt in pts0.items()}
        worker.detector.uv = project(pts1)
        depth1 = np.full((h, w), 0.75, float)
        for pt in pts1.values():
            u, v = int(round(fx * pt[0] / pt[2] + cx)), int(round(fy * pt[1] / pt[2] + cy))
            depth1[max(0, v - 3):v + 4, max(0, u - 3):u + 4] = pt[2]
        head_observer.rgbd_frame = lambda _f: ({'depth_m': depth1, 'rays': rays, 'depth_range': (0.03, 2.0)}, [])
        r1 = worker.head(frame, np.eye(4))
        assert r1['source'] == 'measured'
        p0 = np.array(r0['world_from_head'])
        p1 = np.array(r1['world_from_head'])
        delta_t = p1[:3, 3] - (rot @ p0[:3, 3])
        assert delta_t == pytest.approx(shift, abs=0.002)
        delta_deg = np.degrees(np.linalg.norm(Rotation.from_matrix(p1[:3, :3] @ p0[:3, :3].T).as_rotvec()))
        assert delta_deg == pytest.approx(5.0, abs=0.5)
    finally:
        head_observer.rgbd_frame = orig_rgbd


def test_live_head_reanchors_after_sustained_rms_mismatch():
    """Switching to a differently sized head re-anchors instead of staying permanently lost."""
    h, w = 120, 160
    fx, fy, cx, cy = 400.0, 400.0, 80.0, 60.0
    us, vs = np.meshgrid(np.arange(w, dtype=float), np.arange(h, dtype=float))
    rays = np.stack(((us - cx) / fx, (vs - cy) / fy), axis=-1)
    pts0 = _synthetic_face_3d()
    # Second head scaled by 2.2x in XY so rigid Kabsch RMS against pts0 exceeds MAX_FIT_RMS_M.
    pts_new = {lid: np.array([pt[0] * 2.2, pt[1] * 2.2, pt[2]], float) for lid, pt in pts0.items()}

    def project(pts_dict):
        return np.array([[fx * pts_dict[lid][0] / pts_dict[lid][2] + cx,
                          fy * pts_dict[lid][1] / pts_dict[lid][2] + cy] for lid in head_observer.RIGID_IDS])

    def make_depth(pts_dict):
        d = np.full((h, w), 0.75, float)
        for pt in pts_dict.values():
            u, v = int(round(fx * pt[0] / pt[2] + cx)), int(round(fy * pt[1] / pt[2] + cy))
            d[max(0, v - 3):v + 4, max(0, u - 3):u + 4] = pt[2]
        return d

    class StubDetector:
        def __init__(self, uv):
            self.uv = uv

        def detect(self, bgr):
            return self.uv.copy() if bgr.shape[:2] == (h, w) else None

    binding = {
        'calibration': {'bundle_id': 'test-bundle'},
        'robot_world': {'frame': 'world', 'world_from_base': np.eye(4).tolist()},
        'observer_epoch': 'test-epoch',
        'evidence_kind': 'live-rgbd',
    }
    worker = head_observer.LiveHead(binding, detector=StubDetector(project(pts0)))
    worker._last_rot = None
    frame = {'image': np.zeros((h, w, 3), np.uint8), 'depth_m': make_depth(pts0), 'timestamp_ns': 10_000_000_000}
    orig_rgbd = head_observer.rgbd_frame
    try:
        head_observer.rgbd_frame = lambda _f: ({'depth_m': make_depth(pts0), 'rays': rays, 'depth_range': (0.03, 2.0)}, [])
        assert worker.head(frame, np.eye(4))['source'] == 'measured'
        worker.detector.uv = project(pts_new)
        d_new = make_depth(pts_new)
        head_observer.rgbd_frame = lambda _f: ({'depth_m': d_new, 'rays': rays, 'depth_range': (0.03, 2.0)}, [])
        for _ in range(head_observer.MAX_CONSECUTIVE_RMS_LOSSES):
            res = worker.head(frame, np.eye(4))
            assert res['source'] == 'lost'
        assert worker.head(frame, np.eye(4))['source'] == 'measured'
    finally:
        head_observer.rgbd_frame = orig_rgbd


def test_model_spec_is_well_formed():
    spec = json.loads(head_observer.MODEL_SPEC.read_text())
    assert spec['schema'] == 'tatbot.pose-model-spec/1'
    assert spec['name'] == 'mediapipe-face-v1'
    assert len(spec['files']) == 1
    assert len(spec['files'][0]['sha256']) == 64


def test_idle_empty_scene_sweeps_one_search_roi_per_turn():
    calls = []

    class EmptyDetector:
        def detect(self, bgr):
            calls.append(bgr.shape[:2])
            return None

    binding = {
        'calibration': {'bundle_id': 'test-bundle'},
        'robot_world': {'frame': 'world', 'world_from_base': np.eye(4).tolist()},
    }
    worker = head_observer.LiveHead(binding, detector=EmptyDetector())
    img = np.zeros((100, 100, 3), np.uint8)
    # Cold frame 0 sweeps all SEARCH_ROIS x ROTATIONS.
    assert worker._detect_in_image(img) is None
    assert len(calls) == len(head_observer.SEARCH_ROIS) * len(head_observer.ROTATIONS)
    calls.clear()
    # Subsequent empty frames probe one ROI per turn (6x fewer detector calls).
    for _ in range(len(head_observer.SEARCH_ROIS)):
        assert worker._detect_in_image(img) is None
    assert len(calls) == len(head_observer.SEARCH_ROIS) * len(head_observer.ROTATIONS)
