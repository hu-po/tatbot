"""Tests for the shared RGB-D observer library (`scripts/lib/rgbd_observer.py`)."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'scripts' / 'lib'))

import rgbd_observer  # noqa: E402


def test_sample_depth_median_ignores_zeros_nans_and_oob():
    depth = np.full((20, 20), 0.75, dtype=float)
    depth[10, 10] = 0.0
    depth[10, 11] = np.nan
    depth[9, 9] = 5.0
    out = rgbd_observer.sample_depth_median(depth, [(10, 10), (-1, 5), (5, 25), (np.nan, 5)], window_px=1)
    assert out[0] == pytest.approx(0.75)
    assert np.isnan(out[1:]).all()


def test_lift_pixels_to_3d_matches_exact_rays_and_pinhole():
    height, width = 40, 50
    fx, fy, cx, cy = 400.0, 410.0, 25.0, 20.0
    us, vs = np.meshgrid(np.arange(width, dtype=float), np.arange(height, dtype=float))
    rays = np.stack(((us - cx) / fx, (vs - cy) / fy), axis=-1)
    depth = np.full((height, width), 0.80, dtype=float)
    pixels = np.array([[25.0, 20.0], [35.5, 14.25]], float)
    intrinsics = [[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]]

    pts_rays, z_rays = rgbd_observer.lift_pixels_to_3d(pixels, depth, rays=rays, depth_offset_m=0.02)
    pts_pin, z_pin = rgbd_observer.lift_pixels_to_3d(pixels, depth, intrinsics=intrinsics, depth_offset_m=0.02)

    assert np.allclose(z_rays, 0.82)
    assert np.allclose(pts_rays, pts_pin, atol=1e-6)
    rays3 = np.concatenate((rays, np.ones((height, width, 1))), axis=-1)
    pts_rays3, _ = rgbd_observer.lift_pixels_to_3d(pixels, depth, rays=rays3, depth_offset_m=0.02)
    assert np.allclose(pts_rays3, pts_pin, atol=1e-6)
    assert pts_rays[0] == pytest.approx([0.0, 0.0, 0.82], abs=1e-6)


def test_kabsch_rigid_recovers_se3_without_reflection():
    rng = np.random.default_rng(7)
    src = rng.uniform(-0.15, 0.15, size=(12, 3))
    rot_true = Rotation.from_euler('xyz', [18.0, -11.0, 27.0], degrees=True).as_matrix()
    trans_true = np.array([0.42, -0.13, 0.65])
    dst = src @ rot_true.T + trans_true

    rot, trans, rms = rgbd_observer.kabsch_rigid(src, dst)
    assert np.linalg.det(rot) == pytest.approx(1.0, abs=1e-6)
    assert np.allclose(rot, rot_true, atol=1e-6)
    assert np.allclose(trans, trans_true, atol=1e-6)
    assert rms < 1e-6


def test_pose_smoother_blends_translation_and_slerp_and_resets():
    smoother = rgbd_observer.PoseSmoother(alpha_t=0.5, alpha_r=0.5)
    t0 = np.eye(4)
    t1 = np.eye(4)
    t1[:3, 3] = [0.10, 0.0, 0.0]
    t1[:3, :3] = Rotation.from_euler('z', 20.0, degrees=True).as_matrix()

    first = smoother(t0)
    assert np.allclose(first, t0)
    mid = smoother(t1)
    assert mid[:3, 3] == pytest.approx([0.05, 0.0, 0.0], abs=1e-6)
    angle = np.degrees(np.linalg.norm(Rotation.from_matrix(mid[:3, :3]).as_rotvec()))
    assert angle == pytest.approx(10.0, abs=1e-4)

    smoother.reset()
    fresh = smoother(t1)
    assert np.allclose(fresh, t1, atol=1e-6)


def test_arm_segments_and_on_arm_mask_fresh_links_only(tmp_path):
    link0 = np.eye(4)
    link1 = np.eye(4)
    link1[:3, 3] = [0.0, 0.0, 0.5]
    envelope = {
        'schema': 'tatbot.arm-state/1',
        'stamp': {'wall_ns': 10_000_000_000},
        'payload': {
            'frame': 'world',
            'links': [
                {'frame': 'base', 'parent': 'world', 'pose': link0.tolist()},
                {'frame': 'wrist', 'parent': 'base', 'pose': link1.tolist()},
            ],
        },
    }
    sidecar = tmp_path / 'arm-state.json'
    sidecar.write_text(json.dumps([envelope]))
    states = rgbd_observer.read_arm_states(sidecar)
    segs = rgbd_observer.arm_segments(states, np.eye(4), 10_200_000_000)
    assert len(segs) == 1
    assert rgbd_observer.arm_segments(states, np.eye(4), 15_000_000_000) == []

    mask = rgbd_observer.on_arm(np.array([[0.01, 0.0, 0.25], [0.5, 0.5, 0.25], [np.nan, 0.0, 0.0]]), segs)
    assert mask.tolist() == [True, False, False]


def test_checked_model_and_audit_model(tmp_path):
    payload = b'model-weights-v1'
    model_file = tmp_path / 'weights.bin'
    model_file.write_bytes(payload)
    spec = {
        'files': [{'path': 'weights.bin', 'size': len(payload), 'sha256': hashlib.sha256(payload).hexdigest()}],
        'entries': {'main': 'weights.bin'},
    }
    assert rgbd_observer.checked_model(spec, tmp_path) == {'main': model_file}
    assert rgbd_observer.audit_model(spec, tmp_path) == {'weights.bin': 'ok'}

    model_file.write_bytes(b'X' * len(payload))
    assert rgbd_observer.audit_model(spec, tmp_path) == {'weights.bin': 'sha256 differs from the pin'}
