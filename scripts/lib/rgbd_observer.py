"""Shared RGB-D observer primitives for overhead Python workers (`posed`, `headd`, etc.).

Provides protocol stdout isolation, pinned model verification/auditing, windowed depth sampling,
exact Brown-Conrady 2D-to-3D pixel lifting, robot-arm occlusion masking from `tatbot.arm-state/1`
envelopes, Kabsch rigid SE(3) alignment, and point/SE(3) exponential smoothers.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

WINDOW_PX = 3
ARM_RADIUS_M = 0.08
ARM_STATE_AGE_S = 1.0
SMOOTHING = 0.5


def protocol_stream():
    """Return a clean JSONL reply stream on duplicated fd 1 and redirect stdout to stderr.

    ML runtimes print to stdout while loading or compiling; keeping fd 1 isolated ensures
    library chatter never corrupts the supervisor's JSONL worker pipe.
    """
    replies = os.fdopen(os.dup(1), 'w')
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    return replies


def checked_model(spec: dict, directory: str | Path) -> dict[str, Path]:
    """Verify every pinned model file under `directory` exists at its exact byte size."""
    root = Path(directory)
    for entry in spec['files']:
        path = root / entry['path']
        if not path.is_file() or path.stat().st_size != entry['size']:
            raise ValueError(f"pose model file {entry['path']} is missing or not its pinned size")
    return {name: root / path for name, path in spec['entries'].items()}


def audit_model(spec: dict, directory: str | Path) -> dict[str, str]:
    """Hash every pinned model file under `directory`: {path: 'ok' | reason}."""
    report: dict[str, str] = {}
    for entry in spec['files']:
        path = Path(directory) / entry['path']
        if not path.is_file():
            report[entry['path']] = 'missing'
            continue
        digest = hashlib.sha256()
        with path.open('rb') as handle:
            while chunk := handle.read(1 << 20):
                digest.update(chunk)
        report[entry['path']] = 'ok' if digest.hexdigest() == entry['sha256'] else 'sha256 differs from the pin'
    return report


def sample_depth_median(depth_m: np.ndarray, pixels, *, window_px: int = WINDOW_PX) -> np.ndarray:
    """Median valid depth (m) in a `(2*window_px+1)^2` patch around each `(u, v)` pixel."""
    depth_m = np.asarray(depth_m, float)
    height, width = depth_m.shape
    out = np.full(len(pixels), np.nan, float)
    for index, (u, v) in enumerate(np.asarray(pixels, float)):
        if not (np.isfinite(u) and np.isfinite(v) and 0 <= u < width and 0 <= v < height):
            continue
        ui, vi = int(u), int(v)
        patch = depth_m[max(0, vi - window_px):vi + window_px + 1, max(0, ui - window_px):ui + window_px + 1]
        valid = patch[np.isfinite(patch) & (patch > 0)]
        if valid.size:
            out[index] = float(np.median(valid))
    return out


def _bilinear_rays(rays: np.ndarray, pixels: np.ndarray) -> np.ndarray:
    """Sample precomputed `(H, W, 2)` or `(H, W, 3)` ray directions at subpixel `(u, v)` coordinates."""
    if rays.ndim != 3 or rays.shape[2] not in (2, 3):
        raise ValueError(f'expected rays shape (H, W, 2|3), got {rays.shape}')
    xy = rays[..., :2] / rays[..., 2:3] if rays.shape[2] == 3 else rays
    height, width = xy.shape[:2]
    out = np.full((len(pixels), 2), np.nan, float)
    for idx, (u, v) in enumerate(pixels):
        if not (np.isfinite(u) and np.isfinite(v) and 0 <= u < width and 0 <= v < height):
            continue
        u0 = min(int(np.floor(u)), width - 1)
        v0 = min(int(np.floor(v)), height - 1)
        u1 = min(u0 + 1, width - 1)
        v1 = min(v0 + 1, height - 1)
        du, dv = u - u0, v - v0
        top = (1.0 - du) * xy[v0, u0] + du * xy[v0, u1]
        bot = (1.0 - du) * xy[v1, u0] + du * xy[v1, u1]
        out[idx] = (1.0 - dv) * top + dv * bot
    return out


def lift_pixels_to_3d(
    pixels,
    depth_m: np.ndarray,
    *,
    rays: np.ndarray | None = None,
    intrinsics=None,
    depth_offset_m: float | np.ndarray = 0.0,
    window_px: int = WINDOW_PX,
) -> tuple[np.ndarray, np.ndarray]:
    """Lift 2D pixels to 3D camera-frame points using exact `rays` (preferred) or pinhole `intrinsics`.

    Returns `(points_3d, centre_z)` where invalid pixels carry `NaN`.
    """
    pts = np.asarray(pixels, float).reshape(-1, 2)
    centre_z = sample_depth_median(depth_m, pts, window_px=window_px) + np.asarray(depth_offset_m, float)
    if rays is not None:
        xy_unit = _bilinear_rays(np.asarray(rays, float), pts)
        return np.column_stack((xy_unit[:, 0] * centre_z, xy_unit[:, 1] * centre_z, centre_z)), centre_z
    if intrinsics is None:
        raise ValueError('lift_pixels_to_3d requires either rays or intrinsics')
    (fx, _, cx), (_, fy, cy) = intrinsics[0], intrinsics[1]
    lifted = np.column_stack(((pts[:, 0] - cx) * centre_z / fx, (pts[:, 1] - cy) * centre_z / fy, centre_z))
    return lifted, centre_z


def read_arm_states(path: str | Path | None) -> list[dict]:
    """Read the `arm-state.json` sidecar written by the supervisor, or `[]` when absent."""
    if not path:
        return []
    try:
        states = json.loads(Path(path).read_bytes()[:1 << 20])
    except (OSError, ValueError):
        return []
    return states if isinstance(states, list) else []


def arm_segments(
    states,
    camera_from_world: np.ndarray,
    capture_ns: int,
    *,
    max_age_s: float = ARM_STATE_AGE_S,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return fresh arm link segments `(start, end)` in the camera frame from `tatbot.arm-state/1`."""
    segments: list[tuple[np.ndarray, np.ndarray]] = []
    for state in states or ():
        body = state.get('payload') or {}
        age_ns = abs(int(capture_ns) - int((state.get('stamp') or {}).get('wall_ns', 0)))
        if body.get('frame') != 'world' or age_ns > max_age_s * 1e9:
            continue
        links = body.get('links') or ()
        origins = {link['frame']: (camera_from_world @ np.asarray(link['pose'], float))[:3, 3] for link in links}
        segments += [(origins[link['frame']], origins[link['parent']]) for link in links if link['parent'] in origins]
    return segments


def on_arm(points, segments, *, radius_m: float = ARM_RADIUS_M) -> np.ndarray:
    """Boolean mask of points lying within `radius_m` of any robot arm link segment."""
    points = np.nan_to_num(np.asarray(points, float), nan=np.inf, posinf=np.inf)
    near = np.zeros(len(points), bool)
    for start, end in segments:
        along = end - start
        length2 = float(along @ along)
        with np.errstate(invalid='ignore'):
            t = np.clip((points - start) @ along / length2, 0, 1) if length2 > 0 else np.zeros(len(points))
            near |= np.linalg.norm(points - (start + np.nan_to_num(t)[:, None] * along), axis=1) < radius_m
    return near


def kabsch_rigid(src_pts: np.ndarray, dst_pts: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Compute proper rigid transform `(R, t, rms_m)` minimizing `||R @ src + t - dst||`."""
    src = np.asarray(src_pts, float).reshape(-1, 3)
    dst = np.asarray(dst_pts, float).reshape(-1, 3)
    if len(src) < 3 or len(src) != len(dst):
        raise ValueError('kabsch_rigid requires at least 3 matched 3D point pairs')
    src_mean = src.mean(axis=0)
    dst_mean = dst.mean(axis=0)
    cov = (src - src_mean).T @ (dst - dst_mean)
    u_mat, _, vt_mat = np.linalg.svd(cov)
    rot = vt_mat.T @ u_mat.T
    if np.linalg.det(rot) < 0:
        vt_mat[-1, :] *= -1.0
        rot = vt_mat.T @ u_mat.T
    trans = dst_mean - rot @ src_mean
    err = (src @ rot.T + trans) - dst
    rms = float(np.sqrt(np.mean(np.sum(err * err, axis=1))))
    return rot, trans, rms


class PointSmoother:
    """Exponential smoother over per-point 3D arrays; newly visible points start unblended."""

    def __init__(self, alpha: float = SMOOTHING):
        self.alpha = float(alpha)
        self.points: np.ndarray | None = None
        self.seen: np.ndarray | None = None

    def __call__(self, points: np.ndarray, visible: np.ndarray) -> np.ndarray:
        if self.points is not None and self.seen is not None:
            both = visible & self.seen
            points = points.copy()
            points[both] = self.alpha * points[both] + (1.0 - self.alpha) * self.points[both]
        self.points, self.seen = points, visible.copy()
        return points

    def reset(self) -> None:
        self.points, self.seen = None, None


class PoseSmoother:
    """SE(3) exponential smoother: linear blend on translation, SLERP on SO(3) rotation."""

    def __init__(self, alpha_t: float = 0.4, alpha_r: float = 0.35):
        self.alpha_t = float(alpha_t)
        self.alpha_r = float(alpha_r)
        self.pose: np.ndarray | None = None

    def __call__(self, matrix: np.ndarray) -> np.ndarray:
        mat = np.asarray(matrix, float)
        if self.pose is None:
            self.pose = mat.copy()
            return self.pose.copy()
        out = np.eye(4, dtype=float)
        out[:3, 3] = self.alpha_t * mat[:3, 3] + (1.0 - self.alpha_t) * self.pose[:3, 3]
        slerp = Slerp([0.0, 1.0], Rotation.from_matrix([self.pose[:3, :3], mat[:3, :3]]))
        out[:3, :3] = slerp([self.alpha_r])[0].as_matrix()
        self.pose = out
        return out.copy()

    def reset(self) -> None:
        self.pose = None
